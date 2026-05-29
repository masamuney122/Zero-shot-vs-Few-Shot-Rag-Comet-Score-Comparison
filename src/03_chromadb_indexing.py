"""
03_chromadb_indexing.py
────────────────────────
WMT16 eğitim çiftlerini ChromaDB vektör veritabanına index'ler.

İşlem:
1. train_index_pairs.json'dan çiftleri yükle
2. Sentence-Transformers ile EN cümlelerini göm (embed)
3. ChromaDB'ye kaydet (kalıcı, disk üzerinde)

Bu index daha sonra RAG için kullanılır.

Çalıştırma:
    python src/03_chromadb_indexing.py
"""

import sys
import json
from pathlib import Path
from typing import List, Dict

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from utils import (
    logger,
    DATA_DIR,
    CHROMA_DIR,
    CHROMA_COLLECTION,
    EMBEDDING_MODEL,
    TOP_K,
    load_json,
    save_json,
)

BATCH_SIZE = 256  # ChromaDB'ye toplu ekleme için batch boyutu


def get_chroma_client() -> chromadb.PersistentClient:
    """Kalıcı ChromaDB istemcisi oluştur veya mevcut olanı döndür."""
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    return client


def get_or_create_collection(client: chromadb.PersistentClient) -> chromadb.Collection:
    """Koleksiyonu al veya oluştur."""
    try:
        collection = client.get_collection(name=CHROMA_COLLECTION)
        count = collection.count()
        logger.info(f"Mevcut koleksiyon bulundu: '{CHROMA_COLLECTION}' ({count:,} doküman)")
        return collection
    except Exception:
        collection = client.create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},  # Cosine similarity kullan
        )
        logger.info(f"Yeni koleksiyon oluşturuldu: '{CHROMA_COLLECTION}'")
        return collection


def load_embedding_model(model_name: str = EMBEDDING_MODEL) -> SentenceTransformer:
    """Sentence-Transformer embedding modelini yükle."""
    logger.info(f"Embedding modeli yükleniyor: {model_name}")
    model = SentenceTransformer(model_name)
    logger.info("[OK] Embedding modeli hazır")
    return model


def embed_sentences(
    model: SentenceTransformer,
    sentences: List[str],
    batch_size: int = 64,
    show_progress: bool = True,
) -> np.ndarray:
    """Cümleleri vektörlere dönüştür."""
    embeddings = model.encode(
        sentences,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,  # Cosine similarity için normalize et
        convert_to_numpy=True,
    )
    return embeddings


def index_pairs(
    collection: chromadb.Collection,
    pairs: List[Dict],
    embed_model: SentenceTransformer,
) -> None:
    """
    Çeviri çiftlerini ChromaDB'ye index'le.

    Yapı:
    - documents: EN kaynak cümlesi (arama bu üzerinden yapılır)
    - metadatas: {"tr": Türkçe çeviri, "en": İngilizce kaynak}
    - ids: unique string ID
    - embeddings: embed_model tarafından oluşturulmuş vektörler
    """
    logger.info(f"{len(pairs):,} çift embed ediliyor...")

    en_sentences = [p["en"] for p in pairs]
    embeddings = embed_sentences(embed_model, en_sentences)

    # Batch olarak ekle
    logger.info("ChromaDB'ye ekleniyor...")
    for start in tqdm(range(0, len(pairs), BATCH_SIZE), desc="ChromaDB batch"):
        end = min(start + BATCH_SIZE, len(pairs))
        batch_pairs = pairs[start:end]
        batch_embeddings = embeddings[start:end].tolist()

        collection.add(
            ids=[f"pair_{start + i}" for i in range(len(batch_pairs))],
            documents=[p["en"] for p in batch_pairs],
            metadatas=[{"tr": p["tr"], "en": p["en"]} for p in batch_pairs],
            embeddings=batch_embeddings,
        )

    logger.info(f"[OK] {len(pairs):,} çift başarıyla index'lendi")


def retrieve_similar_examples(
    query: str,
    collection: chromadb.Collection,
    embed_model: SentenceTransformer,
    k: int = TOP_K,
) -> List[Dict]:
    """
    Sorgu cümlesine en benzer k çeviri çiftini getir.

    Returns:
        List[Dict]: [{"en": ..., "tr": ...}, ...] sıralı benzerlik listesi
    """
    query_embedding = embed_model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=k,
        include=["metadatas", "distances", "documents"],
    )

    examples = []
    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        examples.append({
            "en": meta["en"],
            "tr": meta["tr"],
            "similarity": round(1 - distance, 4),  # cosine distance → similarity
        })

    return examples


def test_retrieval(
    collection: chromadb.Collection,
    embed_model: SentenceTransformer,
    n_tests: int = 3,
) -> None:
    """Geri çağırma sistemini test et."""
    test_queries = [
        "The parliament voted on the new law yesterday.",
        "She is studying computer science at the university.",
        "The economy grew by three percent last quarter.",
    ]

    print("\n" + "=" * 70)
    print("🔍 RAG GERİ ÇAĞIRMA TESTİ")
    print("=" * 70)

    for query in test_queries[:n_tests]:
        examples = retrieve_similar_examples(query, collection, embed_model, k=3)
        print(f"\nSorgu: {query}")
        print("  En benzer örnekler:")
        for j, ex in enumerate(examples):
            print(f"  [{j+1}] (sim={ex['similarity']:.3f}) EN: {ex['en'][:60]}...")
            print(f"       TR: {ex['tr'][:60]}...")

    print("=" * 70)


def main():
    print("\n" + "=" * 60)
    print("  PART 3 – ChromaDB Indexleme")
    print("=" * 60)

    # Veri setini yükle
    index_file = DATA_DIR / "train_index_pairs.json"
    if not index_file.exists():
        logger.error(f"[ERROR] {index_file} bulunamadı! Önce 01_dataset_preparation.py çalıştırın.")
        sys.exit(1)

    pairs = load_json(index_file)
    logger.info(f"{len(pairs):,} çift yüklendi")

    # Embedding modeli yükle
    embed_model = load_embedding_model()

    # ChromaDB bağlantısı
    client = get_chroma_client()
    collection = get_or_create_collection(client)

    # Zaten index'lendiyse atla
    if collection.count() >= len(pairs):
        logger.info(f"Koleksiyon zaten dolu ({collection.count():,} doküman). Index atlanıyor.")
    else:
        # Boşsa veya eksikse tamamen yeniden index'le
        if collection.count() > 0:
            logger.info("Mevcut koleksiyon siliniyor ve yeniden oluşturuluyor...")
            client.delete_collection(CHROMA_COLLECTION)
            collection = get_or_create_collection(client)

        index_pairs(collection, pairs, embed_model)

    # Index bilgilerini kaydet
    index_info = {
        "collection_name": CHROMA_COLLECTION,
        "embedding_model": EMBEDDING_MODEL,
        "total_documents": collection.count(),
        "similarity_metric": "cosine",
        "top_k_default": TOP_K,
    }
    save_json(index_info, DATA_DIR / "chroma_index_info.json")

    # Test
    test_retrieval(collection, embed_model)

    print("\n[OK] ChromaDB indexleme tamamlandı!")
    print(f"  Koleksiyon: {CHROMA_COLLECTION}")
    print(f"  Toplam doküman: {collection.count():,}")
    print(f"  Depolama: {CHROMA_DIR}")


if __name__ == "__main__":
    main()
