"""
05_rag_translation.py
──────────────────────
Tüm prompting stratejilerini çalıştıran ana çeviri pipeline'ı.

Bu script:
1. Modeli yükler (Qwen 2.5 7B Instruct, 4-bit)
2. ChromaDB'yi başlatır
3. Test setindeki 200 cümleyi her stratejiyle çevirir
4. Sonuçları JSON'a kaydeder

Çalıştırma:
    python src/05_rag_translation.py
    
    # Sadece belirli stratejiler:
    python src/05_rag_translation.py --strategies zero_shot rag_few_shot
    
    # Hızlı test (ilk 10 cümle):
    python src/05_rag_translation.py --max-samples 10
"""

import sys
import gc
import time
import json
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['PYTHONUTF8'] = '1'

import argparse
from pathlib import Path
from typing import List, Dict, Optional

import torch
from tqdm import tqdm
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).parent))
from utils import (
    logger,
    DATA_DIR,
    RESULTS_DIR,
    CHROMA_DIR,
    CHROMA_COLLECTION,
    EMBEDDING_MODEL,
    TOP_K,
    load_json,
    save_json,
    print_device_info,
    Timer,
)
from model_setup_helper import load_model_and_tokenizer, generate_text
from prompting_strategies_helper import (
    build_zero_shot_prompt,
    build_few_shot_static_prompt,
    build_cot_prompt,
    build_maps_prompt,
    build_rag_prompt,
    build_rag_maps_prompt,
    extract_translation_from_output,
)

# ─── Strateji Tanımları ───────────────────────────────────────────────────────
STRATEGIES = {
    "zero_shot": {
        "name": "Zero-Shot",
        "description": "Direkt çeviri talebi, örnek verilmez",
        "requires_rag": False,
        "prompt_fn": build_zero_shot_prompt,
    },
    "few_shot_static": {
        "name": "Few-Shot (Statik)",
        "description": "3 sabit çeviri örneği ile",
        "requires_rag": False,
        "prompt_fn": build_few_shot_static_prompt,
    },
    "cot": {
        "name": "Chain-of-Thought",
        "description": "Adım adım analiz sonrası çeviri",
        "requires_rag": False,
        "prompt_fn": build_cot_prompt,
    },
    "maps": {
        "name": "MAPS-Inspired",
        "description": "Anahtar kelime + konu analizi sonrası çeviri (He et al., 2023)",
        "requires_rag": False,
        "prompt_fn": build_maps_prompt,
    },
    "rag_few_shot": {
        "name": "RAG Few-Shot",
        "description": "ChromaDB'den semantik olarak benzer dinamik örnekler",
        "requires_rag": True,
        "prompt_fn": build_rag_prompt,
    },
    "rag_maps": {
        "name": "RAG + MAPS",
        "description": "Dinamik RAG örnekleri + yapılandırılmış MAPS analizi",
        "requires_rag": True,
        "prompt_fn": build_rag_maps_prompt,
    },
}


# ─── Yardımcı ─────────────────────────────────────────────────────────────────
def get_rag_components():
    """ChromaDB istemcisi ve embedding modelini başlat."""
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_collection(name=CHROMA_COLLECTION)
    embed_model = SentenceTransformer(EMBEDDING_MODEL)
    logger.info(f"ChromaDB hazır: {collection.count():,} doküman")
    return collection, embed_model


def retrieve_examples(
    source: str,
    collection,
    embed_model: SentenceTransformer,
    k: int = TOP_K,
) -> List[Dict]:
    """Kaynak cümleye benzer örnekleri getir."""
    query_emb = embed_model.encode(
        [source], normalize_embeddings=True, convert_to_numpy=True
    ).tolist()

    results = collection.query(
        query_embeddings=query_emb,
        n_results=k,
        include=["metadatas", "distances"],
    )

    examples = []
    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        dist = results["distances"][0][i]
        examples.append({
            "en": meta["en"],
            "tr": meta["tr"],
            "similarity": round(1 - dist, 4),
        })
    return examples


# ─── Ana Çeviri Fonksiyonu ────────────────────────────────────────────────────
def translate_all_strategies(
    test_pairs: List[Dict],
    strategy_keys: List[str],
    model,
    tokenizer,
    max_samples: Optional[int] = None,
) -> Dict[str, List[Dict]]:
    """
    Test setindeki tüm cümleleri seçilen stratejilerle çevir.

    Returns:
        Dict[strategy_key → List[{en, ref_tr, hyp_tr, prompt, raw_output, time_ms}]]
    """
    if max_samples:
        test_pairs = test_pairs[:max_samples]
        logger.info(f"Test seti {max_samples} ile sınırlandırıldı")

    # RAG gerektiren strateji var mı?
    needs_rag = any(STRATEGIES[k]["requires_rag"] for k in strategy_keys)
    collection, embed_model = (None, None)
    if needs_rag:
        logger.info("RAG bileşenleri başlatılıyor...")
        collection, embed_model = get_rag_components()

    results = {k: [] for k in strategy_keys}

    for idx, pair in enumerate(tqdm(test_pairs, desc="Cümle çevirisi")):
        source_en = pair["en"]
        ref_tr = pair["tr"]

        for strat_key in strategy_keys:
            strat = STRATEGIES[strat_key]
            t0 = time.time()

            # Prompt oluştur
            if strat["requires_rag"]:
                retrieved = retrieve_examples(source_en, collection, embed_model, k=TOP_K)
                prompt = strat["prompt_fn"](source_en, retrieved)
            else:
                prompt = strat["prompt_fn"](source_en)

            # Model inferansı
            raw_output = generate_text(model, tokenizer, prompt)

            # Çeviriyi çıkar
            hypothesis = extract_translation_from_output(raw_output, strat_key)

            elapsed_ms = int((time.time() - t0) * 1000)

            results[strat_key].append({
                "idx": idx,
                "en": source_en,
                "ref_tr": ref_tr,
                "hyp_tr": hypothesis,
                "raw_output": raw_output,
                "elapsed_ms": elapsed_ms,
            })

        # Her 10 cümlede kaydet (crash koruması)
        if (idx + 1) % 10 == 0:
            interim_path = RESULTS_DIR / "translations_interim.json"
            save_json(results, interim_path)

    return results


# ─── Kaydetme ──────────────────────────────────────────────────────────────────
def save_translations(results: Dict, strategy_keys: List[str]) -> None:
    """Her strateji için ayrı JSON dosyası kaydet."""
    for key in strategy_keys:
        out_path = RESULTS_DIR / f"translations_{key}.json"
        save_json(results[key], out_path)
        logger.info(f"Kaydedildi: {out_path} ({len(results[key])} çeviri)")

    # Tüm sonuçları tek dosyaya da kaydet
    save_json(results, RESULTS_DIR / "all_translations.json")


# ─── Main ─────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="MT Prompting Stratejileri")
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=list(STRATEGIES.keys()),
        default=list(STRATEGIES.keys()),
        help="Çalıştırılacak stratejiler (varsayılan: hepsi)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Test için kullanılacak maksimum cümle sayısı",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 60)
    print("  PART 4 – Çeviri Pipeline'ı")
    print("=" * 60)

    print_device_info()

    if not torch.cuda.is_available():
        logger.error("[ERROR] CUDA gerekli!")
        sys.exit(1)

    # Test verisi yükle
    test_file = DATA_DIR / "test_eval_pairs.json"
    if not test_file.exists():
        logger.error("[ERROR] test_eval_pairs.json bulunamadı! Önce 01_dataset_preparation.py çalıştırın.")
        sys.exit(1)

    test_pairs = load_json(test_file)
    logger.info(f"{len(test_pairs)} test çifti yüklendi")

    # ChromaDB kontrolü (RAG stratejisi seçildiyse)
    rag_strategies = [k for k in args.strategies if STRATEGIES[k]["requires_rag"]]
    if rag_strategies:
        chroma_info_file = DATA_DIR / "chroma_index_info.json"
        if not chroma_info_file.exists():
            logger.error("[ERROR] ChromaDB index bulunamadı! Önce 03_chromadb_indexing.py çalıştırın.")
            sys.exit(1)

    # Secilen stratejiler
    print("CHECKPOINT: Before model load")
    logger.info(f"Calistirilacak stratejiler: {args.strategies}")

    # Model yukle
    logger.info("Model yukleniyor (bu ~60 saniye surebilir)...")
    from model_setup_helper import load_model_and_tokenizer
    model, tokenizer = load_model_and_tokenizer()
    print("CHECKPOINT: After model load")

    # Cevir
    with Timer("Toplam ceviri suresi"):
        print("CHECKPOINT: Starting translation")
        results = translate_all_strategies(
            test_pairs=test_pairs,
            strategy_keys=args.strategies,
            model=model,
            tokenizer=tokenizer,
            max_samples=args.max_samples,
        )

    # Kaydet
    save_translations(results, args.strategies)

    # Belleği temizle
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Özet
    print("\n" + "=" * 60)
    print("[OK] Çeviri tamamlandı!")
    for key in args.strategies:
        n = len(results[key])
        avg_ms = sum(r["elapsed_ms"] for r in results[key]) / max(n, 1)
        print(f"  {STRATEGIES[key]['name']:30s}: {n} çeviri, ortalama {avg_ms:.0f}ms/cümle")
    print("=" * 60)


if __name__ == "__main__":
    main()
