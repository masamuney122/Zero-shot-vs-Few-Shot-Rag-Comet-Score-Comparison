"""
01_dataset_preparation.py
─────────────────────────
WMT16 EN→TR veri setini yükler, temizler ve kaydeder.
- Train'den 5.000 çift → ChromaDB indexleme için
- Test'ten 200 çift → Değerlendirme için
- Veri seti istatistiklerini raporlar

Çalıştırma:
    python src/01_dataset_preparation.py
"""

import sys
import json
import random
from pathlib import Path
from collections import Counter

import numpy as np
from tqdm import tqdm
from datasets import load_dataset

# Proje kökünü sys.path'e ekle
sys.path.insert(0, str(Path(__file__).parent))
from utils import (
    logger,
    DATA_DIR,
    TRAIN_INDEX_SIZE,
    TEST_SIZE,
    MIN_TOKENS,
    MAX_TOKENS,
    save_json,
    is_valid_sentence,
)

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def load_wmt16_dataset():
    """WMT16 tr-en veri setini Hugging Face'den yükle."""
    logger.info("WMT16 tr-en veri seti yükleniyor...")
    dataset = load_dataset("wmt/wmt16", "tr-en", trust_remote_code=True)
    logger.info(f"Bölümler: {list(dataset.keys())}")
    for split, data in dataset.items():
        logger.info(f"  {split:10s}: {len(data):>8,} çift")
    return dataset


def extract_pairs(dataset_split) -> list[dict]:
    """Dataset bölümünden EN-TR çiftlerini çıkar."""
    pairs = []
    for item in dataset_split:
        translation = item["translation"]
        en = translation.get("en", "").strip()
        tr = translation.get("tr", "").strip()
        if en and tr:
            pairs.append({"en": en, "tr": tr})
    return pairs


def filter_pairs(pairs: list[dict]) -> list[dict]:
    """
    Kalite filtresi uygula:
    - Çok kısa / çok uzun cümleleri at
    - Boş çiftleri at
    - Kaynak ile hedefin aşırı uzunluk oranını kontrol et
    """
    filtered = []
    stats = Counter()

    for pair in pairs:
        en, tr = pair["en"], pair["tr"]

        if not is_valid_sentence(en, MIN_TOKENS, MAX_TOKENS):
            stats["en_length_fail"] += 1
            continue

        if not is_valid_sentence(tr, MIN_TOKENS, MAX_TOKENS):
            stats["tr_length_fail"] += 1
            continue

        # Uzunluk oranı kontrolü (çok büyük fark → muhtemelen yanlış hizalama)
        en_len = len(en.split())
        tr_len = len(tr.split())
        ratio = max(en_len, tr_len) / max(min(en_len, tr_len), 1)
        if ratio > 4.0:
            stats["ratio_fail"] += 1
            continue

        filtered.append(pair)
        stats["ok"] += 1

    logger.info(f"Filtreleme istatistikleri: {dict(stats)}")
    return filtered


def compute_dataset_statistics(pairs: list[dict]) -> dict:
    """Veri seti istatistiklerini hesapla."""
    en_lengths = [len(p["en"].split()) for p in pairs]
    tr_lengths = [len(p["tr"].split()) for p in pairs]

    stats = {
        "total_pairs": len(pairs),
        "en_avg_tokens": round(float(np.mean(en_lengths)), 2),
        "en_median_tokens": round(float(np.median(en_lengths)), 2),
        "en_min_tokens": int(np.min(en_lengths)),
        "en_max_tokens": int(np.max(en_lengths)),
        "tr_avg_tokens": round(float(np.mean(tr_lengths)), 2),
        "tr_median_tokens": round(float(np.median(tr_lengths)), 2),
        "tr_min_tokens": int(np.min(tr_lengths)),
        "tr_max_tokens": int(np.max(tr_lengths)),
    }
    return stats


def sample_pairs(pairs: list[dict], n: int, seed: int = RANDOM_SEED) -> list[dict]:
    """Rastgele n çift seç."""
    rng = random.Random(seed)
    if len(pairs) <= n:
        return pairs
    return rng.sample(pairs, n)


def print_examples(pairs: list[dict], n: int = 5) -> None:
    """Örnek çiftleri ekrana yazdır."""
    print("\n" + "=" * 70)
    print("[LIST] ÖRNEK ÇEVİRİ ÇİFTLERİ")
    print("=" * 70)
    for i, pair in enumerate(pairs[:n]):
        print(f"\n[{i+1}] EN: {pair['en']}")
        print(f"     TR: {pair['tr']}")
    print("=" * 70 + "\n")


def main():
    print("\n" + "=" * 60)
    print("  PART 1 – Dataset Hazırlama")
    print("=" * 60)

    # 1. Veri setini yükle
    dataset = load_wmt16_dataset()

    # 2. Çiftleri çıkar
    logger.info("Eğitim ve test çiftleri çıkarılıyor...")
    train_pairs_raw = extract_pairs(dataset["train"])
    validation_pairs_raw = extract_pairs(dataset["validation"])
    test_pairs_raw = extract_pairs(dataset["test"])

    logger.info(f"Ham çift sayıları → Train: {len(train_pairs_raw):,} | "
                f"Val: {len(validation_pairs_raw):,} | Test: {len(test_pairs_raw):,}")

    # 3. Filtrele
    logger.info("Kalite filtresi uygulanıyor...")
    train_filtered = filter_pairs(train_pairs_raw)
    test_filtered = filter_pairs(test_pairs_raw)

    logger.info(f"Filtre sonrası → Train: {len(train_filtered):,} | Test: {len(test_filtered):,}")

    # 4. İstatistikler
    train_stats = compute_dataset_statistics(train_filtered)
    test_stats = compute_dataset_statistics(test_filtered)

    print("\n[STAT] EĞİTİM SETİ İSTATİSTİKLERİ (filtrelenmiş):")
    for k, v in train_stats.items():
        print(f"  {k:30s}: {v}")

    # 5. Örnekleme
    logger.info(f"ChromaDB için {TRAIN_INDEX_SIZE:,} eğitim çifti seçiliyor...")
    train_index_pairs = sample_pairs(train_filtered, TRAIN_INDEX_SIZE, seed=42)

    logger.info(f"Test için {TEST_SIZE:,} çift seçiliyor...")
    test_eval_pairs = sample_pairs(test_filtered, TEST_SIZE, seed=123)

    # 6. Örnek göster
    print_examples(test_eval_pairs, n=5)

    # 7. Kaydet
    save_json(train_index_pairs, DATA_DIR / "train_index_pairs.json")
    save_json(test_eval_pairs, DATA_DIR / "test_eval_pairs.json")

    # Ham istatistikleri de kaydet (rapor için)
    full_stats = {
        "dataset": "WMT16 EN-TR",
        "source": "https://huggingface.co/datasets/wmt/wmt16",
        "language_pair": "English → Turkish",
        "raw_counts": {
            "train": len(train_pairs_raw),
            "validation": len(validation_pairs_raw),
            "test": len(test_pairs_raw),
        },
        "filtered_counts": {
            "train": len(train_filtered),
            "test": len(test_filtered),
        },
        "used_for_experiment": {
            "chroma_index": len(train_index_pairs),
            "evaluation": len(test_eval_pairs),
        },
        "filter_criteria": {
            "min_tokens": MIN_TOKENS,
            "max_tokens": MAX_TOKENS,
            "max_length_ratio": 4.0,
        },
        "train_stats": train_stats,
        "test_stats": test_stats,
        "example_pairs": test_eval_pairs[:10],
    }
    save_json(full_stats, DATA_DIR / "dataset_statistics.json")

    print("\n[OK] Dataset hazırlama tamamlandı!")
    print(f"  → ChromaDB index çiftleri: {DATA_DIR / 'train_index_pairs.json'}")
    print(f"  → Test değerlendirme çiftleri: {DATA_DIR / 'test_eval_pairs.json'}")
    print(f"  → İstatistikler: {DATA_DIR / 'dataset_statistics.json'}")


if __name__ == "__main__":
    main()
