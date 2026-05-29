"""
utils.py - Ortak yardımcı fonksiyonlar
Homework 2: Prompt Engineering & RAG for Machine Translation (EN→TR)
"""

import json
import os
import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import torch
import numpy as np

# ─── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("hw2")

# ─── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)

# ─── Constants ───────────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHROMA_COLLECTION = "wmt16_en_tr"

# Dataset params
TRAIN_INDEX_SIZE = 5_000   # ChromaDB'ye index edilecek eğitim çifti sayısı
TEST_SIZE = 200             # Değerlendirme için test cümlesi sayısı
MIN_TOKENS = 5
MAX_TOKENS = 100

# Generation params
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.1           # Deterministik çeviri için düşük sıcaklık
DO_SAMPLE = False

# RAG params
TOP_K = 3                   # Kaç örnek getirilecek


# ─── JSON Utils ──────────────────────────────────────────────────────────────
def save_json(data: Any, path: Path) -> None:
    """JSON dosyasına kaydet."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved → {path}")


def load_json(path: Path) -> Any:
    """JSON dosyasından yükle."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ─── GPU Utils ───────────────────────────────────────────────────────────────
def get_device_info() -> Dict[str, Any]:
    """GPU/CPU bilgisini döndür."""
    info = {
        "cuda_available": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["vram_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        info["vram_free_gb"] = round(
            (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)) / 1e9, 2
        )
        info["cuda_version"] = torch.version.cuda
    return info


def print_device_info() -> None:
    """GPU bilgisini ekrana yazdır."""
    info = get_device_info()
    print("\n" + "=" * 50)
    print("[PC]  DONANIM BİLGİSİ")
    print("=" * 50)
    for k, v in info.items():
        print(f"  {k:25s}: {v}")
    print("=" * 50 + "\n")


# ─── Text Cleaning ────────────────────────────────────────────────────────────
def is_valid_sentence(text: str, min_tokens: int = MIN_TOKENS, max_tokens: int = MAX_TOKENS) -> bool:
    """Cümle geçerlilik kontrolü (token sayısı bazlı)."""
    if not text or not text.strip():
        return False
    tokens = text.strip().split()
    return min_tokens <= len(tokens) <= max_tokens


def clean_translation_output(output: str, prompt: str) -> str:
    """
    Model çıktısından sadece çeviriyi ayıkla.
    Prompt echo'sunu, açıklamaları ve fazla satırları temizle.
    """
    # Prompt'u çıkar (eğer model echo ediyorsa)
    if prompt in output:
        output = output[len(prompt):]

    # Türkçe çeviri satırını bul
    lines = output.strip().split("\n")

    # İlk boş olmayan satırı al
    for line in lines:
        line = line.strip()
        # Açıklama satırlarını atla
        if not line:
            continue
        skip_prefixes = [
            "Translation:", "Türkçe:", "Turkish:", "Output:",
            "Note:", "Here", "The translation", "I ", "Let me",
            "Step", "Keywords", "Topic", "Analysis",
        ]
        if any(line.startswith(p) for p in skip_prefixes):
            continue
        return line

    # Hiçbir şey bulunamazsa ilk satırı döndür
    return lines[0].strip() if lines else output.strip()


def extract_final_translation(raw_output: str) -> str:
    """
    MAPS veya CoT çıktısından 'Final Translation:' bölümünü çıkar.
    """
    markers = ["Final Translation:", "Nihai Çeviri:", "Çeviri:", "Translation:"]
    for marker in markers:
        if marker in raw_output:
            parts = raw_output.split(marker)
            candidate = parts[-1].strip().split("\n")[0].strip()
            if candidate:
                return candidate

    # Marker bulunamazsa son boş olmayan satırı döndür
    lines = [l.strip() for l in raw_output.strip().split("\n") if l.strip()]
    return lines[-1] if lines else raw_output.strip()


# ─── Timer ────────────────────────────────────────────────────────────────────
class Timer:
    """Basit zamanlayıcı."""

    def __init__(self, name: str = ""):
        self.name = name
        self.start_time = None

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, *args):
        elapsed = time.time() - self.start_time
        logger.info(f"[TIME]  {self.name}: {elapsed:.2f}s")
        self.elapsed = elapsed


# ─── Progress ────────────────────────────────────────────────────────────────
def format_results_table(results: Dict[str, Dict]) -> str:
    """Sonuçları tablo formatında yazdır."""
    header = f"{'Strateji':<30} {'BLEU':>8} {'chrF++':>8} {'Süre(s)':>10}"
    sep = "-" * 60
    rows = [header, sep]
    for name, metrics in results.items():
        row = (
            f"{name:<30} "
            f"{metrics.get('bleu', 0.0):>8.2f} "
            f"{metrics.get('chrf', 0.0):>8.2f} "
            f"{metrics.get('time_seconds', 0.0):>10.1f}"
        )
        rows.append(row)
    return "\n".join(rows)
