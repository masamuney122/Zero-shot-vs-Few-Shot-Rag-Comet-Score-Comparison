"""
04_prompting_strategies.py
───────────────────────────
5 farklı prompting stratejisi için prompt oluşturma fonksiyonları.

Stratejiler:
1. Zero-Shot         – Direkt çeviri talebi
2. Few-Shot Static   – 3 sabit örnek
3. Chain-of-Thought  – Adım adım analiz sonrası çeviri
4. MAPS-Inspired     – Anahtar kelime + konu çıkarımı sonrası çeviri
5. RAG Few-Shot      – ChromaDB'den dinamik örnek seçimi (05'te kullanılır)

Çalıştırma (test için):
    python src/04_prompting_strategies.py
"""

import sys
from pathlib import Path
from typing import List, Dict, Optional

sys.path.insert(0, str(Path(__file__).parent))
from utils import logger, extract_final_translation

# ─── Sabit Few-Shot Örnekleri ─────────────────────────────────────────────────
# WMT16 eğitim setinden seçilmiş, diverse ve yüksek kaliteli örnekler
STATIC_EXAMPLES = [
    {
        "en": "The government announced new economic measures yesterday.",
        "tr": "Hükümet dün yeni ekonomik önlemler açıkladı.",
    },
    {
        "en": "Scientists have discovered a new species of bird in the Amazon rainforest.",
        "tr": "Bilim insanları Amazon yağmur ormanlarında yeni bir kuş türü keşfetti.",
    },
    {
        "en": "The agreement was signed by representatives from both countries.",
        "tr": "Anlaşma, her iki ülkeden temsilciler tarafından imzalandı.",
    },
]


# ─── Strateji 1: Zero-Shot ────────────────────────────────────────────────────
def build_zero_shot_prompt(source: str) -> str:
    """
    Sıfır örnek ile doğrudan çeviri talebi.

    Bu en basit yaklaşımdır; modelin temel çeviri yeteneğini ölçer.
    """
    prompt = (
        f"Translate the following English text to Turkish. "
        f"Output only the Turkish translation, nothing else.\n\n"
        f"English: {source}\n"
        f"Turkish:"
    )
    return prompt






# ─── Strateji 2: MAPS-Inspired ────────────────────────────────────────────────
def build_maps_prompt(source: str) -> str:
    """
    MAPS (Multi-Aspect Prompting and Selection) yaklaşımından ilham alınan strateji.

    Kaynak: "Exploring Human-Like Translation Strategy with Large Language Models"
    (He et al., 2023)

    Aşamalar:
    1. Anahtar kelimeleri çıkar (özellikle çevirmesi zor olanlar)
    2. Konuyu/domain'i belirle
    3. Bu bilgileri kullanarak son çeviriyi üret

    Bu yaklaşım, insan çevirmenlerin hazırlık sürecini simüle eder.
    """
    prompt = (
        f"You are an expert English-to-Turkish translator using a structured approach.\n\n"
        f"Source sentence: \"{source}\"\n\n"
        f"--- ANALYSIS ---\n"
        f"Keywords: [List 3-5 key terms that are crucial for accurate translation, "
        f"especially proper nouns, technical terms, or idiomatic expressions]\n"
        f"Topic/Domain: [Identify the subject area: news, science, politics, daily life, etc.]\n"
        f"Translation Challenges: [Note any linguistic differences that require special attention]\n\n"
        f"--- TRANSLATION ---\n"
        f"Based on the analysis above, provide a fluent and accurate Turkish translation.\n"
        f"Final Translation: [Turkish translation only]"
    )
    return prompt


# ─── Strateji 5: RAG Few-Shot (Dinamik) ──────────────────────────────────────
def build_rag_prompt(
    source: str,
    retrieved_examples: List[Dict],
) -> str:
    """
    ChromaDB'den alınan semantik olarak benzer örneklerle few-shot prompting.

    RAG yaklaşımı, statik örnekler yerine kaynak cümleye en benzer
    gerçek çeviri çiftlerini dinamik olarak seçer.

    Args:
        source: Çevrilecek İngilizce cümle
        retrieved_examples: ChromaDB'den getirilen benzer çiftler
                           [{"en": ..., "tr": ..., "similarity": ...}, ...]
    """
    prompt_parts = [
        "Translate the following English text to Turkish.\n"
        "Here are similar translation examples from a reference corpus:\n"
    ]

    for i, ex in enumerate(retrieved_examples, 1):
        sim = ex.get("similarity", 0.0)
        prompt_parts.append(f"Example {i} (similarity: {sim:.3f}):")
        prompt_parts.append(f"  English: {ex['en']}")
        prompt_parts.append(f"  Turkish: {ex['tr']}\n")

    prompt_parts.append(f"Now translate:")
    prompt_parts.append(f"English: {source}")
    prompt_parts.append(f"Turkish:")

    return "\n".join(prompt_parts)


def extract_translation_from_output(
    raw_output: str,
    strategy: str,
) -> str:
    """
    Farklı stratejilerin çıktısından temiz çeviriyi çıkar.

    Args:
        raw_output: Model tarafından üretilen ham metin
        strategy: Kullanılan strateji adı

    Returns:
        str: Temiz Türkçe çeviri
    """
    if strategy in ("zero_shot", "few_shot_static", "rag_few_shot"):
        # Bu stratejiler direkt çeviri üretir
        lines = [l.strip() for l in raw_output.strip().split("\n") if l.strip()]
        # "Turkish:" ile başlayan satırı atla
        for line in lines:
            if line.startswith("Turkish:"):
                line = line[len("Turkish:"):].strip()
            if line:
                return line
        return raw_output.strip()

    elif strategy in ("cot", "maps", "rag_maps"):
        # Bu stratejiler "Final Translation:" marker'ı içerir
        return extract_final_translation(raw_output)

    return raw_output.strip()


# ─── Test ────────────────────────────────────────────────────────────────────
def test_prompts() -> None:
    """Tüm prompt şablonlarını örnek bir cümleyle test et."""
    test_sentence = "The prime minister announced a new climate policy during the summit."

    strategies = {
        "Zero-Shot": build_zero_shot_prompt(test_sentence),
        "Few-Shot Static": build_few_shot_static_prompt(test_sentence),
        "Chain-of-Thought": build_cot_prompt(test_sentence),
        "MAPS-Inspired": build_maps_prompt(test_sentence),
        "RAG Few-Shot (örnek)": build_rag_prompt(
            test_sentence,
            [
                {"en": "Leaders met at the climate conference.", "tr": "Liderler iklim konferansında bir araya geldi.", "similarity": 0.82},
                {"en": "The minister gave a speech about environmental policy.", "tr": "Bakan çevre politikası hakkında bir konuşma yaptı.", "similarity": 0.79},
            ]
        ),
    }

    print("\n" + "=" * 70)
    print("📝 PROMPT STRATEJİLERİ TESTİ")
    print("=" * 70)

    for name, prompt in strategies.items():
        token_count = len(prompt.split())
        print(f"\n{'─' * 60}")
        print(f"  Strateji: {name}")
        print(f"  Tahmini token sayısı: ~{token_count}")
        print(f"{'─' * 60}")
        # İlk 300 karakter göster
        preview = prompt[:300] + ("..." if len(prompt) > 300 else "")
        print(preview)

    print("\n" + "=" * 70)


if __name__ == "__main__":
    test_prompts()
