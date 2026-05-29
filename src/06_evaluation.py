"""
06_evaluation.py
─────────────────
Tüm strateji sonuçlarını COMET metriğiyle değerlendirir.
Sonuç tabloları ve görselleştirmeleri üretir.

Çalıştırma:
    python src/06_evaluation.py
"""

import sys
import json
import torch
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, str(Path(__file__).parent))
from utils import (
    logger,
    RESULTS_DIR,
    DATA_DIR,
    load_json,
    save_json,
)

try:
    from comet import download_model, load_from_checkpoint
except ImportError:
    logger.error("Lütfen 'pip install unbabel-comet' çalıştırın.")
    sys.exit(1)

# Strateji görünen isimler
STRATEGY_DISPLAY_NAMES = {
    "zero_shot": "Zero-Shot",
    "few_shot_static": "Few-Shot\n(Statik)",
    "cot": "Chain-of-\nThought",
    "maps": "MAPS\n(He et al.)",
    "rag_few_shot": "RAG\nFew-Shot",
    "rag_maps": "RAG+MAPS\n(Hibrit)",
}

STRATEGY_COLORS = {
    "zero_shot": "#6c757d",
    "few_shot_static": "#4285f4",
    "cot": "#fbbc04",
    "maps": "#ea4335",
    "rag_few_shot": "#34a853",
    "rag_maps": "#0f9d58",
}

# ─── Görselleştirme ──────────────────────────────────────────────────────────
def plot_comet_bars(
    metrics: Dict[str, Dict],
    output_path: Path,
) -> None:
    """COMET karşılaştırma grafiği."""
    strategies = list(metrics.keys())
    comet_scores = [metrics[s]["comet_score"] for s in strategies]
    labels = [STRATEGY_DISPLAY_NAMES.get(s, s) for s in strategies]
    colors = [STRATEGY_COLORS.get(s, "#333333") for s in strategies]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    bars = ax.bar(
        range(len(strategies)),
        comet_scores,
        color=colors,
        edgecolor="#e0e0e0",
        linewidth=0.5,
        width=0.6,
    )

    # Değerleri bar üstüne yaz
    for bar, val in zip(bars, comet_scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            color="white",
            fontweight="bold",
        )

    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels(labels, fontsize=9, color="white")
    ax.set_ylabel("COMET Skoru", color="white", fontsize=11)
    ax.set_title("COMET Skoru Karşılaştırması\n(EN→TR, WMT16)", color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    ax.spines["bottom"].set_color("#444")
    ax.spines["left"].set_color("#444")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, max(comet_scores) * 1.2 if comet_scores else 100)
    ax.grid(axis="y", color="#333", linewidth=0.5, alpha=0.7)

    plt.tight_layout(pad=2.0)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"COMET Grafiği kaydedildi: {output_path}")


def plot_sentence_comet_distributions(
    metrics: Dict[str, Dict],
    output_path: Path,
) -> None:
    """Cümle bazlı COMET dağılımını box-plot ile göster."""
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    data = []
    labels = []
    for strat_key, strat_metrics in metrics.items():
        if "sentence_scores" in strat_metrics:
            data.append(strat_metrics["sentence_scores"])
            labels.append(STRATEGY_DISPLAY_NAMES.get(strat_key, strat_key))

    if not data:
        return

    bp = ax.boxplot(
        data,
        tick_labels=labels,
        patch_artist=True,
        medianprops={"color": "white", "linewidth": 2},
        whiskerprops={"color": "#aaa"},
        capprops={"color": "#aaa"},
        flierprops={"markerfacecolor": "#aaa", "alpha": 0.3, "markersize": 3},
    )

    colors = [STRATEGY_COLORS.get(k, "#333") for k in metrics.keys()]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    ax.set_ylabel("Cümle COMET Skoru", color="white", fontsize=11)
    ax.set_title("Cümle COMET Dağılımı – Strateji Karşılaştırması", color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#444")
    ax.grid(axis="y", color="#333", linewidth=0.5, alpha=0.7)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Dağılım grafiği kaydedildi: {output_path}")


def plot_time_comparison(
    metrics: Dict[str, Dict],
    output_path: Path,
) -> None:
    """Ortalama çeviri süresi karşılaştırması."""
    strategies = list(metrics.keys())
    times = [metrics[s]["avg_time_sec"] for s in strategies]
    labels = [STRATEGY_DISPLAY_NAMES.get(s, s) for s in strategies]
    colors = [STRATEGY_COLORS.get(s, "#333333") for s in strategies]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    bars = ax.barh(range(len(strategies)), times, color=colors, edgecolor="#e0e0e0", linewidth=0.5)
    for bar, val in zip(bars, times):
        ax.text(
            val + 0.05,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}s",
            ha="left",
            va="center",
            color="white",
            fontsize=9,
        )

    ax.set_yticks(range(len(strategies)))
    ax.set_yticklabels(labels, color="white", fontsize=9)
    ax.set_xlabel("Cümle Başına Ortalama Süre (s)", color="white")
    ax.set_title("Çeviri Süresi Karşılaştırması", color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#444")
    ax.grid(axis="x", color="#333", linewidth=0.5, alpha=0.7)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Süre grafiği kaydedildi: {output_path}")


# ─── Rapor Tablosu ───────────────────────────────────────────────────────────
def print_results_table(metrics: Dict[str, Dict]) -> None:
    """Sonuç tablosunu ekrana yazdır."""
    print("\n" + "=" * 65)
    print("[STAT] DEĞERLENDİRME SONUÇLARI – WMT16 EN→TR")
    print("=" * 65)
    print(f"{'Strateji':<30} {'COMET':>8} {'Ort.Süre(s)':>12} {'N':>6}")
    print("-" * 65)
    for key, m in metrics.items():
        name = STRATEGY_DISPLAY_NAMES.get(key, key).replace("\n", " ")
        print(
            f"{name:<30} {m.get('comet_score', 0.0):>8.2f} "
            f"{m.get('avg_time_sec', 0.0):>12.2f} {m.get('n_samples', 0):>6}"
        )
    print("=" * 65)

    if metrics:
        best_comet = max(metrics.items(), key=lambda x: x[1].get("comet_score", -999))
        c_name = STRATEGY_DISPLAY_NAMES.get(best_comet[0], best_comet[0]).replace("\n", " ")
        print(f"\n  [WINNER] En yüksek COMET: {c_name} ({best_comet[1].get('comet_score', 0):.2f})")


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "=" * 60)
    print("  PART 5 – Değerlendirme (COMET)")
    print("=" * 60)

    # Tüm çeviri dosyalarını bul
    all_translations = {}
    strategy_keys = [
        "zero_shot", "few_shot_static", "cot", "maps", "rag_few_shot", "rag_maps"
    ]

    for key in strategy_keys:
        path = RESULTS_DIR / f"translations_{key}.json"
        if path.exists():
            all_translations[key] = load_json(path)
            logger.info(f"Yüklendi: {key} ({len(all_translations[key])} çeviri)")
        else:
            logger.warning(f"Bulunamadı: {path} – Bu strateji atlanıyor")

    if not all_translations:
        logger.error("[ERROR] Hiç çeviri dosyası bulunamadı! Önce 05_rag_translation.py çalıştırın.")
        sys.exit(1)

    logger.info("COMET modeli yükleniyor: Unbabel/wmt22-comet-da ...")
    model_path = download_model("Unbabel/wmt22-comet-da")
    model = load_from_checkpoint(model_path)
    model.eval()

    if torch.cuda.is_available():
        model.to("cuda")
        logger.info("COMET modeli CUDA üzerinde çalışacak.")

    metrics = {}
    for key, translations in all_translations.items():
        logger.info(f"{key} için COMET skoru hesaplanıyor...")
        
        comet_data = []
        for t in translations:
            comet_data.append({
                "src": t["en"],
                "mt": t["hyp_tr"],
                "ref": t["ref_tr"]
            })
            
        with torch.no_grad():
            output = model.predict(comet_data, batch_size=16, gpus=1 if torch.cuda.is_available() else 0)
        
        # Skorlar 0-1 arasindadir, 100 ile genisletelim.
        comet_score = round(output.system_score * 100, 2)
        sentence_scores = [round(s * 100, 2) for s in output.scores]
        
        times_ms = [t["elapsed_ms"] for t in translations]
        avg_time = round(np.mean(times_ms) / 1000, 2)
        total_time = round(sum(times_ms) / 1000, 1)

        metrics[key] = {
            "comet_score": comet_score,
            "sentence_scores": sentence_scores,
            "avg_time_sec": avg_time,
            "total_time_sec": total_time,
            "n_samples": len(translations)
        }
        
    print_results_table(metrics)

    # Kaydet
    final_results = {
        "dataset": "WMT16 EN-TR",
        "model": "Qwen/Qwen2.5-7B-Instruct (4-bit NF4)",
        "n_test_samples": list(metrics.values())[0]["n_samples"] if metrics else 0,
        "metrics": metrics,
    }
    save_json(final_results, RESULTS_DIR / "evaluation_results.json")

    # Görselleştirmeler
    logger.info("Grafikler oluşturuluyor...")
    plot_comet_bars(metrics, RESULTS_DIR / "comet_comparison.png")
    plot_sentence_comet_distributions(metrics, RESULTS_DIR / "sentence_comet_distribution.png")
    plot_time_comparison(metrics, RESULTS_DIR / "time_comparison.png")

    print(f"\n[OK] Değerlendirme tamamlandı!")
    print(f"  Sonuçlar: {RESULTS_DIR / 'evaluation_results.json'}")
    print(f"  Grafikler: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
