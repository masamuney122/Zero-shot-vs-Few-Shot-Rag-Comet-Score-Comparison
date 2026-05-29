"""
run_all.py
───────────
Tüm pipeline'ı sırayla çalıştıran ana script.

Çalıştırma:
    python src/run_all.py                    # Tam pipeline
    python src/run_all.py --skip-index       # ChromaDB index atla (zaten varsa)
    python src/run_all.py --quick-test       # 10 cümle ile hızlı test
"""

import sys
import subprocess
import argparse
from pathlib import Path
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['PYTHONUTF8'] = '1'

PROJECT_ROOT = Path(__file__).parent.parent
SRC_DIR = PROJECT_ROOT / "src"


def run_script(script_name: str, args: list = None) -> bool:
    """Bir Python scriptini çalıştır."""
    cmd = [sys.executable, str(SRC_DIR / script_name)]
    if args:
        cmd.extend(args)

    print(f"\n{'='*60}")
    print(f"▶ Çalıştırılıyor: {script_name}")
    print("=" * 60)

    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        print(f"[ERROR] HATA: {script_name} başarısız (kod: {result.returncode})")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="HW2 Tam Pipeline")
    parser.add_argument("--skip-dataset", action="store_true", help="Dataset hazırlığı atla")
    parser.add_argument("--skip-index", action="store_true", help="ChromaDB indexleme atla")
    parser.add_argument("--skip-translate", action="store_true", help="Çeviri adımı atla")
    parser.add_argument("--quick-test", action="store_true", help="10 cümle ile hızlı test")
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["zero_shot", "few_shot_static", "cot", "maps", "rag_few_shot", "rag_maps"],
        help="Çalıştırılacak stratejiler",
    )
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  HW2 – FULL PIPELINE BAŞLATIYOR")
    print("=" * 60)

    # Step 1: Dataset
    if not args.skip_dataset:
        ok = run_script("01_dataset_preparation.py")
        if not ok:
            sys.exit(1)
    else:
        print("⏭ Dataset hazırlığı atlandı")

    # Step 2: Model test
    print("\n" + "=" * 60)
    print("⏭ Model test adımı çeviri aşamasında yapılacak")

    # Step 3: ChromaDB index
    if not args.skip_index:
        ok = run_script("03_chromadb_indexing.py")
        if not ok:
            sys.exit(1)
    else:
        print("⏭ ChromaDB indexleme atlandı")

    # Step 4: Çeviri
    if not args.skip_translate:
        translate_args = ["--strategies"] + args.strategies
        if args.quick_test:
            translate_args += ["--max-samples", "10"]
        ok = run_script("05_rag_translation.py", translate_args)
        if not ok:
            sys.exit(1)
    else:
        print("⏭ Çeviri adımı atlandı")

    # Step 5: Değerlendirme
    ok = run_script("06_evaluation.py")
    if not ok:
        sys.exit(1)

    print("\n" + "=" * 60)
    print("[OK] TÜM PIPELINE TAMAMLANDI!")
    print(f"  Sonuçlar: {PROJECT_ROOT / 'results'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
