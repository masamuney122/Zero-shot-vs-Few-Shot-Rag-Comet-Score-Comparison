"""debug_main.py - 05_rag_translation main() adimlarini tek tek test et"""
import sys, os, traceback
sys.path.insert(0, 'src')
os.environ['PYTHONUTF8'] = '1'

# stdout'u UTF-8'e zorla
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

print("=== DEBUG STARTED ===")

try:
    print("[1] torch import...")
    import torch
    print(f"    CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")

    print("[2] utils import...")
    from utils import DATA_DIR, RESULTS_DIR, CHROMA_DIR, load_json, print_device_info
    print(f"    DATA_DIR: {DATA_DIR}")

    print("[3] data dosyalari kontrolu...")
    test_file = DATA_DIR / "test_eval_pairs.json"
    chroma_info = DATA_DIR / "chroma_index_info.json"
    print(f"    test_eval_pairs.json: {'MEVCUT' if test_file.exists() else 'EKSIK!'}")
    print(f"    chroma_index_info.json: {'MEVCUT' if chroma_info.exists() else 'EKSIK!'}")

    if test_file.exists():
        pairs = load_json(test_file)
        print(f"    Test cift sayisi: {len(pairs)}")
    else:
        print("    HATA: test_eval_pairs.json yok! Once 01_dataset_preparation.py calistirin.")
        sys.exit(1)

    print("[4] ChromaDB kontrolu...")
    import chromadb
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    col = client.get_collection('wmt16_en_tr')
    print(f"    ChromaDB dokuman sayisi: {col.count()}")

    print("[5] argparse testi...")
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--strategies', nargs='+', default=['zero_shot'])
    parser.add_argument('--max-samples', type=int, default=None)
    args = parser.parse_args([])
    print(f"    Stratejiler: {args.strategies}")

    print("\n=== TUM ADIMLAR BASARILI ===")
    print("Simdi gercek script calistirilabilir:")
    print("  python src/05_rag_translation.py --strategies zero_shot --max-samples 3")

except Exception as e:
    print(f"\n!!! HATA: {type(e).__name__}: {e}")
    traceback.print_exc()
