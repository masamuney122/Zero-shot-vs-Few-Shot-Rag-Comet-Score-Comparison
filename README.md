# Homework 2 – Prompt Engineering & RAG for Machine Translation (EN→TR)

## 📋 Overview

Bu proje, **WMT16 İngilizce→Türkçe** çeviri görevinde farklı prompting stratejilerini ve RAG (Retrieval-Augmented Generation) yaklaşımını karşılaştırır.

| Bileşen | Detay |
|---|---|
| **Model** | Qwen/Qwen2.5-7B-Instruct (4-bit NF4) |
| **Dataset** | WMT16 EN-TR |
| **Vector DB** | ChromaDB (cosine similarity) |
| **GPU** | RTX 3060 Ti (8 GB VRAM) |
| **Değerlendirme** | BLEU, chrF++ (sacrebleu) |

---

## 🗂️ Proje Yapısı

```
Homework-2/
├── notebooks/
│   └── homework2_report.ipynb     ← Ana rapor notebook
├── src/
│   ├── utils.py                   ← Ortak yardımcı fonksiyonlar
│   ├── 01_dataset_preparation.py  ← WMT16 yükle & hazırla
│   ├── 02_model_setup.py          ← Qwen 2.5 yükle (4-bit CUDA)
│   ├── 03_chromadb_indexing.py    ← ChromaDB vektör index
│   ├── 04_prompting_strategies.py ← 6 prompting stratejisi
│   ├── 05_rag_translation.py      ← Çeviri pipeline'ı
│   ├── 06_evaluation.py           ← BLEU/chrF++ değerlendirme
│   └── run_all.py                 ← Tüm pipeline'ı çalıştır
├── data/                          ← Dataset dosyaları (otomatik oluşur)
├── results/                       ← Sonuçlar & grafikler (otomatik oluşur)
├── chroma_db/                     ← ChromaDB kalıcı depolama
└── requirements.txt
```

---

## 🚀 Hızlı Başlangıç

### 1. Bağımlılıkları Yükle

```bash
pip install -r requirements.txt
```

> ⚠️ **PyTorch CUDA için:** [pytorch.org](https://pytorch.org/get-started/locally/) adresinden RTX 3060 Ti uyumlu versiyonu yükleyin:
> ```bash
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
> ```

### 2. Tam Pipeline'ı Çalıştır

```bash
# Tüm adımlar sırayla:
python src/run_all.py

# Hızlı test (10 cümle, ~5 dakika):
python src/run_all.py --quick-test
```

### 3. Adım Adım

```bash
# Step 1: Dataset hazırla
python src/01_dataset_preparation.py

# Step 2: Model test et
python src/02_model_setup.py

# Step 3: ChromaDB index oluştur
python src/03_chromadb_indexing.py

# Step 4: Tüm stratejilerle çeviri yap
python src/05_rag_translation.py

# Step 5: Değerlendir & görselleştir
python src/06_evaluation.py

# Step 6: Notebook raporu aç
jupyter notebook notebooks/homework2_report.ipynb
```

---

## 📊 Prompting Stratejileri

| # | Strateji | Açıklama |
|---|---|---|
| 1 | **Zero-Shot** | Direkt çeviri talebi |
| 2 | **Few-Shot Static** | 3 sabit örnek |
| 3 | **Chain-of-Thought** | Adım adım analiz |
| 4 | **MAPS-Inspired** | Anahtar kelime + konu analizi (He et al., 2023) |
| 5 | **RAG Few-Shot** | ChromaDB'den dinamik benzer örnekler |
| 6 | **RAG + MAPS** | Hibrit: dinamik örnekler + yapılandırılmış analiz |

---

## 🔬 Teknik Detaylar

### Quantization
- **NF4 (Normal Float 4)** 4-bit quantization
- **Double quantization** ile ek VRAM tasarrufu
- RTX 3060 Ti 8GB VRAM'de ~4.5 GB kullanım

### ChromaDB RAG
- **Embedding:** `paraphrase-multilingual-MiniLM-L12-v2` (384 dim)
- **Index:** 5,000 WMT16 eğitim çifti
- **Retrieval:** top-k=3, cosine similarity
- **Persistence:** `./chroma_db/`

### Değerlendirme
- **BLEU** (sacrebleu, corpus-level)
- **chrF++** (character n-gram + word-order, sacrebleu)
- 200 test cümlesi

---

## 📚 Referanslar

1. He, Z., et al. (2023). *Exploring Human-Like Translation Strategy with Large Language Models*. arXiv:2305.04118
2. Qwen Team (2024). *Qwen2.5 Technical Report*. arXiv:2412.15115
3. Bojar, O., et al. (2016). *Findings of the 2016 Conference on Machine Translation (WMT16)*. ACL Anthology.
4. Papineni, K., et al. (2002). *BLEU: A Method for Automatic Evaluation of Machine Translation*. ACL.
5. Popovic, M. (2015). *chrF: character n-gram F-score for automatic MT evaluation*. WMT.
