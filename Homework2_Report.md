# Homework 2 — Prompt Engineering and RAG for Machine Translation

## Part 1 – Dataset Selection and Preparation

### 1. Dataset Selection
For this assignment, the **WMT16** dataset was selected, focusing on the **English ↔ Turkish** language pair.

### 2. Dataset Characteristics
The WMT16 dataset is a benchmark dataset widely used for machine translation tasks, primarily containing text from news commentary and parliamentary proceedings. The English-Turkish subset provides a rich and complex translation challenge due to the significant structural differences between the two languages (e.g., agglutinative nature of Turkish, subject-verb-object vs. subject-object-verb word order).

### 3. Number of Translation Pairs
- **Raw Train Set:** 205,756 pairs
- **Raw Test Set:** 3,000 pairs
- **Filtered Train Set:** 201,638 pairs
- **Filtered Test Set:** 2,745 pairs
- **Used for Chroma Index (RAG):** 5,000 randomly sampled pairs
- **Used for Evaluation:** 200 randomly sampled pairs

### 4. Preprocessing Pipeline
To ensure high-quality data for both indexing and evaluation, the following filters were applied:
1. **Length Filtering:** Both English and Turkish sentences must contain between 5 and 100 tokens. Extremely short or long sentences were removed to prevent context window overflow and assure meaningful translation.
2. **Length Ratio:** The token count ratio between the source and target sentence must not exceed 4.0. This prevents drastically misaligned or partially translated pairs from entering the system.

### 5. Example Input-Output Samples
- **EN:** *However, analysts such as Morgan Stanley believe Aldi will snare around 5 per cent of the grocery market in these two states within 12 months of opening its first stores, taking sales from all existing players but mainly from independent retailers.*
- **TR:** *Ancak Morgan Stanley gibi analistler Aldi'nin bu iki eyalette ilk mağazalarını açtıktan sonraki 12 ay içinde market piyasasının yaklaşık %5'ini ele geçireceğine, satışları mevcut oyuncuların ama genel olarak bağımsız perakendecilerin elinden alacağına inanıyor.*

---

## Part 2 – Model Selection

### 1. Selected Model
**Qwen/Qwen2.5-7B-Instruct**

### 2. Justification
**a. Hardware requirements and memory constraints:** To run locally on an 8GB VRAM GPU (RTX 3060 Ti), a 7B parameter model is the ideal size. By leveraging 4-bit NF4 quantization (via BitsAndBytes), the model's footprint is reduced to roughly 5.5GB of VRAM, leaving sufficient memory for context windows, activations, and the operating system overhead.
**b. Suitability for machine translation tasks:** Qwen 2.5 is highly capable in multilingual tasks, including Turkish. As an instruction-tuned model, it strictly adheres to complex system prompts, making it exceptionally well-suited for advanced prompting patterns (like multi-step refinement) and few-shot in-context learning.

### 3. Experimental Environment
- **a. GPU/CPU specifications:** NVIDIA GeForce RTX 3060 Ti / Modern multi-core CPU.
- **b. VRAM and RAM capacity:** 8.59 GB VRAM / System RAM.
- **c. Software libraries and frameworks used:** PyTorch, HuggingFace Transformers, BitsAndBytes (for 4-bit quantization), ChromaDB (for vector search), SentenceTransformers (for RAG embeddings), and Datasets.

---

## Part 3 – Prompt Engineering for Machine Translation

### A. Literature Review
**Paper:** *"Exploring Human-Like Translation Strategy with Large Language Models"*
- **The main motivation of the paper:** Traditional machine translation models process text in a rigid, single-pass manner. However, human translators usually follow a multi-stage process: comprehending the source text, drafting an initial translation, and finally refining the translation based on context and fluency. The authors aim to bridge this gap by prompting LLMs to mimic this human-like workflow.
- **The proposed prompting strategy:** The paper proposes decomposing the translation task. Instead of a direct "translate this" prompt, the LLM is guided to first analyze the source sentence, draft a preliminary translation, self-critique it (or use an LLM as a Judge), and finally output a refined translation.
- **The key experimental findings:** By adopting human-like translation strategies, LLMs achieve significantly higher translation quality, producing more fluent and contextually accurate outputs. The decomposed approach helps mitigate hallucinations and unnatural phrasing often seen in zero-shot translations.

### B. Prompting Patterns

**1. Break Complex Tasks into Simpler Subtasks**
- **Define the pattern:** This pattern involves breaking down a large, difficult task into a sequence of smaller, manageable steps (e.g., Chain of Thought).
- **Explain why decomposing tasks may improve translation quality:** It reduces the cognitive load on the LLM in a single generation step. By explicitly generating intermediate thoughts (like identifying key terminology before translating), the model conditions its final output on a stronger, more reasoned context.
- **Explain how this strategy is applied in the paper:** The translation is broken down into understanding context, drafting, and revising, explicitly forcing the LLM to process the sentence sequentially like a human.

**2. LLM as a Judge**
- **Define the approach:** Using a Large Language Model to evaluate, critique, or score a generated output against a specific set of criteria.
- **Explain how LLMs evaluate or refine candidate translations:** The LLM is provided with the source text and the draft translation, and is prompted to identify grammatical errors, awkward phrasing, or lost meaning. It then suggests corrections or generates a revised version.
- **Discuss its advantages and limitations:**
  - *Advantages:* Highly scalable, fast, and often aligns well with human preferences for fluency.
  - *Limitations:* It can sometimes hallucinate errors where none exist, or display a bias toward its own generated phrasing.
- **Explain how the paper applies this strategy in the MT pipeline:** An LLM reviews the drafted translation for adequacy and fluency, serving as an automated editor to produce the final refined output.

### C. Evaluation Metric
**COMET (Crosslingual Optimized Metric for Evaluation of Translation)**
- **Explain how COMET evaluates translation quality:** COMET uses a pre-trained cross-lingual neural model (`Unbabel/wmt22-comet-da`) to project both the source sentence and the generated translation into a shared embedding space. It evaluates how semantically close the translation is to both the source text and the reference translation.
- **Compare COMET with BLEU:** BLEU relies strictly on surface-level exact n-gram matching, meaning it severely penalizes valid paraphrases or synonyms. COMET, on the other hand, understands deep semantic equivalence, allowing it to correctly score fluent, highly accurate translations that use different vocabulary than the strict reference. This makes COMET far superior for evaluating LLMs.

### D. Experimental Evaluation
1. **Reproduce the prompting approach:** The approach was reproduced using Qwen 2.5 7B Instruct and the WMT16 English-Turkish dataset.
2. **Dataset:** Only the 200-sample test dataset was used during evaluation.
3. **Compare approaches / 4. Report COMET scores:**
   - **Zero-shot prompting COMET:** 73.41
   - **Prompting strategy from the paper (MAPS) COMET:** 75.40

---

## Part 4 – Retrieval-Augmented Generation (RAG) for MT

### A. RAG Architecture Design

**Explanation:**
- **Indexing process:** 5,000 English-Turkish translation pairs from the training set are encoded into dense 384-dimensional vectors using an embedding model and stored in a ChromaDB vector database.
- **Retrieval flow:** When a new English sentence arrives, it is embedded using the exact same model. The database is queried to find the top 5 most semantically similar English sentences using L2 distance.
- **Prompt construction pipeline:** The retrieved 5 English-Turkish pairs are injected into the LLM prompt as in-context learning demonstrations (dynamic 5-shot examples).
- **Translation generation workflow:** The LLM receives the prompt containing the system instructions, the 5 relevant examples, and the target sentence, generating the final Turkish translation.

**System Diagram:**
```mermaid
graph TD;
    A[Input English Sentence] --> B[Embedding Model];
    B --> C[(Vector Database / ChromaDB)];
    C -- Retrieves Top-5 Similar Pairs --> D[Prompt Builder];
    A --> D;
    D -- Constructs Few-Shot Prompt --> E[LLM - Qwen 2.5 7B];
    E --> F[Final Turkish Translation];
```

### B. RAG Implementation
- **Vector database:** ChromaDB
- **Retriever/embedding model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Embedding generation:** The SentenceTransformer model creates dense vector representations of the English source sentences.
- **Similarity search mechanism:** ChromaDB utilizes L2 distance to quickly find the nearest neighbor vectors to the query vector.
- **Example selection strategy:** The top 5 nearest neighbors (dynamic k=5) are retrieved specifically for the current sentence, ensuring domain and structural relevance.
- **Integration with the LLM pipeline:** Implemented via a custom Python pipeline where the retrieval step is executed just before prompt formatting, seamlessly passing the context to the HuggingFace `generate` pipeline.

---

## Part 5 – Experimental Comparison

**Evaluate all approaches using COMET score (200 test samples):**
1. **Zero-shot prompting:** 73.41
2. **Prompting strategy from the paper (MAPS):** 75.40
3. **RAG-based dynamic few-shot prompting:** 75.39
*(Note: Chain-of-Thought achieved 76.01, and Few-Shot Static achieved 75.10)*

### Discussion

- **Translation improvements:** 
When evaluated thoroughly across 200 samples, the **Chain-of-Thought (76.01)** and **MAPS (75.40)** strategies significantly outperformed the baseline **Zero-Shot (73.41)** approach. This confirms the hypothesis presented in the literature: breaking the translation process down into intermediate analytical steps (such as identifying keywords and analyzing grammatical structures before drafting) helps the LLM produce a semantically richer and more accurate translation. Supplying relevant context, whether through structured thought or RAG-based examples, effectively reduces hallucinations and forces the model to ground its outputs.

- **Computational overhead:**
  - *Zero-shot:* Fastest execution (~3.09 seconds per sentence) due to direct output generation.
  - *RAG:* Moderate overhead (~3.63s). The retrieval process via ChromaDB is highly optimized, keeping generation times comparable to baseline while providing better context.
  - *Paper Strategy (MAPS) & CoT:* High computational overhead (~4.86s and ~3.73s). Requiring the LLM to generate intermediate thoughts, keywords, and drafts significantly increases the output token count and overall generation time.

- **Strengths and limitations of RAG-based prompting:**
  - *Strengths:* RAG successfully improved semantic quality over Zero-Shot (75.39 vs 73.41). It is excellent for domain adaptation, ensuring the LLM maintains specific terminology (e.g., diplomatic or news-specific phrasing) by showing it dynamically retrieved real-world translations without requiring model fine-tuning.
  - *Limitations:* RAG's performance is completely bounded by the quality of the vector database. If the retrieved WMT16 examples contain poor, literal, or outdated translations, the LLM is highly likely to replicate those bad patterns. Furthermore, searching and formatting dynamic examples adds latency and consumes more context window compared to standard prompting.
