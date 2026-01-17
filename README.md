# Domain-Specific Question Answering for the Swiss Federal Constitution (BV)

This project implements a **domain-specific Question Answering (QA) system in German**, using the Swiss Federal Constitution (Bundesverfassung, BV) as the sole knowledge source.
The system follows a modern *retrieve–rank–read* architecture based on transformer models.

The goal of the project is to compare increasingly sophisticated QA approaches and to analyze their strengths and limitations in a legal domain.

---

## Overview of the Pipeline

The system is built in several clearly separated steps:

1. **Text extraction and chunking**
2. **Baseline QA system (BM25 + reader)**
3. **Dense semantic indexing**
4. **Hybrid QA system with reranking**
5. **Evaluation and error analysis**

Each step builds on the previous one and is documented below.

---

## 1. Text Extraction and Chunking

**Script:** `01_build_BV_chunks.py`
**Input:** BV XML (Akoma Ntoso format)
**Output:** `BV_chunks.jsonl`

### What was done

* The BV XML was parsed article by article.
* Each article was split into logical units (paragraphs / Absätze).
* Units were combined into **chunks** of limited token length, suitable for transformer models.
* Chunk size was measured in **tokens**, not characters, using a transformer tokenizer.
* Optional overlap between chunks was implemented to avoid losing information at boundaries.

### Result

* 232 constitutional articles
* 271 text chunks
* Each chunk contains:

  * article number and heading
  * text content
  * unit indices for traceability

This step creates a clean, reusable textual representation of the constitution.

---

## 2. Baseline QA System

**Script:** `02_qa_BV_baseline.py`
**Approach:** BM25 retrieval + extractive QA reader

### What was done

* A BM25 index was built over all chunks (keyword-based retrieval).
* For a given question:

  1. The top-k chunks were retrieved using BM25.
  2. An extractive QA model selected an answer span from each chunk.
  3. The answer with the highest reader confidence was returned.

### Result

* The system works for questions with strong lexical overlap.
* Performance is limited for paraphrases or abstract questions.
* The system often returns *plausible but incorrect* answers because it always selects a span, even when confidence is low.

This baseline establishes a reference point for later improvements.

---

## 3. Dense Semantic Indexing

**Script:** `03_build_dense_index.py`
**Output:**

* `bv_faiss.index`
* `bv_chunks_meta.json`

### What was done

* Each chunk was embedded using a multilingual transformer model.
* Embeddings were normalized and stored in a FAISS vector index.
* A parallel metadata file was created to map vector IDs back to text and article information.

### Why this matters

* Dense retrieval allows semantic matching beyond exact keywords.
* Questions and passages with similar *meaning* can be matched even if they use different wording.

This step enables semantic retrieval and is a prerequisite for the hybrid system.

---

## 4. Hybrid QA System with Reranking

**Core module:** `qa_system.py`
**CLI wrapper:** `run_cli.py`

### Architecture

1. **Hybrid retrieval**

   * BM25 (lexical) + FAISS (dense semantic)
2. **Cross-encoder reranking**

   * Reranks candidate chunks using joint question–passage scoring
3. **Extractive reader**

   * Selects an answer span from the top-ranked passages
4. **Abstention logic**

   * Suppresses answers when confidence is too low

### Improvements over the baseline

* Significantly better recall of the correct article.
* Better handling of paraphrased and abstract questions.
* Reduced number of nonsensical answers due to abstention.

This system represents the main contribution of the project.

---

## 5. Evaluation and Error Analysis

**Script:** `evaluate_bv.py`
**Gold data:** `gold_test.jsonl`

### Evaluation setup

* A manually constructed gold dataset of question–answer pairs was used.
* Each question is mapped to a specific BV article.
* Evaluation metrics:

  * **ArticleAcc@k**: Is the correct article among the top-k retrieved?
  * **Exact Match (EM)**
  * **Token-level F1**
  * **Coverage** (fraction of non-abstained answers)

### Key findings

* The correct article is often retrieved at rank 1 or within the top-k.
* Many remaining errors are caused by **reranking**, not retrieval.
* Semantically similar legal articles can be confused by general-purpose rerankers.
* Error analysis clearly distinguishes:

  * retrieval errors
  * reranking errors
  * reader extraction errors

These findings motivate domain adaptation (e.g. fine-tuning) as a next step.

---

## Project Structure

```
.
├── 01_build_BV_chunks.py
├── 02_qa_BV_baseline.py
├── 03_build_dense_index.py
├── qa_system.py
├── run_cli.py
├── evaluate_bv.py
├── BV_chunks.jsonl
├── bv_faiss.index
├── bv_chunks_meta.json
├── gold_test.jsonl
└── README.md
```

---

## Conclusion

This project demonstrates how a domain-specific QA system for legal texts can be built incrementally:

* starting from a simple baseline,
* adding semantic retrieval and reranking,
* and evaluating system behavior through targeted error analysis.

The results show that modern transformer-based QA architectures are effective for legal texts, but also highlight the limits of general-purpose models in closely related normative domains.

---

## Possible Extensions

* Fine-tuning the reader or reranker on BV-specific QA data
* Article-level reranking constraints
* Generative QA with citation grounding
* Expansion to other Swiss legal texts
