import json
import re
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

from rank_bm25 import BM25Okapi
from transformers import pipeline

# -----------------------------
# Data loading
# -----------------------------
def load_jsonl(path: str) -> List[Dict[str, Any]]:
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            chunks.append(json.loads(line))
    # Basic validation
    required = {"text", "article_num", "article_id"}
    for i, ch in enumerate(chunks[:5]):
        missing = required - set(ch.keys())
        if missing:
            raise ValueError(f"Chunk {i} missing keys: {missing}")
    return chunks

# -----------------------------
# BM25 Retriever
# -----------------------------
_TOKEN_RE = re.compile(r"[A-Za-zÄÖÜäöüß]+|\d+")

def tokenize_de(text: str) -> List[str]:
    # Simple, robust baseline tokenizer (no external deps)
    # Lowercasing is fine for retrieval; keep umlauts/ß.
    return _TOKEN_RE.findall(text.lower())

@dataclass
class Retrieved:
    idx: int
    score: float
    chunk: Dict[str, Any]

def build_bm25(chunks: List[Dict[str, Any]]) -> Tuple[BM25Okapi, List[List[str]]]:
    tokenized_corpus = [tokenize_de(ch["text"]) for ch in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, tokenized_corpus

def retrieve(bm25: BM25Okapi, chunks: List[Dict[str, Any]], question: str, k: int = 5) -> List[Retrieved]:
    q_tokens = tokenize_de(question)
    scores = bm25.get_scores(q_tokens)
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [Retrieved(idx=i, score=float(scores[i]), chunk=chunks[i]) for i in top_idx]

# -----------------------------
# Reader (Extractive QA)
# -----------------------------
def build_reader(model_name: str = "deepset/gelectra-base-germanquad"):
    # device=-1 for CPU, device=0 for first CUDA GPU
    return pipeline("question-answering", model=model_name, tokenizer=model_name, device=-1)

@dataclass
class Answer:
    answer: str
    score: float
    article_num: str
    article_id: str
    heading: str
    unit_start: int
    unit_end: int
    context: str

def answer_question(
    question: str,
    bm25: BM25Okapi,
    chunks: List[Dict[str, Any]],
    reader,
    top_k_retrieval: int = 5,
) -> Answer:
    candidates = retrieve(bm25, chunks, question, k=top_k_retrieval)

    best = None
    for cand in candidates:
        ctx = cand.chunk["text"]
        out = reader(question=question, context=ctx)
        # out: {'score': float, 'start': int, 'end': int, 'answer': str}
        ans = Answer(
            answer=out["answer"],
            score=float(out["score"]),
            article_num=cand.chunk.get("article_num", ""),
            article_id=cand.chunk.get("article_id", ""),
            heading=cand.chunk.get("heading", ""),
            unit_start=int(cand.chunk.get("unit_start", -1)),
            unit_end=int(cand.chunk.get("unit_end", -1)),
            context=ctx,
        )
        if best is None or ans.score > best.score:
            best = ans

    if best is None:
        raise RuntimeError("No answer candidates produced.")
    return best

# -----------------------------
# Simple CLI demo
# -----------------------------
def main():
    chunks_path = "BV_chunks.jsonl"  # adjust if needed
    chunks = load_jsonl(chunks_path)
    bm25, _ = build_bm25(chunks)
    reader = build_reader()

    print(f"Loaded {len(chunks)} chunks.")
    print("Type a question (German). Empty line to quit.\n")

    while True:
        q = input("Frage> ").strip()
        if not q:
            break
        ans = answer_question(q, bm25, chunks, reader, top_k_retrieval=5)
        print("\nAntwort:", ans.answer)
        print(f"Quelle: {ans.article_num} ({ans.heading}) [{ans.article_id}]  Abschnitte {ans.unit_start}-{ans.unit_end}")
        print(f"Text: {ans.context}")
        print(f"Reader-Score: {ans.score:.4f}")
        print("-" * 80)

if __name__ == "__main__":
    main()
