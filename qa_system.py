"""
qa_system.py

A simplified hybrid QA system for the Swiss Constitution chunks:

1) BM25 keyword retrieval (good for exact term matches)
2) Dense retrieval via FAISS embeddings (good for paraphrases)
3) Cross-encoder reranking (better relevance scoring)
4) Extractive QA reader (select answer span from best passages)
5) Abstention (do not answer when confidence is too low)

Usage:
  from qa_system import BVQASystem
  qa = BVQASystem()
  pred = qa.predict("Welche Sprachen werden in der Schweiz gesprochen?")
"""

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import pipeline


# -----------------------------
# Model names (you can change these later)
# -----------------------------
DENSE_MODEL = "intfloat/multilingual-e5-base"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
READER_MODEL = "deepset/gelectra-base-germanquad"

# Files created by build_dense_index.py
META_PATH = "bv_chunks_meta.json"
FAISS_INDEX_PATH = "bv_faiss.index"


# -----------------------------
# Simple German tokenization for BM25
# -----------------------------
_TOKEN_RE = re.compile(r"[A-Za-zÄÖÜäöüß]+|\d+")

def tokenize_de(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


# -----------------------------
# Data structure for an answer candidate
# -----------------------------
@dataclass
class CandidateAnswer:
    answer: str
    reader_score: float
    rerank_score: float
    chunk_id: int
    article_id: str
    article_num: str
    heading: str


# -----------------------------
# The main system class
# -----------------------------
class BVQASystem:
    """
    Loads models and indexes once, then provides predict(question).
    """

    def __init__(
        self,
        meta_path: str = META_PATH,
        faiss_index_path: str = FAISS_INDEX_PATH,
        use_gpu: bool = True,
    ):
        # Decide device
        self.device = self._choose_device(use_gpu)

        # Load chunk metadata (list of dicts; index in list == FAISS id)
        self.meta = self._load_meta(meta_path)

        # Build BM25 index (keyword-based retrieval)
        # We index retrieval_text if available (article_num + heading + text)
        bm25_corpus = [tokenize_de(ch.get("retrieval_text", ch["text"])) for ch in self.meta]
        self.bm25 = BM25Okapi(bm25_corpus)

        # Load dense retriever + FAISS index
        self.dense = SentenceTransformer(DENSE_MODEL, device=self.device)
        self.faiss_index = faiss.read_index(faiss_index_path)

        # Load reranker (cross-encoder)
        self.reranker = CrossEncoder(RERANK_MODEL, device=self.device, max_length=512)

        # Load extractive QA reader
        # device parameter for transformers pipeline: -1 = CPU, 0 = first GPU
        pipe_device = 0 if self.device == "cuda" else -1
        self.reader = pipeline("question-answering", model=READER_MODEL, tokenizer=READER_MODEL, device=pipe_device)

    # -------------------------
    # Public method
    # -------------------------
    def predict(
        self,
        question: str,
        k_bm25: int = 60,
        k_dense: int = 60,
        rerank_keep: int = 80,
        reader_top_n: int = 10,
        debug: bool = False,
    ) -> Dict[str, Any]:
        """
        Returns a dictionary with:
          - answer (may be "" if abstained)
          - abstained (bool)
          - article_id (chosen)
          - retrieved_article_ids (ranked list for ArticleAcc@k evaluation)
          - scores (reader + rerank)
        """

        # 1) Retrieve candidate chunks (hybrid)
        cand_ids = self._hybrid_retrieve(question, k_bm25=k_bm25, k_dense=k_dense)

        # 2) Rerank candidates with cross-encoder (question, passage) scoring
        reranked = self._rerank(question, cand_ids, top_n=min(rerank_keep, len(cand_ids)))

        if debug:
            self._print_debug_rerank(reranked[:10])

        # 3) Run reader on top reranked passages
        best = self._read_best(question, reranked[:min(reader_top_n, len(reranked))])

        # 4) Decide abstention
        abstained = self._should_abstain(best.reader_score, best.answer)

        # 5) Build ranked retrieved article list for evaluation (deduplicated)
        retrieved_article_ids = []
        seen = set()
        for cid, _ in reranked:
            aid = self.meta[cid].get("article_id", "")
            if aid and aid not in seen:
                retrieved_article_ids.append(aid)
                seen.add(aid)

        return {
            "answer": "" if abstained else best.answer,
            "abstained": abstained,
            "article_id": best.article_id,
            "article_num": best.article_num,
            "heading": best.heading,
            "reader_score": best.reader_score,
            "rerank_score": best.rerank_score,
            "chunk_id": best.chunk_id,
            "retrieved_article_ids": retrieved_article_ids,
        }

    # -------------------------
    # Internal helpers
    # -------------------------
    def _hybrid_retrieve(self, question: str, k_bm25: int, k_dense: int) -> List[int]:
        """
        Combine BM25 and dense retrieval results into one candidate id list.
        """
        # BM25
        bm25_scores = self.bm25.get_scores(tokenize_de(question))
        bm25_top = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:k_bm25]

        # Dense retrieval (FAISS)
        q_emb = self.dense.encode(
            ["query: " + question],  # required for E5
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")
        dense_scores, dense_ids = self.faiss_index.search(q_emb, k_dense)
        dense_top = [i for i in dense_ids[0].tolist() if i != -1]

        # Merge while keeping order and removing duplicates
        merged = []
        seen = set()
        for i in bm25_top + dense_top:
            if i not in seen:
                merged.append(i)
                seen.add(i)
        return merged

    def _rerank(self, question: str, candidate_ids: List[int], top_n: int) -> List[Tuple[int, float]]:
        """
        Cross-encoder reranking.
        We score (question, passage_text) pairs and sort by score descending.
        """
        pairs = []
        for cid in candidate_ids:
            # Use retrieval_text if present (includes headings), otherwise fallback
            passage = self.meta[cid].get("retrieval_text", self.meta[cid]["text"])
            pairs.append((question, passage))

        scores = self.reranker.predict(pairs)  # higher = more relevant
        scored = list(zip(candidate_ids, [float(s) for s in scores]))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_n]

    def _read_best(self, question: str, reranked: List[Tuple[int, float]]) -> CandidateAnswer:
        """
        Run extractive QA on each reranked passage and choose the best answer.
        """
        best = None

        for cid, rscore in reranked:
            context = self.meta[cid]["text"]
            out = self.reader(question=question, context=context)

            cand = CandidateAnswer(
                answer=out["answer"],
                reader_score=float(out["score"]),
                rerank_score=float(rscore),
                chunk_id=cid,
                article_id=self.meta[cid].get("article_id", ""),
                article_num=self.meta[cid].get("article_num", ""),
                heading=self.meta[cid].get("heading", ""),
            )

            # Simple combined score heuristic:
            # - reader_score is usually in [0,1]
            # - rerank_score depends on reranker; we scale it gently
            combined = cand.reader_score * (1.0 + max(0.0, cand.rerank_score) / 10.0)

            if best is None or combined > best[0]:
                best = (combined, cand)

        if best is None:
            raise RuntimeError("No candidates available for reading.")
        return best[1]

    def _should_abstain(self, reader_score: float, answer_text: str) -> bool:
        """
        Avoid returning nonsense answers when the model is not confident.
        You can tune thresholds on a dev set later.
        """
        if reader_score < 0.15:
            return True
        if len(answer_text.split()) < 2 and reader_score < 0.30:
            return True
        return False

    def _print_debug_rerank(self, top: List[Tuple[int, float]]):
        """
        Print top reranked passages (helps you debug retrieval problems).
        """
        for rank, (cid, score) in enumerate(top, 1):
            ch = self.meta[cid]
            snippet = ch["text"][:160].replace("\n", " ")
            print(f"{rank:>2}. {ch.get('article_num','')} ({ch.get('heading','')}) rerank={score:.3f} | {snippet}...")

    @staticmethod
    def _load_meta(path: str) -> List[Dict[str, Any]]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _choose_device(use_gpu: bool) -> str:
        """
        Decide whether to use CUDA or CPU.
        """
        if not use_gpu:
            return "cpu"
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
