"""
qa_system.py

Hybrid QA system for the Swiss Federal Constitution (BV).

Architecture:
- BM25 retrieval (lexical)
- Dense retrieval (FAISS + embeddings)
- Cross-encoder reranking
- Extractive QA reader
- Abstention for low confidence

This version also reconstructs and returns the FULL ARTICLE text
for the predicted answer.
"""

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import pipeline


# --------------------
# Configuration
# --------------------

DENSE_MODEL = "intfloat/multilingual-e5-base"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
READER_MODEL = "deepset/gelectra-base-germanquad"

META_PATH = "bv_chunks_meta.json"
FAISS_INDEX_PATH = "bv_faiss.index"


# --------------------
# Tokenization for BM25
# --------------------

_TOKEN_RE = re.compile(r"[A-Za-zÄÖÜäöüß]+|\d+")


def tokenize_de(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


# --------------------
# Internal data structure
# --------------------

@dataclass
class CandidateAnswer:
    answer: str
    reader_score: float
    rerank_score: float
    chunk_id: int
    article_id: str
    article_num: str
    heading: str


# --------------------
# Main QA system
# --------------------

class BVQASystem:
    def __init__(
        self,
        meta_path: str = META_PATH,
        faiss_index_path: str = FAISS_INDEX_PATH,
        use_gpu: bool = True,
    ):
        # Device selection
        self.device = self._choose_device(use_gpu)

        # Load metadata and build article map
        self.meta = self._load_meta(meta_path)
        self.article_map = self._build_article_map(self.meta)

        # BM25 index
        bm25_corpus = [
            tokenize_de(ch.get("retrieval_text", ch["text"]))
            for ch in self.meta
        ]
        self.bm25 = BM25Okapi(bm25_corpus)

        # Dense retrieval
        self.dense = SentenceTransformer(DENSE_MODEL, device=self.device)
        self.faiss_index = faiss.read_index(faiss_index_path)

        # Reranker
        self.reranker = CrossEncoder(
            RERANK_MODEL, device=self.device, max_length=512
        )

        # Extractive reader
        pipe_device = 0 if self.device == "cuda" else -1
        self.reader = pipeline(
            "question-answering",
            model=READER_MODEL,
            tokenizer=READER_MODEL,
            device=pipe_device,
        )

    # --------------------
    # Public API
    # --------------------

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
        Answer a question and return answer, citation, scores,
        and the full article text.
        """

        # 1) Retrieve candidates
        candidate_ids = self._hybrid_retrieve(question, k_bm25, k_dense)

        # 2) Rerank
        reranked = self._rerank(
            question, candidate_ids, top_n=min(rerank_keep, len(candidate_ids))
        )

        if debug:
            self._print_debug_rerank(reranked[:10])

        # 3) Read best answer
        best = self._read_best(
            question, reranked[:min(reader_top_n, len(reranked))]
        )

        # 4) Abstention
        abstained = self._should_abstain(best.reader_score, best.answer)

        # 5) Full article reconstruction
        full_article_text = self._build_full_article_text(best.article_id)

        # 6) Article-level retrieval list (for evaluation)
        retrieved_article_ids = []
        seen = set()
        for cid, _ in reranked:
            aid = self.meta[cid]["article_id"]
            if aid not in seen:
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
            "full_article_text": full_article_text,
        }

    # --------------------
    # Retrieval components
    # --------------------

    def _hybrid_retrieve(
        self, question: str, k_bm25: int, k_dense: int
    ) -> List[int]:
        # BM25
        bm25_scores = self.bm25.get_scores(tokenize_de(question))
        bm25_top = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )[:k_bm25]

        # Dense
        q_emb = self.dense.encode(
            ["query: " + question],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")
        _, dense_ids = self.faiss_index.search(q_emb, k_dense)
        dense_top = [i for i in dense_ids[0].tolist() if i != -1]

        # Merge
        merged = []
        seen = set()
        for i in bm25_top + dense_top:
            if i not in seen:
                merged.append(i)
                seen.add(i)
        return merged

    def _rerank(
        self, question: str, candidate_ids: List[int], top_n: int
    ) -> List[Tuple[int, float]]:
        pairs = []
        for cid in candidate_ids:
            passage = self.meta[cid].get(
                "retrieval_text", self.meta[cid]["text"]
            )
            pairs.append((question, passage))

        scores = self.reranker.predict(pairs)
        scored = list(zip(candidate_ids, [float(s) for s in scores]))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_n]

    # --------------------
    # Reader
    # --------------------

    def _read_best(
        self, question: str, reranked: List[Tuple[int, float]]
    ) -> CandidateAnswer:
        best = None

        for cid, rscore in reranked:
            context = self.meta[cid]["text"]
            out = self.reader(question=question, context=context)

            cand = CandidateAnswer(
                answer=out["answer"],
                reader_score=float(out["score"]),
                rerank_score=float(rscore),
                chunk_id=cid,
                article_id=self.meta[cid]["article_id"],
                article_num=self.meta[cid]["article_num"],
                heading=self.meta[cid]["heading"],
            )

            combined = cand.reader_score * (1.0 + max(0.0, cand.rerank_score) / 10.0)
            if best is None or combined > best[0]:
                best = (combined, cand)

        if best is None:
            raise RuntimeError("No answer candidates produced.")

        return best[1]

    # --------------------
    # Article reconstruction
    # --------------------

    def _build_article_map(self, meta: List[Dict[str, Any]]):
        article_map = {}
        for ch in meta:
            aid = ch["article_id"]
            article_map.setdefault(aid, []).append(ch)

        # sort chunks within each article
        for aid in article_map:
            article_map[aid].sort(
                key=lambda x: x.get("unit_start", 0)
            )
        return article_map

    def _build_full_article_text(self, article_id: str) -> str:
        chunks = self.article_map.get(article_id, [])
        return "\n\n".join(ch["text"] for ch in chunks)

    # --------------------
    # Utilities
    # --------------------

    def _should_abstain(self, reader_score: float, answer_text: str) -> bool:
        if reader_score < 0.15:
            return True
        if len(answer_text.split()) < 2 and reader_score < 0.30:
            return True
        return False

    def _print_debug_rerank(self, reranked):
        print("\nTop reranked passages:")
        for cid, score in reranked:
            ch = self.meta[cid]
            print(
                f"{ch['article_num']} ({ch['heading']}) "
                f"[{ch['article_id']}]  score={score:.4f}"
            )

    def _load_meta(self, path: str) -> List[Dict[str, Any]]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _choose_device(self, use_gpu: bool) -> str:
        if use_gpu:
            try:
                import torch
                if torch.cuda.is_available():
                    return "cuda"
            except Exception:
                pass
        return "cpu"
