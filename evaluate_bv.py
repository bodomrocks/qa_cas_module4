"""
evaluate_bv.py

Evaluates the BV QA system on a gold JSONL file.

Metrics:
- ArticleAcc@k: Was the correct article in the top-k retrieved articles?
- EM: Exact match between predicted answer and a gold answer (after normalization)
- F1: Token overlap F1 between predicted answer and gold answer(s)
- Coverage: fraction of questions not abstained

Outputs:
- prints metrics as JSON
- writes an error report to bv_eval_errors.json
"""

import json
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

from qa_system import BVQASystem


# -----------------------------
# Text normalization for EM/F1
# -----------------------------
PUNCT = re.compile(r"[^\w\sÄÖÜäöüß]+")

def normalize(s: str) -> str:
    s = s.lower().strip()
    s = PUNCT.sub(" ", s)
    s = " ".join(s.split())
    return s

def exact_match(pred: str, gold: str) -> bool:
    return normalize(pred) == normalize(gold)

def f1_score(pred: str, gold: str) -> float:
    pt = normalize(pred).split()
    gt = normalize(gold).split()

    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0

    common = Counter(pt) & Counter(gt)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pt)
    recall = num_same / len(gt)
    return 2 * precision * recall / (precision + recall)

def best_em_f1(pred: str, gold_answers: List[str]) -> Tuple[int, float]:
    """
    If there are multiple acceptable gold answers, take the best match.
    """
    if not gold_answers:
        return 0, 0.0
    ems = [1 if exact_match(pred, g) else 0 for g in gold_answers]
    f1s = [f1_score(pred, g) for g in gold_answers]
    return max(ems), max(f1s)

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


# -----------------------------
# Evaluation
# -----------------------------
def evaluate(gold_path: str, qa: BVQASystem, ks=(1, 5, 10)) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    gold = load_jsonl(gold_path)
    n = len(gold)

    em_total = 0
    f1_total = 0

    answered = 0
    em_answered = 0
    f1_answered = 0

    # Retrieval metric: correct article present in top-k retrieved articles?
    article_hits = {k: 0 for k in ks}

    errors = []

    for ex in gold:
        qid = ex.get("id", "")
        question = ex["question"]
        gold_article = ex.get("gold_article_id", "")
        gold_answers = ex.get("gold_answers", [])

        pred = qa.predict(question)

        pred_answer = pred.get("answer", "")
        abstained = pred.get("abstained", False)

        # End-to-end EM/F1 (if abstained => empty answer)
        em, f1 = best_em_f1(pred_answer, gold_answers)
        em_total += em
        f1_total += f1

        # Coverage and quality when answered
        if not abstained:
            answered += 1
            em_answered += em
            f1_answered += f1

        # ArticleAcc@k
        retrieved_articles = pred.get("retrieved_article_ids", [])
        for k in ks:
            if gold_article and gold_article in retrieved_articles[:k]:
                article_hits[k] += 1

        # Store error cases for inspection
        if em == 0:
            errors.append({
                "id": qid,
                "question": question,
                "gold_article_id": gold_article,
                "pred_article_id": pred.get("article_id", ""),
                "pred_answer": pred_answer,
                "gold_answers": gold_answers[:3],
                "abstained": abstained,
                "top_retrieved_articles": retrieved_articles[:10],
                "scores": {
                    "reader_score": pred.get("reader_score", None),
                    "rerank_score": pred.get("rerank_score", None),
                }
            })

    results = {
        "n": n,
        "EM": em_total / n if n else 0.0,
        "F1": f1_total / n if n else 0.0,
        "coverage_answered": answered / n if n else 0.0,
        "EM_when_answered": (em_answered / answered) if answered else 0.0,
        "F1_when_answered": (f1_answered / answered) if answered else 0.0,
    }
    for k in ks:
        results[f"ArticleAcc@{k}"] = article_hits[k] / n if n else 0.0

    return results, errors


def main():
    gold_path = "gold_test.jsonl"  # change if needed

    # Load QA system once (models + indices)
    qa = BVQASystem(use_gpu=True)

    results, errors = evaluate(gold_path, qa, ks=(1, 5, 10))

    print(json.dumps(results, ensure_ascii=False, indent=2))

    with open("bv_eval_errors.json", "w", encoding="utf-8") as f:
        json.dump(errors, f, ensure_ascii=False, indent=2)

    print(f"\nWrote error analysis file: bv_eval_errors.json (n_errors={len(errors)})")


if __name__ == "__main__":
    main()
