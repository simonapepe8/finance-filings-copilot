"""Block 3 (and 7) – Small, dependency-free metric functions (code-based evaluators).

Retrieval (did we find the right source?):
  recall@k  = 1 if the correct source is in the top k results, else 0 (averaged over questions)
  MRR       = mean of 1 / rank of the first correct source (0 if not found)
Judge validation (can we trust the LLM judge?), from the evals study guide, chapter 4:
  TPR = of the answers a human marked PASS, how many the judge also marked PASS
  TNR = of the answers a human marked FAIL, how many the judge also marked FAIL
  (accuracy alone hides a judge that says PASS to everything)
"""
from __future__ import annotations


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    # BUILD-START Block 3: 1.0 if any relevant id is within the first k retrieved ids
    return 1.0 if any(r in relevant for r in retrieved[:k]) else 0.0
    # BUILD-END


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    # BUILD-START Block 3: 1/rank of the first relevant id (ranks start at 1), 0 if none
    for rank, r in enumerate(retrieved, start=1):
        if r in relevant:
            return 1.0 / rank
    return 0.0
    # BUILD-END


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def tpr_tnr(human: list[bool], judge: list[bool]) -> tuple[float, float]:
    pos = [j for h, j in zip(human, judge) if h]
    neg = [j for h, j in zip(human, judge) if not h]
    tpr = sum(pos) / len(pos) if pos else float("nan")
    tnr = sum(1 for j in neg if not j) / len(neg) if neg else float("nan")
    return tpr, tnr


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    """Agreement beyond chance between two labelers (>0.8 excellent, 0.6–0.8 good, <0.6 rewrite criteria)."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe != 1 else 1.0


def corrected_success_rate(observed_pass_rate: float, tpr: float, tnr: float) -> float:
    """Correct the judge's raw pass rate for its known errors (the idea behind `judgy`):
    true_rate = (observed + TNR - 1) / (TPR + TNR - 1), clipped to [0, 1]."""
    denom = tpr + tnr - 1
    if denom <= 0:
        return float("nan")
    return max(0.0, min(1.0, (observed_pass_rate + tnr - 1) / denom))
