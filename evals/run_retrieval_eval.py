"""Block 3 – Retrieval evaluation: dense vs BM25 vs hybrid (no LLM needed, runs in seconds).

RAG fails in two places (evals guide, ch. 6): RETRIEVAL (right page not found) or GENERATION
(right page found, answer still wrong). Measure retrieval on its own first.

Ground truth = FinanceBench's evidence: for every question, the document AND page an expert
used. We score at two levels:
  - page level: did we retrieve the exact evidence page?   (strict)
  - document level: did we at least retrieve the right report?

    python evals/run_retrieval_eval.py [--filters]
--filters gives the retriever the company + year from the question (an "oracle" filter), to show
how much query construction could help.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from copilot.cli import load_retriever  # noqa: E402
from copilot.config import get_settings  # noqa: E402
from copilot.ingest import parse_doc_name  # noqa: E402
from metrics import mean, reciprocal_rank, recall_at_k  # noqa: E402

HERE = Path(__file__).parent


def load_golden(questions_path: Path) -> list[dict]:
    """FinanceBench questions -> {question, relevant_pages, relevant_docs, company, year}."""
    rows = []
    if questions_path.exists():
        for line in questions_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            ev = r.get("evidence", [])
            pages = {f"{e.get('doc_name') or e.get('evidence_doc_name')}:p{e['evidence_page_num']}" for e in ev}
            docs = {p.split(":p")[0] for p in pages} or {r["doc_name"]}
            meta = parse_doc_name(r["doc_name"], r["company"])
            rows.append({"id": r["financebench_id"], "question": r["question"], "answer": r["answer"],
                         "question_type": r.get("question_type"), "relevant_pages": pages,
                         "relevant_docs": docs, "company": r["company"], "year": meta["year"],
                         "doc_type": meta["doc_type"]})
    return rows


def evaluate(retriever, golden: list[dict], modes=("dense", "bm25", "hybrid"), k_max: int = 10,
             oracle_filters: bool = False) -> dict:
    results = {}
    for mode in modes:
        scores = {"page_recall@5": [], "page_recall@10": [], "page_MRR": [], "doc_recall@5": []}
        misses = []
        for g in golden:
            filt = {"company": g["company"]} if oracle_filters else {}
            hits = retriever.search(g["question"], k=k_max, mode=mode, **filt)
            pages = list(dict.fromkeys(h.chunk.chunk_id.split("#")[0] for h in hits))  # chunk -> page
            docs = list(dict.fromkeys(h.chunk.doc_id for h in hits))
            scores["page_recall@5"].append(recall_at_k(pages, g["relevant_pages"], 5))
            scores["page_recall@10"].append(recall_at_k(pages, g["relevant_pages"], 10))
            scores["page_MRR"].append(reciprocal_rank(pages, g["relevant_pages"]))
            scores["doc_recall@5"].append(recall_at_k(docs, g["relevant_docs"], 5))
            if scores["page_recall@10"][-1] == 0:
                misses.append(g["question"])
        results[mode] = {k: mean(v) for k, v in scores.items()} | {"misses": misses}
    return results


def to_markdown(results: dict, n: int, embedder: str, oracle: bool) -> str:
    lines = [f"Retrieval on {n} FinanceBench questions (embedder: {embedder}"
             f"{', with company filter' if oracle else ''})\n",
             "| mode | page recall@5 | page recall@10 | page MRR | doc recall@5 |", "|---|---|---|---|---|"]
    for mode, r in results.items():
        lines.append(f"| {mode} | {r['page_recall@5']:.2f} | {r['page_recall@10']:.2f} | "
                     f"{r['page_MRR']:.2f} | {r['doc_recall@5']:.2f} |")
    worst = min(results, key=lambda m: results[m]["page_recall@10"])
    lines.append(f"\nQuestions where `{worst}` missed the evidence page in the top 10 (error analysis):")
    lines += [f"- {q}" for q in results[worst]["misses"][:10]]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--filters", action="store_true", help="give the retriever the right company (oracle)")
    args = ap.parse_args()
    s = get_settings()
    golden = load_golden(s.questions_path)
    if not golden:
        sys.exit("No questions found. Run `python -m copilot.cli ingest` first.")
    retriever, embedder = load_retriever(s)
    results = evaluate(retriever, golden, oracle_filters=args.filters)
    md = to_markdown(results, len(golden), embedder.name, args.filters)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"retrieval{'_filtered' if args.filters else ''}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
