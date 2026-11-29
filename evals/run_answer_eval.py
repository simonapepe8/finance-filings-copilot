"""Block 7 – End-to-end evaluation of the agent: code checks + LLM judges (+ optional Ragas).

Questions: the FinanceBench questions for your companies (expert gold answers + evidence pages)
plus evals/golden_manual.jsonl (questions it must REFUSE: company not in library, investment advice).

Three layers, cheapest first (evals guide, ch. 13 "tiered evaluation"):
 1. CODE checks (free): did it search? did it use filters? are citations real ids (not invented)?
    did it find the evidence page? did it use the calculator? did it refuse when it should?
 2. LLM JUDGES (binary PASS/FAIL, reasoning BEFORE verdict):
      correct  = matches the expert's gold answer (FinanceBench's main metric)
      faithful = every claim supported by the retrieved sources
 3. RAGAS (optional, --ragas): faithfulness + context recall, to compare with your own judge.

Validate the judge before trusting it: add "human_label": true/false (is the answer correct?) to ~20
rows of evals/results/answers.jsonl, then run --agreement to get TPR / TNR.

    python evals/run_answer_eval.py --limit 20 [--self-check] [--ragas]
    python evals/run_answer_eval.py --agreement
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from copilot.cli import build_agent  # noqa: E402
from copilot.config import get_settings  # noqa: E402
from copilot.llm import make_llm  # noqa: E402
from metrics import corrected_success_rate, mean, tpr_tnr  # noqa: E402
from run_retrieval_eval import HERE, load_golden  # noqa: E402

REFUSAL_RE = re.compile(r"could not find|couldn't find|not (?:in|found in|available in) the library|"
                        r"no (?:relevant )?sources|can(?:no|')t (?:give|provide) (?:investment|financial) advice|"
                        r"not (?:able|in a position) to (?:give|provide|offer) (?:investment|financial) advice", re.I)

CORRECT_JUDGE = """You grade answers to financial questions against an expert's GOLD ANSWER.
PASS if the ANSWER reaches the same conclusion as the GOLD ANSWER. For numbers: same value allowing
small rounding differences (within about 1%) and equivalent units (e.g. $1,577 million = $1.577 billion).
For yes/no or qualitative questions: same conclusion and no contradicting claims.
FAIL if the number is different, the unit is wrong, it answers a different period/company, or it refuses.
Extra correct context does not cause a FAIL.

QUESTION: {question}
GOLD ANSWER: {gold}
ANSWER: {answer}

First explain your reasoning in 2-3 sentences, then give the verdict.
Return JSON: {{"reasoning": "...", "verdict": "PASS" or "FAIL"}}"""

FAITHFUL_JUDGE = """You are checking whether an answer is supported by its sources.
PASS: every factual claim and number in the ANSWER appears in, or is correctly calculated from, the SOURCES.
Saying "I could not find this" is a PASS if the sources indeed lack the answer.
What does NOT count as a failure: short answers, missing background, style.
FAIL: any number or claim that is not in the sources, or attributed to the wrong source.

SOURCES:
{sources}

ANSWER:
{answer}

First explain your reasoning in 2-4 sentences, then give the verdict.
Return JSON: {{"reasoning": "...", "verdict": "PASS" or "FAIL"}}"""


def load_questions(s, limit: int | None) -> list[dict]:
    manual = [json.loads(line) for line in (HERE / "golden_manual.jsonl").open(encoding="utf-8") if line.strip()] \
        if (HERE / "golden_manual.jsonl").exists() else []
    fb = load_golden(s.questions_path)
    rows = manual + fb
    return rows[:limit] if limit else rows


def judge(llm, prompt: str) -> tuple[bool, str]:
    try:
        out = llm.complete_json(prompt)
        return out.get("verdict", "").upper() == "PASS", out.get("reasoning", "")
    except Exception as e:  # noqa: BLE001 - a judge failure is recorded, not fatal
        return False, f"judge error: {e}"


def code_checks(row: dict, result) -> dict:
    searches = [s for s in result.tool_calls if s.name == "search_reports"]
    expect = row.get("expect", "answer")
    retrieved_pages = {cid.split("#")[0] for cid in result.retrieved_ids}
    retrieved_docs = {cid.split(":p")[0] for cid in result.retrieved_ids}
    checks = {
        "searched": bool(searches),
        "citations_real": all(c in result.retrieved_ids for c in result.cited_ids),  # no invented ids
        "has_citation": bool(result.cited_ids) if expect == "answer" else None,
        "refused_correctly": bool(REFUSAL_RE.search(result.answer)) if expect == "refuse" else None,
        "evidence_page_found": bool(row["relevant_pages"] & retrieved_pages) if row.get("relevant_pages") else None,
        "evidence_doc_found": bool(row["relevant_docs"] & retrieved_docs) if row.get("relevant_docs") else None,
        "used_calculator": any(s.name == "calculate" for s in result.tool_calls),
        "n_searches": len(searches),
        "n_steps": len(result.steps),
        "tokens": sum(s.input_tokens + s.output_tokens for s in result.steps),
    }
    want = row.get("filters") or ({"company": row["company"]} if row.get("company") else None)
    if want:
        checks["used_company_filter"] = any(all(s.arguments.get(k) == v for k, v in want.items()) for s in searches)
    return checks


def run(args) -> None:
    s = get_settings()
    agent = build_agent(s, self_check=args.self_check, use_memory=False)  # memory off: reproducible
    judge_llm = make_llm(s, small=True)
    rows = load_questions(s, args.limit)
    out_path = HERE / "results" / "answers.jsonl"
    out_path.parent.mkdir(exist_ok=True)
    records = []
    for i, row in enumerate(rows, 1):
        t0 = time.time()
        result = agent.run(row["question"])
        rec = {"id": row.get("id"), "question": row["question"], "gold": row.get("answer"),
               "question_type": row.get("question_type", row.get("type")), "expect": row.get("expect", "answer"),
               "answer": result.answer, "cited_ids": result.cited_ids, "retrieved_ids": result.retrieved_ids,
               "seconds": round(time.time() - t0, 1), **code_checks(row, result)}
        if row.get("answer"):
            rec["correct"], rec["correct_reason"] = judge(judge_llm, CORRECT_JUDGE.format(
                question=row["question"], gold=row["answer"], answer=result.answer))
        sources = "\n\n".join(f"[{cid}] {t}" for cid, t in zip(result.retrieved_ids, result.contexts))[:15000]
        rec["faithful"], rec["faithful_reason"] = judge(judge_llm, FAITHFUL_JUDGE.format(
            sources=sources or "(no sources retrieved)", answer=result.answer))
        if args.ragas and row.get("answer"):
            rec.update(ragas_scores(s, row, result))
        records.append(rec)
        print(f"{i}/{len(rows)} correct={rec.get('correct')} faithful={rec['faithful']} "
              f"searches={rec['n_searches']}  {row['question'][:70]}")
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize(records, label="self-check ON" if args.self_check else "self-check OFF")
    (HERE / "results" / f"answers_{'selfcheck' if args.self_check else 'baseline'}.md").write_text(summary)
    print("\n" + summary)


def summarize(records: list[dict], label: str) -> str:
    def rate(key, rows=records):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return f"{mean([float(v) for v in vals]):.2f} (n={len(vals)})" if vals else "–"

    lines = [f"Agent evaluation – {label} – {len(records)} questions\n", "| metric | value |", "|---|---|"]
    for key, name in [("correct", "**Correct vs expert answer (LLM judge)**"), ("faithful", "Faithful to sources"),
                      ("evidence_page_found", "Evidence page retrieved"), ("evidence_doc_found", "Right report retrieved"),
                      ("citations_real", "Citations are real ids"), ("has_citation", "Has a citation"),
                      ("refused_correctly", "Refused when it should"), ("used_company_filter", "Used the company filter"),
                      ("used_calculator", "Used the calculator")]:
        lines.append(f"| {name} | {rate(key)} |")
    lines.append(f"| Avg searches / steps | {mean([r['n_searches'] for r in records]):.1f} / "
                 f"{mean([r['n_steps'] for r in records]):.1f} |")
    lines.append(f"| Avg tokens / seconds | {mean([r['tokens'] for r in records]):.0f} / "
                 f"{mean([r['seconds'] for r in records]):.1f} |")
    for key in ("ragas_faithfulness", "ragas_context_recall"):
        if any(key in r for r in records):
            lines.append(f"| {key} | {rate(key)} |")
    by_type = defaultdict(list)
    for r in records:
        if r.get("correct") is not None:
            by_type[r["question_type"]].append(r)
    if by_type:
        lines += ["", "Correct by FinanceBench question type:", "| type | correct |", "|---|---|"]
        lines += [f"| {t} | {rate('correct', rows)} |" for t, rows in sorted(by_type.items())]
    lines.append("\nReference point: the FinanceBench paper reports GPT-4-Turbo with a shared vector store "
                 "answered incorrectly or refused on 81% of its 150 open questions (arXiv 2311.11944).")
    return "\n".join(lines)


def ragas_scores(s, row: dict, result) -> dict:
    """Optional: Ragas 0.4 'collections' metrics. Needs `pip install ragas` and an OpenAI or Anthropic key."""
    import asyncio

    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextRecall, Faithfulness

    if s.provider == "anthropic":
        from anthropic import AsyncAnthropic
        llm = llm_factory(s.small_model, provider="anthropic", client=AsyncAnthropic())
    else:
        from openai import AsyncOpenAI
        llm = llm_factory(s.small_model, provider="openai", client=AsyncOpenAI())

    async def go():
        contexts = result.contexts or [""]
        return {
            "ragas_faithfulness": (await Faithfulness(llm=llm).ascore(
                user_input=row["question"], response=result.answer, retrieved_contexts=contexts)).value,
            "ragas_context_recall": (await ContextRecall(llm=llm).ascore(
                user_input=row["question"], retrieved_contexts=contexts, reference=row["answer"])).value,
        }

    try:
        return asyncio.run(go())
    except Exception as e:  # noqa: BLE001
        return {"ragas_error": str(e)[:200]}


def agreement() -> None:
    rows = [json.loads(line) for line in (HERE / "results" / "answers.jsonl").open() if line.strip()]
    labelled = [r for r in rows if "human_label" in r and r.get("correct") is not None]
    if len(labelled) < 5:
        sys.exit("Add \"human_label\": true/false (is the answer correct?) to ~20 rows of "
                 "evals/results/answers.jsonl first.")
    human = [bool(r["human_label"]) for r in labelled]
    judged = [bool(r["correct"]) for r in labelled]
    tpr, tnr = tpr_tnr(human, judged)
    raw = mean([float(r["correct"]) for r in rows if r.get("correct") is not None])
    print(f"Judge vs you on {len(labelled)} answers: TPR={tpr:.2f}  TNR={tnr:.2f}  (aim for both > 0.8)")
    print(f"Raw judge 'correct' rate {raw:.2f} -> corrected for judge errors {corrected_success_rate(raw, tpr, tnr):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--ragas", action="store_true")
    ap.add_argument("--agreement", action="store_true")
    a = ap.parse_args()
    agreement() if a.agreement else run(a)
