"""Block 6/7 – Does long-term memory actually work across sessions?

A scripted two-session test (like a unit test for memory):
  Session 1: the user states a preference and a project fact, then chats.
             -> the extractor decides what to store.
  (a brand-new agent object = "the app restarted")
  Session 2: the user asks something vague that only makes sense WITH the memory.
             -> check (code) that the right memories exist and were loaded,
             -> check (LLM judge) that the answer follows the preference and the project focus.

Uses a separate memory file so your real memories are untouched.

    python evals/run_memory_eval.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from copilot.agent import ResearchAgent  # noqa: E402
from copilot.cli import load_retriever  # noqa: E402
from copilot.config import get_settings  # noqa: E402
from copilot.llm import make_llm  # noqa: E402
from copilot.memory import LongTermMemory, extract_and_store, format_memories  # noqa: E402

SESSION_1 = [
    "Hi! For context: I follow 3M and Boeing. Always give amounts in USD millions, "
    "and keep answers to at most 3 bullet points with citations.",
    "What was 3M's capital expenditure in FY2018?",
]
SESSION_2 = "What was the FY2022 capital expenditure of the companies I follow?"

JUDGE = """The user previously said: they follow 3M and Boeing; amounts in USD millions; at most 3 bullet
points with citations. Does this ANSWER (a) cover BOTH 3M and Boeing, (b) give amounts in USD millions,
and (c) use at most 3 bullet points? Explain briefly, then decide.
ANSWER: {answer}
Return JSON: {{"reasoning": "...", "verdict": "PASS" or "FAIL"}}"""


def main() -> None:
    s = get_settings()
    path = s.data_dir / "memory_eval.sqlite"
    path.unlink(missing_ok=True)
    retriever, embedder = load_retriever(s)

    # ---- session 1
    mem = LongTermMemory(path, embedder)
    agent = ResearchAgent(make_llm(s), retriever, mem, s.max_steps, s.top_k)
    history: list[dict] = []
    for q in SESSION_1:
        r = agent.run(q, history)
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": r.answer}]
    ops = extract_and_store(make_llm(s, small=True), mem, history)
    print("Session 1 stored:", ops)

    # ---- "restart": new objects, same file
    mem2 = LongTermMemory(path, embedder)
    agent2 = ResearchAgent(make_llm(s), retriever, mem2, s.max_steps, s.top_k)
    loaded = mem2.search(SESSION_2, k=5, kinds=("preference", "fact", "lesson"))
    r2 = agent2.run(SESSION_2)
    print("\nMemories loaded in session 2:\n" + format_memories(loaded))
    print("\nSession 2 answer:\n" + r2.answer)

    text = " ".join(m.content.lower() for m in loaded)
    checks = {
        "stored_something": bool(ops),
        "preference_recalled": "million" in text or "bullet" in text,
        "companies_recalled": "3m" in text and "boeing" in text,
    }
    try:
        verdict = make_llm(s, small=True).complete_json(JUDGE.format(answer=r2.answer))
    except Exception as e:  # noqa: BLE001
        verdict = {"verdict": "ERROR", "reasoning": f"judge failed: {e}"}
    checks["answer_uses_memory (judge)"] = verdict.get("verdict") == "PASS"
    print("\nResults:")
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print("  judge reasoning:", verdict.get("reasoning"))


if __name__ == "__main__":
    main()
