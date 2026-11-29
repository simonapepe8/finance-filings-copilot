"""Rebuild the student version from the solutions.

solutions/copilot/*.py and solutions/metrics.py are complete. This script copies them to
src/copilot/ and evals/metrics.py, replacing every
    # BUILD-START Block N: hint
    ...code...
    # BUILD-END
with a TODO that raises NotImplementedError, so YOU write those lines.

    python tools/make_student_version.py            # create the exercise files (overwrites!)
    python tools/make_student_version.py --solution # put the full solutions in place instead
"""
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [(p, ROOT / "src" / "copilot" / p.name) for p in (ROOT / "solutions" / "copilot").glob("*.py")]
PAIRS.append((ROOT / "solutions" / "metrics.py", ROOT / "evals" / "metrics.py"))
BLOCK = re.compile(r"^(?P<indent>[ \t]*)# BUILD-START (?P<hint>.*?)\n.*?^[ \t]*# BUILD-END\n", re.S | re.M)


def strip(code: str) -> str:
    def repl(m):
        ind, hint = m.group("indent"), m.group("hint").strip()
        block = hint.split(":")[0]
        return (f"{ind}# TODO {hint}\n"
                f"{ind}# (see PLAN.md, {block}; the tests in tests/ tell you when it works)\n"
                f"{ind}raise NotImplementedError(\"{block}: {hint.split(':', 1)[-1].strip()}\")\n")
    return BLOCK.sub(repl, code)


def main():
    solution = "--solution" in sys.argv
    for src, dst in PAIRS:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if solution:
            shutil.copy(src, dst)
        else:
            dst.write_text(strip(src.read_text(encoding="utf-8")), encoding="utf-8")
    print("Full solutions copied." if solution else "Exercise files created: look for 'TODO Block' in src/ and evals/.")


if __name__ == "__main__":
    main()
