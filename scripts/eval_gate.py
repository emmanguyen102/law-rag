"""Quality gate: fail (exit 1) if retrieval quality drops below the floors in eval/thresholds.json.

    uv run python scripts/eval_gate.py [thresholds.json]
Uses retrieval metrics only (no chat model). With the local embedder it is free; with EUREGRAG_EMBEDDER=openai
it embeds each question (about 45 short queries, well under a cent) and needs OPENAI_API_KEY.
"""
import json
import sys
from pathlib import Path

from euregrag import evaluate

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "eval" / "thresholds.json"
    cfg = json.loads(path.read_text())
    failed = False
    print(f"{'retriever':10}{'metric':>8}{'measured':>10}{'floor':>8}   result")
    for name, floors in cfg["retrievers"].items():
        report = evaluate.run_retrieval(name, include_draft=False)
        if report["n"] < cfg["min_questions"]:
            print(f"FAIL {name}: only {report['n']} questions scored (need {cfg['min_questions']})")
            failed = True
            continue
        for metric, floor in floors.items():
            got = report["overall"][metric]
            ok = got >= floor
            failed |= not ok
            print(f"{name:10}{metric:>8}{got:>10.3f}{floor:>8.2f}   {'ok' if ok else 'BELOW FLOOR'}")
    print("\nGATE FAILED" if failed else "\nGate passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
