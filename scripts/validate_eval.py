"""Validate the eval question sets against the parsed corpora and print a coverage summary.

    uv run python scripts/validate_eval.py                      # both sets
    uv run python scripts/validate_eval.py eval/fi_migration_questions.jsonl
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LANGS = {"en", "sv", "fi"}
TYPES = {"single", "multi", "cross_reg", "unanswerable", "point_in_time", "change"}


def load_units(name: str) -> dict:
    """(uid, lang) -> list of records, for either corpus."""
    units: dict = {}
    if name.startswith("eu_"):
        for line in (ROOT / "data/processed/units.jsonl").open():
            u = json.loads(line)
            units.setdefault((u["uid"], u["lang"]), []).append(u)
    else:
        for lang in ("fi", "sv"):
            for line in (ROOT / f"data/finlex/aliens_act/sections_{lang}.jsonl").open():
                u = json.loads(line)
                units.setdefault((u["uid"], u["lang"]), []).append(u)
    return units


def validate(path: Path) -> int:
    units = load_units(path.name)
    qs = [json.loads(line) for line in path.open()]
    errors, seen = [], set()
    by_qid: dict[str, list[dict]] = {}
    for q in qs:
        qid = q["id"]
        if qid in seen:
            errors.append(f"duplicate id {qid}")
        seen.add(qid)
        by_qid.setdefault(q["qid"], []).append(q)
        if q["type"] not in TYPES:
            errors.append(f"{qid}: bad type {q['type']}")
        if q["lang"] not in LANGS:
            errors.append(f"{qid}: bad lang {q['lang']}")
        if (q["type"] == "unanswerable") != (not q["gold"]):
            errors.append(f"{qid}: gold must be empty exactly for unanswerable")
        if q["type"] == "cross_reg" and len({g.split(":")[0] for g in q["gold"]}) < 2:
            errors.append(f"{qid}: cross_reg needs gold from both regulations")
        if q["type"] == "point_in_time" and not q.get("as_of"):
            errors.append(f"{qid}: point_in_time needs as_of")
        for g in q["gold"]:
            for lang in (LANGS if path.name.startswith("eu_") else {"fi", "sv"}):
                if (g, lang) not in units:
                    errors.append(f"{qid}: gold {g} missing in {lang}")
        if q["type"] == "change":
            dates = q.get("expected_change_dates") or []
            real = {r["valid_from"] for r in units.get((q["gold"][0], "fi"), [])}
            if not dates or any(d not in real for d in dates):
                errors.append(f"{qid}: expected_change_dates must be real version dates of {q['gold'][0]}")
    for qid, group in by_qid.items():
        if {q["lang"] for q in group} != LANGS:
            errors.append(f"{qid}: not present in all three languages")
        if len({json.dumps({k: v for k, v in q.items() if k not in ('id', 'lang', 'question', 'status')}, sort_keys=True)
                for q in group}) > 1:
            errors.append(f"{qid}: gold or metadata differs across languages")
    print(f"\n{path.name}: {len(qs)} questions, {len(by_qid)} base questions")
    print("  by type:", dict(Counter(q["type"] for q in qs if q["lang"] == "en")), "(per language)")
    print("  by status:", dict(Counter(q["status"] for q in qs)))
    for e in errors:
        print("  ERROR", e)
    return 1 if errors else 0


def main() -> int:
    paths = [Path(a) for a in sys.argv[1:]] or sorted((ROOT / "eval").glob("*.jsonl"))
    return max(validate(p) for p in paths)


if __name__ == "__main__":
    sys.exit(main())
