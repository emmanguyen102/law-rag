"""Print a unit in all three languages for label checking: uv run python scripts/show_unit.py gdpr:art_17 [chars]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
uid = sys.argv[1]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
for line in (ROOT / "data/processed/units.jsonl").open():
    u = json.loads(line)
    if u["uid"] == uid:
        print(f"--- {u['lang']} | {u['title']}\n{u['text'][:limit]}\n")
