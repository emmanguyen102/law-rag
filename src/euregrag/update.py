"""Keep the database current: fetch new law versions, re-parse, re-embed only what changed.

    uv run python -m euregrag.update

Cheap when nothing changed (one API request, no parsing or embedding). Writes
data/status.json (read by the chatbot so it can say how fresh its data is) and a
human-readable change report in data/reports/. Schedule it, e.g. daily with cron:

    17 6 * * *  cd /path/to/eu-reg-rag && uv run python -m euregrag.update
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .ingest import finlex_fetch, finlex_parse
from .rag import store

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / "data" / "status.json"
REPORTS = ROOT / "data" / "reports"
LOG = ROOT / "docs" / "law_updates.md"  # committed history of what each update changed, newest first
LOG_HEAD = ("# Law update log\n\nOne entry per run that found a new amendment, newest first. Written by "
            "`euregrag.update`; the scheduled workflow commits it in its pull request.\n\n")


def run(name: str = "aliens_act") -> dict:
    manifest_path = ROOT / "data" / "finlex" / name / "manifest.json"
    before = set(json.loads(manifest_path.read_text())["versions"]) if manifest_path.exists() else set()
    manifest = finlex_fetch.sync(name)["versions"]
    new_keys = sorted(set(manifest) - before)
    new_versions = sorted({k.split("@")[1] for k in new_keys if manifest[k]["status"] == "ok"})
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    index_stats = None
    if new_versions or not store.DB_PATH.exists():
        finlex_parse.build(name)
        index_stats = store.sync_index()

    ok = [(v["date"], k.split("@")[1]) for k, v in manifest.items() if k.startswith("fin") and v["status"] == "ok"]
    latest_version = max(v for _, v in ok)
    status = {
        "checked_at": now, "source": "Finlex open data (consolidated, non-authoritative)",
        "statute": name, "versions_total": len({v for _, v in ok}),
        "latest_version": latest_version, "latest_version_date": manifest[f"fin@{latest_version}"]["date"],
        "new_versions_last_run": new_versions, "index": index_stats,
    }
    STATUS.write_text(json.dumps(status, indent=1))

    if new_versions:
        REPORTS.mkdir(parents=True, exist_ok=True)
        lines = [f"# Law update {now}", "", f"New versions of `{name}`: {', '.join(new_versions)}", ""]
        for lang in ("fi",):
            recs = [json.loads(x) for x in (ROOT / "data" / "finlex" / name / f"sections_{lang}.jsonl").open()]
            for v in new_versions:
                started = [r for r in recs if r["version"] == v]
                lines.append(f"## Version {v}: {len(started)} section texts started")
                lines += [f"- {r['chapter']} {r['section']} {r['title']}" + (" (repealed)" if r["repealed"] else "")
                          for r in started[:50]]
                lines.append("")
        lines.append("Gold labels for any evaluation question citing these sections need review.")
        report = "\n".join(lines)
        (REPORTS / f"{now[:10]}_{name}.md").write_text(report)
        entry = "\n".join(["## " + now[:10] + f" (`{name}`)", *report.split("\n")[2:]]) + "\n\n"
        old = LOG.read_text().removeprefix(LOG_HEAD) if LOG.exists() else ""
        LOG.parent.mkdir(exist_ok=True)
        LOG.write_text(LOG_HEAD + entry + old)
    print(json.dumps(status, indent=1))
    return status


if __name__ == "__main__":
    run()
