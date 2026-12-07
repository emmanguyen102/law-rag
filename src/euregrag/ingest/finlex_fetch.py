"""Incremental fetcher for consolidated Finnish statutes from the Finlex open-data API.

Only versions missing from the manifest are downloaded, so re-running is cheap.
Each consolidated version is identified by the number of the amending statute
(e.g. fin@20240487), not by a date; the date is read from the ELI in the XML.

    uv run python -m euregrag.ingest.finlex_fetch         # fetch new versions of the Aliens Act
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

BASE = "https://opendata.finlex.fi/finlex/avoindata/v1/akn/fi/act/statute-consolidated"
STATUTES = {"aliens_act": "2004/301"}  # Ulkomaalaislaki
LANGS = ("fin", "swe")  # no English consolidated texts exist
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "finlex"
HEADERS = {"User-Agent": "eu-reg-rag-research/0.1", "Accept-Encoding": "gzip"}
EXPR_RE = re.compile(r"<FRBRExpression>\s*<FRBRthis value=\"([^\"]+)/!main\"")
ELI_RE = re.compile(r"/ajantasa/(\d{4}-\d{2}-\d{2})/")


def _get(client: httpx.Client, url: str, **params) -> httpx.Response:
    """GET with backoff on 429/5xx (the API throttles heavy clients)."""
    for attempt in range(6):
        r = client.get(url, params=params or None)
        if r.status_code not in (429, 500, 502, 503, 504):
            return r
        time.sleep(2**attempt)
    r.raise_for_status()
    return r


def list_versions(client: httpx.Client, number: str, known: list[str] | None = None) -> list[str]:
    """New consolidated version ids (amending-statute numbers) of a statute, oldest first.

    With `known`, paging resumes after the newest known version, so a poll with no
    changes costs one request instead of re-listing the whole history.
    """
    known = sorted(known or [])
    versions: list[str] = []
    if known:
        last = f"/akn/fi/act/statute-consolidated/{number}/fin@{known[-1]}"
    else:
        r = _get(client, f"{BASE}/{number}")  # the statute's own listing: its first versions
        r.raise_for_status()
        versions += _own(r.text, number)
        last = f"/akn/fi/act/statute-consolidated/{number}/fin@{versions[-1]}"
    while True:
        time.sleep(0.5)  # be gentle: the API returns 429 to heavy clients
        r = _get(client, BASE, limit=10, lastSeen=last)
        r.raise_for_status()
        new = [v for v in _own(r.text, number) if v not in versions and v not in known]
        if not new:  # reached other statutes, or the API wrapped around
            break
        versions += new
        last = f"/akn/fi/act/statute-consolidated/{number}/fin@{versions[-1]}"
    return sorted(set(versions))


def _own(xml: str, number: str) -> list[str]:
    return [e.rsplit("@", 1)[1] for e in EXPR_RE.findall(xml) if f"/{number}/" in e and "@" in e]


def sync(name: str = "aliens_act") -> dict:
    number = STATUTES[name]
    root = OUT / name
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"versions": {}}
    got = manifest["versions"]
    fetched = 0
    with httpx.Client(headers=HEADERS, timeout=120, follow_redirects=True) as client:
        known = sorted({k.split("@")[1] for k in got})
        versions = list_versions(client, number, known)
        print(f"{name}: {len(known)} versions known, {len(versions)} new")
        for v in versions:
            for lang in LANGS:
                key = f"{lang}@{v}"
                if key in got:
                    continue
                r = _get(client, f"{BASE}/{number}/{key}")
                if r.status_code == 404:
                    got[key] = {"status": "missing"}
                    continue
                r.raise_for_status()
                path = root / lang / f"{v}.xml"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(r.content)
                m = ELI_RE.search(r.text)
                got[key] = {
                    "status": "ok",
                    "date": m.group(1) if m else None,
                    "sha256": hashlib.sha256(r.content).hexdigest(),
                    "bytes": len(r.content),
                    "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
                fetched += 1
                print("saved", key, got[key]["date"], got[key]["bytes"])
                manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print(f"fetched {fetched} new documents")
    return manifest


if __name__ == "__main__":
    sync()
