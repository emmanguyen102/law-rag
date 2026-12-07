"""Query rewriting: turn a user question (any language) into a Finnish legal search query.

Finnish statute text is what gets embedded, so an English question matches it less well than a query written in
the statute's own vocabulary. Rewrites are cached on disk (keyed by model and question), which makes
re-evaluating a retriever free and deterministic.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env")
MODEL = os.environ.get("EUREGRAG_REWRITE_MODEL", "gpt-4o-mini")
CACHE = ROOT / "eval" / "results" / "rewrite_cache.json"
USAGE = {"in": 0, "out": 0, "calls": 0}  # tokens spent in this process, for cost control

SYSTEM = (
    "You rewrite questions into search queries for Finland's Aliens Act (ulkomaalaislaki). "
    "Write one Finnish query, at most 25 words, using the Finnish legal terms the statute itself would use "
    "(for example: karkottaminen, säilöön ottaminen, oleskelulupa, maahantulokielto, kansainvälinen suojelu). "
    "Omit dates, years and section numbers. Output only the query."
)
_cache: dict | None = None


def _load() -> dict:
    global _cache
    if _cache is None:
        _cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    return _cache


def rewrite(question: str, client: OpenAI | None = None) -> str:
    cache, key = _load(), f"{MODEL}|{question}"
    if key not in cache:
        client = client or OpenAI()
        resp = client.chat.completions.create(
            model=MODEL, temperature=0, max_tokens=80,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}])
        cache[key] = (resp.choices[0].message.content or "").strip().strip('"')
        if resp.usage:
            USAGE["in"] += resp.usage.prompt_tokens
            USAGE["out"] += resp.usage.completion_tokens
        USAGE["calls"] += 1
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
    return cache[key]
