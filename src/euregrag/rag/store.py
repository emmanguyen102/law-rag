"""Vector store: incremental indexing of law sections into Chroma, and search.

Chunk ids are `<uid>|<text_hash>|<lang>|<n>`, so identical text is never re-embedded.
When an amendment closes a section's validity (valid_to set), only metadata is updated.

    uv run python -m euregrag.rag.store          # index/refresh from data/finlex/*/sections_*.jsonl
"""
from __future__ import annotations

import json
import os
import re
from contextvars import ContextVar
from pathlib import Path

import chromadb
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env")  # OPENAI_API_KEY for the openai embedding backend


def _default_db() -> Path:
    """data/chroma when built locally, else the committed deploy/chroma snapshot (used by hosted demos)."""
    local = ROOT / "data" / "chroma"
    return local if local.exists() else ROOT / "deploy" / "chroma"


DB_PATH = Path(os.environ["EUREGRAG_DB_PATH"]) if "EUREGRAG_DB_PATH" in os.environ else _default_db()
OPEN_END = 99991231  # valid_to for the currently valid text
MAX_CHARS = 1400  # keep chunks inside the model's 512-token window

# Embedding backend. "local" runs multilingual-e5-large on the CPU (2.2 GB model, best quality so far).
# "openai" calls the embeddings API instead, for hosts with little memory (e.g. Streamlit Community Cloud).
# Each backend/model gets its own Chroma collection, since vectors from different models are not comparable.
# Default: local when a locally built index exists, otherwise openai (hosted demo with the committed deploy/chroma).
EMBEDDER = os.environ.get("EUREGRAG_EMBEDDER", "local" if (ROOT / "data" / "chroma").exists() else "openai")
LOCAL_MODEL = os.environ.get("EUREGRAG_EMBED_MODEL", "intfloat/multilingual-e5-large")
OPENAI_MODEL = os.environ.get("EUREGRAG_OPENAI_EMBED_MODEL", "text-embedding-3-large")
OPENAI_DIMS = int(os.environ.get("EUREGRAG_OPENAI_EMBED_DIMS", 1024))  # 3-large cut to 1024 dims: 80 MB index
OPENAI_PRICE_PER_TOKEN = float(os.environ.get("EUREGRAG_EMBED_PRICE", 0.13e-6))  # assumed USD per token (3-large)
EMBED_USAGE = {"tokens": 0}  # tokens sent to the embeddings API in this process

_embedder = None
# Per-session API key for the embeddings call (the hosted app's visitors may bring their own); None = environment.
api_key: ContextVar[str | None] = ContextVar("euregrag_api_key", default=None)


def embedder():
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding  # imported lazily: heavy, and not needed with the openai backend

        _embedder = TextEmbedding(LOCAL_MODEL, cache_dir=os.environ.get("FASTEMBED_CACHE_PATH"))
    return _embedder


def _openai_embed(texts: list[str]) -> list[list[float]]:
    from openai import OpenAI

    client, out = OpenAI(api_key=api_key.get()), []
    for i in range(0, len(texts), 100):
        extra = {"dimensions": OPENAI_DIMS} if OPENAI_DIMS else {}
        resp = client.embeddings.create(model=OPENAI_MODEL, input=texts[i:i + 100], **extra)
        EMBED_USAGE["tokens"] += resp.usage.total_tokens
        out += [d.embedding for d in resp.data]
    return out


def embed_passages(texts: list[str]) -> list[list[float]]:
    if EMBEDDER == "openai":
        return _openai_embed(texts)
    return [v.tolist() for v in embedder().embed([f"passage: {t}" for t in texts], batch_size=16)]


def embed_query(text: str) -> list[float]:
    if EMBEDDER == "openai":
        return _openai_embed([text])[0]
    return next(iter(embedder().embed([f"query: {text}"]))).tolist()


def collection_name() -> str:
    if EMBEDDER == "local":
        return "laws"
    return f"laws_{OPENAI_MODEL}" + (f"_{OPENAI_DIMS}" if OPENAI_DIMS else "")


def collection():
    client = chromadb.PersistentClient(path=str(DB_PATH))
    return client.get_or_create_collection(collection_name(), metadata={"hnsw:space": "cosine"})


def _ymd(s: str | None) -> int:
    return int(s.replace("-", "")) if s else OPEN_END


def chunk(rec: dict) -> list[str]:
    """Split a section on moment boundaries; every chunk repeats the heading for context."""
    head = f"{rec['chapter']} {rec['chapter_title']} | {rec['section']} {rec['title']}".strip()
    chunks, cur = [], ""
    for line in rec["text"].split("\n"):
        while len(line) > MAX_CHARS:  # very long moment: split on sentence ends
            cut = max(line.rfind(". ", 0, MAX_CHARS), MAX_CHARS // 2)
            chunks.append(line[: cut + 1])
            line = line[cut + 1:].lstrip()
        if cur and len(cur) + len(line) > MAX_CHARS:
            chunks.append(cur)
            cur = ""
        cur = f"{cur}\n{line}" if cur else line
    if cur:
        chunks.append(cur)
    return [f"{head}\n{c}" for c in chunks] or [head]


def desired(records: list[dict]):
    for rec in records:
        for n, text in enumerate(chunk(rec)):
            yield f"{rec['uid']}|{rec['text_hash']}|{rec['lang']}|{n}", text, {
                "uid": rec["uid"], "doc": rec["doc"], "country": rec["country"], "lang": rec["lang"],
                "section": rec["section"], "title": rec["title"], "chapter": rec["chapter"],
                "valid_from": _ymd(rec["valid_from"]), "valid_to": _ymd(rec["valid_to"]),
                "is_current": rec["valid_to"] is None, "repealed": rec["repealed"],
                "version": rec["version"], "changed_by": rec["changed_by"],
            }


def load_records() -> list[dict]:
    out = []
    for path in sorted((ROOT / "data" / "finlex").glob("*/sections_*.jsonl")):
        out += [json.loads(line) for line in path.open()]
    return out


def sync_index(batch: int = 64) -> dict:
    col = collection()
    want = {i: (t, m) for i, t, m in desired(load_records())}
    have = col.get(include=["metadatas"])
    have_meta = dict(zip(have["ids"], have["metadatas"], strict=True))
    new = [i for i in want if i not in have_meta]
    changed = [i for i in want if i in have_meta and have_meta[i] != want[i][1]]
    for i in range(0, len(new), batch):
        ids = new[i:i + batch]
        col.add(ids=ids, documents=[want[j][0] for j in ids], metadatas=[want[j][1] for j in ids],
                embeddings=embed_passages([want[j][0] for j in ids]))
        print(f"embedded {min(i + batch, len(new))}/{len(new)}", flush=True)
    if changed:
        col.update(ids=changed, metadatas=[want[j][1] for j in changed])
    stale = [i for i in have_meta if i not in want]  # text no longer part of any section history
    if stale:
        col.delete(ids=stale)
    stats = {"total": len(want), "embedded_new": len(new), "metadata_updated": len(changed),
             "removed_stale": len(stale), "unchanged": len(want) - len(new) - len(changed)}
    if EMBED_USAGE["tokens"]:
        stats["embed_tokens"] = EMBED_USAGE["tokens"]
        stats["embed_cost_usd_est"] = round(EMBED_USAGE["tokens"] * OPENAI_PRICE_PER_TOKEN, 4)
    print(stats)
    return stats


def search(query: str, k: int = 8, country: str | None = None, lang: str | None = None,
           as_of: str | None = None, history: bool = False) -> list[dict]:
    """Nearest chunks. Default: only text in force today. `as_of` (YYYY-MM-DD) gives the
    text in force on that date; `history=True` searches every version (for trend questions)."""
    conds: list[dict] = []
    if country:
        conds.append({"country": country})
    if lang:
        conds.append({"lang": lang})
    if as_of:
        d = _ymd(as_of)
        conds += [{"valid_from": {"$lte": d}}, {"valid_to": {"$gt": d}}]
    elif not history:
        conds.append({"is_current": True})
    where = {"$and": conds} if len(conds) > 1 else (conds[0] if conds else None)
    res = collection().query(query_embeddings=[embed_query(query)], n_results=k, where=where)
    return [{"id": i, "text": d, "distance": dist, **m}
            for i, d, dist, m in zip(res["ids"][0], res["documents"][0], res["distances"][0], res["metadatas"][0], strict=True)]


# ---------------------------------------------------------------- keyword (BM25) and hybrid search

_BM25: dict | None = None
STEM_LEN = int(os.environ.get("EUREGRAG_STEM_LEN", 6))  # crude stemmer for inflected Finnish/Swedish
BM25_K1, BM25_B, RRF_K = 1.5, 0.75, 60


def tokenize(text: str) -> list[str]:
    return [w[:STEM_LEN] for w in re.findall(r"\w+", text.lower())]


def _bm25_index() -> dict:
    """In-memory BM25 over every stored chunk (a few thousand, so building takes well under a second)."""
    global _BM25
    col = collection()
    if _BM25 is None or _BM25["n"] != col.count() or _BM25["stem"] != STEM_LEN:
        from collections import Counter
        res = col.get(include=["documents", "metadatas"])
        postings: dict[str, list[tuple[int, int]]] = {}
        lengths = []
        for i, doc in enumerate(res["documents"]):
            toks = tokenize(doc)
            lengths.append(len(toks))
            for term, tf in Counter(toks).items():
                postings.setdefault(term, []).append((i, tf))
        _BM25 = {"n": len(res["ids"]), "stem": STEM_LEN, "ids": res["ids"], "docs": res["documents"],
                 "meta": res["metadatas"], "postings": postings, "len": lengths,
                 "avg": sum(lengths) / max(len(lengths), 1)}
    return _BM25


def _allowed(m: dict, country, lang, as_of, history) -> bool:
    if country and m["country"] != country:
        return False
    if lang and m["lang"] != lang:
        return False
    if as_of:
        d = _ymd(as_of)
        return m["valid_from"] <= d < m["valid_to"]
    return bool(history) or m["is_current"]


def bm25_search(query: str, k: int = 30, country=None, lang=None, as_of=None, history=False) -> list[dict]:
    import math
    ix = _bm25_index()
    scores: dict[int, float] = {}
    for term in set(tokenize(query)):
        post = ix["postings"].get(term)
        if not post:
            continue
        idf = math.log(1 + (ix["n"] - len(post) + 0.5) / (len(post) + 0.5))
        for i, tf in post:
            norm = tf + BM25_K1 * (1 - BM25_B + BM25_B * ix["len"][i] / ix["avg"])
            scores[i] = scores.get(i, 0.0) + idf * tf * (BM25_K1 + 1) / norm
    ranked = [i for i in sorted(scores, key=scores.get, reverse=True)
              if _allowed(ix["meta"][i], country, lang, as_of, history)][:k]
    return [{"id": ix["ids"][i], "text": ix["docs"][i], "bm25": scores[i], **ix["meta"][i]} for i in ranked]


def search_hybrid(query: str, k: int = 8, pool: int = 40, w_sparse: float = 1.0, **filters) -> list[dict]:
    """Dense + BM25 lists merged with reciprocal rank fusion, under the same metadata filters."""
    dense = search(query, k=pool, **filters)
    sparse = bm25_search(query, k=pool, **{f: filters.get(f) for f in ("country", "lang", "as_of", "history")})
    fused: dict[str, float] = {}
    by_id: dict[str, dict] = {}
    for weight, hits in ((1.0, dense), (w_sparse, sparse)):
        for rank, h in enumerate(hits, 1):
            fused[h["id"]] = fused.get(h["id"], 0.0) + weight / (RRF_K + rank)
            by_id.setdefault(h["id"], h)
    top = sorted(fused, key=fused.get, reverse=True)[:k]
    return [{**by_id[i], "rrf": fused[i]} for i in top]


def canon_section(ref: str) -> str | None:
    """'17c', '17 c §', '17 C' -> '17 c §' (the form stored in metadata)."""
    m = re.fullmatch(r"\s*(?:§\s*)?(\d+)\s*([a-zA-Z]?)\s*§?\s*", ref)
    return f"{m.group(1)} {m.group(2).lower()} §".replace("  ", " ") if m else None


def get_section(ref: str, lang: str = "fi", history: bool = False, as_of: str | None = None) -> list[dict]:
    """Exact lookup by section number (no similarity search), oldest version first."""
    sec = canon_section(ref)
    if not sec:
        return []
    conds: list[dict] = [{"section": sec}, {"lang": lang}]
    if as_of:
        conds += [{"valid_from": {"$lte": _ymd(as_of)}}, {"valid_to": {"$gt": _ymd(as_of)}}]
    elif not history:
        conds.append({"is_current": True})
    res = collection().get(where={"$and": conds}, include=["documents", "metadatas"])
    rows = [{"id": i, "text": d, **m} for i, d, m in zip(res["ids"], res["documents"], res["metadatas"], strict=True)]
    return sorted(rows, key=lambda r: (r["valid_from"], r["id"]))


if __name__ == "__main__":
    sync_index()
