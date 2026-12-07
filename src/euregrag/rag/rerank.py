"""Cross-encoder reranking: re-score the candidates from vector search with a model that reads the query
and each passage together. Local and free per query; the cost is CPU time.

Multilingual model, because the passages are Finnish/Swedish and the questions may be English.
"""
from __future__ import annotations

import os

from fastembed.rerank.cross_encoder import TextCrossEncoder

MODEL = os.environ.get("EUREGRAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3-int8")
_model: TextCrossEncoder | None = None


def rerank(query: str, hits: list[dict], top_n: int | None = None) -> list[dict]:
    """Return `hits` sorted by cross-encoder relevance (adds a `rerank` score)."""
    global _model
    if not hits:
        return []
    if _model is None:
        _model = TextCrossEncoder(MODEL, cache_dir=os.environ.get("FASTEMBED_CACHE_PATH"))
    scores = list(_model.rerank(query, [h["text"] for h in hits], batch_size=8))
    ranked = sorted(zip(scores, hits, strict=True), key=lambda p: p[0], reverse=True)
    return [{**h, "rerank": float(s)} for s, h in ranked][:top_n]
