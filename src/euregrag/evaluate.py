"""Evaluation harness: score retrieval variants and chatbot answers on the Aliens Act question set.

    uv run python -m euregrag.evaluate retrieval [--retriever naive] [--include-draft]
    uv run python -m euregrag.evaluate answers   [--limit 6] [--lang en] [--types change,unanswerable]

Retrieval metrics need no LLM (gold section ids only). Answer metrics are deterministic checks on the
chatbot's tool trace and text: are citations backed by retrieved passages, are gold sections cited, are the
expected amendments mentioned, does it refuse out-of-scope questions. An LLM judge is not used yet.
New retrieval techniques are added to RETRIEVERS and compared on the same questions.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from .rag import store

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / "eval" / "fi_migration_questions.jsonl"
RESULTS = ROOT / "eval" / "results"
K_POOL = 30
# Assumed gpt-4o list prices in USD per token (check OpenAI's pricing page; override via env if they differ).
# USD is treated as EUR, which slightly overestimates cost: the cap errs on the safe side.
PRICE_IN = float(__import__("os").environ.get("EUREGRAG_PRICE_IN", 2.5e-6))
PRICE_OUT = float(__import__("os").environ.get("EUREGRAG_PRICE_OUT", 10e-6))


def load_questions(include_draft: bool = False) -> list[dict]:
    qs = [json.loads(line) for line in QUESTIONS.open()]
    return [q for q in qs if include_draft or q["status"] == "reviewed"]


# ---------------------------------------------------------------- retrievers

def _filters(q: dict) -> dict:
    kw: dict = {"k": K_POOL, "country": "FI"}
    if q["type"] == "point_in_time":
        kw["as_of"] = q["as_of"]
    elif q["type"] == "change":
        kw["history"] = True
    return kw


def _uids(hits: list[dict]) -> list[str]:
    out: list[str] = []
    for h in hits:
        if h["uid"] not in out:
            out.append(h["uid"])
    return out


def naive(q: dict) -> list[str]:
    """Plain dense vector search, with the date filter the question calls for. Returns ranked unique uids."""
    return _uids(store.search(q["question"], **_filters(q)))


def bm25(q: dict) -> list[str]:
    """Keyword search only (for comparison)."""
    kw = _filters(q)
    return _uids(store.bm25_search(q["question"], **kw))


def hybrid(q: dict) -> list[str]:
    """Dense + BM25 fused with reciprocal rank fusion."""
    return _uids(store.search_hybrid(q["question"], **_filters(q)))


def rewrite(q: dict) -> list[str]:
    """Dense search with the question rewritten into Finnish legal vocabulary (query rewriting)."""
    from .rag import rewrite as rw
    return _uids(store.search(rw.rewrite(q["question"]), **_filters(q)))


def rewrite_plus_original(q: dict) -> list[str]:
    """Dense search on the original question and the rewritten query joined together."""
    from .rag import rewrite as rw
    return _uids(store.search(f"{q['question']} {rw.rewrite(q['question'])}", **_filters(q)))


def adaptive(q: dict) -> list[str]:
    """Rewrite only when the question is not in a corpus language (Finnish or Swedish)."""
    return rewrite_plus_original(q) if q["lang"] == "en" else naive(q)


def rerank(q: dict) -> list[str]:
    """Dense search for K_POOL candidates, then a multilingual cross-encoder re-orders them."""
    from .rag import rerank as rr
    return _uids(rr.rerank(q["question"], store.search(q["question"], **_filters(q))))


def rerank_pool10(q: dict) -> list[str]:
    """Same as rerank, but only the top 10 dense candidates are re-scored (faster)."""
    from .rag import rerank as rr
    kw = _filters(q) | {"k": 10}
    return _uids(rr.rerank(q["question"], store.search(q["question"], **kw)))


RETRIEVERS = {"naive": naive, "bm25": bm25, "hybrid": hybrid, "rewrite": rewrite,
              "rewrite+orig": rewrite_plus_original, "adaptive": adaptive, "rerank": rerank,
              "rerank10": rerank_pool10}


# ---------------------------------------------------------------- retrieval metrics

def score_retrieval(ranked: list[str], gold: list[str]) -> dict:
    ranks = sorted(ranked.index(g) + 1 for g in gold if g in ranked)
    first = ranks[0] if ranks else None
    dcg = sum(1 / math.log2(r + 1) for r in ranks if r <= 10)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), 10)))
    return {
        "hit@1": bool(first and first <= 1), "hit@3": bool(first and first <= 3),
        "hit@5": bool(first and first <= 5), "hit@10": bool(first and first <= 10),
        "mrr": 1 / first if first else 0.0,
        "recall@10": sum(r <= 10 for r in ranks) / len(gold),
        "ndcg@10": dcg / idcg,
    }


def aggregate(rows: list[dict], key) -> dict:
    groups: dict = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r["scores"])
    return {g: {"n": len(v), **{m: round(sum(float(s[m]) for s in v) / len(v), 3) for m in v[0]}}
            for g, v in sorted(groups.items())}


def run_retrieval(name: str, include_draft: bool, tag: str = "") -> dict:
    retriever = RETRIEVERS[name]
    rows = []
    for q in load_questions(include_draft):
        if q["type"] == "unanswerable":
            continue
        rows.append({"id": q["id"], "lang": q["lang"], "type": q["type"],
                     "scores": score_retrieval(retriever(q), q["gold"])})
    report = {"retriever": name, "n": len(rows), "include_draft": include_draft,
              "overall": aggregate(rows, lambda r: "all")["all"],
              "by_lang": aggregate(rows, lambda r: r["lang"]),
              "by_type": aggregate(rows, lambda r: r["type"]),
              "per_question": rows}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"retrieval_{name}{tag}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    return report


def print_table(title: str, groups: dict) -> None:
    cols = ["n", "hit@1", "hit@5", "hit@10", "mrr", "recall@10", "ndcg@10"]
    print(f"\n{title}\n  {'':14}" + "".join(f"{c:>10}" for c in cols))
    for g, m in groups.items():
        print(f"  {g:14}" + "".join(f"{m[c]:>10}" for c in cols))


# ---------------------------------------------------------------- answer checks

CITATION = re.compile(r"\[[^\]]*?§[^\]]*\]")
SECTION = re.compile(r"(?<![\d/.])(\d{1,3})\s?([a-z])?\s?§")
RANGE_END = re.compile(r"\bto\s+\d{4}-\d{2}-\d{2}")
HEADER = re.compile(r"^\[(\d{1,3})\s?([a-z])?\s?§", re.M)


def _norm(num: str, letter: str | None) -> str:
    return f"{num}{(letter or '').lower()}"


def cited_sections(answer: str) -> set[str]:
    out: set[str] = set()
    for block in CITATION.findall(answer):
        out |= {_norm(n, letter) for n, letter in SECTION.findall(block)}
    return out


def retrieved_sections(trace: list[dict]) -> set[str]:
    return {_norm(n, letter) for t in trace for n, letter in HEADER.findall(t["result"])}


def gold_sections(q: dict) -> set[str]:
    return {g.rsplit(":", 1)[1] for g in q["gold"]}


def amendment_tokens(date: str, versions: dict[str, set[str]]) -> set[str]:
    """Ways an answer can mention one change: the ISO date, d.m.yyyy, or the amending statute (N/YYYY)."""
    y, m, d = date.split("-")
    toks = {date, f"{int(d)}.{int(m)}.{y}"}
    for v in versions.get(date, set()):
        toks |= {f"{int(v[4:])}/{v[:4]}", f"{v[:4]}/{int(v[4:])}"}
    return toks


def version_index() -> dict[str, set[str]]:
    idx: dict[str, set[str]] = defaultdict(set)
    for line in (ROOT / "data/finlex/aliens_act/sections_fi.jsonl").open():
        r = json.loads(line)
        idx[r["valid_from"]].add(r["version"])
    return idx


def check_answer(q: dict, answer: str, trace: list[dict], versions: dict) -> dict:
    cited, retrieved, gold = cited_sections(answer), retrieved_sections(trace), gold_sections(q)
    res: dict = {"cited": sorted(cited), "n_tool_calls": len(trace)}
    if q["type"] == "unanswerable":
        res["refused"] = not cited  # heuristic: a correct refusal cites no section. Read the answers too.
        return res
    res["citations_backed"] = (len(cited & retrieved) / len(cited)) if cited else 0.0
    res["gold_cited"] = len(cited & gold) / len(gold)
    if q["type"] == "change":
        dates = q["expected_change_dates"]
        text = RANGE_END.sub("", answer)  # a date that only closes a validity range is not a described change
        hit = [d for d in dates if any(t in text for t in amendment_tokens(d, versions))]
        res["change_recall"] = len(hit) / len(dates)
        res["missed_dates"] = [d for d in dates if d not in hit]
    return res


def run_answers(limit: int | None, lang: str | None, types: set[str] | None, include_draft: bool,
                budget: float, tag: str = "latest", qids: set[str] | None = None) -> dict:
    from openai import OpenAI

    from .rag import chat

    client, versions = OpenAI(), version_index()
    qs = [q for q in load_questions(include_draft)
          if (not lang or q["lang"] == lang) and (not types or q["type"] in types)
          and (not qids or q["qid"] in qids)]
    qs = qs[:limit] if limit else qs
    rows, spent, tokens = [], 0.0, {"in": 0, "out": 0}
    for q in qs:
        if spent >= budget:
            print(f"STOP: estimated spend {spent:.3f} reached the budget {budget}; {len(rows)}/{len(qs)} done")
            break
        trace: list[dict] = []
        usage: dict = {}
        answer = chat.ask(client, [{"role": "user", "content": q["question"]}], verbose=False, trace=trace,
                          usage=usage)
        cost = usage.get("in", 0) * PRICE_IN + usage.get("out", 0) * PRICE_OUT
        spent += cost
        tokens["in"] += usage.get("in", 0)
        tokens["out"] += usage.get("out", 0)
        rows.append({"id": q["id"], "lang": q["lang"], "type": q["type"], "question": q["question"],
                     "answer": answer, "checks": check_answer(q, answer, trace, versions),
                     "searches": [{"tool": t["tool"], "args": t["args"]} for t in trace],
                     "tokens": usage, "est_cost": round(cost, 4)})
        print(q["id"], f"~{cost:.3f} (total ~{spent:.3f})", {k: v for k, v in rows[-1]["checks"].items() if k != "cited"})
    summary = {}
    for metric in ("citations_backed", "gold_cited", "change_recall", "refused"):
        vals = [float(r["checks"][metric]) for r in rows if metric in r["checks"]]
        if vals:
            summary[metric] = {"n": len(vals), "mean": round(sum(vals) / len(vals), 3)}
    report = {"model": chat.MODEL, "n": len(rows), "tokens": tokens, "est_cost": round(spent, 4),
              "summary": summary, "rows": rows}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"answers_{tag}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("retrieval")
    r.add_argument("--retriever", default="naive", choices=RETRIEVERS)
    r.add_argument("--include-draft", action="store_true")
    r.add_argument("--tag", default="", help="suffix for the results file, e.g. _openai")
    a = sub.add_parser("answers")
    a.add_argument("--limit", type=int)
    a.add_argument("--lang")
    a.add_argument("--types", help="comma separated, e.g. change,unanswerable")
    a.add_argument("--include-draft", action="store_true")
    a.add_argument("--qids", help="comma separated base question ids, e.g. q22,q23")
    a.add_argument("--tag", default="latest", help="results are written to eval/results/answers_<tag>.json")
    a.add_argument("--budget", type=float, default=0.25, help="stop when estimated spend (EUR/USD) reaches this")
    args = ap.parse_args()
    if args.cmd == "retrieval":
        rep = run_retrieval(args.retriever, args.include_draft, args.tag)
        print(f"retriever={rep['retriever']}  questions={rep['n']}  draft included={rep['include_draft']}")
        print_table("overall", {"all": rep["overall"]})
        print_table("by question language", rep["by_lang"])
        print_table("by type", rep["by_type"])
    else:
        rep = run_answers(args.limit, args.lang, set(args.types.split(",")) if args.types else None, args.include_draft,
                          args.budget, args.tag,
                          set(args.qids.split(",")) if args.qids else None)
        print(json.dumps(rep["summary"], indent=1))
        print(f"tokens in/out: {rep['tokens']}  estimated cost: {rep['est_cost']}")


if __name__ == "__main__":
    main()
