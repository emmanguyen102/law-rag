"""Chatbot over the law database. The model calls `search_law` against the vector store and
may only answer from what comes back.

    uv run python -m euregrag.rag.chat                       # interactive
    uv run python -m euregrag.rag.chat "your question"       # single question
Needs OPENAI_API_KEY (set it in .env). Override the model with EUREGRAG_CHAT_MODEL.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from . import store

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env")  # OPENAI_API_KEY lives in .env (git-ignored)
MODEL = os.environ.get("EUREGRAG_CHAT_MODEL", "gpt-4o")
MAX_TURNS = 6
ENFORCE_CITATIONS = os.environ.get("EUREGRAG_ENFORCE_CITATIONS", "1") == "1"  # one retry if an answer lacks citations
CITATION = re.compile(r"\[[^\]]*§[^\]]*\]")
NUDGE = ("Your answer has no citations. If you answered from the passages you retrieved, rewrite it now with every "
         "claim cited in the form [Ulkomaalaislaki 17 c §, in force 2023-02-16 to 2024-05-03, amendment 216/2023], "
         "using only those passages. If you could not answer from the passages, reply again with the same answer.")
VERSION_DIFF = os.environ.get("EUREGRAG_VERSION_DIFF", "1") == "1"  # history as explicit removed/added lines (0 = raw)
TEMPERATURE = float(os.environ["EUREGRAG_TEMPERATURE"]) if "EUREGRAG_TEMPERATURE" in os.environ else None
RERANK = os.environ.get("EUREGRAG_RERANK") == "1"  # set to 1 to enable reranking in the chatbot
RERANK_POOL = 10  # candidates re-scored; 10 gave most of the gain at a third of the latency of 30

TOOLS = [{"type": "function", "function": {
    "name": "search_law",
    "description": (
        "Search the legal database (currently Finland's Aliens Act / Ulkomaalaislaki 301/2004, in Finnish "
        "and Swedish). Returns passages with their section, validity dates and amending statute. "
        "Default returns only text in force today. Use as_of for the law on a past date, and "
        "history=true to compare how a topic changed over time (trend questions): then search the "
        "same topic more than once, e.g. with different as_of dates, and compare the passages."),
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string", "description": "What to look for. Finnish or Swedish legal terms work best."},
        "as_of": {"type": "string", "description": "YYYY-MM-DD: text in force on this date."},
        "history": {"type": "boolean", "description": "Search all versions, including superseded ones."},
        "lang": {"type": "string", "enum": ["fi", "sv"], "description": "Restrict to one language."},
        "k": {"type": "integer", "description": "Number of passages (default 8, max 15)."},
    }, "required": ["query"]},
}}]


TOOLS.append({"type": "function", "function": {
    "name": "get_section",
    "description": (
        "Fetch a section of the Aliens Act by its number, e.g. '17 c' or '149'. Exact lookup, not similarity "
        "search: use it whenever the user names a section. history=true returns every version of the "
        "section in date order, which is the right tool for 'how did this section change' questions."),
    "parameters": {"type": "object", "properties": {
        "section": {"type": "string", "description": "Section number such as '17 c' or '149'."},
        "history": {"type": "boolean", "description": "Return all versions, oldest first."},
        "as_of": {"type": "string", "description": "YYYY-MM-DD: version in force on this date."},
        "lang": {"type": "string", "enum": ["fi", "sv"], "description": "Default fi."},
    }, "required": ["section"]},
}})


def system_prompt() -> str:
    status = ROOT / "data" / "status.json"
    if not status.exists():
        status = ROOT / "deploy" / "status.json"
    fresh = json.loads(status.read_text()) if status.exists() else {}
    return f"""You answer questions about migration law using ONLY passages returned by the search_law tool.

Rules:
- Always search before answering a legal question. Search again with different terms if the first results do not cover it.
- Use only what the passages say. If they do not contain the answer, say you could not find it in the database. Never fill gaps from memory.
- Cite every claim: section, and for changes over time the validity dates, e.g. [Ulkomaalaislaki 17 c §, in force 2023-02-16 onward, amended by 2023/216].
- Passages marked repealed (kumottu/upphävd) are no longer law; say so.
- Trend questions: retrieve the relevant section at different dates, then describe what the text changed (added, removed, tightened, loosened conditions). Describe changes factually; do not make political judgments.
- Cover only the jurisdictions in the database. If asked about another country (e.g. Sweden), say it is not in the database yet.
- Reply in the language of the user's question (an English question gets an English answer), quoting key legal terms in the original Finnish or Swedish.
- When the user names a section (e.g. "17 c §"), use get_section, not search_law. For topic questions use search_law with topical Finnish or Swedish legal words, never with bare section numbers.
- You provide information from consolidated texts, which are not authoritative, and this is not legal advice.

Database freshness: latest law version {fresh.get('latest_version', 'unknown')} dated {fresh.get('latest_version_date', 'unknown')}, last checked {fresh.get('checked_at', 'unknown')}. If the user asks about something newer, say it may not be included."""


def run_tool(name: str, inp: dict) -> str:
    if name == "get_section":
        hits = store.get_section(inp["section"], lang=inp.get("lang", "fi"),
                                 history=bool(inp.get("history")), as_of=inp.get("as_of"))
        if not hits:
            return f"No section '{inp['section']}' found (check the number; sections look like '17 c' or '149')."
        if VERSION_DIFF and inp.get("history"):
            from . import diff
            return diff.format_history(hits, store.OPEN_END)
    else:
        k = min(int(inp.get("k", 8)), 15)
        hits = store.search(inp["query"], k=max(k, RERANK_POOL) if RERANK else k, country="FI",
                            lang=inp.get("lang"), as_of=inp.get("as_of"), history=bool(inp.get("history")))
        if RERANK and hits:  # opt-in: a cross-encoder re-orders the candidates (about +1 s per search on CPU)
            from . import rerank
            hits = rerank.rerank(inp["query"], hits, top_n=k)
        if not hits:
            return "No passages found."
    out = []
    for h in hits:
        vt = "present" if h["valid_to"] == store.OPEN_END else _iso(h["valid_to"])
        flag = " [REPEALED]" if h["repealed"] else ""
        out.append(f"[{h['section']} {h['title']} | lang={h['lang']} | in force {_iso(h['valid_from'])} to {vt} | "
                   f"text introduced by amendment {_statute(h['version'])} | id={h['id']}]{flag}\n{h['text']}")
    return "\n\n".join(out)


def _iso(ymd: int) -> str:
    s = str(ymd)
    return f"{s[:4]}-{s[4:6]}-{s[6:]}"


def _statute(version: str) -> str:
    """Finlex version id '20240225' -> statute '225/2024'."""
    return f"{int(version[4:])}/{version[:4]}"


def ask(client: OpenAI, messages: list[dict], verbose: bool = True, trace: list | None = None,
        usage: dict | None = None) -> str:
    """Run the tool loop. If `trace` is a list, every tool call and its result is appended to it."""
    searched = nudged = False
    for _ in range(MAX_TURNS):
        resp = client.chat.completions.create(
            model=MODEL, tools=TOOLS, **({"temperature": TEMPERATURE} if TEMPERATURE is not None else {}),
            messages=[{"role": "system", "content": system_prompt()}, *messages])
        if usage is not None and resp.usage:  # token accounting for cost control
            usage["in"] = usage.get("in", 0) + resp.usage.prompt_tokens
            usage["out"] = usage.get("out", 0) + resp.usage.completion_tokens
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            text = msg.content or ""
            if ENFORCE_CITATIONS and searched and not nudged and not CITATION.search(text):
                nudged = True  # safeguard: one reminder, no new search
                if usage is not None:
                    usage["retries"] = usage.get("retries", 0) + 1
                messages.append({"role": "user", "content": NUDGE})
                continue
            return text
        searched = True
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            if verbose:
                print(f"  [search] {json.dumps(args, ensure_ascii=False)}", file=sys.stderr)
            result = run_tool(call.function.name, args)
            if trace is not None:
                trace.append({"tool": call.function.name, "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "I could not finish searching within the step limit; please narrow the question."


def main() -> None:
    client = OpenAI()
    messages: list[dict] = []
    if len(sys.argv) > 1:
        messages.append({"role": "user", "content": " ".join(sys.argv[1:])})
        print(ask(client, messages))
        return
    print("Migration law chatbot (Finland, Aliens Act). Ctrl-D to quit.")
    while True:
        try:
            q = input("\n> ").strip()
        except EOFError:
            break
        if q:
            messages.append({"role": "user", "content": q})
            print("\n" + ask(client, messages))


if __name__ == "__main__":
    main()
