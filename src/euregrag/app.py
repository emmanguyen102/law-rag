"""Demo UI: ask about Finnish migration law, get a cited answer with the statute text behind each citation.

    uv run streamlit run src/euregrag/app.py
"""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import streamlit as st
from openai import OpenAI

from euregrag.rag import chat, store
from euregrag.ui.citations import extract_citations, source_passage

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = [
    "On what grounds can a foreigner be deported from Finland?",
    "How has section 84 (processing times) changed since 2023?",
    "Millä edellytyksillä ulkomaalainen voidaan ottaa säilöön?",
    "Did the Aliens Act have screening rules at the external border on 1 January 2025?",
]

# Spending protection for the hosted demo (the owner's key pays). Set a monthly limit in the OpenAI dashboard too.
SESSION_LIMIT = int(os.environ.get("EUREGRAG_SESSION_LIMIT", 8))  # questions per browser session
DAILY_LIMIT = int(os.environ.get("EUREGRAG_DAILY_LIMIT", 150))  # questions per day across all visitors
DAILY_TOKENS = int(os.environ.get("EUREGRAG_DAILY_TOKENS", 1_500_000))  # model input+output tokens per day, all visitors
MAX_QUESTION_CHARS = 1000


@st.cache_resource
def daily_counter() -> dict:
    return {"day": date.today(), "n": 0, "tokens": 0}  # in memory: resets when the app restarts, so it is a soft cap


def secret(name: str) -> str | None:
    if name in os.environ:
        return os.environ[name]
    try:
        return st.secrets.get(name)
    except Exception:  # no secrets file locally
        return None


st.set_page_config(page_title="Finnish migration law Q&A", page_icon="⚖️", layout="wide")


def freshness() -> str:
    path = ROOT / "data" / "status.json"
    if not path.exists():
        path = ROOT / "deploy" / "status.json"
    if not path.exists():
        return "Data status unknown (run the update job)."
    s = json.loads(path.read_text())
    return (f"Latest law version: {s['latest_version']} (in force {s['latest_version_date']}). "
            f"Last checked: {s['checked_at'][:16].replace('T', ' ')} UTC. {s['versions_total']} versions stored.")


def show_sources(answer: str, key: str) -> None:
    cites = extract_citations(answer)
    if not cites:
        return
    st.markdown("**Sources** (statute text from the database, Finnish)")
    for c in cites[:8]:
        p = source_passage(c["section"], c["since"])
        label = f"{c['section']}, in force from {c['since']}" if c["since"] else f"{c['section']}, current text"
        with st.expander(label if p else f"{label} (not found in database)"):
            if not p:
                st.warning("This citation does not match any section in the database. Treat it with caution.")
                continue
            if p["repealed"]:
                st.info("This section was repealed in this version.")
            st.caption(f"{p['header']} | in force {p['since']} to {p['until']} | amendment {p['amendment']}")
            st.text(p["body"])


def show_turn(turn: dict, idx: int) -> None:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn["role"] == "assistant":
            show_sources(turn["content"], f"src{idx}")
            if turn.get("searches"):
                with st.expander(f"What I searched ({len(turn['searches'])})"):
                    for s in turn["searches"]:
                        st.code(f"{s['tool']}  {json.dumps(s['args'], ensure_ascii=False)}", language=None)


def main() -> None:
    st.title("⚖️ Finnish migration law Q&A")
    st.caption("Answers come only from Finland's Aliens Act (Ulkomaalaislaki 301/2004) as stored in the database, "
               "with citations you can open. Consolidated texts are not authoritative. Not legal advice.")
    with st.sidebar:
        st.subheader("Data")
        st.write(freshness())
        st.subheader("Options")
        if (ROOT / "data" / "chroma").exists():  # needs the local reranker model, so not offered on the hosted demo
            chat.RERANK = st.toggle("Rerank search results", value=chat.RERANK,
                                    help="A local cross-encoder re-orders results (about +1 s per search).")
        own_key = st.text_input("Use your own OpenAI key (optional)", type="password",
                                help="Removes the demo's question limit. Used only for your session, never stored.")
        st.subheader("Try")
        for q in EXAMPLES:
            if st.button(q, use_container_width=True):
                st.session_state.pending = q
        if st.button("Clear conversation"):
            st.session_state.turns, st.session_state.api = [], []
            st.rerun()

    st.session_state.setdefault("turns", [])
    st.session_state.setdefault("api", [])
    for i, t in enumerate(st.session_state.turns):
        show_turn(t, i)

    question = st.chat_input("Ask about Finnish migration law (English, Finnish or Swedish)") \
        or st.session_state.pop("pending", None)
    if not question:
        return
    if len(question) > MAX_QUESTION_CHARS:
        st.warning(f"Please keep questions under {MAX_QUESTION_CHARS} characters.")
        return
    user = {"role": "user", "content": question}
    st.session_state.turns.append(user)
    show_turn(user, len(st.session_state.turns))
    key = own_key or secret("OPENAI_API_KEY")
    if not key:
        st.error("OPENAI_API_KEY is not set. Add it to .env (see .env.example) and restart the app.")
        return
    if not own_key:
        used, counter = st.session_state.get("asked", 0), daily_counter()
        if counter["day"] != date.today():
            counter.update(day=date.today(), n=0, tokens=0)
        if used >= SESSION_LIMIT or counter["n"] >= DAILY_LIMIT or counter["tokens"] >= DAILY_TOKENS:
            st.warning("The demo's question limit is reached (it runs on the author's API budget). "
                       "Paste your own OpenAI key in the sidebar to continue, or come back tomorrow.")
            st.session_state.turns.pop()
            return
        st.session_state.asked, counter["n"] = used + 1, counter["n"] + 1
    store.api_key.set(key)  # this session's key also pays for its query embeddings (not a process-wide setting)
    client = OpenAI(api_key=key)
    trace: list[dict] = []
    st.session_state.api.append({"role": "user", "content": question})
    with st.chat_message("assistant"), st.spinner("Searching the law..."):
        usage: dict = {}
        answer = chat.ask(client, st.session_state.api, verbose=False, trace=trace, usage=usage)
    if not own_key:
        daily_counter()["tokens"] += usage.get("in", 0) + usage.get("out", 0)
    turn = {"role": "assistant", "content": answer,
            "searches": [{"tool": t["tool"], "args": t["args"]} for t in trace]}
    st.session_state.turns.append(turn)
    st.rerun()


main()
