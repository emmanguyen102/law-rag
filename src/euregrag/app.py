"""Demo UI: ask about Finnish migration law, get a cited answer with the statute text behind each citation.

    uv run streamlit run src/euregrag/app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st
from openai import OpenAI

from euregrag.rag import chat
from euregrag.ui.citations import extract_citations, source_passage

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = [
    "On what grounds can a foreigner be deported from Finland?",
    "How has section 84 (processing times) changed since 2023?",
    "Millä edellytyksillä ulkomaalainen voidaan ottaa säilöön?",
    "Did the Aliens Act have screening rules at the external border on 1 January 2025?",
]

st.set_page_config(page_title="Finnish migration law Q&A", page_icon="⚖️", layout="wide")


def freshness() -> str:
    path = ROOT / "data" / "status.json"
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
    for i, c in enumerate(cites[:8]):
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
        chat.RERANK = st.toggle("Rerank search results", value=chat.RERANK,
                                help="A local cross-encoder re-orders results (about +1 s per search).")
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
    user = {"role": "user", "content": question}
    st.session_state.turns.append(user)
    show_turn(user, len(st.session_state.turns))
    try:
        client = OpenAI()
    except Exception:
        st.error("OPENAI_API_KEY is not set. Add it to .env (see .env.example) and restart the app.")
        return
    trace: list[dict] = []
    st.session_state.api.append({"role": "user", "content": question})
    with st.chat_message("assistant"), st.spinner("Searching the law..."):
        answer = chat.ask(client, st.session_state.api, verbose=False, trace=trace)
    turn = {"role": "assistant", "content": answer,
            "searches": [{"tool": t["tool"], "args": t["args"]} for t in trace]}
    st.session_state.turns.append(turn)
    st.rerun()


main()
