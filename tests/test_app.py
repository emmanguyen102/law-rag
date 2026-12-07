"""Headless run of the Streamlit app with the LLM mocked: checks the page renders, answers show,
and every citation becomes a source panel (including a warning for a citation not in the database)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from euregrag.rag import chat

APP = str(Path(__file__).resolve().parents[1] / "src" / "euregrag" / "app.py")
FAKE = ("Deportation grounds are in [Ulkomaalaislaki 149 §, in force 2015-02-06 to present, amendment 90/2015]. "
        "Invented: [Ulkomaalaislaki 999 §, in force 2020-01-01 to present, amendment 1/2020].")


def fake_ask(client, messages, verbose=True, trace=None, usage=None):
    if trace is not None:
        trace.append({"tool": "get_section", "args": {"section": "149"}, "result": ""})
    messages.append({"role": "assistant", "content": FAKE})
    return FAKE


def test_app_renders_without_error(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "Finnish migration law Q&A" in at.title[0].value


@pytest.mark.needs_data
def test_question_shows_answer_and_sources(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(chat, "ask", fake_ask)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("On what grounds can a foreigner be deported?").run()
    assert not at.exception
    assert any("Deportation grounds" in m.value for m in at.markdown)
    labels = [e.label for e in at.expander]
    assert any(x.startswith("149 §") and "not found" not in x for x in labels)
    assert any(x.startswith("999 §") and "not found in database" in x for x in labels)
    assert any(x.startswith("What I searched") for x in labels)
