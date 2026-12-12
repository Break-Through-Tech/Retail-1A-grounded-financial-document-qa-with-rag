"""Tests for the demo page (app.py, Issue #43), run headless with Streamlit's AppTest.

The engine is the tiny one from test_demo_engine.py, built over a real development
filing's name so the example list, answer key and replay are real. The model is the
pipeline's fake LLM and Ollama's status is faked: no model, no browser, no network.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.demo.engine as E
import src.pipeline as P
from tests.test_demo_engine import WordEncoder, make_chunk, write_chunks

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
FID = "financebench_id_00705"   # PepsiCo 8-K, a development question
DOC = "PEPSICO_2023_8K_dated-2023-05-30"
CHUNKS = [
    make_chunk(DOC, "PepsiCo", 2023, 0, "PepsiCo current report on Form 8-K dated May 30, 2023."),
    make_chunk(DOC, "PepsiCo", 2023, 1, "PepsiCo increased its unsecured five year revolving credit "
                                        "agreement by $400 million on May 26, 2023."),
    make_chunk(DOC, "PepsiCo", 2023, 2, "Exhibits and signatures."),
]


class ReplyLLM:
    """An LLM that always gives the same raw reply."""

    name, num_ctx = "fixed", P.NUM_CTX

    def __init__(self, raw: str):
        self.raw = raw

    def generate(self, system: str, user: str) -> str:
        return self.raw


@pytest.fixture
def app(tmp_path, monkeypatch):
    engine = E.load_engine(write_chunks(tmp_path / "chunks.jsonl", CHUNKS), device="cpu",
                           cache_dir=tmp_path / "cache", encoder=WordEncoder())
    calls = []
    llm = {"value": P.FakeLLM()}

    def make_llm(think, model=E.MODEL):
        calls.append(think)
        return llm["value"]

    monkeypatch.setattr(E, "load_engine", lambda *a, **k: engine)
    monkeypatch.setattr(E, "make_llm", make_llm)
    monkeypatch.setattr(E, "ollama_status", lambda *a, **k: (True, "qwen3:14b ready"))
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    at.calls, at.llm = calls, llm
    return at


def ask_example(at: AppTest) -> AppTest:
    at.selectbox(key="example").select(FID).run()
    return at.button(key="ask").click().run()


def text_of(elements) -> str:
    return "\n".join(str(e.value) for e in elements)


def test_live_example_answer(app):
    assert app.text_area(key="question").value == ""
    ask_example(app)
    assert not app.exception
    assert app.text_area(key="question").value.startswith("By how much did Pepsico")
    assert "FAKE ANSWER" in text_of(app.success)
    assert any("Raw JSON" in e.label for e in app.expander)
    assert any("Answer key" in e.label for e in app.expander)
    assert app.calls == [False]


def test_typed_unknown_company_warns(app):
    app.text_area(key="question").input("What was Initech's revenue?").run()
    app.button(key="ask").click().run()
    assert not app.exception
    assert "No company in the index matched" in text_of(app.warning)
    assert not any("Answer key" in e.label for e in app.expander)  # typed questions have no key


def test_empty_question(app):
    app.button(key="ask").click().run()
    assert not app.exception
    assert "Type a question or pick an example." in text_of(app.info)
    assert app.calls == []


def test_ollama_down(app, monkeypatch):
    message = "Answer model offline: open the Ollama app"
    monkeypatch.setattr(E, "ollama_status", lambda *a, **k: (False, message))
    app.run()
    assert ":red[●] Answer model offline" in text_of(app.sidebar.markdown)
    ask_example(app)
    assert not app.exception
    assert "Answer model offline" in text_of(app.main.error)
    assert app.calls == []


def test_abstained_reply(app):
    app.llm["value"] = ReplyLLM(json.dumps(
        {"citations": [], "calculation_steps": [], "answer": "", "abstained": True}))
    ask_example(app)
    assert not app.exception
    assert "Not enough evidence" in text_of(app.warning)
    assert not app.success


def test_invalid_json_reply(app):
    app.llm["value"] = ReplyLLM("not json")
    ask_example(app)
    assert not app.exception
    assert "not valid JSON" in text_of(app.error)


def test_replay_needs_example(app):
    app.radio(key="mode").set_value("Replay").run()
    app.button(key="ask").click().run()
    assert not app.exception
    assert "example questions" in text_of(app.info)
    assert app.calls == []


def test_replay_shows_saved_answer(app, monkeypatch):
    saved = {FID: {"financebench_id": FID, "answer": "Saved answer: up $400 million.", "abstained": False,
                   "calculation": {"shown": False, "steps": []}, "retrieved_but_unused": [f"{DOC} p0"],
                   "citations": [{"doc_name": DOC, "company": "PepsiCo", "doc_type": "8k", "doc_period": 2023,
                                  "evidence_page_num": 1, "evidence_text": "by $400 million",
                                  "doc_link": "https://example.com/p.pdf", "retrieval_score": 0.7,
                                  "rerank_score": None}],
                   "latency_ms": 43000, "model_calls": 1}}
    seen = []
    monkeypatch.setattr(E, "load_replay", lambda think, *a, **k: seen.append(think) or saved)
    app.radio(key="mode").set_value("Replay").run()
    ask_example(app)
    assert not app.exception
    assert "Saved answer: up \\$400 million." in text_of(app.success)
    assert app.calls == [] and seen == [False]


def test_think_toggle_builds_16k_llm(app):
    app.toggle(key="think").set_value(True).run()
    ask_example(app)
    assert not app.exception
    assert app.calls == [True]


def test_dollar_signs_are_escaped(app):
    app.llm["value"] = ReplyLLM(json.dumps({
        "citations": [{"source": 1, "quote": "by $400 million"}], "calculation_steps": [],
        "answer": "It rose by $400 million to $8 billion.", "abstained": False}))
    ask_example(app)
    assert "\\$400 million to \\$8 billion" in text_of(app.success)


def test_year_only_question_names_the_year_searched(app):
    app.text_area(key="question").input("What was Tesla's revenue in FY2023?").run()
    app.button(key="ask").click().run()
    warning = text_of(app.warning)
    assert "No company in the index matched" in warning
    assert "every 2023 filing" in warning
    assert "so every filing was searched" not in warning


def test_inputs_are_disabled_while_answering(app, monkeypatch):
    monkeypatch.setattr(st, "rerun", lambda *a, **k: None)  # freeze the page as it is mid-answer
    ask_example(app)
    assert app.button(key="ask").disabled
    assert app.text_area(key="question").disabled
    assert app.selectbox(key="example").disabled
    assert app.toggle(key="think").disabled
    assert app.radio(key="mode").disabled


def test_inputs_come_back_after_answering(app):
    ask_example(app)
    assert not app.exception
    assert "FAKE ANSWER" in text_of(app.success)
    assert not app.button(key="ask").disabled
    assert not app.text_area(key="question").disabled
    app.text_area(key="question").input("What was Acme's revenue in FY2022?").run()
    assert "FAKE ANSWER" not in text_of(app.success)  # a new question clears the old answer


def test_answer_without_a_confirmed_company_is_amber(app):
    app.text_area(key="question").input("What was the total revenue last year?").run()
    app.button(key="ask").click().run()
    assert not app.exception
    assert not app.success   # never the green "correct-looking" box
    warning = text_of(app.warning)
    assert "Unconfirmed company." in warning
    assert "FAKE ANSWER" in warning
    assert "PepsiCo" in warning   # says whose filing the answer came from


def test_editing_the_question_clears_the_example(app):
    app.selectbox(key="example").select(FID).run()
    assert app.selectbox(key="example").value == FID
    app.text_area(key="question").input("What was PepsiCo's revenue in FY2023?").run()
    assert not app.exception
    assert app.selectbox(key="example").value is None


def test_answer_runs_off_the_page_thread(app, monkeypatch):
    import threading

    threads = {}
    real_ask, real_scope = E.ask, E.search_scope

    def ask(*args, **kwargs):
        threads["ask"] = threading.get_ident()
        return real_ask(*args, **kwargs)

    def scope(*args, **kwargs):
        threads["page"] = threading.get_ident()
        return real_scope(*args, **kwargs)

    monkeypatch.setattr(E, "ask", ask)
    monkeypatch.setattr(E, "search_scope", scope)
    ask_example(app)
    assert not app.exception
    assert "FAKE ANSWER" in text_of(app.success)
    assert threads["ask"] != threads["page"]   # the page keeps running, so its timer can count


def test_an_error_while_answering_is_shown(app, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("the model server stopped")

    monkeypatch.setattr(E, "ask", boom)
    ask_example(app)
    assert not app.exception
    assert "the model server stopped" in text_of(app.main.error)
    assert not app.button(key="ask").disabled


def test_an_unexpected_error_after_answering_is_shown(app, monkeypatch):
    def broken_table(*args, **kwargs):
        raise KeyError("doc_name")

    monkeypatch.setattr(E, "pages_table", broken_table)
    ask_example(app)
    assert not app.exception
    assert "KeyError" in text_of(app.main.error)
    assert not app.button(key="ask").disabled


def test_citations_without_an_answer_are_not_shown_as_an_empty_answer(app):
    app.llm["value"] = ReplyLLM(json.dumps({
        "citations": [{"source": 1, "quote": "by $400 million"}], "calculation_steps": [],
        "answer": "", "abstained": False}))
    ask_example(app)
    assert not app.exception
    assert not app.success
    assert "cited pages but wrote no answer" in text_of(app.warning)


def test_replay_still_works_when_the_index_cannot_load(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("couldn't reach huggingface.co")

    saved = {FID: {"financebench_id": FID, "answer": "Saved answer 42", "abstained": False,
                   "calculation": {"shown": False, "steps": []}, "retrieved_but_unused": [],
                   "citations": [], "latency_ms": 1000, "model_calls": 1}}
    monkeypatch.setattr(E, "load_engine", broken)
    monkeypatch.setattr(E, "load_replay", lambda think, *a, **k: saved)
    monkeypatch.setattr(E, "ollama_status", lambda *a, **k: (True, "qwen3:14b ready"))
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    assert "couldn't reach huggingface.co" in text_of(at.error)
    assert at.radio(key="mode").value == "Replay"
    at.selectbox(key="example").select(FID).run()
    at.button(key="ask").click().run()
    assert not at.exception
    assert "Saved answer 42" in text_of(at.success)


def test_answer_key_says_whether_search_found_the_gold_page(app):
    ask_example(app)
    text = "\n".join(str(c.value) for c in app.caption)
    assert "Search found the gold page" in text or "Search didn't find the gold page" in text


def test_pages_table_has_no_none_scores_and_proper_doc_types(app, monkeypatch):
    saved = {FID: {"financebench_id": FID, "answer": "Saved.", "abstained": False,
                   "calculation": {"shown": False, "steps": []}, "retrieved_but_unused": [f"{DOC} p0"],
                   "citations": [{"doc_name": DOC, "company": "PepsiCo", "doc_type": "8k", "doc_period": 2023,
                                  "evidence_page_num": 1, "evidence_text": "q", "doc_link": "https://e.com/p.pdf",
                                  "retrieval_score": 0.7, "rerank_score": None}],
                   "latency_ms": 1000, "model_calls": 1}}
    monkeypatch.setattr(E, "load_replay", lambda think, *a, **k: saved)
    app.radio(key="mode").set_value("Replay").run()
    ask_example(app)
    table = app.dataframe[0].value
    assert "None" not in table.astype(str).to_string()
    assert "8-K" in "\n".join(str(m.value) for m in app.markdown)


def test_unknown_company_warning_points_to_the_company_list(app):
    app.text_area(key="question").input("What was Tesla's revenue in FY2023?").run()
    app.button(key="ask").click().run()
    assert "What can I ask about?" in text_of(app.warning)


def count_type(at: AppTest, kind: str) -> int:
    def walk(node):
        return sum((getattr(ch, "type", "") == kind) + walk(ch) for ch in getattr(node, "children", {}).values())
    return walk(at._tree)


def labels_in_order(at: AppTest) -> list[str]:
    out = []
    def walk(node):
        for ch in getattr(node, "children", {}).values():
            if getattr(ch, "label", None):
                out.append(ch.label)
            walk(ch)
    walk(at.main)
    return out


def test_new_copy_and_layout(app):
    assert app.title[0].value == "Grounded Financial Q&A"
    assert app.subheader[0].value == "Ask a question about a company's SEC filing."
    assert "29 companies" not in text_of(app.main.markdown)
    assert app.sidebar.header[0].value == "Settings"
    assert "Retail 1A team, Break Through Tech AI Studio, Fall 2026" in text_of(app.sidebar.caption)
    assert app.toggle(key="think").label == "Thinking mode"
    assert "Faster. Usually under a minute." in text_of(app.sidebar.caption)
    assert "M5" not in text_of(app.sidebar.caption) and "/111" not in text_of(app.sidebar.caption)
    order = labels_in_order(app)
    assert order.index("Your question") < order.index("Or try an example")


def test_status_lines(app):
    status = text_of(app.sidebar.markdown)
    assert ":green[●] Search index ready" in status
    assert ":green[●] qwen3:14b ready" in status   # the fixture's Ollama message, passed through


def test_no_answer_no_details(app):
    assert not app.exception
    assert not any(e.label in ("Run details", "Pages the search found") for e in app.expander)
    assert not app.chat_message


def test_answer_shows_as_a_chat_exchange(app):
    ask_example(app)
    assert not app.exception
    roles = [c.name for c in app.chat_message]
    assert roles == ["user", "assistant"]
    assert "By how much did Pepsico" in text_of(app.chat_message[0].markdown)
    assert "FAKE ANSWER" in text_of(app.chat_message[1].success)


def test_details_column_sections(app):
    ask_example(app)
    labels = [e.label for e in app.expander]
    for wanted in ("Pages the search found", "Run details", "Answer key", "Raw JSON"):
        assert any(wanted in label for label in labels), wanted
    assert count_type(app, "vega_lite_chart") == 1
    assert "8,192 tokens" in text_of(app.main.markdown)   # context window in Run details


def test_quotes_read_as_quotes(app):
    ask_example(app)
    quotes = [m.value for m in app.main.markdown if str(m.value).startswith("> ")]
    assert quotes and quotes[0].startswith("> “") and quotes[0].rstrip().endswith("”")
    assert "From the filing, PDF page" in text_of(app.main.caption)


def test_replay_details_have_no_none(app, monkeypatch):
    saved = E.load_replay(False)
    pick = {FID: dict(saved[FID])}
    monkeypatch.setattr(E, "load_replay", lambda think, *a, **k: pick)
    app.radio(key="mode").set_value("Replay").run()
    ask_example(app)
    assert not app.exception
    assert "Recorded" in text_of(app.main.markdown)
    assert "None" not in text_of(app.main.markdown)


def test_chat_avatars_fit_the_theme(app):
    ask_example(app)
    assert [c.avatar for c in app.chat_message] == [":material/person:", ":material/account_balance:"]


def test_pages_table_puts_short_columns_first(app):
    ask_example(app)
    assert list(app.dataframe[0].value.columns) == ["Rank", "PDF page", "Score", "Cited", "Filing"]


def test_chart_needs_at_least_two_scored_pages(app, monkeypatch):
    saved = E.load_replay(False)
    monkeypatch.setattr(E, "load_replay", lambda think, *a, **k: {FID: dict(saved[FID])})
    app.radio(key="mode").set_value("Replay").run()
    ask_example(app)
    assert count_type(app, "vega_lite_chart") == 0   # replay knows only the cited page's score


def test_run_details_are_labeled_lines(app):
    ask_example(app)
    assert "**Context window:** 8,192 tokens" in text_of(app.main.markdown)


def test_chart_shows_full_labels_with_room_for_the_bars(app):
    import json

    ask_example(app)
    chart = next(e for e in app.get("vega_lite_chart"))
    spec = json.loads(chart.proto.spec)
    assert spec["encoding"]["y"]["axis"]["labelLimit"] == 0
    assert spec["height"] >= 32 * 3 + 110   # three pages in the fixture


def test_config_privacy():
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["browser"]["gatherUsageStats"] is False
    assert config["server"]["showEmailPrompt"] is False   # first launch would stop at an "Email:" prompt
    assert config["server"]["address"] == "localhost"     # not reachable from the venue Wi-Fi
    assert config["logger"]["hideWelcomeMessage"] is True # no "Help agents write better apps" pop-up


def test_requirements_list_streamlit():
    assert "streamlit>=1.50,<2.0" in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
