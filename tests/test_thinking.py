"""Tests for the --think option and pilot runs from an ID list (--ids-file).

No model, no network: the Ollama client is replaced by a stand-in that records its calls.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import src.pipeline as pl
from src.pipeline import (
    MAX_REPLY_TOKENS,
    THINK_REPLY_TOKENS,
    OllamaLLM,
    answer_question,
    build_index,
    main,
)

ROOT = Path(__file__).resolve().parents[1]


class RecordingClient:
    """Answers every call with one fixed JSON reply and keeps the arguments it was given."""

    def __init__(self, thinking: str | None = None):
        self.calls = []
        self.thinking = thinking

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content='{"answer": "1"}', thinking=self.thinking)
        return SimpleNamespace(message=message, prompt_eval_count=100)


def test_thinking_is_off_by_default_and_the_reply_limit_is_unchanged():
    llm = OllamaLLM()
    llm.client = RecordingClient()
    llm.generate("system", "user")
    sent = llm.client.calls[0]
    assert sent["think"] is False
    assert sent["options"]["num_predict"] == MAX_REPLY_TOKENS
    assert llm.last_thinking_chars is None


def test_thinking_on_asks_for_reasoning_and_a_longer_reply():
    llm = OllamaLLM(num_ctx=16384, think=True)
    llm.client = RecordingClient(thinking="Operating income is on the income statement...")
    assert llm.generate("system", "user") == '{"answer": "1"}'  # the JSON, not the reasoning
    sent = llm.client.calls[0]
    assert sent["think"] is True
    assert sent["options"]["num_predict"] == THINK_REPLY_TOKENS
    assert sent["options"]["num_ctx"] == 16384
    assert llm.last_thinking_chars == len("Operating income is on the income statement...")


def chunk(page, text):
    return {"chunk_id": f"ACME_2022_10K_p{page}_0", "doc_name": "ACME_2022_10K", "page_num": page,
            "section": "", "text": text, "company": "Acme", "doc_type": "10k", "doc_period": 2022,
            "doc_link": "https://example.com/acme.pdf"}


def test_a_thinking_model_leaves_less_room_for_pages(monkeypatch):
    """The reasoning needs room in the window, so the pages' budget shrinks by the same amount."""
    chunks = [chunk(1, "Acme revenue was $900 million in FY2022.")]
    by_id = {c["chunk_id"]: c for c in chunks}
    budgets = []

    def spy(question, retrieved, max_tokens):
        budgets.append(max_tokens)
        return "system", "user", len(retrieved)

    monkeypatch.setattr(pl, "build_prompt", spy)

    class Plain:
        num_ctx, reply_tokens, last_calls = 16384, MAX_REPLY_TOKENS, 1

        def generate(self, system, user):
            return '{"answer": "1", "citations": [{"source": 1, "quote": "q"}]}'

    class Thinking(Plain):
        reply_tokens = THINK_REPLY_TOKENS

    for llm in (Plain(), Thinking()):
        answer_question("fb_1", "What was Acme's FY2022 revenue?", {}, build_index(chunks),
                        chunks, by_id, llm, k=1)
    assert budgets[0] - budgets[1] == THINK_REPLY_TOKENS - MAX_REPLY_TOKENS
    assert budgets[0] == 16384 - pl.RESERVED_TOKENS  # without thinking, exactly as before


def test_think_needs_ollama_and_a_big_enough_window(tmp_path):
    with pytest.raises(SystemExit):
        main(["--all-dev", "--think"])  # fake model
    with pytest.raises(SystemExit):
        main(["--all-dev", "--llm", "ollama", "--think"])  # 8,192-token window is too small


def test_ids_file_refuses_test_questions(tmp_path):
    test_id = (ROOT / "data" / "splits" / "test_ids.txt").read_text(encoding="utf-8").split()[0]
    ids = tmp_path / "pilot.txt"
    ids.write_text(f"# a pilot set\n{test_id}\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["--ids-file", str(ids)])


def test_ids_file_must_exist(tmp_path):
    with pytest.raises(SystemExit):
        main(["--ids-file", str(tmp_path / "missing.txt")])
