"""Tests for the demo app's engine (src/demo/engine.py, Issue #43).

Tiny made-up chunks, a word-counting stand-in for the embedding model and the
pipeline's fake LLM: no PDFs, no model download, no Ollama, no network.
"""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import src.demo.engine as E
import src.pipeline as P
from src.data.split import load_rows
from src.retrieval.queries import load_dev_queries


def make_chunk(doc: str, company: str, year: int, page: int, text: str) -> dict:
    return {
        "chunk_id": f"{doc}_p{page}_0",
        "doc_name": doc,
        "page_num": page,
        "section": "",
        "text": text,
        "company": company,
        "doc_type": "10k",
        "doc_period": year,
        "doc_link": f"https://example.com/{doc}.pdf",
    }


CHUNKS = [
    make_chunk("ACME_2022_10K", "Acme", 2022, 10, "Acme capital expenditure was $120 million in FY2022."),
    make_chunk("ACME_2022_10K", "Acme", 2022, 11, "Acme revenue was $900 million in FY2022."),
    make_chunk("ACME_2022_10K", "Acme", 2022, 12, "Consolidated balance sheets total current assets 500 400 300"),
    make_chunk("GLOBEX_2022_10K", "Globex", 2022, 5, "Globex capital expenditure was $75 million in FY2022."),
]
QUESTION = "What was Acme's FY2022 capital expenditure?"
DEV_IDS = {q.financebench_id for q in load_dev_queries(P.DATASET, P.DEV_IDS)}
ROWS = {r["financebench_id"]: r for r in load_rows(P.DATASET)}


class WordEncoder:
    """Deterministic stand-in for an embedding model: hashed word counts."""

    DIM = 64

    def __init__(self, tag: str = "word-encoder"):
        self.tag = tag
        self.document_calls = 0

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.DIM, dtype=np.float32)
        for word in text.lower().split():
            v[sum(map(ord, word.strip(".,$?'s"))) % self.DIM] += 1.0
        v[0] += 0.01  # never an all-zero row
        return v

    def encode_documents(self, texts):
        self.document_calls += 1
        return np.stack([self._vec(t) for t in texts])

    def encode_queries(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def describe(self):
        return {"encoder": self.tag, "dimension": self.DIM}


def write_chunks(path: Path, chunks: list[dict]) -> Path:
    path.write_text("".join(json.dumps(c) + "\n" for c in chunks), encoding="utf-8")
    return path


@pytest.fixture
def engine(tmp_path):
    chunks_path = write_chunks(tmp_path / "chunks.jsonl", CHUNKS)
    return E.load_engine(chunks_path, device="cpu", cache_dir=tmp_path / "cache", encoder=WordEncoder())


# ---------------------------------------------------------------- vector cache

def test_cache_round_trip(tmp_path):
    encoder = WordEncoder()
    r1, hit1 = E.load_or_build_dense(CHUNKS, encoder, tmp_path)
    r2, hit2 = E.load_or_build_dense(CHUNKS, encoder, tmp_path)
    assert (hit1, hit2) == (False, True)
    assert len(list(tmp_path.glob("*.npz"))) == 1
    assert encoder.document_calls == 1  # the second load encoded nothing
    assert r1.retrieve(QUESTION, 4) == r2.retrieve(QUESTION, 4)


def test_cache_misses_when_chunks_or_encoder_change(tmp_path):
    E.load_or_build_dense(CHUNKS, WordEncoder(), tmp_path)
    edited = [dict(CHUNKS[0], text="Acme capital expenditure was $121 million.")] + CHUNKS[1:]
    assert E.load_or_build_dense(edited, WordEncoder(), tmp_path)[1] is False
    assert E.load_or_build_dense(CHUNKS, WordEncoder(tag="another-model"), tmp_path)[1] is False


def test_corrupt_cache_file_is_rebuilt(tmp_path):
    E.load_or_build_dense(CHUNKS, WordEncoder(), tmp_path)
    (cache_file,) = tmp_path.glob("*.npz")
    cache_file.write_bytes(b"not a numpy file")
    retriever, hit = E.load_or_build_dense(CHUNKS, WordEncoder(), tmp_path)
    assert hit is False
    assert retriever.retrieve(QUESTION, 1)[0].chunk_id == "ACME_2022_10K_p10_0"


def test_load_engine_second_launch_uses_cache(tmp_path, engine):
    again = E.load_engine(tmp_path / "chunks.jsonl", device="cpu", cache_dir=tmp_path / "cache",
                          encoder=WordEncoder())
    assert engine.from_cache is False and again.from_cache is True
    assert set(again.by_id) == {c["chunk_id"] for c in CHUNKS}
    assert again.page_tags["ACME_2022_10K_p12_0"]  # statement page tagged for the boost


def test_pick_device_falls_back_to_cpu_without_torch(monkeypatch):
    assert E.pick_device() in {"mps", "cuda", "cpu"}
    monkeypatch.setitem(sys.modules, "torch", None)
    assert E.pick_device() == "cpu"


# ---------------------------------------------------------------- search scope

def test_search_scope_named_company_and_year():
    scope = E.search_scope(QUESTION, CHUNKS)
    assert scope.companies == ("Acme",)
    assert scope.years == (2022,)
    assert scope.filings == ("ACME_2022_10K",)
    assert scope.searched_everything is False


def test_search_scope_unknown_company_searches_everything():
    scope = E.search_scope("What was Initech's revenue?", CHUNKS)
    assert scope.companies == ()
    assert scope.searched_everything is True
    assert scope.filings == ("ACME_2022_10K", "GLOBEX_2022_10K")


def test_search_scope_year_only_searches_that_year():
    chunks = CHUNKS + [make_chunk("ACME_2021_10K", "Acme", 2021, 3, "Acme revenue was $800 million.")]
    scope = E.search_scope("What was Tesla's revenue in FY2022?", chunks)
    assert scope.companies == () and scope.years == (2022,)
    assert scope.filings == ("ACME_2022_10K", "GLOBEX_2022_10K")
    assert scope.searched_everything is False


def test_search_scope_company_and_year_with_no_filing_falls_back():
    scope = E.search_scope("What was Acme's revenue in FY2019?", CHUNKS)
    assert scope.companies == ("Acme",) and scope.years == (2019,)
    assert scope.searched_everything is True
    assert scope.filings == ("ACME_2022_10K", "GLOBEX_2022_10K")


def test_load_examples_without_an_index_offers_every_dev_question():
    examples = E.load_examples(None)
    assert {e.financebench_id for e in examples} == DEV_IDS


def test_indexed_filings_lists_each_filing_once():
    assert E.indexed_filings(CHUNKS) == [
        ("Acme", 2022, "ACME_2022_10K"), ("Globex", 2022, "GLOBEX_2022_10K")]


# ---------------------------------------------------------------- asking

def test_ask_uses_boost_and_returns_found(engine):
    result = E.ask(engine, QUESTION, P.FakeLLM())
    assert result.response["answer"].startswith("FAKE ANSWER")
    assert 1 <= len(result.found) <= E.K
    expected = P.retrieve(QUESTION, engine.index, engine.chunks, engine.by_id, E.K, engine.page_tags)
    assert result.found == expected


def test_ask_example_carries_id_and_meta(engine):
    example = E.Example("financebench_id_99999", QUESTION, "Acme", "metrics-generated", "Information extraction")
    response = E.ask(engine, QUESTION, P.FakeLLM(), example).response
    assert response["financebench_id"] == "financebench_id_99999"
    assert response["question_type"] == "metrics-generated"


def test_ask_typed_question_id(engine):
    assert E.ask(engine, QUESTION, P.FakeLLM()).response["financebench_id"] == "typed-question"


def test_ask_refuses_an_empty_question(engine):
    with pytest.raises(ValueError):
        E.ask(engine, "   ", P.FakeLLM())


# ---------------------------------------------------------------- display helpers

def test_pages_table_from_found_and_from_response(engine):
    result = E.ask(engine, QUESTION, P.FakeLLM())
    rows = E.pages_table(result.response, result.found)
    assert [r["rank"] for r in rows] == list(range(1, len(result.found) + 1))
    assert all(r["score"] is not None for r in rows)
    first_chunk = result.found[0][0]
    assert rows[0]["pdf_page"] == first_chunk["page_num"] + 1
    assert rows[0]["cited"] is True  # FakeLLM always cites source 1
    assert sum(r["cited"] for r in rows) == len(result.response["citations"])

    replay_rows = E.pages_table(result.response)
    assert all(r["rank"] is None for r in replay_rows)
    assert [r["cited"] for r in replay_rows][:1] == [True]
    assert all(r["score"] is None for r in replay_rows if not r["cited"])
    assert len(replay_rows) == len(result.found)


def test_pages_table_for_an_abstention():
    response = {"citations": [], "retrieved_but_unused": ["ACME_2022_10K p10", "ACME_2022_10K p11"]}
    rows = E.pages_table(response)
    assert [(r["filing"], r["pdf_page"], r["cited"]) for r in rows] == [
        ("ACME_2022_10K", 11, False), ("ACME_2022_10K", 12, False)]


def test_plain_escapes_markdown():
    # Streamlit reads "$...$" as math and "*" as italics; filings are full of both.
    assert E.plain("$1,577 and *net* sales_total") == "\\$1,577 and \\*net\\* sales\\_total"


def test_pdf_link():
    assert E.pdf_link("https://x/a.pdf", 0) == "https://x/a.pdf#page=1"


def test_make_llm_settings():
    off, on = E.make_llm(False), E.make_llm(True)
    assert (off.name, off.num_ctx, off.think) == ("qwen3:14b", 8192, False)
    assert (on.name, on.num_ctx, on.think) == ("qwen3:14b", 16384, True)


class FakeClient:
    def __init__(self, models=None, error=None, **_kwargs):
        self.models, self.error = models or [], error

    def list(self):
        if self.error:
            raise self.error
        from types import SimpleNamespace
        return SimpleNamespace(models=[SimpleNamespace(model=m) for m in self.models])


def test_ollama_status(monkeypatch):
    import ollama

    monkeypatch.setattr(ollama, "Client", lambda **kw: FakeClient(models=["qwen3:14b", "qwen3:8b"]))
    assert E.ollama_status()[0] is True
    monkeypatch.setattr(ollama, "Client", lambda **kw: FakeClient(models=["qwen3:8b"]))
    ok, message = E.ollama_status()
    assert ok is False and "ollama pull qwen3:14b" in message
    monkeypatch.setattr(ollama, "Client", lambda **kw: FakeClient(error=ConnectionError("refused")))
    ok, message = E.ollama_status()
    assert ok is False and "isn't running" in message


# ---------------------------------------------------------------- dev-only data

def test_load_examples_dev_only():
    dev_doc = ROWS[sorted(DEV_IDS)[0]]["doc_name"]
    chunks = [make_chunk(dev_doc, "Whoever", 2020, 0, "text")]
    examples = E.load_examples(chunks)
    assert examples
    assert all(e.financebench_id in DEV_IDS for e in examples)
    assert all(ROWS[e.financebench_id]["doc_name"] == dev_doc for e in examples)


def test_answer_key_refuses_non_dev():
    fid = sorted(DEV_IDS)[0]
    key = E.answer_key(fid)
    assert key["answer"] == ROWS[fid]["answer"]
    assert key["pages"] == sorted({e["evidence_page_num"] for e in ROWS[fid]["evidence"]})
    non_dev = sorted(set(ROWS) - DEV_IDS)[0]
    with pytest.raises(ValueError):
        E.answer_key(non_dev)


def test_load_replay_refuses_non_dev(tmp_path):
    non_dev = sorted(set(ROWS) - DEV_IDS)[0]
    run = tmp_path / "run.jsonl"
    run.write_text(json.dumps({"financebench_id": non_dev, "answer": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        E.load_replay(False, runs={False: run, True: run})


def test_load_replay_real_runs():
    off, on = E.load_replay(False), E.load_replay(True)
    assert len(off) == len(on) == 111
    assert set(off) <= DEV_IDS and set(on) <= DEV_IDS


def test_never_opens_test_ids(monkeypatch):
    real_open = builtins.open

    def guarded_open(file, *args, **kwargs):
        if "test_ids" in str(file):
            raise AssertionError("the frozen test ID file was opened")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (
        (_ for _ in ()).throw(AssertionError("test_ids read")) if "test_ids" in str(self)
        else guarded_open(self, encoding=k.get("encoding", "utf-8")).read()))
    dev_doc = ROWS[sorted(DEV_IDS)[0]]["doc_name"]
    assert E.load_examples([make_chunk(dev_doc, "X", 2020, 0, "t")])
    assert E.answer_key(sorted(DEV_IDS)[0])
    assert E.load_replay(False)
