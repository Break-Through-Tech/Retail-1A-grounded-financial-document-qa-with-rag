"""Tests for the Task #4 timing script. Fake LLM, made-up pages, no model, no network."""

from __future__ import annotations

import csv
import json

import pytest

from src import pipeline as P
from src import task4_latency as T


def test_percentile_uses_nearest_rank():
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert T.percentile(values, 0.9) == 9
    assert T.percentile(values, 0.5) == 5
    assert T.percentile([7], 0.9) == 7


def test_pick_sample_is_fixed_balanced_and_dev_only():
    rows = (
        [{"financebench_id": f"a{i}", "question_type": "A", "doc_name": "D1"} for i in range(8)]
        + [{"financebench_id": f"b{i}", "question_type": "B", "doc_name": "D1"} for i in range(8)]
        + [{"financebench_id": "test1", "question_type": "A", "doc_name": "D1"},   # not a dev id
           {"financebench_id": "a_nofile", "question_type": "A", "doc_name": "D9"}]  # filing missing
    )
    dev = {r["financebench_id"] for r in rows} - {"test1"}
    first = T.pick_sample(rows, dev, {"D1"}, per_type=3, seed=42)
    assert first == T.pick_sample(rows, dev, {"D1"}, per_type=3, seed=42)  # same every time
    assert len(first) == 6
    assert sum(i.startswith("a") for i in first) == 3 and sum(i.startswith("b") for i in first) == 3
    assert "test1" not in first and "a_nofile" not in first


def make_rows(device, setup, totals, qtype="A", abstained=False):
    rows = [{"device": device, "setup": setup, "rep": "0", "financebench_id": "w",
             "question_type": qtype, "total_s": "99", "search_s": "0.1", "model_s": "98.9",
             "prompt_tokens": "", "abstained": "False", "error": "", "index_build_s": "5"}]
    for rep, total in enumerate(totals, start=1):
        rows.append({"device": device, "setup": setup, "rep": str(rep), "financebench_id": "q1",
                     "question_type": qtype, "total_s": str(total), "search_s": "0.5",
                     "model_s": str(total - 0.5), "prompt_tokens": "4000",
                     "abstained": str(abstained), "error": "", "index_build_s": "5"})
    return rows


def test_summary_leaves_out_the_warm_up_question():
    text = T.summarize(make_rows("T4", "8B", [10, 12, 14]))
    assert "| T4 | 8B | 1 x 3 | 12.0 | 12.0 | 14.0 | 10.0-14.0 |" in text
    assert "99" in text.split("One-time costs")[1]   # the warm-up shows only under one-time costs
    assert "99" not in text.split("One-time costs")[0]


def test_run_writes_one_row_per_question_and_rep(tmp_path, monkeypatch):
    dev_rows = list(P.load_rows(P.DATASET))
    dev_ids = {l.strip() for l in P.DEV_IDS.read_text(encoding="utf-8").splitlines() if l.strip()}
    row = next(r for r in dev_rows if r["financebench_id"] in dev_ids)
    chunk = {"chunk_id": f"{row['doc_name']}_p1_0", "doc_name": row["doc_name"], "page_num": 1,
             "section": "", "text": "revenue net income total assets", "company": row["company"],
             "doc_type": row["doc_type"], "doc_period": row["doc_period"]}
    chunks = [chunk]
    monkeypatch.setattr(P, "load_chunks", lambda: (chunks, {c["chunk_id"]: c for c in chunks}))
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("# sample\n" + row["financebench_id"] + "\n", encoding="utf-8")
    out = tmp_path / "timing.csv"

    T.main(["run", "--setup", "fake", "--device-label", "test box", "--ids-file", str(ids_file),
            "--llm", "fake", "--retriever", "bm25", "--reps", "2", "--out", str(out)])

    with out.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["rep"] for r in rows] == ["0", "1", "2"]          # warm-up, then two repeats
    assert all(r["device"] == "test box" and r["setup"] == "fake" for r in rows)
    assert all(float(r["total_s"]) >= float(r["search_s"]) for r in rows)
    assert "fake" in T.summarize(rows)


def test_run_refuses_a_question_that_is_not_in_the_dev_set(tmp_path, monkeypatch):
    test_ids = [l.strip() for l in (P.ROOT / "data" / "splits" / "test_ids.txt")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
    monkeypatch.setattr(P, "load_chunks", lambda: ([], {}))
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text(test_ids[0] + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="never run here"):
        T.main(["run", "--setup", "x", "--ids-file", str(ids_file), "--llm", "fake",
                "--retriever", "bm25", "--out", str(tmp_path / "t.csv")])


def _one_question_setup(tmp_path, monkeypatch, n_questions=1):
    dev_rows = list(P.load_rows(P.DATASET))
    dev_ids = {l.strip() for l in P.DEV_IDS.read_text(encoding="utf-8").splitlines() if l.strip()}
    rows = [r for r in dev_rows if r["financebench_id"] in dev_ids][:n_questions]
    chunks = list({f"{r['doc_name']}_p1_0": {
        "chunk_id": f"{r['doc_name']}_p1_0", "doc_name": r["doc_name"], "page_num": 1,
        "section": "", "text": "revenue net income", "company": r["company"],
        "doc_type": r["doc_type"], "doc_period": r["doc_period"], "doc_link": ""} for r in rows}.values())
    monkeypatch.setattr(P, "load_chunks", lambda: (chunks, {c["chunk_id"]: c for c in chunks}))
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("\n".join(r["financebench_id"] for r in rows) + "\n", encoding="utf-8")
    return ids_file


def _failing(monkeypatch, fail_after=0):
    """Make answer_question report a failed model call (after `fail_after` good ones)."""
    real = P.answer_question
    calls = {"n": 0}

    def fake(*a, **k):
        calls["n"] += 1
        result = real(*a, **k)
        if calls["n"] > fail_after:
            result["error"] = "Failed to connect to Ollama"
        return result
    monkeypatch.setattr(P, "answer_question", fake)


def test_summary_leaves_failed_rows_out_of_every_average():
    rows = make_rows("T4", "8B", [10, 12, 14])
    bad = dict(rows[0], rep="4", total_s="20.0", error="Failed to connect to Ollama")
    text = T.summarize(rows + [bad])
    assert "| T4 | 8B | 1 x 3 | 12.0 | 12.0 | 14.0 | 10.0-14.0 |" in text   # same as without it
    assert "1 left out" in text


def test_run_stops_and_saves_nothing_when_the_warm_up_fails(tmp_path, monkeypatch):
    ids_file = _one_question_setup(tmp_path, monkeypatch)
    _failing(monkeypatch)
    out = tmp_path / "t.csv"
    with pytest.raises(SystemExit, match="warm-up question failed"):
        T.main(["run", "--setup", "x", "--ids-file", str(ids_file), "--llm", "fake",
                "--retriever", "bm25", "--out", str(out)])
    assert not out.exists()


def test_run_stops_after_three_failures_in_a_row(tmp_path, monkeypatch):
    ids_file = _one_question_setup(tmp_path, monkeypatch, n_questions=5)
    _failing(monkeypatch, fail_after=1)          # warm-up works, then the server "dies"
    out = tmp_path / "t.csv"
    with pytest.raises(SystemExit, match="3 questions in a row failed"):
        T.main(["run", "--setup", "x", "--ids-file", str(ids_file), "--llm", "fake",
                "--retriever", "bm25", "--reps", "1", "--out", str(out)])
    with out.open(newline="", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 3     # warm-up + 2 failed rows; the 3rd is not saved