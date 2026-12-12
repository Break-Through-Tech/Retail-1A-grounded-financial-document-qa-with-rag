"""Tests for table-aware ingestion (src/ingest). They build a small fake 10-K,
so no real filings or network access are needed."""

import json

import pytest

from src.ingest.chunk_cards import chunk_document, split_table, word_windows
from src.ingest.extract import extract_pdf, merge_stray_cells, parse_doc_name, split_numeric_line
from src.ingest.run import run
from src.ingest.sample_pdf import build

BASE_FIELDS = {"chunk_id", "doc_name", "page_num", "section", "text",
               "company", "doc_type", "doc_period", "doc_link"}


@pytest.fixture(scope="module")
def sample_pdf(tmp_path_factory):
    return build(tmp_path_factory.mktemp("pdfs") / "SAMPLECO_2023_10K.pdf")


@pytest.fixture(scope="module")
def doc(sample_pdf):
    return extract_pdf(sample_pdf, use_ocr=False)


def test_doc_name_parsing():
    assert parse_doc_name("3M_2018_10K")["company"] == "3M"
    assert parse_doc_name("BESTBUY_2024Q2_10Q")["doc_period"] == 2024
    assert parse_doc_name("AMCOR_2023Q4_EARNINGS")["doc_type"] == "Earnings"
    assert parse_doc_name("PEPSICO_2023_8K_dated-2023-05-30")["doc_type"] == "8k"


def test_stray_symbols_rejoin_their_numbers():
    assert merge_stray_cells(["$", "1,250", "(", "415", ")", "12", "%"]) == ["$1,250", "(415)", "12%"]
    assert split_numeric_line("Net income $ 1,250 $ 1,100") == ["Net income", "$1,250", "$1,100"]
    assert split_numeric_line("Revenue grew 5% in 2023.") is None


def test_headers_footers_and_page_numbers_removed(doc):
    body = "\n".join(p["text"] for p in doc["pages"])
    assert "SampleCo Inc. Annual Report 2023" not in body
    assert "See accompanying notes." not in body
    assert all(line.strip() not in {"1", "2", "3"} for line in body.splitlines())


def test_hyphenated_word_rejoined(doc):
    assert "The company sells" in doc["pages"][0]["text"]


def test_unruled_table_found_and_not_duplicated(doc):
    page = doc["pages"][1]
    rows = page["tables"][0]["rows"]
    assert ["Purchases of property, plant and equipment", "(415)", "(390)", "(372)"] in rows
    assert "(415)" not in page["text"]


def test_ruled_table_found(doc):
    rows = doc["pages"][2]["tables"][0]["rows"]
    assert rows[0] == ["Segment", "2023", "2022"]
    assert ["Total", "6,985", "6,620"] in rows


def test_no_flags_on_clean_sample(doc):
    assert all(p["flags"] == [] for p in doc["pages"])


def test_chunks_keep_metadata_units_and_page(doc):
    cards = chunk_document(doc)
    assert all(BASE_FIELDS <= set(c) for c in cards)
    tables = [c for c in cards if c["content_type"] == "table"]
    assert {c["page_num"] for c in tables} == {1, 2}
    assert all(c["units"] == "millions" for c in tables)
    cash = next(c for c in tables if c["page_num"] == 1)
    assert cash["section"].startswith("Consolidated Statements of Cash Flows")
    assert cash["embed_text"].startswith("SAMPLECO | 10k | 2023 |")
    assert len({c["chunk_id"] for c in cards}) == len(cards)


def test_windows_overlap_and_tables_repeat_header():
    windows = word_windows([str(i) for i in range(600)], 250, 40)
    assert [w[0] for w in windows] == ["0", "210", "420"]
    assert windows[-1][-1] == "599"
    rows = [["Item", "2023"]] + [[f"line {i}", str(i)] for i in range(200)]
    pieces = split_table(rows, max_words=50)
    assert len(pieces) > 1
    assert all(p[0] == ["Item", "2023"] for p in pieces)
    assert sum(len(p) - 1 for p in pieces) == 200


def test_run_is_deterministic_and_skips_test_filings(sample_pdf, tmp_path):
    # A tiny dataset: one dev filing (the sample) and one frozen-test filing.
    pdf_dir = sample_pdf.parent
    build(pdf_dir / "TESTCO_2022_10K.pdf")
    dataset = tmp_path / "data.jsonl"
    rows = [
        {"financebench_id": "dev_1", "doc_name": "SAMPLECO_2023_10K", "company": "SampleCo",
         "doc_type": "10k", "doc_period": 2023, "doc_link": "https://example.com/s.pdf"},
        {"financebench_id": "test_1", "doc_name": "TESTCO_2022_10K", "company": "TestCo",
         "doc_type": "10k", "doc_period": 2022, "doc_link": ""},
    ]
    dataset.write_text("".join(json.dumps(r) + "\n" for r in rows))
    dev_ids = tmp_path / "dev_ids.txt"
    dev_ids.write_text("dev_1\n")

    outputs = []
    for name in ("a", "b"):
        out = tmp_path / name
        report = run(pdf_dir, out, use_ocr=False, dataset=dataset, dev_ids=dev_ids)
        outputs.append((out / "chunks_cards.jsonl").read_bytes() + (out / "report.json").read_bytes())

    assert outputs[0] == outputs[1]
    assert report["filings_skipped_frozen_test"] == ["TESTCO_2022_10K"]
    assert [f["doc_name"] for f in report["filings"]] == ["SAMPLECO_2023_10K"]
    first = json.loads((tmp_path / "a" / "chunks_cards.jsonl").read_text().splitlines()[0])
    assert first["company"] == "SampleCo"

def test_parallel_run_matches_serial(sample_pdf, tmp_path):
    pdf_dir = tmp_path / "pdfs"
    for name in ("SAMPLECO_2023_10K", "OTHERCO_2022_10K"):
        build(pdf_dir / f"{name}.pdf")
    dataset = tmp_path / "data.jsonl"
    dataset.write_text("")
    dev_ids = tmp_path / "dev_ids.txt"
    dev_ids.write_text("")

    outputs = []
    for name, workers in (("serial", 1), ("parallel", 2)):
        out = tmp_path / name
        run(pdf_dir, out, use_ocr=False, dataset=dataset, dev_ids=dev_ids, workers=workers)
        outputs.append((out / "chunks_cards.jsonl").read_bytes() + (out / "report.json").read_bytes())
    assert outputs[0] == outputs[1]
