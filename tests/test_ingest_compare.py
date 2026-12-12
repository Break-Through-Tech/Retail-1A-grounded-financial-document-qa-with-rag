"""Tests for src/ingest/compare.py on a tiny made-up corpus (no PDFs needed)."""

from types import SimpleNamespace

from src.ingest.compare import evidence_check, first_pages, score_variant


def chunk(doc, page, n, text, company="Acme", period=2022):
    return {"chunk_id": f"{doc}_p{page}_{n}", "doc_name": doc, "page_num": page,
            "text": text, "embed_text": f"{company} | {period}\n{text}",
            "company": company, "doc_period": period}


def test_first_pages_skips_repeated_pages():
    chunks = [chunk("A", 1, 0, "x"), chunk("A", 1, 1, "y"), chunk("A", 2, 0, "z")]
    by_id = {c["chunk_id"]: c for c in chunks}
    pages = first_pages(["A_p1_0", "A_p1_1", "A_p2_0"], by_id, 5)
    assert pages == [{"doc_name": "A", "evidence_page_num": 1},
                     {"doc_name": "A", "evidence_page_num": 2}]


def test_score_variant_finds_the_gold_page():
    chunks = [
        chunk("ACME_2022_10K", 3, 0, "capital expenditure purchases of property plant equipment 415"),
        chunk("ACME_2022_10K", 7, 0, "risk factors raw material prices"),
        chunk("ACME_2022_10K", 9, 0, "segment sales industrial consumer"),
    ]
    queries = [SimpleNamespace(financebench_id="q1", question="What was Acme capital expenditure in 2022?")]
    gold = {"q1": [{"doc_name": "ACME_2022_10K", "evidence_page_num": 3}]}
    row = score_variant(chunks, "text", queries, gold, {"q1": "metrics-generated"})
    assert row["hit@1"] == 1.0
    assert row["pages_hit@5"] == 1.0
    assert row["pages_hit@5 metrics-generated"] == 1.0
    assert row["chunks"] == 3


def test_evidence_check_counts_numbers_kept():
    chunks = [chunk("ACME_2022_10K", 3, 0, "Purchases of PP&E (1,577) (1,373)"),
              chunk("ACME_2022_10K", 3, 1, "Net income 5,363")]
    rows = [{"evidence": [
        {"doc_name": "ACME_2022_10K", "evidence_page_num": 3,
         "evidence_text": "Purchases (1,577) (1,373) net income 5,363 total 9,999"},
        {"doc_name": "ACME_2022_10K", "evidence_page_num": 8, "evidence_text": "Revenue 4,210"},
    ]}]
    out = evidence_check(chunks, rows)
    assert out["evidence_pages"] == 2 and out["pages_present"] == 1
    assert (out["numbers"], out["numbers_kept"]) == (5, 3)
    assert out["pages_with_every_number"] == 0
