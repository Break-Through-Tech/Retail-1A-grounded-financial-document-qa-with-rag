"""Tests for statement-aware boosting (src/retrieval/statement_boost.py).

Tiny made-up pages and questions only: no PDFs, no model, no network.
"""

from __future__ import annotations

from types import SimpleNamespace

from src.pipeline import build_index, retrieve
from src.retrieval.statement_boost import (
    boost,
    page_statements,
    question_statements,
    tag_pages,
)

NUMBERS = " 1,234 5,678 9,012 3,456 7,890 2,345 6,789 " * 20  # a page that is mostly numbers


# ------------------------------------------------------------- pages

def test_statement_heading_on_a_page_of_numbers_is_tagged():
    assert page_statements("CONSOLIDATED BALANCE SHEETS (in millions)" + NUMBERS) == {"balance"}
    assert page_statements("Consolidated Statements of Cash Flows" + NUMBERS) == {"cashflow"}
    assert page_statements("Consolidated Statements of Operations" + NUMBERS) == {"income"}


def test_a_page_of_prose_is_not_a_statement_page():
    prose = "Our balance sheet remained strong this year, and we expect further growth. " * 20
    assert page_statements(prose) == frozenset()


def test_notes_and_index_pages_are_not_statement_pages():
    notes = "Notes to Consolidated Financial Statements. Balance sheet details" + NUMBERS
    index = "Index to Consolidated Financial Statements. Balance Sheets 45" + NUMBERS
    assert page_statements(notes) == frozenset()
    assert page_statements(index) == frozenset()


def test_only_the_heading_counts():
    late_mention = "Segment results" + NUMBERS + " see the balance sheet"
    assert page_statements(late_mention) == frozenset()


# ------------------------------------------------------------- questions

def test_a_named_statement_wins_over_concepts():
    q = "Using the cash flow statement, what was 3M's FY2018 capital expenditure and revenue?"
    assert question_statements(q) == ({"cashflow"}, "named")


def test_several_named_statements_are_all_kept():
    q = "Based on the balance sheet and the P&L, what is Walmart's FY2018 DPO?"
    assert question_statements(q) == ({"balance", "income"}, "named")


def test_concepts_point_to_their_statement():
    assert question_statements("Does Corning have positive working capital in FY2022?") == (
        {"balance"}, "concept")
    assert question_statements("What was AMD's operating margin in FY2022?") == ({"income"}, "concept")


def test_a_question_with_no_statement_or_concept_is_left_alone():
    assert question_statements("Which segment of JPM had the lowest net revenue in Q1?")[1] != "named"
    assert question_statements("Who is the CEO of Pfizer?") == (frozenset(), "none")


# ------------------------------------------------------------- boosting

TAGS = {"a": frozenset(), "b": frozenset({"balance"}), "c": frozenset(),
        "d": frozenset({"income"}), "e": frozenset({"balance", "income"})}


def test_matching_pages_move_to_the_front_and_keep_their_order():
    assert boost(["a", "b", "c", "d", "e"], frozenset({"balance"}), TAGS) == ["b", "e", "a", "c", "d"]


def test_no_wanted_statement_leaves_the_ranking_unchanged():
    assert boost(["c", "a", "b"], frozenset(), TAGS) == ["c", "a", "b"]


def test_boost_works_on_search_results_through_chunk_id():
    ranked = [SimpleNamespace(chunk_id=c, score=s) for c, s in [("a", 9.0), ("d", 5.0)]]
    out = boost(ranked, frozenset({"income"}), TAGS, chunk_id=lambda r: r.chunk_id)
    assert [(r.chunk_id, r.score) for r in out] == [("d", 5.0), ("a", 9.0)]  # scores untouched


def test_unknown_chunk_ids_count_as_not_statements():
    assert boost(["x", "b"], frozenset({"balance"}), TAGS) == ["b", "x"]


# ------------------------------------------------------------- inside the pipeline

def chunk(doc, company, page, text):
    return {"chunk_id": f"{doc}_p{page}_0", "doc_name": doc, "page_num": page, "section": "",
            "text": text, "company": company, "doc_type": "10k", "doc_period": 2022,
            "doc_link": f"https://example.com/{doc}.pdf"}


CHUNKS = [
    chunk("ACME_2022_10K", "Acme", 30, "Acme working capital and liquidity discussion, "
          "working capital improved in 2022 as described in our working capital section."),
    # Real statement pages name the company and the year. BM25 only returns pages that
    # share at least one word with the question, so these do too.
    chunk("ACME_2022_10K", "Acme", 55, "ACME CONSOLIDATED BALANCE SHEETS 2022" + NUMBERS),
    chunk("GLOBEX_2022_10K", "Globex", 40, "GLOBEX CONSOLIDATED BALANCE SHEETS 2022" + NUMBERS),
]
BY_ID = {c["chunk_id"]: c for c in CHUNKS}
INDEX = build_index(CHUNKS)
QUESTION = "Does Acme have positive working capital in FY2022?"


def test_pipeline_without_boost_is_unchanged():
    top = retrieve(QUESTION, INDEX, CHUNKS, BY_ID, k=1)
    assert top[0][0]["page_num"] == 30  # plain search prefers the page that repeats the words


def test_pipeline_with_boost_puts_the_balance_sheet_first_and_still_filters():
    tags = tag_pages(CHUNKS)
    top = retrieve(QUESTION, INDEX, CHUNKS, BY_ID, k=2, page_tags=tags)
    assert [c["page_num"] for c, _ in top] == [55, 30]
    assert all(c["company"] == "Acme" for c, _ in top)  # Globex's balance sheet stays out
