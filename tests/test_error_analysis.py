"""Tests for the cause rules in src/error_analysis.py."""

from src.error_analysis import cause, filing_size, first_gold_rank

A0 = {"doc_name": "A", "page_num": 0}
A1 = {"doc_name": "A", "page_num": 1}
B0 = {"doc_name": "B", "page_num": 0}


def test_first_gold_rank_counts_from_one():
    assert first_gold_rank([B0, A0, A1], {("A", 1)}) == 3


def test_first_gold_rank_is_none_when_missing():
    assert first_gold_rank([A0, B0], {("A", 1)}) is None


def test_cause_order():
    assert cause(1, 1, True) == "found"
    assert cause(5, 5, True) == "found"
    assert cause(None, 1, False) == "filter lost filing"
    assert cause(8, 3, True) == "other filing in way"
    assert cause(6, 6, True) == "near miss"
    assert cause(50, 50, True) == "near miss"
    assert cause(51, 51, True) == "far miss"
    assert cause(None, None, True) == "far miss"


def test_filing_size_groups():
    assert filing_size(49) == "under 50 pages"
    assert filing_size(50) == "50 to 149 pages"
    assert filing_size(150) == "150 pages or more"
