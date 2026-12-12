"""Statement-aware boosting: put the financial statement pages a question needs first.

Why: most FinanceBench metric questions say which statement to use ("based on the cash
flow statement"), and many domain questions ask about a concept that one primary
statement reports (working capital -> balance sheet, operating margin -> income
statement). The gold page is usually that statement page, but search ranks it low,
because a question shares few words with a table of numbers.

How:
1. Tag every page with the primary statement(s) it holds, from its heading.
2. Tag every question with the statement(s) it names, or else the statement(s) its
   finance concepts belong to.
3. Move the pages whose tags match the question's to the front of the ranking. The
   search order is kept among those pages and among the rest.

The rules use general finance knowledge (statement names and standard line items), not
anything about particular questions. They were designed on development questions only
(experiments/statement_boost.py, Nov 18, 2026).
"""

from __future__ import annotations

import re
from typing import Callable, Iterable, Sequence, TypeVar

T = TypeVar("T")

STATEMENTS = ("income", "balance", "cashflow")

# A page is a primary statement page if its heading names one, it is mostly numbers,
# and it is not a notes or index page.
HEAD_CHARS = 500          # how much of the page counts as its heading
MIN_DIGIT_SHARE = 0.12    # at least 12% of the page's characters must be digits
PAGE_PATTERNS = {
    "income": r"statements? of (consolidated )?(income|operations|earnings)|income statements?"
              r"|statements? of (consolidated )?comprehensive (income|loss)|profit and loss",
    "balance": r"balance sheets?|statements? of (consolidated )?financial (position|condition)",
    "cashflow": r"statements? of (consolidated )?cash ?flows?|cash flows? statements?",
}
NOT_A_STATEMENT = r"notes? to (the )?consolidated financial statements|index to"

# Statements a question names outright.
NAMED = {
    "income": r"income statement|statement of income|statements? of operations|p&l"
              r"|profit and loss|statement of earnings|statement of comprehensive income",
    "balance": r"balance sheet|statement of financial position",
    "cashflow": r"cash ?flow statement|statement of cash ?flows?|cash flows? statement",
}
# Standard concepts and the statement that reports them (used only if none is named).
CONCEPTS = {
    "balance": r"working capital|quick ratio|current ratio|current assets|current liabilities"
               r"|total assets|total liabilities|inventor(y|ies)|accounts receivable|\bnet ar\b"
               r"|accounts payable|pp&e|ppne|property,? plant|shareholders'? equity"
               r"|stockholders'? equity|debt[- ]to[- ]equity|goodwill|total debt|net debt"
               r"|cash (and|&) cash equivalents",
    "income": r"revenue|net sales|gross (margin|profit)|operating (margin|income|profit)"
              r"|net (income|earnings|profit)|\beps\b|earnings per share|cogs"
              r"|cost of (goods|sales|revenue)|\bebit(da)?\b|sg&a|selling, general|r&d"
              r"|interest expense|effective tax rate",
    "cashflow": r"capex|capital expenditure|operating cash flow|cash (from|provided by) operat"
                r"|free cash flow|dividends? paid|repurchase|buyback"
                r"|depreciation (and|&) amortization|\bd&a\b",
}


def page_statements(text: str) -> frozenset[str]:
    """The primary statements a page holds: empty unless its heading names one."""
    if sum(ch.isdigit() for ch in text) / max(1, len(text)) < MIN_DIGIT_SHARE:
        return frozenset()
    head = re.sub(r"\s+", " ", text[:HEAD_CHARS]).lower()
    if re.search(NOT_A_STATEMENT, head[:200]):
        return frozenset()
    return frozenset(s for s, pattern in PAGE_PATTERNS.items() if re.search(pattern, head))


def question_statements(question: str) -> tuple[frozenset[str], str]:
    """The statements a question needs, and which rule found them.

    The rule is "named" (the question names the statement), "concept" (a finance concept
    points to one) or "none". A named statement wins over concepts.
    """
    q = question.lower()
    named = frozenset(s for s, pattern in NAMED.items() if re.search(pattern, q))
    if named:
        return named, "named"
    concepts = frozenset(s for s, pattern in CONCEPTS.items() if re.search(pattern, q))
    return concepts, ("concept" if concepts else "none")


def tag_pages(chunks: Iterable[dict]) -> dict[str, frozenset[str]]:
    """chunk_id -> the statements that page holds, for every chunk."""
    return {c["chunk_id"]: page_statements(c["text"]) for c in chunks}


def boost(ranked: Sequence[T], wanted: frozenset[str], page_tags: dict[str, frozenset[str]],
          chunk_id: Callable[[T], str] = lambda item: item) -> list[T]:
    """Move the items whose page holds a wanted statement to the front.

    ``ranked`` is a search ranking, best first. ``chunk_id`` gets an item's chunk ID
    (by default the item is the ID). The order is kept within the moved items and
    within the rest, so nothing is reordered except by the rule. With no wanted
    statements the ranking is returned unchanged.
    """
    if not wanted:
        return list(ranked)
    match = [bool(page_tags.get(chunk_id(item), frozenset()) & wanted) for item in ranked]
    return ([item for item, m in zip(ranked, match) if m]
            + [item for item, m in zip(ranked, match) if not m])
