"""November Task #3: error analysis, search part.

Runs three searches on every dev question and gives each question one cause, so we
can count why search fails and see which causes each improvement fixed:
  bm25          the keyword baseline
  dense         BAAI/bge-base-en-v1.5, the embedding model the pipeline uses
  dense+boost   dense plus the statement boost: the final search (run 22)
All three use page chunks and the company/year filter, like src/pipeline.py.

Causes, checked in this order:
  found                 a gold page is in the top 5
  filter lost filing    the company/year filter removed the right filing
  other filing in way   the page is top 5 inside its own filing, but pages from
                        another filing the filter kept pushed it out
  near miss             the gold page is ranked 6 to 50
  far miss              the gold page is ranked below 50

The frozen test questions are never read.

Usage: python -m src.error_analysis     (from the repository root)
Dense search encodes all 7,997 pages first: about 30 minutes or more on a laptop CPU.
"""

import json

import pandas as pd

from src.eval_retrieval import ROOT, allowed, dev_questions
from src.pipeline import CHUNKS, build_dense_index, build_index
from src.retrieval.statement_boost import boost, question_statements, tag_pages
from src.task3_search_test import short_reasoning

OUT = ROOT / "results" / "error_analysis"
NEAR = 50
CAUSES = ["found", "filter lost filing", "other filing in way", "near miss", "far miss"]
SETUPS = ["bm25", "dense", "dense+boost"]


def first_gold_rank(ranked, gold_pages):
    """Position (from 1) of the first gold page in a ranked list of chunks, or None."""
    for position, c in enumerate(ranked, start=1):
        if (c["doc_name"], c["page_num"]) in gold_pages:
            return position
    return None


def cause(rank, rank_in_filing, filing_kept):
    """Name why search missed (or 'found'). See the list at the top of the file."""
    if not filing_kept:
        return "filter lost filing"
    if rank is not None and rank <= 5:
        return "found"
    if rank_in_filing is not None and rank_in_filing <= 5:
        return "other filing in way"
    if rank is not None and rank <= NEAR:
        return "near miss"
    return "far miss"


def filing_size(pages):
    """Put a filing into a length group by its page count."""
    if pages < 50:
        return "under 50 pages"
    if pages < 150:
        return "50 to 149 pages"
    return "150 pages or more"


def analyse(setup, index, chunks, questions, page_tags=None):
    """Rank every chunk for each question; return one row per question."""
    by_id = {c["chunk_id"]: c for c in chunks}
    pages_in = pd.Series([c["doc_name"] for c in chunks]).value_counts()
    rows = []
    for q in questions:
        gold_pages = {(e["doc_name"], e["evidence_page_num"]) for e in q["evidence"]}
        order = [by_id[r.chunk_id] for r in index.retrieve(q["question"], len(chunks))]
        keep = allowed(q["question"], chunks)
        allowed_ids = {c["chunk_id"] for c, ok in zip(chunks, keep) if ok}
        kept = [c for c in order if c["chunk_id"] in allowed_ids]
        own = [c for c in order if c["doc_name"] == q["doc_name"]]
        wanted, rule = question_statements(q["question"])
        if page_tags is not None:  # same steps as retrieve() in src/pipeline.py
            kept = boost(kept, wanted, page_tags, chunk_id=lambda c: c["chunk_id"])
            own = boost(own, wanted, page_tags, chunk_id=lambda c: c["chunk_id"])

        rank, rank_own = first_gold_rank(kept, gold_pages), first_gold_rank(own, gold_pages)
        top5 = {(c["doc_name"], c["page_num"]) for c in kept[:5]}
        rows.append({
            "setup": setup,
            "financebench_id": q["financebench_id"],
            "question_type": q["question_type"],
            "reasoning": short_reasoning(q["question_reasoning"]),
            "doc_type": q["doc_type"],
            "doc_name": q["doc_name"],
            "filing_size": filing_size(pages_in[q["doc_name"]]),
            "gold_pages": len(gold_pages),
            "all_gold_in_top5": gold_pages <= top5,
            "statement_rule": rule,
            "filings_after_filter": len({c["doc_name"] for c in kept}),
            "rank": rank,
            "rank_in_own_filing": rank_own,
            "cause": cause(rank, rank_own, any(c["doc_name"] == q["doc_name"] for c in kept)),
            "question": q["question"],
        })
    return rows


def main():
    """Run the three searches, save the tables and print them."""
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = [json.loads(l) for l in CHUNKS.open()]
    questions, n_filings = dev_questions()
    print(f"{len(questions)} dev questions, {n_filings} filings, {len(chunks)} pages")

    rows = analyse("bm25", build_index(chunks), chunks, questions)
    print("encoding pages for dense search ...")
    dense = build_dense_index(chunks)
    rows += analyse("dense", dense, chunks, questions)
    rows += analyse("dense+boost", dense, chunks, questions, tag_pages(chunks))
    per_q = pd.DataFrame(rows)
    per_q.to_csv(OUT / "search_per_question.csv", index=False)

    causes = pd.crosstab(per_q.cause, per_q.setup).reindex(index=CAUSES, columns=SETUPS,
                                                           fill_value=0)
    causes.to_csv(OUT / "search_miss_causes.csv")
    print("\nWhy search misses (questions)\n")
    print(causes.to_string())

    final = per_q[per_q.setup == "dense+boost"].copy()
    final["hit@5"] = final.cause == "found"
    tables = []
    for col in ["question_type", "reasoning", "doc_type", "filing_size", "gold_pages",
                "statement_rule"]:
        t = final.groupby(col)["hit@5"].agg(questions="size", found="sum", hit5="mean")
        t = t.round(3).rename_axis("value").reset_index()
        t.insert(0, "group", col)
        tables.append(t)
    by_group = pd.concat(tables)
    by_group.to_csv(OUT / "search_hit5_by_group.csv", index=False)
    print("\nHit@5 by kind of question (dense+boost)\n")
    print(by_group.to_string(index=False))


if __name__ == "__main__":
    main()
