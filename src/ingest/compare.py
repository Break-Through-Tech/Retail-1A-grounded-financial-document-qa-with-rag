"""Compare table-aware chunks with the team's page and 300-word chunks, using BM25.

Same setup as src/task10_compare.py: the 111 dev questions, the company/year
filter, and the page rule from src/evaluation/metrics.py (a hit is a chunk from
a gold evidence page). Two ways of counting:

  hit@1, hit@5, mrr@10   the team rule: the top chunks, mapped to their pages
  pages_hit@5            the first 5 *different* pages, so a page split into
                         many chunks cannot fill the top 5 on its own

Results go to results/ingest_compare.csv (its own file, so it never collides
with results/task10-comparison.csv).

It also checks extraction against the gold evidence: for every dev question's
evidence page, how many of the numbers (3+ digits) in the gold evidence text
appear in that page's chunks. Written to results/ingest_evidence_check.csv.

Usage (after python src/chunk.py and python -m src.ingest.run):
    python -m src.ingest.compare
"""

import csv
import json
import re
from pathlib import Path

from src.evaluation.metrics import evaluate_rankings
from src.retrieval.bm25 import BM25Index
from src.retrieval.queries import load_dev_queries
from src.task10_compare import Filtered, allowed, load_gold

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
DATASET = ROOT / "data" / "financebench_merged.jsonl"
OUT = ROOT / "results" / "ingest_compare.csv"
EVIDENCE_OUT = ROOT / "results" / "ingest_evidence_check.csv"
NUMBER = re.compile(r"\d[\d,]{2,}")
DEPTH = 50  # chunks fetched per question, enough to find 5 different pages

# name -> (chunk file under data/processed, field that BM25 indexes)
VARIANTS = {
    "page (team)": ("chunks_page.jsonl", "text"),
    "w300 (team)": ("chunks_w300.jsonl", "text"),
    "cards text": ("ingest/chunks_cards.jsonl", "text"),
    "cards embed_text": ("ingest/chunks_cards.jsonl", "embed_text"),
}
QUESTION_TYPES = ["metrics-generated", "domain-relevant", "novel-generated"]


def first_pages(chunk_ids, by_id, n):
    """The first n different (doc_name, page) pairs in a ranking of chunk ids."""
    seen, pages = set(), []
    for cid in chunk_ids:
        c = by_id[cid]
        key = (c["doc_name"], c["page_num"])
        if key not in seen:
            seen.add(key)
            pages.append({"doc_name": key[0], "evidence_page_num": key[1]})
            if len(pages) == n:
                break
    return pages


def question_types():
    with open(DATASET, encoding="utf-8") as f:
        return {r["financebench_id"]: r["question_type"] for r in map(json.loads, f)}


def score_variant(chunks, field, queries, gold, qtype):
    by_id = {c["chunk_id"]: c for c in chunks}
    bm25 = Filtered(BM25Index.build((c["chunk_id"], c[field]) for c in chunks), len(chunks))
    team, distinct = {}, {}
    for q in queries:
        bm25.keep = {chunks[i]["chunk_id"] for i in allowed(q.question, chunks)}
        ids = [h.chunk_id for h in bm25.retrieve(q.question, DEPTH)]
        team[q.financebench_id] = [
            {"doc_name": by_id[i]["doc_name"], "evidence_page_num": by_id[i]["page_num"]}
            for i in ids[:10]
        ]
        distinct[q.financebench_id] = first_pages(ids, by_id, 5)

    golds = {q.financebench_id: gold[q.financebench_id] for q in queries}
    row = {k: round(v, 3) for k, v in evaluate_rankings(team, golds).items()
           if k in ("hit@1", "hit@5", "mrr@10")}
    row["pages_hit@5"] = round(evaluate_rankings(distinct, golds)["hit@5"], 3)
    for t in QUESTION_TYPES:
        ids = [q.financebench_id for q in queries if qtype[q.financebench_id] == t]
        if not ids:
            row[f"pages_hit@5 {t}"] = ""
            continue
        sub = evaluate_rankings({i: distinct[i] for i in ids}, {i: golds[i] for i in ids})
        row[f"pages_hit@5 {t}"] = round(sub["hit@5"], 3)
    row["chunks"] = len(chunks)
    row["filings"] = len({c["doc_name"] for c in chunks})
    return row


def evidence_check(chunks, dev_rows):
    """How much of the gold evidence survives extraction, page by page."""
    page_text = {}
    for c in chunks:
        key = (c["doc_name"], c["page_num"])
        page_text[key] = page_text.get(key, "") + " " + c["text"]
    pages = present = numbers = kept = complete = 0
    for r in dev_rows:
        for e in r["evidence"]:
            text = page_text.get((e["doc_name"], e["evidence_page_num"]), "").replace(",", "")
            wanted = [n.replace(",", "") for n in NUMBER.findall(e["evidence_text"])]
            found = sum(n in text for n in wanted)
            pages += 1
            present += bool(text.strip())
            numbers += len(wanted)
            kept += found
            complete += found == len(wanted)
    return {"evidence_pages": pages, "pages_present": present, "pages_with_every_number": complete,
            "numbers": numbers, "numbers_kept": kept,
            "share_kept": round(kept / numbers, 4) if numbers else ""}


def dev_rows():
    dev = set((ROOT / "data" / "splits" / "dev_ids.txt").read_text().split())
    with open(DATASET, encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if r["financebench_id"] in dev]


def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {path.relative_to(ROOT)}")


def main():
    queries = load_dev_queries()
    gold = load_gold()
    qtype = question_types()
    rows, evidence, checked = [], [], set()
    for name, (fname, field) in VARIANTS.items():
        path = PROC / fname
        if not path.exists():
            print(f"skip {name}: {path} not found")
            continue
        with open(path, encoding="utf-8") as f:
            chunks = [json.loads(l) for l in f]
        row = {"variant": name, "questions": len(queries), **score_variant(chunks, field, queries, gold, qtype)}
        rows.append(row)
        print(f"{name:18} hit@5 {row['hit@5']:.3f}  pages_hit@5 {row['pages_hit@5']:.3f}  "
              f"mrr@10 {row['mrr@10']:.3f}  ({row['chunks']} chunks)")
        if fname not in checked:  # the evidence check depends on the chunk file, not the field
            checked.add(fname)
            ev = {"chunks": fname, **evidence_check(chunks, dev_rows())}
            evidence.append(ev)
            print(f"{fname:28} numbers kept {ev['numbers_kept']}/{ev['numbers']}, "
                  f"pages with every number {ev['pages_with_every_number']}/{ev['evidence_pages']}")

    if rows:
        write_csv(OUT, rows)
        write_csv(EVIDENCE_OUT, evidence)


if __name__ == "__main__":
    main()
