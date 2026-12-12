"""Run table-aware ingestion over a folder of filing PDFs.

    python -m src.ingest.run                                   # every dev PDF in data/pdfs/
    python -m src.ingest.run --docs 3M_2018_10K BESTBUY_2024Q2_10Q
    python -m src.ingest.run --sample-out results/ingest_sample
    python -m src.ingest.run --workers 4                       # 4 filings at a time

Writes, under --out (default data/processed/ingest/):
  extracted/<doc_name>.json   page text and tables for each filing
  chunks_cards.jsonl          all passages, one JSON object per line
  report.json                 per-filing counts and every flagged page

Which PDFs are processed: development filings, plus PDFs that are not in the
dataset at all (such as the synthetic test filing). Filings that belong to the
frozen test set are skipped. Like src/chunk.py, only dev_ids.txt is read; the
test ID file is never opened.
"""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

from src.ingest.chunk_cards import chunk_document
from src.ingest.extract import extract_pdf, parse_doc_name

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "financebench_merged.jsonl"
DEV_IDS = ROOT / "data" / "splits" / "dev_ids.txt"
PDF_DIR = ROOT / "data" / "pdfs"
OUT_DIR = ROOT / "data" / "processed" / "ingest"
SAMPLE_PER_TYPE = 3


def dataset_docs(dataset=DATASET, dev_ids=DEV_IDS):
    """(doc_name -> metadata from the dataset, set of dev filing names)."""
    dev = set(Path(dev_ids).read_text().split())
    meta, dev_docs = {}, set()
    with open(dataset, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            meta[r["doc_name"]] = {k: r[k] for k in ("company", "doc_type", "doc_period", "doc_link")}
            if r["financebench_id"] in dev:
                dev_docs.add(r["doc_name"])
    return meta, dev_docs


def choose_pdfs(pdf_dir, meta, dev_docs, only=None):
    """Split PDFs into (to process, skipped because they are frozen-test filings)."""
    keep, skipped = [], []
    for pdf in sorted(Path(pdf_dir).glob("*.pdf")):
        name = pdf.stem
        if only and name not in only:
            continue
        if name in meta and name not in dev_docs:
            skipped.append(name)
        else:
            keep.append(pdf)
    return keep, skipped


def summarize(doc, cards):
    flagged = {}
    for p in doc["pages"]:
        for flag in p["flags"]:
            flagged.setdefault(flag, []).append(p["page_num"])
    return {
        "doc_name": doc["doc_name"],
        "source_sha256": doc["source_sha256"],
        "pages": doc["n_pages"],
        "tables": sum(len(p["tables"]) for p in doc["pages"]),
        "text_chunks": sum(1 for c in cards if c["content_type"] == "text"),
        "table_chunks": sum(1 for c in cards if c["content_type"] == "table"),
        "flagged_pages": flagged,
    }


def _extract_job(job):
    pdf, doc_meta, use_ocr = job
    return extract_pdf(pdf, doc_meta, use_ocr=use_ocr)


def _collect(docs, out_dir):
    """Chunk each extracted filing, save its JSON, and gather chunks, report rows and samples."""
    all_cards, docs_report, samples = [], [], []
    for doc in docs:
        cards = chunk_document(doc)
        (out_dir / "extracted" / f"{doc['doc_name']}.json").write_text(
            json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        all_cards.extend(cards)
        docs_report.append(summarize(doc, cards))
        for kind in ("text", "table"):
            samples.extend([c for c in cards if c["content_type"] == kind][:SAMPLE_PER_TYPE])
        print(f"{doc['doc_name']}: {doc['n_pages']} pages, {len(cards)} chunks", flush=True)
    return all_cards, docs_report, samples


def run(pdf_dir=PDF_DIR, out_dir=OUT_DIR, only=None, use_ocr=True,
        dataset=DATASET, dev_ids=DEV_IDS, sample_out=None, workers=1):
    meta, dev_docs = dataset_docs(dataset, dev_ids)
    pdfs, skipped = choose_pdfs(pdf_dir, meta, dev_docs, only)

    out_dir = Path(out_dir)
    (out_dir / "extracted").mkdir(parents=True, exist_ok=True)

    jobs = [(pdf, meta.get(pdf.stem) or parse_doc_name(pdf.stem), use_ocr) for pdf in pdfs]
    if workers > 1 and len(jobs) > 1:
        with get_context("spawn").Pool(workers) as pool:  # spawn: same on macOS, Linux, Windows
            docs = pool.imap(_extract_job, jobs)  # imap keeps file order, so output is the same
            all_cards, docs_report, samples = _collect(docs, out_dir)
    else:
        all_cards, docs_report, samples = _collect(map(_extract_job, jobs), out_dir)

    with open(out_dir / "chunks_cards.jsonl", "w", encoding="utf-8") as f:
        for c in all_cards:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    report = {
        "settings": {"ocr": use_ocr, "text_words": 250, "text_overlap": 40, "table_words": 250},
        "filings_processed": len(docs_report),
        "filings_skipped_frozen_test": skipped,
        "total_pages": sum(d["pages"] for d in docs_report),
        "total_tables": sum(d["tables"] for d in docs_report),
        "total_chunks": len(all_cards),
        "filings": docs_report,
    }
    report_text = json.dumps(report, indent=2) + "\n"
    (out_dir / "report.json").write_text(report_text, encoding="utf-8")

    if sample_out:
        sample_out = Path(sample_out)
        sample_out.mkdir(parents=True, exist_ok=True)
        (sample_out / "report.json").write_text(report_text, encoding="utf-8")
        with open(sample_out / "sample_chunks.jsonl", "w", encoding="utf-8") as f:
            for c in samples:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"{len(docs_report)} filings, {len(all_cards)} chunks -> {out_dir}")
    if skipped:
        print(f"skipped {len(skipped)} frozen-test filings")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pdf-dir", default=PDF_DIR)
    p.add_argument("--out", default=OUT_DIR)
    p.add_argument("--docs", nargs="*", help="only these doc names (file names without .pdf)")
    p.add_argument("--no-ocr", action="store_true", help="never run OCR on empty pages")
    p.add_argument("--sample-out", help="also write report.json and a few chunks per filing here")
    p.add_argument("--workers", type=int, default=1, help="filings processed at the same time")
    a = p.parse_args()
    run(a.pdf_dir, a.out, set(a.docs) if a.docs else None, not a.no_ocr,
        sample_out=a.sample_out, workers=a.workers)


if __name__ == "__main__":
    main()
