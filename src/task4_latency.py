"""Task #4: cost and latency of the RAG pipeline on the development questions.

Times the pipeline for one setup (model, thinking on/off, statement boost, search type)
on a fixed sample of dev questions, several times over, and writes one row per
question and repeat to results/task4-latency.csv. A second command turns the rows into
the tables for docs/task4_cost_latency.md.

Three commands, run from the repository root:

    python -m src.task4_latency sample
        Pick the fixed sample (10 dev questions of each question type) and save it to
        results/task4_sample_ids.txt. Run once; everyone then times the same questions.

    python -m src.task4_latency run --setup "14B boost" --device-label "Colab T4" \\
        --model qwen3:14b --retriever dense --device cuda --boost statements
        Time the sample 3 times (--reps). Add --think to time reasoning mode.

    python -m src.task4_latency summary [--csv results/task4-latency.csv ...]
        Print markdown tables: overall and by question type, plus search vs model time.

What is timed. `total_s` is exactly the `latency_ms` the pipeline records for each answer
(search, prompt building, model call, formatting), converted to seconds. `search_s` times
the search step alone, so `model_s` = `total_s` - `search_s` is the prompt and model part.
The one-time costs are kept apart: `index_build_s` (building the search index, and for
dense search loading the embedding model) and the warm-up question (rep 0), which pays
for loading the answer model into memory. The summary leaves rep 0 out of the averages.

Only development questions are used. Frozen test questions are refused.
"""

from __future__ import annotations

import argparse
import csv
import math
import platform
import random
import statistics
import subprocess
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

from src import pipeline as P

ROOT = P.ROOT
SAMPLE = ROOT / "results" / "task4_sample_ids.txt"
OUT = ROOT / "results" / "task4-latency.csv"
MAX_FAILURES_IN_A_ROW = 3   # a dead model server fails every question; stop instead of timing it

COLUMNS = [
    "date", "device", "setup", "rep", "financebench_id", "question_type", "question_reasoning",
    "total_s", "search_s", "model_s", "prompt_tokens", "thinking_chars", "abstained", "calls",
    "error", "model", "think", "boost", "retriever", "num_ctx", "index_build_s", "commit",
]


# ---------------------------------------------------------------- sample

def pick_sample(rows: list[dict], dev_ids: set[str], available_docs: set[str],
                per_type: int = 10, seed: int = 42) -> list[str]:
    """`per_type` dev questions of each question type, chosen with a fixed seed.

    Only questions whose filing is downloaded can be answered, so only those are eligible.
    """
    by_type: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        if row["financebench_id"] in dev_ids and row["doc_name"] in available_docs:
            by_type[row["question_type"]].append(row["financebench_id"])
    rng = random.Random(seed)
    chosen: list[str] = []
    for qtype in sorted(by_type):
        ids = sorted(by_type[qtype])
        chosen += rng.sample(ids, min(per_type, len(ids)))
    return sorted(chosen)


def cmd_sample(args: argparse.Namespace) -> None:
    chunks, _ = P.load_chunks()
    docs = {c["doc_name"] for c in chunks}
    dev_ids = {line.strip() for line in P.DEV_IDS.read_text(encoding="utf-8").splitlines() if line.strip()}
    ids = pick_sample(list(P.load_rows(P.DATASET)), dev_ids, docs, args.per_type, args.seed)
    SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE.write_text(
        f"# Task #4 timing sample: {args.per_type} dev questions per question type, seed {args.seed}\n"
        + "\n".join(ids) + "\n", encoding="utf-8")
    print(f"Saved {len(ids)} question ids to {SAMPLE}")


# ---------------------------------------------------------------- timing

def commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow({c: row.get(c, "") for c in COLUMNS})


def cmd_run(args: argparse.Namespace) -> None:
    if args.think and args.num_ctx is None:
        args.num_ctx = P.THINK_MIN_CTX
    num_ctx = args.num_ctx or P.NUM_CTX
    if args.think and num_ctx < P.THINK_MIN_CTX:
        raise SystemExit(f"--think needs --num-ctx {P.THINK_MIN_CTX} or more")

    dev = {q.financebench_id: q.question for q in P.load_dev_queries(P.DATASET, P.DEV_IDS)}
    meta = {r["financebench_id"]: {"question_type": r["question_type"],
                                   "question_reasoning": r["question_reasoning"],
                                   "doc_name": r["doc_name"]}
            for r in P.load_rows(P.DATASET) if r["financebench_id"] in dev}
    if not args.ids_file.exists():
        raise SystemExit(f"{args.ids_file} not found; run `python -m src.task4_latency sample` first")
    ids = [line.strip() for line in args.ids_file.read_text(encoding="utf-8").splitlines()
           if line.strip() and not line.startswith("#")]
    outside = [i for i in ids if i not in dev]
    if outside:
        raise SystemExit(f"not development questions (test questions are never run here): {outside}")

    chunks, by_id = P.load_chunks()
    start = time.perf_counter()
    if args.retriever == "dense":
        index = P.build_dense_index(chunks, args.embed_model, args.embed_revision, args.device)
    else:
        index = P.build_index(chunks)
    page_tags = P.tag_pages(chunks) if args.boost == "statements" else None
    index_build_s = round(time.perf_counter() - start, 1)
    print(f"index ready in {index_build_s} s ({len(chunks)} pages)")

    llm = P.FakeLLM() if args.llm == "fake" else P.OllamaLLM(args.model, num_ctx, args.think)
    label = args.device_label or platform.node()
    base = {
        "date": date.today().isoformat(), "device": label, "setup": args.setup,
        "model": llm.name, "think": args.think, "boost": args.boost,
        "retriever": args.retriever, "num_ctx": num_ctx, "index_build_s": index_build_s,
        "commit": commit(),
    }

    def time_one(rep: int, fid: str) -> dict:
        question = dev[fid]
        t0 = time.perf_counter()
        P.retrieve(question, index, chunks, by_id, args.k, page_tags)   # the search step alone
        search_s = time.perf_counter() - t0
        result = P.answer_question(fid, question, meta[fid], index, chunks, by_id, llm,
                                   args.k, page_tags)
        total_s = result["latency_ms"] / 1000
        return {
            **base, "rep": rep, "financebench_id": fid,
            "question_type": meta[fid]["question_type"],
            "question_reasoning": meta[fid]["question_reasoning"],
            "total_s": round(total_s, 2), "search_s": round(search_s, 3),
            "model_s": round(max(total_s - search_s, 0), 2),
            "prompt_tokens": getattr(llm, "last_prompt_tokens", None) or "",
            "thinking_chars": getattr(llm, "last_thinking_chars", None) or "",
            "abstained": result["abstained"], "calls": result["model_calls"],
            "error": result.get("error", ""),
        }

    # Rep 0: one throwaway question that pays for loading the model. Kept, but never averaged.
    row = time_one(0, ids[0])
    if row["error"]:
        raise SystemExit(f"The warm-up question failed ({row['error']}). Nothing was saved. "
                         "Check that the model server is running (for Ollama: `ollama list`).")
    append_row(args.out, row)
    print(f"warm-up question: {row['total_s']} s (includes loading the model)")

    failures = 0   # in a row
    for rep in range(1, args.reps + 1):
        for n, fid in enumerate(ids, start=1):
            row = time_one(rep, fid)
            failures = failures + 1 if row["error"] else 0
            if failures >= MAX_FAILURES_IN_A_ROW:
                raise SystemExit(f"{failures} questions in a row failed ({row['error']}). Stopping. "
                                 "The rows written so far include these failures, which the summary "
                                 "leaves out of every average.")
            append_row(args.out, row)
            print(f"[rep {rep}/{args.reps}  {n}/{len(ids)}] {fid}  {row['total_s']} s "
                  f"(search {row['search_s']} s)  "
                  f"{'abstained' if row['abstained'] else 'answered'}")
    print(f"\nRows appended to {args.out}")


# ---------------------------------------------------------------- summary

def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q between 0 and 1) of a non-empty list."""
    ordered = sorted(values)
    return ordered[max(math.ceil(q * len(ordered)) - 1, 0)]


def _num(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_rows(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    return rows


def summarize(rows: list[dict]) -> str:
    """Markdown tables from timing rows. Rep 0 (warm-up) and rows whose model call failed are
    left out of every average; the failures are counted in the last column."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    warm: dict[tuple[str, str], dict] = {}
    failed: dict[tuple[str, str], int] = defaultdict(int)
    for row in rows:
        key = (row["device"], row["setup"])
        if row["error"]:           # a failed call measures the retries, not the model
            failed[key] += 1
        elif row["rep"] == "0":
            warm[key] = row
        else:
            groups[key].append(row)

    out: list[str] = []
    out.append("### Seconds per question (warm-up question excluded)\n")
    out.append("| Device | Setup | Questions x reps | Mean | Median | 90th pct | Rep means (min-max) "
               "| Search (mean) | Model (mean) | Prompt tokens (mean) | Abstained | Failed rows |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    fastest = min((statistics.mean(float(r["total_s"]) for r in g) for g in groups.values()), default=None)
    for key in sorted(groups):
        g = groups[key]
        total = [float(r["total_s"]) for r in g]
        by_rep: dict[str, list[float]] = defaultdict(list)
        for r in g:
            by_rep[r["rep"]].append(float(r["total_s"]))
        rep_means = [statistics.mean(v) for v in by_rep.values()]
        tokens = [t for t in (_num(r["prompt_tokens"]) for r in g) if t is not None]
        ids = {r["financebench_id"] for r in g}
        out.append(
            f"| {key[0]} | {key[1]} | {len(ids)} x {len(by_rep)} | {statistics.mean(total):.1f} | "
            f"{statistics.median(total):.1f} | {percentile(total, 0.9):.1f} | "
            f"{min(rep_means):.1f}-{max(rep_means):.1f} | "
            f"{statistics.mean(float(r['search_s']) for r in g):.2f} | "
            f"{statistics.mean(float(r['model_s']) for r in g):.1f} | "
            f"{(statistics.mean(tokens) if tokens else 0):.0f} | "
            f"{sum(r['abstained'] == 'True' for r in g)}/{len(g)} | "
            f"{failed[key]} left out |")
    if fastest:
        out.append(f"\nFastest setup: {fastest:.1f} s per question on average.")

    out.append("\n### Mean seconds per question, by question type\n")
    types = sorted({r["question_type"] for g in groups.values() for r in g})
    out.append("| Device | Setup | " + " | ".join(types) + " |")
    out.append("|---|---|" + "---|" * len(types))
    for key in sorted(groups):
        cells = []
        for t in types:
            vals = [float(r["total_s"]) for r in groups[key] if r["question_type"] == t]
            cells.append(f"{statistics.mean(vals):.1f} (n={len(vals)})" if vals else "-")
        out.append(f"| {key[0]} | {key[1]} | " + " | ".join(cells) + " |")

    out.append("\n### One-time costs (seconds)\n")
    out.append("| Device | Setup | Build the search index | Warm-up question (loads the model) |")
    out.append("|---|---|---|---|")
    for key in sorted(groups):
        w = warm.get(key)
        index_s = groups[key][0]["index_build_s"]
        out.append(f"| {key[0]} | {key[1]} | {index_s} | {w['total_s'] if w else '-'} |")
    return "\n".join(out)


def cmd_summary(args: argparse.Namespace) -> None:
    paths = args.csv or [OUT]
    rows = load_rows(paths)
    if not rows:
        raise SystemExit("no timing rows found")
    print(summarize(rows))


# ---------------------------------------------------------------- command line

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("sample", help="pick the fixed timing sample")
    s.add_argument("--per-type", type=int, default=10)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_sample)

    r = sub.add_parser("run", help="time one setup on the sample")
    r.add_argument("--setup", required=True, help='a short name, e.g. "14B boost"')
    r.add_argument("--device-label", help='where this runs, e.g. "Colab T4" or "MacBook M2"')
    r.add_argument("--ids-file", type=Path, default=SAMPLE)
    r.add_argument("--reps", type=int, default=3, help="times to repeat the whole sample")
    r.add_argument("--llm", choices=["fake", "ollama"], default="ollama")
    r.add_argument("--model", default=P.DEFAULT_MODEL, help="Ollama model tag")
    r.add_argument("--k", type=int, default=P.TOP_K)
    r.add_argument("--retriever", choices=["bm25", "dense"], default="dense")
    r.add_argument("--embed-model", default=P.EMBED_MODEL)
    r.add_argument("--embed-revision", default=P.EMBED_REVISION)
    r.add_argument("--device", default="cpu", help="device for the embedding model: cpu, cuda or mps")
    r.add_argument("--boost", choices=["none", "statements"], default="none")
    r.add_argument("--think", action="store_true", help="time the model's reasoning mode")
    r.add_argument("--num-ctx", type=int, default=None)
    r.add_argument("--out", type=Path, default=OUT)
    r.set_defaults(func=cmd_run)

    m = sub.add_parser("summary", help="print the markdown tables")
    m.add_argument("--csv", type=Path, nargs="+")
    m.set_defaults(func=cmd_summary)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()