"""Everything the demo app does, without Streamlit (Issue #43).

app.py is only the page. This module loads the searchable filings, answers a question
with the same functions the measured runs used (src/pipeline.py), and prepares what the
page shows. Keeping it free of Streamlit means it can be tested with no model, no
browser and no network.

Live settings are run 19's: dense search (bge-base) with the statement boost, top 5
pages, qwen3:14b. The thinking switch picks run 22's settings instead: thinking on and a
16,384-token window. See docs/task4_cost_latency.md for the timings.

Privacy: questions are never printed, logged or saved. Test-set rule: only development
questions are ever offered, graded or replayed; the frozen test ID file is never opened.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import src.pipeline as P
from src.data.split import load_rows
from src.eval_retrieval import allowed
from src.retrieval.dense import DenseRetriever, VectorIndex
from src.retrieval.queries import load_dev_queries
from src.retrieval.statement_boost import tag_pages

MODEL = "qwen3:14b"
K = 5                                               # pages retrieved for the model
LIVE_CTX = {False: P.NUM_CTX, True: P.THINK_MIN_CTX}  # thinking off: 8,192; on: 16,384
CACHE_DIR = P.ROOT / "data" / "processed" / "dense_cache"   # git-ignored, like all of data/processed
REPLAY_RUNS = {
    False: P.ROOT / "results" / "dense_boost_qwen3-14b.jsonl",        # run 19
    True: P.ROOT / "results" / "dense_boost_think_qwen3-14b.jsonl",   # run 22
}
TYPED_ID = "typed-question"
# Shown first in the example list, in this order (no label on the page). Each was right in
# both run 19 and run 22, the company filter matched, and each was among the fastest:
# PepsiCo restructuring FY2022 ($411M), Amazon FY2019 net income ($11,588M), Costco total
# assets FY2021 ($59,268M), Amazon revenue change FY2016-17 (30.8%, shows a calculation),
# AMD cash flow FY2022 (operating activities, $3,565M). See the project doc
# claude/demo-app-stress-test.md.
DEMO_PICKS = ("financebench_id_01328", "financebench_id_08286", "financebench_id_04209",
              "financebench_id_08135", "financebench_id_01279")


# ---------------------------------------------------------------- loading the filings

def pick_device() -> str:
    """The fastest device the embedding model can use: "mps" (Apple GPU), "cuda" or "cpu"."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _cache_key(chunks: list[dict], encoder: Any) -> str:
    """Fingerprint of the page texts and the embedding model's settings.

    Any change to a page, the model, its revision or the device gives a new key, so a
    stale cache is never used.
    """
    pages = hashlib.sha256()
    for chunk in sorted(chunks, key=lambda c: c["chunk_id"]):
        pages.update(json.dumps([chunk["chunk_id"], chunk["text"]]).encode("utf-8"))
    record = {"encoder": encoder.describe(), "chunks": pages.hexdigest()}
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode("utf-8")).hexdigest()


def load_or_build_dense(chunks: list[dict], encoder: Any, cache_dir: Path) -> tuple[DenseRetriever, bool]:
    """The dense index over ``chunks``, read from disk when it was built before.

    Encoding every page takes minutes; reading the saved vectors takes a second. Returns
    the retriever and whether it came from the cache. A damaged cache file is rebuilt.
    """
    cache_dir = Path(cache_dir)
    path = cache_dir / f"dense_{_cache_key(chunks, encoder)[:16]}.npz"
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as saved:
                ids, vectors = [str(i) for i in saved["ids"]], saved["vectors"]
            return DenseRetriever(index=VectorIndex.build(ids, vectors), encoder=encoder), True
        except Exception:
            pass  # damaged or partial file: build it again below

    ordered = sorted(chunks, key=lambda c: c["chunk_id"])  # same order DenseRetriever.build uses
    ids = [c["chunk_id"] for c in ordered]
    vectors = np.asarray(encoder.encode_documents([c["text"] for c in ordered]), dtype=np.float32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".partial.npz")
    np.savez(partial, ids=np.array(ids), vectors=vectors)
    os.replace(partial, path)  # appears only once complete
    return DenseRetriever(index=VectorIndex.build(ids, vectors), encoder=encoder), False


@dataclass
class Engine:
    """The filings loaded and indexed, ready to answer questions."""

    chunks: list[dict]
    by_id: dict[str, dict]
    index: Any
    page_tags: dict[str, frozenset[str]]
    from_cache: bool
    device: str = "cpu"


def load_engine(chunks_path: Path = P.CHUNKS, device: str | None = None,
                cache_dir: Path = CACHE_DIR, encoder: Any = None) -> Engine:
    """Load the page chunks, the dense index and the statement-page tags.

    ``encoder`` defaults to the team's pinned bge-base model (src/pipeline.py).
    """
    chunks_path = Path(chunks_path)
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"{chunks_path} not found. Build it first: python src/download_pdfs.py, "
            "python src/extract_text.py, python src/chunk.py")
    chunks, by_id = P.load_chunks(chunks_path)
    device = device or pick_device()
    if encoder is None:
        from src.retrieval.embeddings import SentenceTransformerEncoder

        encoder = SentenceTransformerEncoder.load(P.EMBED_MODEL, P.EMBED_REVISION, device=device,
                                                  query_prompt=P.EMBED_QUERY_PROMPT)
    index, from_cache = load_or_build_dense(chunks, encoder, cache_dir)
    return Engine(chunks, by_id, index, tag_pages(chunks), from_cache, device)


def indexed_filings(chunks: list[dict]) -> list[tuple[str, int, str]]:
    """(company, year, filing) once per filing, sorted: what questions can be about."""
    return sorted({(c["company"], c["doc_period"], c["doc_name"]) for c in chunks})


# ---------------------------------------------------------------- what gets searched

@dataclass(frozen=True)
class Scope:
    """Which filings the company/year filter lets the search look at."""

    companies: tuple[str, ...]
    years: tuple[int, ...]
    filings: tuple[str, ...]
    searched_everything: bool   # the filter matched nothing (or the question names no company
                                # and no year), so every filing was searched


def search_scope(question: str, chunks: list[dict]) -> Scope:
    """Describe the filter the pipeline applies (src.eval_retrieval.allowed), for display."""
    q = question.lower()
    companies = sorted({c["company"] for c in chunks
                        if c["company"].lower() in q or c["company"].split()[0].lower() in q})
    years = sorted({int(y) for y in re.findall(r"20\d\d", q)})
    keep = allowed(question, chunks)
    filings = sorted({c["doc_name"] for c, ok in zip(chunks, keep) if ok})
    matched_any = any(
        (not companies or c["company"] in companies) and (not years or c["doc_period"] in years)
        for c in chunks)
    return Scope(tuple(companies), tuple(years), tuple(filings),
                 searched_everything=not matched_any or (not companies and not years))


def company_confirmed(scope: Scope) -> bool:
    """Whether the filter pinned the question to a named company's filings.

    When it didn't, the answer may come from any company, so the page must not present
    it as a confirmed answer.
    """
    return bool(scope.companies) and not scope.searched_everything


def wait_label(elapsed_s: float, think: bool) -> str:
    """The chatbot-style status with a running timer, shown while the model answers."""
    if elapsed_s < 1:
        return "Searching the filings…"
    minutes, seconds = divmod(int(elapsed_s), 60)
    return f"{'Thinking' if think else 'Writing the answer'}… {minutes}:{seconds:02d}"


# ---------------------------------------------------------------- example questions (dev only)

@dataclass(frozen=True)
class Example:
    financebench_id: str
    question: str
    company: str
    question_type: str
    question_reasoning: str


def _dev_rows() -> dict[str, dict]:
    """Development rows only. The frozen test ID file is never opened."""
    dev = {q.financebench_id for q in load_dev_queries(P.DATASET, P.DEV_IDS)}
    return {r["financebench_id"]: r for r in load_rows(P.DATASET) if r["financebench_id"] in dev}


def load_examples(chunks: list[dict] | None) -> list[Example]:
    """Development questions whose filing is indexed, sorted by company.

    With ``chunks=None`` (the index couldn't load) every development question is
    offered, for Replay mode: the saved runs cover all of them.
    """
    have = None if chunks is None else {c["doc_name"] for c in chunks}
    rows = [r for r in _dev_rows().values() if have is None or r["doc_name"] in have]
    first = {fid: n for n, fid in enumerate(DEMO_PICKS)}
    rows.sort(key=lambda r: (first.get(r["financebench_id"], len(first)), r["company"], r["financebench_id"]))
    return [Example(r["financebench_id"], r["question"], r["company"], r["question_type"],
                    r["question_reasoning"]) for r in rows]


def answer_key(financebench_id: str) -> dict:
    """The benchmark's answer and evidence pages (0-based) for one development question."""
    rows = _dev_rows()
    if financebench_id not in rows:
        raise ValueError(f"{financebench_id} is not a development question")
    row = rows[financebench_id]
    return {"answer": row["answer"], "doc_name": row["doc_name"],
            "pages": sorted({e["evidence_page_num"] for e in row["evidence"]})}


def gold_page_found(rows: list[dict], key: dict) -> bool:
    """Whether any retrieved page (``pages_table`` rows) is one of the answer key's pages."""
    return any(r["filing"] == key["doc_name"] and r["pdf_page"] - 1 in key["pages"] for r in rows)


def load_replay(think: bool, runs: dict[bool, Path] = REPLAY_RUNS) -> dict[str, dict]:
    """Saved answers from run 19 (thinking off) or run 22 (thinking on), by question ID."""
    path = Path(runs[think])
    with path.open(encoding="utf-8") as f:
        saved = [json.loads(line) for line in f if line.strip()]
    dev = {q.financebench_id for q in load_dev_queries(P.DATASET, P.DEV_IDS)}
    outside = [r["financebench_id"] for r in saved if r["financebench_id"] not in dev]
    if outside:
        raise ValueError(f"{path.name} holds non-development questions, e.g. {outside[0]}")
    return {r["financebench_id"]: r for r in saved}


def load_replay_meta(think: bool, runs: dict[bool, Path] = REPLAY_RUNS) -> dict:
    """The settings recorded with run 19 or run 22 (the .meta.json beside its answers)."""
    return json.loads(Path(runs[think]).with_suffix(".meta.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the model

def make_llm(think: bool, model: str = MODEL) -> P.OllamaLLM:
    """qwen3:14b through Ollama, with run 19's (off) or run 22's (on) settings."""
    return P.OllamaLLM(model, LIVE_CTX[think], think)


def ollama_status(model: str = MODEL) -> tuple[bool, str]:
    """Whether Ollama is running with ``model`` downloaded, and a message saying so."""
    import ollama

    try:
        listed = ollama.Client(timeout=3).list()
    except Exception:
        return False, "Answer model offline: open the Ollama app"
    names = {m.model for m in listed.models}
    if model not in names and f"{model}:latest" not in names:
        return False, f"{model} isn't downloaded: run ollama pull {model}"
    return True, "Answer model ready"


# ---------------------------------------------------------------- one question

@dataclass
class Answer:
    response: dict                       # the pipeline's response (docs/response_structure.md)
    found: list[tuple[dict, float]]      # the pages search returned, best first, with scores
    search_ms: float = 0.0               # time the search alone took
    sent: int = 0                        # retrieved pages that fit in the model's prompt
    prompt_tokens: int | None = None     # tokens the prompt used, as Ollama reports it
    num_ctx: int = P.NUM_CTX             # the model's context window


def ask(engine: Engine, question: str, llm: Any, example: Example | None = None) -> Answer:
    """Answer one question exactly as the measured runs did (src.pipeline.answer_question)."""
    if not question.strip():
        raise ValueError("the question is empty")
    fid = example.financebench_id if example else TYPED_ID
    meta = ({"question_type": example.question_type, "question_reasoning": example.question_reasoning}
            if example else {})
    started = time.perf_counter()
    found = P.retrieve(question, engine.index, engine.chunks, engine.by_id, K, engine.page_tags)
    search_ms = (time.perf_counter() - started) * 1000
    num_ctx = getattr(llm, "num_ctx", P.NUM_CTX)
    # The same room for pages that answer_question gives the prompt, so "sent" matches it.
    extra_reply = getattr(llm, "reply_tokens", P.MAX_REPLY_TOKENS) - P.MAX_REPLY_TOKENS
    sent = P.build_prompt(question, found, num_ctx - P.RESERVED_TOKENS - extra_reply)[2] if found else 0
    response = P.answer_question(fid, question, meta, engine.index, engine.chunks, engine.by_id,
                                 llm, K, engine.page_tags)
    return Answer(response, found, search_ms, sent, getattr(llm, "last_prompt_tokens", None), num_ctx)


def run_details(response: dict, think: bool, scope: Scope | None, answer: Answer | None = None,
                saved: dict | None = None) -> list[tuple[str, str]]:
    """(label, value) rows for the Run details panel, for a live or a replayed answer."""
    on_off = lambda flag: "On" if flag else "Off"   # noqa: E731
    latency_ms = response.get("latency_ms") or 0
    rows: list[tuple[str, str]] = []
    if answer is not None:
        rows += [("Answer model", MODEL), ("Thinking", on_off(think)),
                 ("Context window", f"{answer.num_ctx:,} tokens")]
        if answer.prompt_tokens:
            rows.append(("Prompt size", f"{answer.prompt_tokens:,} tokens"))
        rows += [("Pages in the prompt", f"{answer.sent} of {len(answer.found)}"),
                 ("Search time", f"{answer.search_ms / 1000:.2f} s"),
                 ("Model time", f"{max(latency_ms - answer.search_ms, 0) / 1000:.1f} s")]
    elif saved is not None:
        num_ctx = (saved.get("options") or {}).get("num_ctx")
        rows += [("Answer model", str(saved.get("model", MODEL))), ("Thinking", on_off(saved.get("think", think)))]
        if num_ctx:
            rows.append(("Context window", f"{num_ctx:,} tokens"))
        rows += [("Recorded", str(saved.get("date", "unknown date"))), ("Time", f"{latency_ms / 1000:.0f} s")]
    if scope is not None:
        rows.append(("Filings searched", str(len(scope.filings))))
    rows.append(("Search", f"bge-base-en-v1.5, statement boost, top {K} pages"))
    return rows


# ---------------------------------------------------------------- display helpers

def pages_table(response: dict, found: list[tuple[dict, float]] | None = None) -> list[dict]:
    """One row per retrieved page: rank, filing, PDF page (page_num + 1), score, cited.

    With ``found`` (a live answer) every row has its rank and score. Without it (a
    replayed answer) only cited pages have a score and no rank is known.
    """
    cited = {(c["doc_name"], c["evidence_page_num"]) for c in response.get("citations") or []}
    if found is not None:
        return [{"rank": n, "filing": chunk["doc_name"], "pdf_page": chunk["page_num"] + 1,
                 "score": round(score, 4), "cited": (chunk["doc_name"], chunk["page_num"]) in cited}
                for n, (chunk, score) in enumerate(found, start=1)]
    rows = [{"rank": None, "filing": c["doc_name"], "pdf_page": c["evidence_page_num"] + 1,
             "score": c.get("retrieval_score"), "cited": True}
            for c in response.get("citations") or []]
    for item in response.get("retrieved_but_unused") or []:   # "DOC_NAME p47"
        doc, page = item.rsplit(" p", 1)
        rows.append({"rank": None, "filing": doc, "pdf_page": int(page) + 1, "score": None, "cited": False})
    return rows


_MARKDOWN_SPECIALS = re.compile(r"([\\`*_$\[\]<>#~|])")


def plain(text: Any) -> str:
    """Text safe to show through Streamlit's Markdown.

    Filings are full of "$" (which Streamlit reads as math), "*" and "_", so every
    Markdown special character is escaped and shown as itself.
    """
    return _MARKDOWN_SPECIALS.sub(r"\\\1", str(text))


def doc_label(doc_type: Any) -> str:
    """How filing types are written: 10k -> 10-K, 10q -> 10-Q, 8k -> 8-K; others unchanged."""
    text = str(doc_type)
    match = re.fullmatch(r"(10|8)([kq])", text, flags=re.IGNORECASE)
    return f"{match[1]}-{match[2].upper()}" if match else text   # "Earnings" stays as written


def page_labels(rows: list[dict]) -> list[str]:
    """Chart labels for retrieved pages: "Page 62" when they all come from one filing."""
    if len({r["filing"] for r in rows}) == 1:
        return [f"Page {r['pdf_page']}" for r in rows]
    return [f"{r['filing']} p.{r['pdf_page']}" for r in rows]


def pdf_link(doc_link: str, page_num: int) -> str:
    """Link that opens the filing at a 0-based page (PDF viewers count from 1)."""
    return f"{doc_link}#page={page_num + 1}"
