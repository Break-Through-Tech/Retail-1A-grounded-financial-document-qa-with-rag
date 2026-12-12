"""First end-to-end RAG pipeline (Issue #23).

One development question goes in; one answer in the team's response format
(docs/response_structure.md) comes out:

    question -> BM25 search with the company/year filter -> top-k pages
             -> prompt with numbered sources, trimmed to fit the model's context window
             -> LLM -> JSON reply -> answer with citations filled in from chunk metadata

The model cites sources by NUMBER only. The filing name, page, company and link in
each citation come from the chunk metadata, so the model can never invent a page.

Usage, from the repository root:
    python -m src.pipeline --id financebench_id_00705                # one question, fake LLM
    python -m src.pipeline --id financebench_id_00705 --llm ollama   # one question, real model
    python -m src.pipeline --all-dev --llm ollama                    # every dev question we have filings for
    python -m src.pipeline --all-dev --retriever dense --boost statements  # statement pages first
    python -m src.pipeline --ids-file pilot.txt --llm ollama --think --num-ctx 16384  # reasoning on

Only development questions are accepted. Frozen test IDs are refused.
Page numbers are 0-based, like the dataset: add 1 to find a page in a PDF viewer.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from datetime import date
from pathlib import Path
from typing import Any

from src.data.split import load_rows
from src.eval_retrieval import allowed
from src.retrieval.bm25 import BM25Index, config_record
from src.retrieval.queries import load_dev_queries
from src.retrieval.statement_boost import boost, question_statements, tag_pages

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "financebench_merged.jsonl"
DEV_IDS = ROOT / "data" / "splits" / "dev_ids.txt"
CHUNKS = ROOT / "data" / "processed" / "chunks_page.jsonl"
DEFAULT_OUT = ROOT / "results" / "pipeline_dev_run.jsonl"

TOP_K = 5                    # pages retrieved for the model
DEFAULT_MODEL = "qwen3:8b"   # Ollama model tag
# Context window in tokens. At 8,192, qwen3:8b fits entirely on an 8 GB graphics card.
# When part of the model spills onto the CPU, Ollama on Windows can crash with
# "CUDA error: shared object initialization failed" (ollama/ollama#17380).
# Bigger cards can raise it with --num-ctx.
NUM_CTX = 8192
MAX_REPLY_TOKENS = 1024      # longest reply the model may write
RESERVED_TOKENS = 1500       # room kept for the instructions, the question and the reply
# With --think the model writes its reasoning before the JSON, so the reply needs far more
# room, and so does the context window that holds the prompt plus the reply.
THINK_REPLY_TOKENS = 6144
THINK_MIN_CTX = 16384
MAX_ATTEMPTS = 3             # tries per question before recording an error and moving on

# Dense search (Task 10). bge-base had the best Hit@5 on the 111 dev questions
# (0.505 against 0.234 for BM25); see docs/task10_models.md and results/task10-comparison.csv.
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
EMBED_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"   # pinned 40-character commit
EMBED_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "

SYSTEM_PROMPT = """You answer questions about company financial filings.
Use ONLY the numbered sources in the user's message. Never use outside knowledge.

Rules:
1. For every source you rely on, give its number and copy one short exact quote from it (a sentence or a table row). Copy the words exactly as they appear. Never change, round or shorten a number inside a quote.
2. If the question needs a calculation, write each step with the numbers you used in "calculation_steps". Quote every number you use in a calculation. Read the whole table row or sentence before you choose a figure.
3. Answer the question that was asked, in one or two full sentences. For a yes/no question, begin with "Yes" or "No". For a "which" or "who" question, name the item first. For "how much" or "what percent", give the number with its unit (for example "$1,577 million" or "24.5%"). Add a short reason only when it helps. Never reply with only a number unless the question asks for a single number.
4. If the sources do not contain what you need, set "abstained" to true, "answer" to "" and "citations" to [].

Reply with JSON only, in exactly this form:
{"citations": [{"source": 1, "quote": "..."}], "calculation_steps": ["..."], "answer": "...", "abstained": false}"""

# The JSON shape Ollama is forced to follow. Evidence comes first and the answer last,
# so the model quotes and calculates before it commits to an answer.
REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"source": {"type": "integer"}, "quote": {"type": "string"}},
                "required": ["source", "quote"],
            },
        },
        "calculation_steps": {"type": "array", "items": {"type": "string"}},
        "answer": {"type": "string"},
        "abstained": {"type": "boolean"},
    },
    "required": ["citations", "calculation_steps", "answer", "abstained"],
}


# ---------------------------------------------------------------- 1. data and search

def load_chunks(path: Path = CHUNKS) -> tuple[list[dict], dict[str, dict]]:
    """Read the chunk file. Returns the chunks and a chunk_id -> chunk lookup."""
    with path.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    return chunks, {c["chunk_id"]: c for c in chunks}


def build_index(chunks: list[dict]) -> BM25Index:
    """Build the team's BM25 index over every chunk (Issue #9 configuration)."""
    return BM25Index.build((c["chunk_id"], c["text"]) for c in chunks)


def build_dense_index(chunks: list[dict], model: str = EMBED_MODEL, revision: str = EMBED_REVISION,
                      device: str = "cpu") -> Any:
    """Build the team's dense index (src/retrieval/dense.py) over every chunk.

    Needs the sentence-transformers and faiss packages. Encoding all page chunks takes
    a few minutes on a GPU or Apple chip and much longer on a plain CPU.
    """
    from src.retrieval.dense import DenseRetriever
    from src.retrieval.embeddings import SentenceTransformerEncoder

    encoder = SentenceTransformerEncoder.load(model, revision, device=device,
                                              query_prompt=EMBED_QUERY_PROMPT)
    return DenseRetriever.build(((c["chunk_id"], c["text"]) for c in chunks), encoder)


def retrieve(question: str, index: Any, chunks: list[dict],
             by_id: dict[str, dict], k: int = TOP_K,
             page_tags: dict[str, frozenset[str]] | None = None) -> list[tuple[dict, float]]:
    """Top-k (chunk, score) pairs, searching only the company/year the question names.

    ``index`` is any retriever with ``retrieve(query, k)`` returning items that have
    ``chunk_id`` and ``score``: the BM25 index or the dense index. It ranks every chunk,
    then chunks outside the filter are skipped. This matches how src/eval_retrieval.py
    and src/task10_compare.py apply the same filter.

    With ``page_tags`` (from statement_boost.tag_pages), the statement pages the question
    needs move to the front before the top k are taken (src/retrieval/statement_boost.py).
    Scores are the search's own, unchanged.
    """
    keep = allowed(question, chunks)
    allowed_ids = {c["chunk_id"] for c, ok in zip(chunks, keep) if ok}
    ranked = index.retrieve(question, k=len(chunks))
    ranked = [r for r in ranked if r.chunk_id in allowed_ids]
    if page_tags is not None:
        wanted, _rule = question_statements(question)
        ranked = boost(ranked, wanted, page_tags, chunk_id=lambda r: r.chunk_id)
    return [(by_id[r.chunk_id], r.score) for r in ranked[:k]]


# ---------------------------------------------------------------- 2. prompt

def estimate_tokens(text: str) -> int:
    """A cautious guess at how many tokens a Qwen model will see.

    Qwen gives every digit its own token and financial tables are full of digits and
    symbols, so those count one each; ordinary text runs about 4 characters per token.
    """
    digits = sum(ch.isdigit() for ch in text)
    symbols = sum(not ch.isalnum() and not ch.isspace() for ch in text)
    return digits + symbols + (len(text) - digits - symbols) // 4 + 1


def build_prompt(question: str, retrieved: list[tuple[dict, float]],
                 max_tokens: int = NUM_CTX - RESERVED_TOKENS) -> tuple[str, str, int]:
    """Return (system message, user message, number of sources sent).

    Sources are numbered [1]..[n], best first. If they would not fit in ``max_tokens``,
    the page that overflows is cut short and lower-ranked pages are left out, so the
    prompt never outgrows the model's context window.
    """
    sources, left = [], max_tokens
    for n, (chunk, _score) in enumerate(retrieved, start=1):
        source = f"[{n}] {chunk['doc_name']}, page {chunk['page_num']}\n{chunk['text']}"
        cost = estimate_tokens(source)
        if cost > left:
            if left < 150:  # too little room left for a useful excerpt
                break
            source = source[: len(source) * left // cost] + " [...]"
            left = 0
        else:
            left -= cost
        sources.append(source)
        if left == 0:
            break
    user = "Sources:\n\n" + "\n\n".join(sources) + f"\n\nQuestion: {question}"
    return SYSTEM_PROMPT, user, len(sources)


# ---------------------------------------------------------------- 3. language models

class FakeLLM:
    """Stands in for a real model: always returns the same valid reply.

    Lets the whole pipeline run and be tested with no model installed.
    """

    name = "fake"
    num_ctx = NUM_CTX

    def generate(self, system: str, user: str) -> str:
        """Return a fixed JSON reply without calling any model."""
        return json.dumps({
            "citations": [{"source": 1, "quote": "(fake quote)"}],
            "calculation_steps": [],
            "answer": "FAKE ANSWER - no model was called",
            "abstained": False,
        })


class OllamaLLM:
    """A local open model served by Ollama (https://ollama.com).

    No API key, and questions never leave the laptop. Temperature 0 and a fixed
    seed make runs repeatable. A failed call is retried, because Ollama's GPU engine
    occasionally crashes ("CUDA error: an illegal memory access") and restarts itself.
    """

    def __init__(self, model: str = DEFAULT_MODEL, num_ctx: int = NUM_CTX, think: bool = False):
        """Connect to Ollama and set the model, context window and thinking mode."""
        import ollama  # imported here so the fake LLM and the tests never need it

        self.client = ollama.Client()
        self.name = model
        self.num_ctx = num_ctx
        # Thinking: qwen3 reasons first (kept apart from the JSON by Ollama), then answers.
        self.think = think
        self.reply_tokens = THINK_REPLY_TOKENS if think else MAX_REPLY_TOKENS
        self.options = {"temperature": 0, "seed": 42, "num_ctx": num_ctx,
                        "num_predict": self.reply_tokens}
        self.last_prompt_tokens = None
        self.last_thinking_chars = None  # length of the last reasoning text, with --think
        self.last_calls = 0     # model calls the last question needed, retries included
        self.retry_wait = 10    # seconds to wait before retrying

    def generate(self, system: str, user: str) -> str:
        """Send the prompt to Ollama and return its JSON reply, retrying failed calls."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self.last_calls = attempt
            try:
                response = self.client.chat(
                    model=self.name,
                    messages=messages,
                    format=REPLY_SCHEMA,  # forces valid JSON in exactly this shape
                    options=self.options,
                    think=self.think,     # off: answer at once; on: reason first, then the JSON
                )
            except Exception as error:
                if attempt == MAX_ATTEMPTS:
                    raise
                print(f"  model call failed ({str(error).splitlines()[0][:80]}); "
                      f"retrying in {self.retry_wait} s")
                time.sleep(self.retry_wait)
                continue
            if response.message.content or attempt == MAX_ATTEMPTS:
                break
            print(f"  empty reply; retrying in {self.retry_wait} s")
            time.sleep(self.retry_wait)

        self.last_prompt_tokens = response.prompt_eval_count
        self.last_thinking_chars = len(getattr(response.message, "thinking", None) or "") if self.think else None
        if (self.last_prompt_tokens or 0) > self.num_ctx - self.reply_tokens:
            # Ollama cuts an over-long prompt without raising an error.
            print(f"  warning: the prompt used {self.last_prompt_tokens} of {self.num_ctx} tokens, "
                  "so it or the reply may have been cut")
        return response.message.content or ""


# ---------------------------------------------------------------- 4. reply -> team format

def parse_reply(raw: str) -> dict | None:
    """The model's reply as a dict, or None if it is not a JSON object."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())  # drop ```json fences
    try:
        reply = json.loads(text)
    except json.JSONDecodeError:
        return None
    return reply if isinstance(reply, dict) else None


def to_response(financebench_id: str, meta: dict, retrieved: list[tuple[dict, float]],
                reply: dict | None, raw: str, latency_ms: int, model_calls: int = 1,
                sent: int | None = None) -> dict:
    """Build one answer in the format of docs/response_structure.md.

    ``sent`` is how many of the retrieved pages were in the prompt (all, if None);
    a citation can only point at one of those. ``confidence`` and ``rerank_score``
    stay None: they belong to the abstention (#24) and reranking (#22) tasks. A reply
    that is not valid JSON gets an extra ``error`` field instead of crashing the run.
    """
    error = None
    if reply is None:
        error = f"model reply was not valid JSON: {raw[:300]!r}"
        reply = {}
    sent = len(retrieved) if sent is None else sent

    citations, used = [], set()
    for item in reply.get("citations") or []:
        number = item.get("source") if isinstance(item, dict) else None
        # Keep only numbers that point at a source we actually sent.
        if isinstance(number, bool) or not isinstance(number, int):
            continue
        if not 1 <= number <= sent or number in used:
            continue
        used.add(number)
        chunk, score = retrieved[number - 1]
        citations.append({
            "doc_name": chunk["doc_name"],
            "company": chunk["company"],
            "doc_type": chunk["doc_type"],
            "doc_period": chunk["doc_period"],
            "evidence_page_num": chunk["page_num"],
            "evidence_text": str(item.get("quote", "")),
            "doc_link": chunk["doc_link"],
            "retrieval_score": round(score, 4),
            "rerank_score": None,
        })

    steps = [str(s) for s in (reply.get("calculation_steps") or []) if str(s).strip()]
    answer = reply.get("answer")
    abstained = reply.get("abstained") is True
    if not abstained and answer and not citations and error is None:
        abstained = True  # an answer with no citation is unsupported, so it counts as an abstention
    if abstained:  # an abstention cites nothing (docs/response_structure.md); every page goes to the audit trail
        citations, used = [], set()
    response = {
        "financebench_id": financebench_id,
        "question_type": meta.get("question_type"),
        "question_reasoning": meta.get("question_reasoning"),
        "answer": None if abstained or not answer else str(answer),
        "confidence": None,
        "abstained": abstained,
        "calculation": {"shown": bool(steps), "steps": steps},
        "citations": citations,
        "retrieved_but_unused": [
            f"{chunk['doc_name']} p{chunk['page_num']}"
            for n, (chunk, _score) in enumerate(retrieved, start=1)
            if n not in used
        ],
        "latency_ms": latency_ms,
        "model_calls": model_calls,
    }
    if error:
        response["error"] = error
    return response


# ---------------------------------------------------------------- 5. one question, end to end

def answer_question(financebench_id: str, question: str, meta: dict, index: Any,
                    chunks: list[dict], by_id: dict[str, dict], llm, k: int = TOP_K,
                    page_tags: dict[str, frozenset[str]] | None = None) -> dict:
    """Run one question through search, prompt, model and formatting."""
    start = time.perf_counter()
    failure = None
    retrieved = retrieve(question, index, chunks, by_id, k, page_tags)
    if not retrieved:  # nothing matched: don't ask the model to answer from nothing
        reply, raw, calls, sent = {"abstained": True}, "", 0, 0
    else:
        # Room for the pages: the window minus the instructions, the question and the reply.
        # A thinking model's reply is longer, so the pages get less room.
        extra_reply = getattr(llm, "reply_tokens", MAX_REPLY_TOKENS) - MAX_REPLY_TOKENS
        system, user, sent = build_prompt(question, retrieved,
                                          llm.num_ctx - RESERVED_TOKENS - extra_reply)
        try:
            raw = llm.generate(system, user)
            reply = parse_reply(raw)
        except Exception as error:  # the model kept failing: record it and move on
            raw, reply = "", None
            failure = f"model call failed: {str(error)[:300]}"
        calls = getattr(llm, "last_calls", 1)
    latency_ms = round((time.perf_counter() - start) * 1000)
    response = to_response(financebench_id, meta, retrieved, reply, raw, latency_ms, calls, sent)
    if failure:
        response["error"] = failure
    return response


# ---------------------------------------------------------------- 6. command line

def git_commit() -> str:
    """Current commit, marked "+dirty" if the code has uncommitted changes (as in eval_retrieval.py)."""
    try:
        def git(*args):
            """Run one git command in the repository and return its output."""
            return subprocess.run(["git", *args], capture_output=True, text=True,
                                  check=True, cwd=ROOT).stdout.strip()
        dirty = git("status", "--porcelain", "--untracked-files=no") != ""
        return git("rev-parse", "--short", "HEAD") + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> None:
    """Command line: answer one, a list of, or all development questions and save the results."""
    parser = argparse.ArgumentParser(description="Answer development questions with the RAG pipeline.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--id", help="one development financebench_id")
    which.add_argument("--all-dev", action="store_true",
                       help="every development question whose filing is downloaded")
    which.add_argument("--ids-file", type=Path,
                       help="a text file of development financebench_ids, one per line (a pilot set)")
    parser.add_argument("--llm", choices=["fake", "ollama"], default="fake")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model tag")
    parser.add_argument("--k", type=int, default=TOP_K, help="pages retrieved for the model")
    parser.add_argument("--retriever", choices=["bm25", "dense"], default="bm25",
                        help="how pages are found (dense = embeddings; slower to start)")
    parser.add_argument("--embed-model", default=EMBED_MODEL, help="embedding model for --retriever dense")
    parser.add_argument("--embed-revision", default=EMBED_REVISION,
                        help="pinned 40-character revision of the embedding model")
    parser.add_argument("--device", default="cpu", help="device for the embedding model: cpu, cuda or mps")
    parser.add_argument("--boost", choices=["none", "statements"], default="none",
                        help="statements = put the financial statement pages the question needs first")
    parser.add_argument("--think", action="store_true",
                        help="let the model reason before it answers (much slower; needs --num-ctx 16384)")
    parser.add_argument("--num-ctx", type=int, default=NUM_CTX,
                        help="model context window in tokens (8192 fits qwen3:8b on an 8 GB card)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="results file for --all-dev")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k must be at least 1")
    if args.num_ctx < 2 * RESERVED_TOKENS:
        parser.error(f"--num-ctx must be at least {2 * RESERVED_TOKENS}")
    if args.think and args.llm != "ollama":
        parser.error("--think needs --llm ollama")
    if args.think and args.num_ctx < THINK_MIN_CTX:
        parser.error(f"--think needs --num-ctx {THINK_MIN_CTX} or more, to fit the reasoning")

    # Questions come only from the dev split. The test ID file is never opened.
    dev = {q.financebench_id: q.question for q in load_dev_queries(DATASET, DEV_IDS)}
    if args.id and args.id not in dev:
        parser.error(f"{args.id} is not a development question; test questions are never run here")
    listed = None
    if args.ids_file:
        if not args.ids_file.exists():
            parser.error(f"{args.ids_file} not found")
        listed = [line.strip() for line in args.ids_file.read_text(encoding="utf-8").splitlines()
                  if line.strip() and not line.startswith("#")]
        outside = [i for i in listed if i not in dev]
        if outside:
            parser.error(f"not development questions (test questions are never run here): {outside}")

    # Question type and filing name only. Answers and evidence are never read.
    meta = {
        row["financebench_id"]: {
            "question_type": row["question_type"],
            "question_reasoning": row["question_reasoning"],
            "doc_name": row["doc_name"],
        }
        for row in load_rows(DATASET)
        if row["financebench_id"] in dev
    }

    if not CHUNKS.exists():
        parser.error(f"{CHUNKS} not found; run download_pdfs.py, extract_text.py and chunk.py first")
    chunks, by_id = load_chunks()
    have = {c["doc_name"] for c in chunks}
    if listed is not None:
        missing = [i for i in listed if meta[i]["doc_name"] not in have]
        if missing:
            parser.error(f"filings not downloaded for: {missing}")
        ids = listed
    else:
        ids = [args.id] if args.id else [i for i in sorted(dev) if meta[i]["doc_name"] in have]
    if args.id and meta[args.id]["doc_name"] not in have:
        parser.error(f"the filing for {args.id} ({meta[args.id]['doc_name']}) is not downloaded")

    if args.retriever == "dense":
        index = build_dense_index(chunks, args.embed_model, args.embed_revision, args.device)
    else:
        index = build_index(chunks)
    page_tags = None
    if args.boost == "statements":
        page_tags = tag_pages(chunks)
        print(f"statement boost on: {sum(bool(t) for t in page_tags.values())} of {len(chunks)} "
              "pages tagged as statement pages")
    llm = FakeLLM() if args.llm == "fake" else OllamaLLM(args.model, args.num_ctx, args.think)

    if args.id:
        result = answer_question(args.id, dev[args.id], meta[args.id], index, chunks, by_id, llm,
                                 args.k, page_tags)
        print(json.dumps(result, indent=2))
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for n, fid in enumerate(ids, start=1):
            result = answer_question(fid, dev[fid], meta[fid], index, chunks, by_id, llm,
                                     args.k, page_tags)
            f.write(json.dumps(result) + "\n")
            status = "ERROR" if "error" in result else "abstained" if result["abstained"] else "answered"
            tokens = getattr(llm, "last_prompt_tokens", None)
            thought = getattr(llm, "last_thinking_chars", None)
            print(f"[{n}/{len(ids)}] {fid}  {status}  citations={len(result['citations'])}  "
                  f"{result['latency_ms']} ms" + (f"  prompt_tokens={tokens}" if tokens else "")
                  + (f"  thinking_chars={thought}" if thought is not None else ""))

    run_record = {
        "date": date.today().isoformat(),
        "commit": git_commit(),
        "llm": args.llm,
        "model": llm.name,
        "options": getattr(llm, "options", None),
        "top_k": args.k,
        "chunks": CHUNKS.name,
        "retriever": ("dense " + args.embed_model if args.retriever == "dense" else "bm25")
                     + " + company/year filter",
        "embed_revision": args.embed_revision if args.retriever == "dense" else None,
        "bm25_config": config_record() if args.retriever == "bm25" else None,
        "boost": args.boost,
        "think": args.think,
        "ids_file": args.ids_file.name if args.ids_file else None,
        "questions": len(ids),
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(run_record, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {len(ids)} answers to {args.out}")


if __name__ == "__main__":
    main()
