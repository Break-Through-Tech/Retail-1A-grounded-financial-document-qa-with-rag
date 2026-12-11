"""Retail 1A demo app (Issue #43): ask a question, get a grounded answer from the filings.

Run from the repository root, with Ollama open:

    streamlit run app.py

The first launch builds the search index (a few minutes) and saves it; later launches
load it in seconds. All logic lives in src/demo/engine.py; this file is only the page.
Questions are never saved or logged.
"""

from __future__ import annotations

from collections import defaultdict

import pandas as pd
import streamlit as st

import src.demo.engine as E

st.set_page_config(page_title="Retail 1A: ask a financial filing", layout="centered")

THINKING_NOTE = {
    False: "Faster: about 45 seconds a question on the M5 MacBook Air. 63 of 111 dev questions correct (run 19).",
    True: "Slower but more accurate: about 2 minutes a question. 70 of 111 dev questions correct (run 22).",
}
RUN_NAME = {False: "run 19 (thinking off)", True: "run 22 (thinking on)"}


def count(n: int, noun: str) -> str:
    return f"{n:,} {noun}" + ("" if n == 1 else "s")


def years_text(years) -> str:
    return " or ".join(map(str, years))


# ---------------------------------------------------------------- cached resources

@st.cache_resource(show_spinner=False)
def get_engine() -> E.Engine:
    return E.load_engine(device=E.pick_device())


@st.cache_resource(show_spinner=False)
def get_examples(indexed: bool) -> list[E.Example]:
    return E.load_examples(get_engine().chunks if indexed else None)


@st.cache_resource(show_spinner=False)
def get_llm(think: bool):
    return E.make_llm(think)


@st.cache_resource(show_spinner=False)
def get_replay(think: bool) -> dict[str, dict]:
    return E.load_replay(think)


# ---------------------------------------------------------------- callbacks (run before the page)

def clear_answer() -> None:
    st.session_state.pop("last", None)
    st.session_state.pop("notice", None)


def fill_question() -> None:
    """Copy the chosen example into the question box."""
    chosen = st.session_state.get("example")
    if chosen:
        st.session_state["question"] = EXAMPLES[chosen].question
    clear_answer()


def start_ask() -> None:
    """Mark an answer as running, so this run draws every input disabled."""
    clear_answer()
    st.session_state["pending"] = True


# ---------------------------------------------------------------- load the filings

engine, load_error = None, None
try:
    with st.spinner("Loading the filings and search index. The first launch builds the index "
                    "(about 5 minutes); after that it loads in seconds."):
        engine = get_engine()
except FileNotFoundError as error:
    load_error = str(error)
except Exception as error:  # e.g. the embedding model can't be downloaded
    load_error = f"{type(error).__name__}: {error}"
EXAMPLES = {e.financebench_id: e for e in get_examples(engine is not None)}
if engine is None:
    st.session_state["mode"] = "Replay"   # Replay needs no index: it's the backup

busy = bool(st.session_state.get("pending"))


# ---------------------------------------------------------------- sidebar: settings and status

with st.sidebar:
    st.header("Retail 1A demo")
    mode = st.radio("Mode", ["Live", "Replay"], key="mode", horizontal=True, on_change=clear_answer,
                    disabled=busy or engine is None,
                    help="Live runs the model now. Replay shows a saved answer instantly.")
    think = st.toggle("Thinking", key="think", on_change=clear_answer, disabled=busy,
                      help="Lets the model reason before it answers.")
    st.caption(THINKING_NOTE[think])
    if mode == "Replay":
        st.caption(f"Replay shows saved answers from {RUN_NAME[think]}.")

    st.markdown(f"**Model:** qwen3:14b  \n**Search:** meaning-based (bge-base) with the "
                f"statement-page boost, top {E.K} pages")
    if engine is not None:
        filings = E.indexed_filings(engine.chunks)
        st.caption(f"Index ready: {count(len(engine.chunks), 'page')} from {count(len(filings), 'filing')}, "
                   f"{'loaded from disk' if engine.from_cache else 'built and saved'} ({engine.device}).")
    else:
        st.caption("Index not loaded: Live mode is off.")

    ollama_ok, ollama_message = E.ollama_status()
    if ollama_ok:
        st.caption(f"Ollama: {ollama_message}.")
    elif engine is not None:
        st.error(ollama_message)

    if engine is not None:
        with st.expander("What can I ask about?"):
            years = defaultdict(set)
            for company, year, _doc in filings:
                years[company].add(year)
            st.markdown("\n".join(f"- {E.plain(company)}: {', '.join(map(str, sorted(ys)))}"
                                  for company, ys in sorted(years.items())))
            st.caption("Name the company and the fiscal year in your question.")


# ---------------------------------------------------------------- main: the question

st.title("Ask a financial filing")
st.write("Answers come only from the company's own filing, with every source page cited. "
         "When the pages don't support an answer, the system says so instead of guessing.")
if load_error:
    st.error(f"The search index couldn't load, so only Replay works right now. {load_error}")

st.selectbox(
    "Example question", options=list(EXAMPLES), index=None, key="example", on_change=fill_question,
    format_func=lambda fid: f"{EXAMPLES[fid].company}: {EXAMPLES[fid].question}"[:120],
    placeholder="Pick one of the development-set questions", disabled=busy,
)
st.text_area("Question", key="question", height=90, on_change=clear_answer, disabled=busy,
             placeholder="For example: What was 3M's capital expenditure in FY2018?")
st.button("Ask" if mode == "Live" else "Show saved answer", key="ask", type="primary",
          on_click=start_ask, disabled=busy)


def current_example(question: str) -> E.Example | None:
    """The chosen example, unless the question box no longer holds its text."""
    chosen = EXAMPLES.get(st.session_state.get("example") or "")
    return chosen if chosen and chosen.question.strip() == question else None


def answer_now() -> None:
    """Answer the question in the box. Stores the answer or a notice in session state."""
    question = (st.session_state.get("question") or "").strip()
    example = current_example(question)
    scope = E.search_scope(question, engine.chunks) if engine is not None and question else None
    if mode == "Replay":
        if example is None:
            st.session_state["notice"] = (
                "info", "Replay covers the example questions only. Pick one from the list above.")
            return
        try:
            response = get_replay(think)[example.financebench_id]
        except Exception as error:
            st.session_state["notice"] = ("error", f"Couldn't read the saved answers: {type(error).__name__}: {error}")
            return
        st.session_state["last"] = {
            "question": question, "example_id": example.financebench_id, "source": "replay",
            "think": think, "response": response, "rows": E.pages_table(response), "scope": scope}
        return
    if not question:
        st.session_state["notice"] = ("info", "Type a question or pick an example.")
        return
    if not ollama_ok:
        st.session_state["notice"] = ("error", ollama_message)
        return
    wait = "about 2 minutes" if think else "about 45 seconds"
    with st.status(f"Searching the filing and asking qwen3:14b. This usually takes {wait}. "
                   "The inputs stay locked until the answer arrives."):
        try:
            result = E.ask(engine, question, get_llm(think), example)
        except Exception as error:
            st.session_state["notice"] = (
                "error", f"Something went wrong while answering: {type(error).__name__}: {error}")
            return
    st.session_state["last"] = {
        "question": question, "example_id": example.financebench_id if example else None,
        "source": "live", "think": think, "response": result.response,
        "rows": E.pages_table(result.response, result.found), "scope": scope}


if st.session_state.pop("pending", False):
    try:
        answer_now()
    except Exception as error:   # show it, never lose it behind the rerun below
        st.session_state["notice"] = ("error", f"Something went wrong: {type(error).__name__}: {error}")
    st.rerun()   # draw the page again with the inputs unlocked and the answer below


# ---------------------------------------------------------------- main: the answer

def show_scope(scope: E.Scope | None) -> None:
    if scope is None:
        return
    if scope.searched_everything and not scope.companies:
        st.warning("No company in the index matched your question, so every filing was searched "
                   "and the answer may come from the wrong company. Name the company and the year.")
    elif scope.searched_everything:
        st.warning(f"No indexed filing matched {E.plain(', '.join(scope.companies))} in "
                   f"{years_text(scope.years)}, so every filing was searched.")
    elif not scope.companies:
        st.warning(f"No company in the index matched your question, so every {years_text(scope.years)} "
                   f"filing was searched ({count(len(scope.filings), 'filing')}) and the answer may come "
                   "from the wrong company. Name the company.")
    else:
        what = ", ".join(scope.companies) + (f" in {years_text(scope.years)}" if scope.years else "")
        st.caption(f"Searched {E.plain(what)}: {count(len(scope.filings), 'filing')}.")


def show_answer(last: dict) -> None:
    response = last["response"]
    st.markdown(f"**Question:** {E.plain(last['question'])}")
    show_scope(last["scope"])
    citations = response.get("citations") or []

    if "error" in response:
        st.error(f"The model's reply couldn't be used: {E.plain(response['error'])}")
    elif response.get("abstained"):
        st.warning("**Not enough evidence.** The retrieved pages don't support an answer, "
                   "so the system declined instead of guessing.")
    elif not (response.get("answer") or "").strip():
        st.warning("The model cited pages but wrote no answer. Try again, or turn thinking on.")
    else:
        st.success(E.plain(response["answer"]))

    seconds = (response.get("latency_ms") or 0) / 1000
    timing = (f"Answered in {seconds:.0f} seconds" if last["source"] == "live"
              else f"Saved answer from {RUN_NAME[last['think']]}; it took {seconds:.0f} seconds when recorded")
    st.caption(f"{timing}. Thinking {'on' if last['think'] else 'off'}.")

    steps = (response.get("calculation") or {}).get("steps") or []
    if steps:
        st.subheader("Calculation")
        st.markdown("\n".join(f"{n}. {E.plain(step)}" for n, step in enumerate(steps, start=1)))

    if citations:
        st.subheader("Sources")
        for c in citations:
            page = c["evidence_page_num"]
            st.markdown(
                f"**{E.plain(c['company'])} {E.plain(str(c['doc_type']).upper())} {c['doc_period']}**, "
                f"PDF page {page + 1}. [Open this page]({E.pdf_link(c['doc_link'], page)})")
            st.markdown("> " + E.plain(c["evidence_text"]).replace("\n", "\n> "))

    rows = last["rows"]
    if rows:
        st.subheader("Pages the search found")
        table = pd.DataFrame(rows).rename(columns={
            "rank": "Rank", "filing": "Filing", "pdf_page": "PDF page", "score": "Score", "cited": "Cited"})
        if table["Rank"].isna().all():
            table = table.drop(columns="Rank")
        st.dataframe(table, hide_index=True, width="stretch")

    with st.expander("Raw JSON (the pipeline's exact output)"):
        st.caption("Page numbers here are 0-based, as in the dataset. Add 1 for the PDF page.")
        st.json(response)

    if last["example_id"]:
        with st.expander("Answer key (benchmark)"):
            key = E.answer_key(last["example_id"])
            st.markdown(f"**Benchmark answer:** {E.plain(key['answer'])}")
            st.caption(f"Evidence: {E.plain(key['doc_name'])}, PDF page(s) "
                       f"{', '.join(str(p + 1) for p in key['pages'])}.")
            cited_gold = any(c["doc_name"] == key["doc_name"] and c["evidence_page_num"] in key["pages"]
                             for c in citations)
            st.caption("The answer cites a gold evidence page." if cited_gold
                       else "The answer doesn't cite a gold evidence page.")


if "notice" in st.session_state:
    kind, text = st.session_state["notice"]
    getattr(st, kind)(text)
if "last" in st.session_state:
    show_answer(st.session_state["last"])
