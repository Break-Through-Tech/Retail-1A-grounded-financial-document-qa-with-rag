"""Retail 1A demo app (Issue #43): ask a question, get a grounded answer from the filings.

Run from the repository root, with Ollama open:

    streamlit run app.py

The first launch builds the search index (a few minutes) and saves it; later launches
load it in seconds. All logic lives in src/demo/engine.py; this file is only the page.
The theme and fonts are in .streamlit/ and static/fonts/. Questions are never saved or logged.
"""

from __future__ import annotations

import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import altair as alt
import pandas as pd
import streamlit as st

import src.demo.engine as E

st.set_page_config(page_title="Grounded Financial Q&A", layout="wide")

# Quotes from a filing read as quotes: serif italic with a green rule (IBM Plex Serif is
# bundled in static/fonts and declared in .streamlit/config.toml).
st.html("""<style>
[data-testid="stMarkdownContainer"] blockquote {
  font-family: "IBM Plex Serif", Georgia, serif; font-style: italic;
  border-left: 3px solid #2F855A; margin: 0.35rem 0 0.15rem; padding: 0.1rem 0 0.1rem 0.9rem;
}
</style>""")

THINKING_NOTE = {
    False: "Faster. Usually under a minute.",
    True: "Reasons step by step first. Better for math and multi-step questions. Takes 1–2 minutes.",
}
RUN_NAME = {False: "run 19 (thinking off)", True: "run 22 (thinking on)"}
AVATAR = {"user": ":material/person:", "assistant": ":material/account_balance:"}
CHART_COLORS = {   # cited vs not cited; checked for contrast and color-blind separation per theme
    "dark": ["#4FB582", "#6B7A8C"],
    "light": ["#2F855A", "#7A8694"],
}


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


@st.cache_resource(show_spinner=False)
def get_replay_meta(think: bool) -> dict:
    return E.load_replay_meta(think)


@st.cache_resource(show_spinner=False)
def get_worker() -> ThreadPoolExecutor:
    """One background worker for model calls: the page stays free to run its timer, and
    questions from two browser tabs wait their turn instead of competing for the GPU."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="answer")


# ---------------------------------------------------------------- callbacks (run before the page)

def clear_answer() -> None:
    st.session_state.pop("last", None)
    st.session_state.pop("notice", None)


def question_edited() -> None:
    """A typed question is no longer the chosen example, so stop showing that example."""
    clear_answer()
    chosen = EXAMPLES.get(st.session_state.get("example") or "")
    if chosen and chosen.question.strip() != (st.session_state.get("question") or "").strip():
        st.session_state["example"] = None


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
    st.header("Settings")
    mode = st.radio("Mode", ["Live", "Replay"], key="mode", horizontal=True, on_change=clear_answer,
                    disabled=busy or engine is None,
                    help="Live asks the model now. Replay shows an answer saved during testing, "
                         "instantly, for the example questions.")
    think = st.toggle("Thinking mode", key="think", on_change=clear_answer, disabled=busy,
                      help="Turn this on for questions that need a calculation, like a ratio "
                           "or a year-over-year change.")
    st.caption(THINKING_NOTE[think])

    st.markdown("**Status**")
    ollama_ok, ollama_message = E.ollama_status()
    index_line = (f":green[●] Search index ready ({count(len(engine.chunks), 'page')})" if engine is not None
                  else ":red[●] Search index didn't load: Replay only")
    st.markdown(f"{index_line}  \n:{'green' if ollama_ok else 'red'}[●] {E.plain(ollama_message)}")

    if engine is not None:
        with st.expander("What can I ask about?"):
            years = defaultdict(set)
            for company, year, _doc in E.indexed_filings(engine.chunks):
                years[company].add(year)
            st.markdown("\n".join(f"- {E.plain(company)}: {', '.join(map(str, sorted(ys)))}"
                                  for company, ys in sorted(years.items(), key=lambda kv: kv[0].lower())))
            st.caption("Name the company and the fiscal year in your question.")

    st.caption("Retail 1A team, Break Through Tech AI Studio, Fall 2026")


# ---------------------------------------------------------------- header

st.title("Grounded Financial Q&A")
st.subheader("Ask a question about a company's SEC filing.", anchor=False)
st.markdown("Every answer comes only from the filing's own pages and cites them. If the pages don't "
            "support an answer, it says so instead of guessing. Name the company and fiscal year. "
            "See \"What can I ask about?\" in the sidebar.")
if load_error:
    st.error(f"The search index couldn't load, so only Replay works right now. {load_error}")

left, right = st.columns([5, 4], gap="large")


# ---------------------------------------------------------------- left: the question

with left:
    st.text_area("Your question", key="question", height=90, on_change=question_edited, disabled=busy,
                 placeholder="What was 3M's capital expenditure in FY2018?")
    st.selectbox(
        "Or try an example", options=list(EXAMPLES), index=None, key="example", on_change=fill_question,
        format_func=lambda fid: f"{EXAMPLES[fid].company}: {EXAMPLES[fid].question}"[:120],
        placeholder="Choose a benchmark question", disabled=busy,
    )
    st.button("Ask" if mode == "Live" else "Show saved answer", key="ask", type="primary",
              on_click=start_ask, disabled=busy)
    # Separate slots, so a new question never shows under the previous answer while it waits.
    pending_slot = st.empty()
    answer_slot = st.empty()

with right:
    details_slot = st.empty()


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
            details = E.run_details(response, think, scope, saved=get_replay_meta(think))
        except Exception as error:
            st.session_state["notice"] = ("error", f"Couldn't read the saved answers: {type(error).__name__}: {error}")
            return
        st.session_state["last"] = {
            "question": question, "example_id": example.financebench_id, "source": "replay",
            "think": think, "response": response, "rows": E.pages_table(response), "scope": scope,
            "details": details}
        return
    if not question:
        st.session_state["notice"] = ("info", "Type a question or pick an example.")
        return
    if not ollama_ok:
        st.session_state["notice"] = ("error", ollama_message)
        return
    llm = get_llm(think)
    started = time.monotonic()
    with st.chat_message("user", avatar=AVATAR["user"]):
        st.markdown(E.plain(question))
    with st.chat_message("assistant", avatar=AVATAR["assistant"]):
        with st.status(E.wait_label(0, think)) as status:
            job = get_worker().submit(E.ask, engine, question, llm, example)
            while not job.done():   # the timer: the answer runs on the worker, the page counts
                status.update(label=E.wait_label(time.monotonic() - started, think))
                time.sleep(0.5)
    try:
        result = job.result()
    except Exception as error:
        st.session_state["notice"] = (
            "error", f"Something went wrong while answering: {type(error).__name__}: {error}")
        return
    st.session_state["last"] = {
        "question": question, "example_id": example.financebench_id if example else None,
        "source": "live", "think": think, "response": result.response,
        "rows": E.pages_table(result.response, result.found), "scope": scope,
        "details": E.run_details(result.response, think, scope, answer=result)}


if st.session_state.pop("pending", False):
    answer_slot.empty()     # clear the previous answer and details for the whole wait
    details_slot.empty()
    with pending_slot.container():
        try:
            answer_now()
        except Exception as error:   # show it, never lose it behind the rerun below
            st.session_state["notice"] = ("error", f"Something went wrong: {type(error).__name__}: {error}")
    st.rerun()   # draw the page again with the inputs unlocked and the answer below


# ---------------------------------------------------------------- left: the answer

def show_scope(scope: E.Scope | None) -> None:
    if scope is None:
        return
    guide = "See \"What can I ask about?\" in the sidebar for the companies covered"
    if scope.searched_everything and not scope.companies:
        st.warning("No company in the index matched your question, so every filing was searched "
                   f"and the answer may come from the wrong company. {guide}, and name one with a year.")
    elif scope.searched_everything:
        st.warning(f"No indexed filing matched {E.plain(', '.join(scope.companies))} in "
                   f"{years_text(scope.years)}, so every filing was searched.")
    elif not scope.companies:
        st.warning(f"No company in the index matched your question, so every {years_text(scope.years)} "
                   f"filing was searched ({count(len(scope.filings), 'filing')}) and the answer may come "
                   f"from the wrong company. {guide}.")
    else:
        what = ", ".join(scope.companies) + (f" in {years_text(scope.years)}" if scope.years else "")
        st.caption(f"Searched {E.plain(what)}: {count(len(scope.filings), 'filing')}.")


def show_answer(last: dict) -> None:
    response = last["response"]
    citations = response.get("citations") or []
    with st.chat_message("user", avatar=AVATAR["user"]):
        st.markdown(E.plain(last["question"]))
    with st.chat_message("assistant", avatar=AVATAR["assistant"]):
        show_scope(last["scope"])
        if "error" in response:
            st.error(f"The model's reply couldn't be used: {E.plain(response['error'])}")
        elif response.get("abstained"):
            st.warning("**Not enough evidence.** The retrieved pages don't support an answer, "
                       "so the system declined instead of guessing.")
        elif not (response.get("answer") or "").strip():
            st.warning("The model cited pages but wrote no answer. Try again, or turn on thinking mode.")
        elif last["scope"] is not None and not E.company_confirmed(last["scope"]):
            source = (f"This comes from the {E.plain(citations[0]['company'])} "
                      f"{E.doc_label(citations[0]['doc_type'])} {citations[0]['doc_period']} filing, "
                      "but your question" if citations else "Your question")
            st.warning(f"**Unconfirmed company.** {E.plain(response['answer'])}\n\n"
                       f"{source} didn't pin down a company in the index. Check that it's the company you meant.")
        else:
            st.success(E.plain(response["answer"]))

        seconds = (response.get("latency_ms") or 0) / 1000
        timing = (f"Answered in {seconds:.0f} seconds" if last["source"] == "live"
                  else f"Saved answer from {RUN_NAME[last['think']]}; it took {seconds:.0f} seconds when recorded")
        st.caption(f"{timing}. Thinking mode {'on' if last['think'] else 'off'}.")

        steps = (response.get("calculation") or {}).get("steps") or []
        if steps:
            st.markdown("**Calculation**")
            st.markdown("\n".join(f"{n}. {E.plain(step)}" for n, step in enumerate(steps, start=1)))

        if citations:
            st.markdown("**Sources**")
            for c in citations:
                page = c["evidence_page_num"]
                st.markdown(f"**{E.plain(c['company'])} {E.doc_label(c['doc_type'])} {c['doc_period']}**")
                quote = " ".join(E.plain(c["evidence_text"]).split())
                st.markdown(f"> “{quote}”")
                st.caption(f"From the filing, PDF page {page + 1}. "
                           f"[Open this page]({E.pdf_link(c['doc_link'], page)})")


# ---------------------------------------------------------------- right: the details

def score_chart(rows: list[dict]) -> alt.Chart | None:
    """Horizontal bars of the retrieved pages' search scores, cited pages highlighted."""
    scored = [r for r in rows if r["score"] is not None]
    if len(scored) < 2:   # a replay knows only the cited page's score: one bar says nothing
        return None
    data = pd.DataFrame({
        "page": E.page_labels(scored),
        "score": [float(r["score"]) for r in scored],
        "status": ["Cited" if r["cited"] else "Not cited" for r in scored],
    })
    mode_name = getattr(st.context.theme, "type", None) or "dark"
    return alt.Chart(data).mark_bar(cornerRadiusEnd=4, height=14).encode(
        x=alt.X("score:Q", title="Search score"),
        y=alt.Y("page:N", sort=None, title=None, axis=alt.Axis(labelLimit=0)),   # never cut labels
        color=alt.Color("status:N", title=None, legend=alt.Legend(orient="bottom"),
                        scale=alt.Scale(domain=["Cited", "Not cited"], range=CHART_COLORS.get(mode_name, CHART_COLORS["dark"]))),
        tooltip=[alt.Tooltip("page:N", title="Page"), alt.Tooltip("score:Q", title="Score", format=".4f"),
                 alt.Tooltip("status:N", title="Status")],
    ).properties(height=32 * len(data) + 110)   # the height includes the axis and legend


def show_details(last: dict) -> None:
    response = last["response"]
    st.subheader("Details", anchor=False)

    rows = last["rows"]
    if rows:
        with st.expander("Pages the search found", expanded=True):
            chart = score_chart(rows)
            if chart is not None:
                st.altair_chart(chart, width="stretch")
            table = pd.DataFrame(rows).rename(columns={
                "rank": "Rank", "filing": "Filing", "pdf_page": "PDF page", "score": "Score", "cited": "Cited"})
            table = table[["Rank", "PDF page", "Score", "Cited", "Filing"]]   # long names last
            if table["Rank"].isna().all():
                table = table.drop(columns="Rank")
            table["Score"] = [f"{s:.4f}" if pd.notna(s) else "" for s in table["Score"]]
            st.dataframe(table, hide_index=True, width="stretch")

    with st.expander("Run details"):
        st.markdown("  \n".join(f"**{E.plain(k)}:** {E.plain(v)}" for k, v in last["details"]))

    if last["example_id"]:
        with st.expander("Answer key (benchmark)"):
            key = E.answer_key(last["example_id"])
            citations = response.get("citations") or []
            st.markdown(f"**Benchmark answer:** {E.plain(key['answer'])}")
            st.caption(f"Evidence: {E.plain(key['doc_name'])}, PDF page(s) "
                       f"{', '.join(str(p + 1) for p in key['pages'])}.")
            cited_gold = any(c["doc_name"] == key["doc_name"] and c["evidence_page_num"] in key["pages"]
                             for c in citations)
            st.caption("Search found the gold page." if E.gold_page_found(rows, key)
                       else "Search didn't find the gold page, so the model never saw the evidence.")
            st.caption("The answer cites a gold evidence page." if cited_gold
                       else "The answer doesn't cite a gold evidence page.")

    with st.expander("Raw JSON"):
        st.caption("The pipeline's exact output. Page numbers here are 0-based, as in the dataset.")
        st.json(response)


with answer_slot.container():
    if "notice" in st.session_state:
        kind, text = st.session_state["notice"]
        getattr(st, kind)(text)
    if "last" in st.session_state:
        show_answer(st.session_state["last"])

with details_slot.container():
    if "last" in st.session_state:
        show_details(st.session_state["last"])
    else:
        st.caption("Details about the search and the model appear here after an answer.")
