# Demo app (Issue #43)

A web page for asking the RAG pipeline a question and seeing its grounded answer, the pages it cites, and its exact JSON output. Built with [Streamlit](https://streamlit.io). The page is `app.py`; its logic is `src/demo/engine.py`.

## Before the first launch

You need what the pipeline needs (see `docs/pipeline_doc.md`):

1. The page chunks: `data/processed/chunks_page.jsonl` (from `download_pdfs.py`, `extract_text.py`, `chunk.py`).
2. Ollama running, with the answer model downloaded: `ollama pull qwen3:14b`.
3. The Python packages: `pip install -r requirements.txt` (this adds `streamlit`).

## Run it

From the repository root, with the virtual environment active:

```bash
streamlit run app.py
```

Your browser opens the page at `http://localhost:8501`. The terminal doesn't print that address, because the setting that hides Streamlit's "Help agents write better apps" pop-up hides it too. Press **Control + C** in the terminal to stop the app.

- **Projector backup:** the app uses a dark theme. If a projector washes it out, stop the app and launch it in light colors instead (one line):
  ```bash
  streamlit run app.py --theme.base light --theme.backgroundColor "#FFFFFF" --theme.secondaryBackgroundColor "#F1F4F2" --theme.textColor "#1B232C" --theme.borderColor "#CBD5D0" --theme.primaryColor "#2F855A" --theme.linkColor "#23704A" --theme.dataframeHeaderBackgroundColor "#F1F4F2"
  ```
- **First launch:** the page builds the search index by turning all 7,997 pages into vectors (several minutes; about 4.5 minutes on a Colab T4). It saves them to `data/processed/dense_cache/` (ignored by git).
- **Later launches:** the index loads from that file in seconds. Changing the chunk file or the embedding model builds a fresh one automatically.
- **First question:** Ollama loads qwen3:14b into memory, which adds up to a minute. Ollama unloads it again after 5 idle minutes, so ask one question within 5 minutes of presenting.

## What it does

| Setting | What happens |
|---|---|
| **Live**, thinking off | Run 19 settings: dense bge-base search with the statement boost, top 5 pages, qwen3:14b, 8,192-token window. About 45 s per question on the M5 MacBook Air; 63/111 dev questions correct. |
| **Live**, thinking on | Run 22 settings: the same, plus thinking and a 16,384-token window. About 2 minutes per question; 70/111 correct. The first question after switching reloads the model. |
| **Replay** | Shows the saved answer for an example question from run 19 (thinking off) or run 22 (thinking on), instantly. Use it as a backup if a live answer is too slow. |

- **Questions:** pick a development-set example or type your own. Editing an example's text turns it into your own question and clears the example. The list starts with five questions that were answered correctly in both run 19 and run 22. Name the company and fiscal year. If no indexed company matches, the page warns that every filing was searched, because the answer could then come from the wrong company. The sidebar lists the indexed companies and years.
- **While it answers:** the answer bubble shows a running timer ("Thinking… 0:42" or "Writing the answer… 0:12"), and the inputs stay locked.
- **The answer** shows as a short chat exchange (your question, then the answer): either an answer with its sources (filing, PDF page, exact quote, link to the page) or "Not enough evidence" when the pipeline abstains. Calculation steps appear when the model shows them. If the question didn't pin down a company in the index, the answer is shown in amber as **Unconfirmed company**, with the filing it came from, instead of in green.
- **Details column (right):** *Pages the search found* (a bar chart of the 5 pages' search scores, cited pages in green, plus the table), *Run details* (model, thinking mode, context window, prompt size, pages that fit in the prompt, search and model time, filings searched), the *Answer key* and the *Raw JSON*, the pipeline's response exactly as `docs/response_structure.md` defines it (0-based page numbers). In a narrow window the column drops below the answer.
- **Answer key:** for example questions only, the benchmark answer, whether search found the gold evidence page (if not, the model never saw the evidence), and whether the answer cites it.

PDF page numbers on the page are the dataset's 0-based page plus 1.

## Privacy and the test set

- Streamlit's usage statistics and its first-launch email prompt are turned off in `.streamlit/config.toml`.
- The app only listens on `localhost`, so nobody else on the same Wi-Fi can open it.
- Questions are never saved, logged or printed by the app.
- Only development questions are offered, graded or replayed. The frozen test ID file is never opened, and test filings are not in the index.

## Tips for a live demo

- Launch the app and ask one question within 5 minutes of presenting, so the index and the model are already loaded.
- While an answer is being written, the inputs are locked so a stray click can't start a second answer. Don't refresh the browser tab during an answer: the model would keep working on the old one.
- If the search index can't load (for example, no internet for a first launch), the page still opens in Replay mode.
- Keep the Mac plugged in. A long answer with thinking on can take over 2 minutes.

## Tests

```bash
python -m pytest tests/test_demo_engine.py tests/test_demo_app.py -q
```

They use tiny made-up pages, a stand-in embedding model and the pipeline's fake LLM: no PDFs, no model download, no Ollama.

## Look and feel

- Theme colors are in `.streamlit/config.toml` (`[theme]`). The light backup overrides them from the command line (see *Projector backup* above).
- Fonts are IBM Plex Sans and IBM Plex Serif (for quotes), bundled in `static/fonts/` under the SIL Open Font License (`static/fonts/OFL.txt`) and served by Streamlit's static file serving, so the page needs no internet.
