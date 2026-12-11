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

Your browser opens the page at `http://localhost:8501`. Press **Control + C** in the terminal to stop it.

- **First launch:** the page builds the search index by turning all 7,997 pages into vectors (several minutes; about 4.5 minutes on a Colab T4). It saves them to `data/processed/dense_cache/` (ignored by git).
- **Later launches:** the index loads from that file in seconds. Changing the chunk file or the embedding model builds a fresh one automatically.
- **First question:** Ollama loads qwen3:14b into memory, which adds up to a minute. Ask one question before you present.

## What it does

| Setting | What happens |
|---|---|
| **Live**, thinking off | Run 19 settings: dense bge-base search with the statement boost, top 5 pages, qwen3:14b, 8,192-token window. About 45 s per question on the M5 MacBook Air; 63/111 dev questions correct. |
| **Live**, thinking on | Run 22 settings: the same, plus thinking and a 16,384-token window. About 2 minutes per question; 70/111 correct. The first question after switching reloads the model. |
| **Replay** | Shows the saved answer for an example question from run 19 (thinking off) or run 22 (thinking on), instantly. Use it as a backup if a live answer is too slow. |

- **Questions:** pick a development-set example or type your own. Name the company and fiscal year. If no indexed company matches, the page warns that every filing was searched, because the answer could then come from the wrong company. The sidebar lists the indexed companies and years.
- **The answer:** either an answer with its sources (filing, PDF page, exact quote, link to the page) or "Not enough evidence" when the pipeline abstains. Calculation steps appear when the model shows them.
- **Pages the search found:** all 5 retrieved pages with their scores, and which ones the answer cites.
- **Raw JSON:** the pipeline's response exactly as `docs/response_structure.md` defines it (0-based page numbers).
- **Answer key:** for example questions only, the benchmark answer and whether the answer cites a gold evidence page.

PDF page numbers on the page are the dataset's 0-based page plus 1.

## Privacy and the test set

- Streamlit's usage statistics and its first-launch email prompt are turned off in `.streamlit/config.toml`.
- The app only listens on `localhost`, so nobody else on the same Wi-Fi can open it.
- Questions are never saved, logged or printed by the app.
- Only development questions are offered, graded or replayed. The frozen test ID file is never opened, and test filings are not in the index.

## Tips for a live demo

- Launch the app and ask one question a few minutes before you present, so the index and the model are already loaded.
- While an answer is being written, the inputs are locked so a stray click can't start a second answer. Don't refresh the browser tab during an answer: the model would keep working on the old one.
- If the search index can't load (for example, no internet for a first launch), the page still opens in Replay mode.
- Keep the Mac plugged in. A long answer with thinking on can take over 2 minutes.

## Tests

```bash
python -m pytest tests/test_demo_engine.py tests/test_demo_app.py -q
```

They use tiny made-up pages, a stand-in embedding model and the pipeline's fake LLM: no PDFs, no model download, no Ollama.
