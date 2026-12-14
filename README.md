# Grounded Financial Document QA with RAG
 
**Break Through Tech AI Studio, Fall 2026 | Retail 1A**
 
This repository implements a grounded question-answering system for public financial filings and their tables. Answers come from the filing text, not from the model's memory, and every answer carries page citations. The system combines document ingestion, page-level chunking, BM25 and dense retrieval, statement-aware retrieval boosting, source-aware response formatting, and insufficient-evidence abstention for the FinanceBench benchmark. It also includes a Streamlit app for asking questions live or replaying saved development-set answers.
 
## Team Members
 
| Name | GitHub Handle | Repository contributions |
|---|---|---|
| Benita Benjamin | [@12b12](https://github.com/12b12) | Dense retrieval, model revision, error analysis, and input/output structuring |
| Marceliott Encarnacion | [@marceliottencarnacion](https://github.com/marceliottencarnacion) | Data verification, pipeline construction, tuning, and Streamlit |
| Kerwyn Jean | [@kjean230](https://github.com/kjean230) | Baseline computation, vector indexing, and training set creation |
| Anjena Raja | [@Anjena-Raja](https://github.com/Anjena-Raja) | Insufficient evidence behavior, reranker implementation, and baseline research|
| Shruti Senthilram | [@shrutisenthilram](https://github.com/shrutisenthilram) | PDF parsing while maintaining document structure and format context |
| Maanveer Singh | [@mannyS04](https://github.com/mannyS04) | Data understanding, chunking comparisons, and logging implementation |
| Kanishka Yadav | [@kanishkay](https://github.com/kanishkay) | Data understanding, metric code implementation, and evaluation metric computation |
 
 
## Project Highlights
 
- Created a deterministic, filing-level development/test split: 111 development questions across 58 filings and 39 frozen-test questions across 26 filings.
- Built a reproducible ingestion and chunking pipeline for PDF pages and overlapping 300-word/600-word chunks.
- Implemented Lucene-style BM25, exact FAISS cosine-similarity dense retrieval, hybrid reciprocal-rank fusion, and cross-encoder reranking.
- Compared retrieval models and chunk sizes using saved, per-question evaluation artifacts.
- Improved dense retrieval with a statement-aware boost: Hit@5 rose from 50.5% to 63.1% on the 111-question development set, a 39.7-point gain over the 23.4% BM25 baseline.
- Reached 63.1% answer accuracy (70 of 111) on the development set with `qwen3:14b` and thinking mode, above the 55% target. Citation correctness (share of quotes that appear word for word on the cited page) is 66%, below the 85% target.
- Added grounded responses with page citations and abstention when the model declines, retrieval is empty, or an answer lacks a citation. A separately implemented evidence policy supports pre-generation scope and confidence checks.
- Added a Streamlit demo with live and replay modes, answer citations, retrieved-page details, and raw JSON output. The model runs locally through Ollama, so documents stay in the user's own environment.
- Added frozen-test evaluation infrastructure that requires a clean worktree and validates corpus, split, configuration, and artifact hashes.
 
## Setup and Installation
 
### 1. Clone the repository
 
```bash
git clone https://github.com/Break-Through-Tech/Retail-1A-grounded-financial-document-qa-with-rag.git
cd Retail-1A-grounded-financial-document-qa-with-rag
```
 
### 2. Create a Python environment
 
Python 3.10 or newer is recommended. A virtual environment keeps the retrieval and test dependencies isolated:
 
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
 
The Python dependencies include pandas, NumPy, scikit-learn, Sentence Transformers, FAISS, pypdf, BeautifulSoup, Jupyter, Streamlit, and pytest.
 
### 3. Use the included dataset
 
The repository already includes `data/financebench_merged.jsonl`, a 150-row public FinanceBench sample (from the FinanceBench dataset on Hugging Face). It is pinned by SHA-256 and loaded by the split module. Verify it with:
 
```bash
shasum -a 256 data/financebench_merged.jsonl
```
 
Expected SHA-256:
 
```text
7a1c81789e0fd2f1c37057a7ec0097756d726b05e7228e68e57db8e18c54fd0b
```
 
See [data/README.md](data/README.md) for dataset provenance.
 
### 4. Download and process source PDFs
 
The public source PDFs are downloaded through the approved FinanceBench repository. The script reads only the development filing list and writes PDFs under `data/pdfs/`:
 
```bash
python src/download_pdfs.py
python src/extract_text.py
python src/chunk.py
```
 
This produces `data/processed/pages.jsonl` and page, 300-word, and 600-word chunk variants. The chunking stage only indexes development filings and never opens the frozen-test ID file.
 
### 5. Rebuild the development/test split
 
The committed split is reproducible and may be regenerated with:
 
```bash
python -m src.data.split --dry-run
python -m src.data.split
```
 
The split uses seed 42 and groups rows by `doc_name`, keeping all questions about the same filing on one side.
 
### 6. Run retrieval comparisons
 
Run one or more searches after processing the PDFs:
 
```bash
# BM25
python -m src.task10_compare --chunks page --retriever bm25
 
# Dense retrieval with a pinned embedding model
python -m src.task10_compare --chunks page --retriever dense \
  --model BAAI/bge-base-en-v1.5 \
  --revision a5beb1e3e68b9ab74eb54cfd186867f64f240e1a \
  --device cpu
 
# Hybrid BM25 + dense retrieval
python -m src.task10_compare --chunks page --retriever hybrid \
  --model BAAI/bge-base-en-v1.5 \
  --revision a5beb1e3e68b9ab74eb54cfd186867f64f240e1a \
  --device cpu
 
# Reranking
python -m src.task10_compare --chunks page --retriever rerank \
  --model BAAI/bge-small-en-v1.5 \
  --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a \
  --rerank-model cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --rerank-revision 233902d25c440f23af6f7d6e94d2946bac0bee0a \
  --device cpu
```
 
Use `--device mps` on Apple Silicon or `--device cuda` on CUDA-enabled hardware. Retrieval results are appended to [results/task10-comparison.csv](results/task10-comparison.csv).
 
To explore the dataset interactively, open [notebooks/01_explore_data.ipynb](notebooks/01_explore_data.ipynb).
 
### 7. Run tests
 
```bash
pytest -q
```
 
The test suite covers BM25, dense retrieval, embedding provenance, reranking, metrics, split isolation, response structure, abstention policy/tuning, and frozen-test evaluation.
 
### Optional answer-generation setup
 
Answer-model experiments used Ollama with Qwen3 models:
 
```bash
ollama pull qwen3:8b
ollama pull qwen3:14b
```
 
The pipeline and Streamlit demo use Ollama for local answer generation. The demo uses `qwen3:14b`; the earlier model comparison also used `qwen3:8b`. Ollama is an external runtime; it is not installed by `requirements.txt`. Start the Ollama app/service before using Live mode.
 
### Launch the Streamlit demo
 
After processing the development PDFs and installing the dependencies above, run:
 
```bash
streamlit run app.py
```
 
The app opens at `http://localhost:8501`. It builds a dense search index on first launch and caches it under `data/processed/dense_cache/`; later launches reuse the cache. Use Live mode to ask the model or Replay mode to show saved answers from runs 19 and 22. The app's built-in questions come from the development set, and it does not load the frozen-test IDs or filings. Users can also provide their own filings so that answers are based on the documents they supply. See [docs/demo_app.md](docs/demo_app.md) for setup details, modes, privacy notes, and troubleshooting.
 
## Project Overview
 
This project is part of the Break Through Tech AI Studio Retail 1A challenge. The objective is to build a retrievable, reproducible, and grounded QA system that helps users obtain answers from long public financial filings without inventing unsupported facts.
 
The working scope is single-document questions over filing text and text extracted from tables. The system accepts a natural-language question and returns either:
 
- A grounded answer, cited by filing and 0-based PDF page number, or
- An insufficient-evidence response with a structured abstention reason.
 
The implemented components separate:
 
1. Dataset splitting and validation
2. PDF extraction and chunk construction
3. Keyword, dense, hybrid, and reranked retrieval, with an optional statement-page boost
4. Evidence-scope and confidence checks in the separate abstention module
5. Answer generation, citation formatting, and model-side abstention in the demo pipeline
6. Development metrics and isolated frozen-test evaluation infrastructure
 
The demo's run-19/run-22 pipeline uses the statement boost and asks the generator to abstain when evidence is insufficient; the separate policy-based abstention component provides a pre-generation evidence check. The frozen-test evaluation infrastructure is available, but no frozen-test run has been completed.
 
### Pipeline architecture
 
Built once (offline): 58 development PDFs → text extraction with pypdf, per page → page chunks tagged with company and year → page index of `bge-base` vectors.
 
Every question (online): question → company + year filter → dense search (ranks by meaning) → statement boost (financial statements first) → top 5 pages, numbered [1]–[5] → `qwen3:14b` via Ollama → citation check (source number → page) → response that cites or abstains.
 
### Business impact
 
- Removes the need to manually identify details in long filings, saving hours of reading.
- Because answers come from the filing and not from memory (RAG), companies can use their own documents, and decisions rest on the information provided.
- Every answer includes citations, so a human can verify the output easily.
- Tailored to financial document analysis, including filings and their tables.
- Secure, since the model runs in its own environment (local Ollama).
- States when insufficient information is available, which also helps identify gaps in a company's documentation.
 
## Data Exploration
 
The primary dataset is the public 150-row FinanceBench JSONL sample (from Hugging Face). Because there are only 150 rows, the team had to be judicious about how data was used for development and testing. A row includes:
 
- Stable question ID
- Company, filing name, period, and filing type
- Question and question category
- Gold answer and human justification
- Gold evidence passage and 0-based page number
- Source-document URL
- GICS sector
 
The split contains 111 development rows and 39 frozen-test rows across 84 source filings. It is partitioned by `doc_name`; no filing appears on both sides. The split uses `question_type` and `doc_type` as balancing strata and has a fixed SHA-256, seed, and 40-row target test size.
 
| Split | Questions | Filings |
|---|---:|---:|
| Development | 111 | 58 |
| Frozen test | 39 | 26 |
 
Dataset composition (all 150 rows):
 
- Document types: 112 10-K, 15 10-Q, 14 earnings releases, 9 8-K. The 10-K filings carry all three question types (50 metrics-generated, 48 domain-relevant, 14 novel-generated); the other document types are almost entirely novel-generated.
- GICS sectors: 9 of 11 sectors are represented, led by Consumer Discretionary (30 questions), Consumer Staples (23), and Information Technology (22).
- Filing periods span fiscal years 2015 to 2024, with 66% from 2022 onward (61 questions from 2022 alone).
 
Question distribution in the development split:
 
- 38 novel-generated
- 37 metrics-generated
- 36 domain-relevant
- 82 10-K questions
- 23 questions requiring evidence from two passages
- 3 questions requiring evidence from three passages
 
The exploration notebook [notebooks/01_explore_data.ipynb](notebooks/01_explore_data.ipynb) inspects the JSONL data and can be run with Jupyter.
 
### Chunking and preprocessing
 
Filings come as PDF, HTML, and plain text, so they are converted into one consistent JSON format. Text is extracted with pypdf, repeated headers, footers, and table-of-contents headings are removed, and broken line wraps are fixed. SEC section context is preserved, and chunks do not cross PDF page boundaries. Every chunk retains its filing name, page, section, company, fiscal year, filing type, period, and source URL, so answers can cite exact sources.
 
| Chunking strategy | Chunk definition | Use |
|---|---|---|
| Page | One complete extracted PDF page (7,997 pages in the demo corpus) | Default retrieval and demo |
| 300-word | 300-word windows with 50-word overlap | Comparison variant |
| 600-word | 600-word windows with 100-word overlap | Comparison variant |
 
The table-aware ingestion path below keeps tables as rows and columns instead of flattening them into text, and splits text into passages of about 250 words with 40 words of overlap between neighbors. The retrieval results reported in this README for the demo pipeline use page-level chunks.
 
The chunk format and reconstruction rules are documented in [docs/chunk_format.md](docs/chunk_format.md).
 
### Table-aware ingestion (`src/ingest`)
 
An alternative ingestion path built with pdfplumber. It sits next to `src/extract_text.py` and `src/chunk.py` and does not change them or any committed result. It is exploratory: it is not part of the demo pipeline, and its combination with dense retrieval has not yet been tested.
 
What it adds over the page-text pipeline:
 
- Tables are kept as rows (with `$`, `(` and `%` glued back onto their numbers), both for tables drawn with lines and for the unruled statement tables most filings use. Table text is not repeated in the body text.
- Running headers, footers and page numbers are removed, and words hyphenated across lines are rejoined.
- Every passage carries the base fields from [docs/chunk_format.md](docs/chunk_format.md) plus `content_type` (`text` or `table`), `caption`, `units` (millions, thousands or billions) and `embed_text` (a company, type, period, section and page header in front of the text, meant for embedding).
- Text passages are about 250 words with a 40-word overlap. Tables are never cut mid-row, and long tables repeat their header row. No passage crosses a page.
- A digit count before and after cleanup flags any page where numbers may have been lost or doubled. Pages with no text layer fall back to OCR if `pytesseract` and Tesseract are installed.
- Frozen-test filings are skipped. Like `src/chunk.py`, it reads only `dev_ids.txt`.
 
```bash
python src/download_pdfs.py
python -m src.ingest.run --workers 4          # all dev PDFs -> data/processed/ingest/
python -m src.ingest.run --docs 3M_2018_10K   # one filing
python -m src.ingest.compare                  # BM25: table-aware vs team chunks
pytest tests/test_ingest.py tests/test_ingest_compare.py -q
```
 
Output: `data/processed/ingest/chunks_cards.jsonl`, one `extracted/<doc_name>.json` per filing, and `report.json` with per-filing counts and flagged pages.
 
A first run on four filings, one of each type, is in [results/ingest_sample/](results/ingest_sample/) (report plus a few passages per filing); two runs gave byte-identical output.
 
**Results on all 58 development filings** (8,029 pages, 4,336 tables, 27,495 passages; per-filing report in [results/ingest_full/report.json](results/ingest_full/report.json)):
 
- **Extraction keeps the numbers.** Every gold evidence page of the 111 development questions (140 pages) is present. Of the 5,588 numbers with three or more digits in the gold evidence text, 5,584 (99.9%) appear in that page's passages, against 5,553 (99.4%) in the `extract_text.py` page text. 139 of 140 evidence pages keep every number, against 136 ([results/ingest_evidence_check.csv](results/ingest_evidence_check.csv)).
- **Flags are rare.** 96 pages (1.2%) in 23 filings are flagged `digit_mismatch`, and 32 pages are empty. 9 of the empty pages are scans in `AMCOR_2020_10K` (pages 178 to 186); with Tesseract installed, OCR reads them and adds 15 passages.
- **BM25 does not improve on table questions.** Same setup as `task10_compare` (111 dev questions, company/year filter, page rule), from `python -m src.ingest.compare` ([results/ingest_compare.csv](results/ingest_compare.csv)):
 
| Chunks | BM25 indexes | Hit@1 | Hit@5 | MRR@10 | Hit@5, first 5 different pages: metrics / domain / novel questions |
|---|---|---:|---:|---:|---|
| Page (team) | text | 11.7% | 23.4% | 17.9% | 21.6% / 19.4% / 28.9% |
| 300-word (team) | text | 11.7% | 26.1% | 18.8% | 27.0% / 19.4% / 34.2% |
| Table-aware | text | 9.0% | 18.9% | 13.2% | 8.1% / 16.7% / 34.2% |
| Table-aware | embed_text | 11.7% | 25.2% | 17.6% | 13.5% / 27.8% / 34.2% |
 
The page baseline reproduces the published 23.4%, so the numbers are comparable. The metadata header in `embed_text` adds 6.3 points of Hit@5 over plain text and lifts domain-relevant questions from 19.4% to 27.8%. Metrics-generated questions drop from 21.6% to 13.5%, likely because a table passage holds rows of numbers but not the words around the statement that a keyword query matches, and the table is split from its page's text. The next test is `embed_text` with dense retrieval, where row labels and headers carry meaning without exact word matches.
 
**Known limits:**
 
- A `digit_mismatch` page lost or doubled digits during extraction, for example where pdfplumber splits merged cells in the Amcor earnings release's reconciliation tables. The most flagged filings are `ADOBE_2016_10K` and `ADOBE_2017_10K` (14 pages each). Check flagged pages before relying on them.
- Extraction is slower than pypdf: about 45 seconds for the 160-page 3M 10-K, against about 17 seconds. All 58 filings took about 25 minutes with `--workers 2` in our run.
 
### Key data findings
 
- Gold evidence for 105 of 111 development questions is present in the extracted PDF text.
- BM25 performs well for questions using filing terminology but misses paraphrases such as “quick ratio,” “healthy liquidity profile,” and “customer concentration.”
- Numerical and logical-reasoning questions are difficult because the query often does not name the pages that contain the needed values.
- Page-level chunks were selected as the default: page chunks matched or beat 300/600-word chunks in the BM25 chunking comparison.
- Multi-page evidence remains a weakness. In a 48-question filing-downloaded subset, no tested setup found every gold page for every multi-page question.
 
## Model Development
 
### Retrieval
 
The baseline is Lucene-style Okapi BM25. Two keyword baselines were compared, TF-IDF and BM25. With the company/year filter on, BM25 found the right page in the top 5 for about 48% of questions versus about 25% for TF-IDF, so BM25 was chosen as the baseline. On all 111 development questions it reached 23.4% Hit@5.
 
BM25 configuration:
 
- K1: 1.2
- B: 0.75
- Lucene-style positive IDF
- NFKC normalization and case folding
- No stop-word removal or stemming
- Deterministic `(-score, chunk_id)` tie-breaking
 
Dense retrieval uses exact cosine similarity over a FAISS `IndexFlatIP` index, ranking pages by meaning rather than exact keywords. The evaluated dense model was `BAAI/bge-base-en-v1.5`, pinned to revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`. Dense retrieval helps with vocabulary differences between questions and financial documents.
 
Additional evaluated approaches were:
 
- BM25 + dense reciprocal-rank fusion
- BM25 + dense candidate generation followed by `cross-encoder/ms-marco-MiniLM-L-6-v2`
- 300-word and 600-word chunk variants
- Company and fiscal-year metadata filtering, which keeps only pages from the company and fiscal year the question names, so search cannot pull another company's or year's filing
 
The reranker did not improve over dense search in the 111-question development comparison.
 
The current demo configuration adds a statement-aware boost to dense retrieval: pages are labeled by the financial statement they contain, and pages likely to hold the statement requested are moved to the front of the candidate order. On the development set, this increased Hit@5 from 50.5% to 63.1% (70 of 111 questions). This is a development result and has not been measured on the frozen test set.
 
### Answer generation and abstention
 
The demo pipeline:
 
1. Retrieves candidate passages.
2. Applies the company/year filter and statement-aware boost.
3. Sends up to five pages to the answer model, constrained by its context window.
4. Formats citations from retrieved chunk metadata, so filing/page references are not invented by the model.
5. Abstains if retrieval is empty, the generator declines, or the answer has no citation.
 
The answer model is `qwen3:14b`, run locally through Ollama with a 16,384-token context window. It reads the top five pages, shows its math, and quotes each source. When search finds the gold page, `qwen3:14b` answers about 62% of questions correctly versus about 52% for `qwen3:8b`. Thinking mode, in which the model reasons step by step before answering, produced 70 versus 63 correct answers out of 111 at about 2.8 times the latency. Each question takes one model call.
 
The separate policy-based abstention component can reject out-of-scope or low-scoring evidence before generation and reports a confidence value. It is not the policy used by the demo's run-19/run-22 answer pipeline. The response format is documented in [docs/response_structure.md](docs/response_structure.md).
 
## Results and Key Findings
 
All headline numbers below are development-set results (n = 111), not frozen-test results.
 
### Overview
 
| Metric | Result | Target |
|---|---:|---:|
| Hit@5 (dense + statement boost) | 63.1% (up from 23.4% with BM25) | 70% |
| Answer accuracy (run 22) | 63.1% (70 of 111) | 55% |
| Citation correctness (quotes that appear word for word on the cited page) | 66% | 85% |
| MRR@10 (dense + statement boost) | 0.55 | — |
| Model calls per question | 1 | — |
 
### Retrieval comparison
 
| Method | Model | Hit@1 | Hit@5 | MRR@10 |
|---|---|---:|---:|---:|
| BM25 | — | 11.7% | 23.4% | 17.9% |
| Dense | `bge-small-en-v1.5` | 26.1% | 49.5% | 35.2% |
| Dense | `bge-base-en-v1.5` | 27.9% | 50.5% | 37.6% |
| Hybrid RRF | `bge-small` + BM25 | 18.0% | 38.7% | 27.9% |
| Rerank | `bge-small` + MS MARCO MiniLM | 18.9% | 46.8% | 31.0% |
 
These are the initial Task 10 retrieval comparisons, before adding the statement-aware boost. The best Task 10 result was dense retrieval with `bge-base-en-v1.5`, one-page chunks, and company/year filtering: a gold evidence page appeared in the top five for 56 of 111 development questions. The later demo runs improved this to 70 of 111 with the statement boost.
 
In an earlier 48-question subset, BM25 with company/year filtering achieved:
 
- Hit@1: 22.9%
- Hit@5: 47.9%
- MRR@10: 32.2%
 
This subset is smaller and is not directly comparable to the 111-question Task 10 run.
 
### Latest answer runs
 
The latest full development-set answer runs use dense `bge-base-en-v1.5` retrieval, the statement boost, five pages, and `qwen3:14b`. Run 19 uses an 8,192-token context without thinking; run 22 enables thinking with a 16,384-token context. Hand grading covers all 111 development questions.
 
| Run | Thinking | Gold page retrieved | Gold page cited | Answered / abstained | Correct | Partly correct | Wrong or abstained | Mean time per question (Mac) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 19 | Off | 70/111 (63.1%) | 60/111 (54.1%) | 92 / 19 | 63/111 (56.8%) | 8 | 40 | 43.1 s |
| 22 | On | 70/111 (63.1%) | 62/111 (55.9%) | 88 / 23 | 70/111 (63.1%) | 4 | 37 | 120.5 s |
 
Thinking improved the number of correct answers by seven, at about 2.8 times the latency on the M5 MacBook Air. On a Colab T4, the corresponding measured averages were 21.0 seconds per question without thinking and 59.1 seconds with thinking. See [docs/task4_cost_latency.md](docs/task4_cost_latency.md) for the timing methodology and caveats, and [docs/master_findings.md](docs/master_findings.md) for the current project summary.
 
### Results against challenge targets
 
On the development set, the statement-boosted configuration reached 63.1% Hit@5, below the 70% retrieval target. Run 22 reached 63.1% answer accuracy (70/111), above the 55% target. Citation correctness, measured as the share of quoted passages that appear word for word on the cited page, is 66%, below the 85% target. The separate 55.9% gold-page citation rate in run 22 measures whether the cited page is a gold evidence page. The unsupported-answer rate has not yet been measured. These are development results, not final test metrics.
 
## Areas of Improvement
 
| Area | Problem we measured | Next step |
|---|---|---|
| Search | The right page is found for 63% of questions; the boost does not help open-ended questions (segments, debt, narrative text) | Try a stronger embedding model (`bge-large`) and a reranker (`bge-reranker-base`) |
| Math | The model slips on multi-step division in ratio questions | Have the model write the formula and let Python compute the result |
| Speed | Thinking mode adds 7 correct answers but is 2.8× slower | Use thinking only on calculation questions |
 
Multi-page evidence also remains a challenge for standard Hit@k metrics.
 
## Next Steps
 
The Streamlit demo, end-to-end answer pipeline, and latency reporting are implemented. The main remaining work is:
 
1. Try `bge-large` embeddings and a `bge-reranker-base` reranker to improve retrieval on open-ended questions. The earlier MiniLM cross-encoder did not improve over dense search, so the new reranker needs its own development-set comparison.
2. Have the model write the formula and compute ratio results in Python, and enable thinking mode only on calculation questions to recover its accuracy gain at lower latency.
3. Prepare and validate the 26 frozen-test PDFs and isolated test corpus, then run one separately frozen configuration on the 39 frozen-test questions.
4. Report frozen-test Hit@1, Hit@5, MRR@10, and all-pages Hit@5; then complete answer and citation grading.
5. Measure the unsupported-answer rate, work toward the 85% citation-correctness target, and tune any thresholds on development data only.
6. Evaluate table-aware passages with dense retrieval and statement boosting, with particular attention to numerical and multi-page questions.
 
## Lessons Learned
 
- Teamwork across a seven-person group
- Working on a larger codebase
- Deploying a model
- Metrics and testing
- Documentation

## License

This project is listed under the MIT license. 
 
## References
 
- [FinanceBench: A New Benchmark for Financial Question Answering](https://arxiv.org/abs/2311.11944)
- [Patronus AI FinanceBench dataset](https://huggingface.co/datasets/PatronusAI/financebench)
- [Patronus AI FinanceBench source repository](https://github.com/patronus-ai/financebench)
- [Sentence Transformers semantic search](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
- [Sentence Transformers retrieve-and-rerank](https://sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)
 
## Acknowledgements
 
We thank Challenge Advisor Sai Sandeep Kantareddy, Coach Alexandra Ladyzhensky, and Break Through Tech for project guidance and support.
