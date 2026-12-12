# FinanceBench RAG: master findings

Retail 1A, Break Through Tech AI Studio, Fall 2026. Status as of 2026-12-11. Updates the October 17 master document for the challenge advisor.

**Bottom line:** on the 111 development questions, our best setup (dense retrieval with a statement boost, qwen3:14b with thinking) answers 70 correctly by hand grading (63.1%), above the 55% answer target. Retrieval finds a gold evidence page in the top 5 for 63.1% of questions, still short of the 70% target. Nothing has been run on the frozen test set yet, so every number here is a development result.

## Data

| | Questions | Filings |
|---|---:|---:|
| Development | 111 | 58 |
| Frozen test | 39 | 26 |

The 150-question public FinanceBench sample covers 84 filings from 32 companies, split by filing (seed 42) so no filing is on both sides. 112 questions are about 10-Ks. 35 of the 150 need two or three evidence passages. Of the 100 questions with a reasoning label, 67 involve numerical reasoning. Details: [dataset_description.md](dataset_description.md).

Three properties shaped the design:

- **Tables carry the answers.** Most metric questions are answered by one row of a financial statement, and units often appear only in the table header.
- **Pages are the citation unit.** Every chunk stays inside one page, so a retrieved chunk maps straight to a gold `evidence_page_num`.
- **Filings differ a lot.** 8-Ks can be 150+ pages of legal text; earnings releases are short but full of reconciliation tables.

## Benchmarks against targets

| Metric | Target | BM25 baseline | Best so far (dev) |
|---|---:|---:|---:|
| Gold page in top 5 | 70% | 23.4% | 63.1% (dense + statement boost, run 19) |
| Answer accuracy, hand-graded | 55% | not reported | 63.1%, 70/111 (run 22, thinking on); 56.8% without thinking (run 19) |
| Gold page cited in the answer | 85% | not reported | 55.9% (run 22) |
| Unsupported answers | under 10% | not measured | not measured yet |

"Gold page cited" counts answers whose citations include a gold evidence page. It is stricter than the original citation-correctness target, which still needs a scoring rule (open question 2).

## What moved the numbers

| Run | Change | Gold page in top 5 | Correct (of 111) | Seconds per question |
|---|---|---:|---:|---:|
| Task 10 | BM25, page chunks | 23.4% | not graded | |
| Task 10 | Dense, bge-base-en-v1.5 | 50.5% | | |
| 18 | Dense + qwen3:14b (Mac) | 50.5% | 54 | 52.1 |
| 19 | + statement-aware boost | 63.1% | 63 | 43.1 |
| 22 | + thinking, 16k context | 63.1% | 70 | 120.5 |

- **Dense retrieval roughly doubled retrieval** over BM25 (23.4% to 50.5% Hit@5). Hybrid fusion and a cross-encoder reranker did not beat dense alone.
- **The statement boost was the biggest single gain:** +12.6 points of retrieval and +9 correct answers.
- **Thinking adds 7 correct answers at 2.8x the time.** On a Colab T4, qwen3:14b takes 21 s per question without thinking and 59 s with it (Task 4). Search takes 0.05 s; nearly all the time is the model.
- **Abstention works but costs coverage.** qwen3:14b declined 23 of 111 questions in run 22, against 5 for qwen3:8b in the earlier comparison.

## Table-aware ingestion

A second ingestion path (`src/ingest`, pdfplumber) keeps tables as rows with captions and units. On all 58 dev filings:

- It keeps 5,584 of the 5,588 gold-evidence numbers on their pages (99.9%), against 5,553 (99.4%) for the current pypdf text. 139 of 140 evidence pages keep every number, against 136.
- With BM25, adding a metadata header to each passage helps (25.2% Hit@5 against 23.4% for page chunks; domain-relevant questions 27.8% against 19.4%). Table-only passages hurt metric questions (13.5% against 21.6%), likely because a table row lacks the statement words a keyword query matches.
- It has not been tried with dense retrieval or the answer model yet.

Code, tests and the full comparison: README section "Table-aware ingestion" and [results/ingest_compare.csv](../results/ingest_compare.csv).

## Progress

| Area | Status |
|---|---|
| Data, split, frozen-test isolation | Done |
| Page extraction and chunking (pypdf) | Done, the team default |
| Table-aware extraction and chunking (pdfplumber) | Done, full dev corpus |
| BM25, dense, hybrid, rerank comparison | Done |
| Grounded answers with page citations | Done |
| Abstention policy | Done, tuned on dev only |
| Statement boost and thinking mode | In PR #52 |
| Cost and latency (Task 4) | In PR #52 |
| Streamlit demo app | In PR #53 |
| Frozen-test evaluation | Infrastructure done, not run |

## Plan forward

1. Merge PR #52 (tuning) and PR #53 (demo app).
2. Try table-aware `embed_text` passages with dense retrieval and the statement boost.
3. Measure unsupported answers and set the citation scoring rule.
4. Freeze one configuration and run it once on the 39 frozen-test questions.
5. Report test Hit@5, answer accuracy and citation results against the four targets.

## Risks

- **Retrieval caps accuracy.** When search misses the gold page (37% of dev questions in run 19), the model never sees the evidence.
- **Multi-page questions.** In a 48-question subset, no setup found every gold page for every multi-page question.
- **Dev numbers may not hold on test.** The boost and abstention threshold were tuned on dev; only the frozen test can confirm them.
- **Hand grading.** Answer accuracy is graded by hand, not by a fixed script, so close calls can vary between graders.

## Questions for the advisor

1. Is 70% Hit@5 still the right retrieval target, given that 63% retrieval already gives 63% answer accuracy?
2. How should citation correctness be scored: any gold page cited, all gold pages cited, or the quote found on the cited page?
3. Should the final configuration use thinking mode (+7 correct, 2.8x the time) or the faster default?
4. For the test run, should questions where we abstain count as wrong or be reported separately?
