# November Task #3: Error analysis

Maanveer Singh | Retail 1A | Updated December 12, 2026

Earlier tasks measured how often the system is right. This one asks why it is wrong. It covers the final setup (run 22): dense search with the statement boost, then qwen3:14b with thinking. Only the 111 development questions are used. The frozen test questions are never read.

To rerun Part 1: `python -m src.error_analysis` from the repository root. It needs all 58 dev filings (`src/download_pdfs.py`, `src/extract_text.py`, `src/chunk.py`).

## Main findings

1. Search is still the biggest source of errors. 28 of the 41 answers that were not correct had no gold page in the top 5.
2. Most search misses are close. For 31 of the 41 missed questions the gold page is ranked 6 to 50. It is in the top 50 for 101 of 111 questions (91%).
3. The statement boost fixed the questions it was built for. Questions that name a statement are found 38 of 39 times. Questions with no statement are found 17 of 43 times.
4. Earnings releases are never found (0 of 11).
5. When search finds a gold page, the model is right 57 of 70 times (81%). When it does not, 13 of 41 (32%).

## Part 1: Why search misses

Setup: page chunks, company/year filter on, top 5. Each question gets one cause, checked in this order.

| Cause | Meaning | BM25 | Dense | Dense + boost |
|---|---|---|---|---|
| Found | A gold page is in the top 5 | 26 | 56 | 70 |
| Filter lost filing | The filter removed the right filing | 1 | 1 | 1 |
| Other filing in way | The page is top 5 inside its own filing, but pages from another filing the filter kept pushed it out | 11 | 6 | 8 |
| Near miss | The gold page is ranked 6 to 50 | 38 | 36 | 23 |
| Far miss | The gold page is ranked below 50 | 35 | 12 | 9 |

The 31 questions ranked 6 to 50 are the 23 near misses plus the 8 "other filing in way".

**What dense search fixed.** It matches meaning instead of exact words, so far misses fell from 35 to 12.

**What the boost fixed.** It gained 15 questions (13 near misses and 2 far misses) and lost 1.

**What is left.** 9 of the 41 misses are ranked 6 to 10, 10 are ranked 11 to 20, 12 are ranked 21 to 50, and 9 are lower. In the last one, the filter removed the filing: the question says "JnJ" and the filter looks for "Johnson".

**Other filing in way (8).** The filter kept more than one filing. Some questions write the year as "FY22", which the filter does not read. Others have two filings for the same company and year, such as MGM's 10-K and its earnings release.

### Hit@5 by kind of question (dense + boost)

| Kind | Questions | Found | Hit@5 |
|---|---|---|---|
| metrics-generated | 37 | 37 | 1.000 |
| domain-relevant | 36 | 18 | 0.500 |
| novel-generated | 38 | 15 | 0.395 |
| Names a statement | 39 | 38 | 0.974 |
| Names a concept tied to a statement | 29 | 15 | 0.517 |
| No statement | 43 | 17 | 0.395 |
| 8-K | 7 | 6 | 0.857 |
| 10-K | 82 | 60 | 0.732 |
| 10-Q | 11 | 4 | 0.364 |
| Earnings release | 11 | 0 | 0.000 |

Of the 11 earnings release misses, 5 are near misses, 4 are "other filing in way", 1 is a far miss and 1 is "filter lost filing".

## Part 2: Why answers are wrong

Source: run 22 (`results/mac-run-qwen3-14b-boost-think-answer-review.csv`). 70 answers are correct, 4 partly correct, 14 wrong and 23 abstained. I gave each of the 41 that were not correct one cause, by comparing the model's answer with the answer key. The labels are in `results/error_analysis/answer_error_labels.csv`.

| Cause | Answers | Example |
|---|---|---|
| Search miss, abstained | 18 | Gold page not in the top 5; the model said it could not answer |
| Search miss, answered anyway | 10 | Gold page not in the top 5; the model answered from other pages |
| Calculation error | 4 | Steps right, last division slightly off: 93.83 against 93.86 |
| Abstained with the evidence | 3 | The right answer was "none"; the model abstained instead |
| Only part of the evidence found | 3 | The question needs two pages; not all were in the top 5 |
| Wrong fact from the right page | 2 | Counted streaming content amortization as D&A |
| Misread the question | 1 | Compared 2017 with 2023 instead of year to year |

The two "search miss" rows and "only part of the evidence found" are search failures: 31 of the 41. The other 10 are model failures, made with the evidence in front of the model.

**Right without the gold page.** 13 of the 70 correct answers never saw a gold page. Accuracy compares the answer with the key and does not check the source. Another page may support the answer, or the model may have guessed. We have not checked.

### The four error types the project overview asks for

| Type | What we can say now |
|---|---|
| Retrieval misses | 41 of 111 questions at the search step |
| Calculation errors | 4 of the 41 answer errors |
| Unsupported claims | Not measured directly. The closest number: 10 of 111 answers (9%) were given without a gold page and were not correct |
| Citation failures | Not measured directly. 79 of 120 quotes (66%) appear word for word on the page they cite |

## What to try next

- Read "FY22" style years and short names like "JnJ" in the filter.
- Prefer the earnings release when the question asks for a number found there, such as adjusted EBITDA.
- Let Python do the final division.
- Tell the model that "none" is an answer, not a reason to abstain.

These are ideas from the errors, not tested results.

## Limitations

- One person labelled the causes by comparing answers with the key. The cited pages were not read.
- The boost was tuned on these same questions, so the frozen test may score lower.
- Small groups, such as the 7 8-Ks and the 11 earnings releases, are hints, not results.

## Files

- `src/error_analysis.py`: the Part 1 script.
- `results/error_analysis/search_per_question.csv`: one row per question and setup, with its rank and cause.
- `results/error_analysis/search_miss_causes.csv`: the cause counts.
- `results/error_analysis/search_hit5_by_group.csv`: Hit@5 by kind of question.
- `results/error_analysis/answer_error_labels.csv`: the Part 2 causes.
