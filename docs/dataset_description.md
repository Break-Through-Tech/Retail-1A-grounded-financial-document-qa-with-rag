# FinanceBench dataset description

What the data looks like, so anyone building retrieval or answering on top of it knows what to expect. Counts come from `data/financebench_merged.jsonl` (150 rows, SHA-256 in [data/README.md](../data/README.md)).

## At a glance

| | Count |
|---|---:|
| Questions | 150 |
| Source filings (PDFs) | 84 |
| Companies | 32 |
| Filing years | 2015 to 2024 |
| Development questions / filings | 111 / 58 |
| Frozen-test questions / filings | 39 / 26 |

The split is by filing (`doc_name`), so no filing appears on both sides. Some companies (14) appear on both sides through different filings. See `data/splits/split_metadata.json`.

## Document types

| Type | Filings | Questions | What it is |
|---|---:|---:|---|
| `10k` | 64 | 112 | Annual report. Long (often 100+ pages), with full financial statements and notes. |
| `10q` | 8 | 15 | Quarterly report. Shorter, condensed statements. |
| `8k` | 6 | 9 | Event filing. Mostly prose, sometimes with long legal exhibits (credit agreements). |
| `Earnings` | 6 | 14 | Earnings release. Short, table-heavy, with non-GAAP reconciliations. |

The file name encodes company, period and type, for example `3M_2018_10K`, `BESTBUY_2024Q2_10Q`, `AMCOR_2023Q4_EARNINGS` and `PEPSICO_2023_8K_dated-2023-05-30`.

## Questions

Three question types, 50 each:

- **metrics-generated**: one financial metric from a statement, e.g. FY2018 capital expenditure for 3M. Usually one table row, sometimes a small calculation.
- **domain-relevant**: analyst-style questions, e.g. "Is 3M a capital-intensive business?" Often need several numbers and some judgment.
- **novel-generated**: free-form questions written for the specific filing.

Of the 100 questions with a `question_reasoning` label, 67 involve numerical reasoning (ratios, margins, year-over-year change), which is why keeping table numbers intact matters more than clean prose.

## Evidence

- 115 questions cite one evidence passage, 31 cite two and 4 cite three. Multi-passage questions can span different pages and even different statements (income statement plus balance sheet).
- Each evidence item has `evidence_text`, `evidence_page_num` (0-based), the full page text and the `doc_name`.
- 50 rows have no `justification`.

## One row

| Field | Example |
|---|---|
| `financebench_id` | `financebench_id_03029` |
| `company` / `doc_name` | `3M` / `3M_2018_10K` |
| `doc_type` / `doc_period` | `10k` / `2018` |
| `question_type` / `question_reasoning` | `metrics-generated` / `Information extraction` |
| `question` | What is the FY2018 capital expenditure amount (in USD millions) for 3M? |
| `answer` | `$1577.00` |
| `evidence[0].evidence_page_num` | `59` |
| `gics_sector` | `Industrials` |
| `doc_link` | link to the original filing |

## What this means for chunking

- **Tables carry most answers.** Statement tables in filings usually have no ruling lines, so plain text extraction flattens them into number streams. `src/ingest` keeps them as rows, with a caption and units.
- **Units are often only in a header**, e.g. "(Millions)" or "(Dollars in millions, except per share amount)". A chunk without it can turn $1,577 million into $1,577.
- **Page is the citation unit.** Every chunk stays inside one page, so a retrieved chunk maps straight to `evidence_page_num`.
- **Filing types differ a lot.** 8-Ks can be 150+ pages of legal text with a few relevant pages, while earnings releases are short but full of reconciliation tables that are hard to parse.
