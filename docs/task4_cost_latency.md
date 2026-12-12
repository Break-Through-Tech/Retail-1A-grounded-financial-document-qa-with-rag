# Task #4: cost and latency analysis

How long does the RAG pipeline take to answer one question, and what does each model setup cost?
Raw timings: `results/task4-latency.csv`. Script: `src/task4_latency.py` (`run` and `summary`).
Questions: 30 dev-set questions (10 per question type, seed 42), listed in `results/task4_sample_ids.txt`. The frozen test set was never used.

## Method

- **Per-question time** is the whole `answer_question` call: search, prompt building and the model call. Search is also timed alone.
- **Repetitions:** every question was timed 3 times (2 for the thinking setup). The first question of each run is a throwaway warm-up that loads the model; it is stored but never averaged.
- **One-time costs** (building the search index, loading the model) are reported separately.
- **Device:** Google Colab, Tesla T4 (16 GB), models served by Ollama. `ollama ps` showed 100% GPU for every setup.
- **Settings:** dense retrieval (bge-base-en-v1.5) with the statement-page boost, top-5 pages, temperature 0, seed 42. Context 8192 tokens; 16384 for thinking mode.

## Results (Colab T4, seconds per question, warm-up excluded)

| Setup | Questions x reps | Mean | Median | 90th pct | Abstained |
|---|---|---|---|---|---|
| qwen3:8b | 30 x 3 | 11.7 | 11.3 | 15.2 | 3/90 |
| qwen3:14b | 30 x 3 | 21.0 | 21.9 | 31.6 | 21/90 |
| qwen3:14b + thinking | 30 x 2 | 59.1 | 54.3 | 89.1 | 16/60 |

- **Search is not the bottleneck:** 0.05 s on average, under 0.5% of the total. Almost all the time is the model call.
- **Repeats agree:** rep means differ by less than 0.5 s in every setup (for example 20.8 to 21.1 s for 14B), so the averages are stable.
- **14B costs about 1.8x the time of 8B; thinking costs about 2.8x the time of plain 14B** and about 5x that of 8B.

### By question type (mean seconds)

| Setup | domain-relevant | metrics-generated | novel-generated |
|---|---|---|---|
| qwen3:8b | 10.5 | 13.8 | 10.7 |
| qwen3:14b | 19.6 | 25.7 | 17.6 |
| qwen3:14b + thinking | 62.0 | 62.8 | 52.7 |

Metrics-generated questions are the slowest without thinking (they need calculations, so answers are longer). Differences between types are small compared with differences between setups.
The slowest single question was 133 s (financebench_id_00807, thinking mode).

### One-time costs (seconds, Colab T4)

| Setup | Build search index | First question (loads model) |
|---|---|---|
| qwen3:8b | 288.6 | 99.7 |
| qwen3:14b | 272.6 | 63.0 |
| qwen3:14b + thinking | 258.3 | 105.6 |

The index (7,997 pages) is built once per session, about 4.5 minutes. Model loading is a one-off of 1 to 2 minutes.

## Cost

All models run locally, so there is no per-token fee. The cost is compute time and memory:

- qwen3:8b fits comfortably on a T4; qwen3:14b uses about 11 GB of the 16 GB (about 11 GB also with 16384 context).
- Answering the 111-question dev set takes roughly 22 min with 8B, 39 min with 14B and 110 min with 14B + thinking on this T4 (mean x 111).
- Free Colab sessions disconnect when idle, which wipes the disk, so the CSV must be downloaded right after each run.

## Quality against time

From the Task 10 comparison (dev set, hand-graded): 14B + thinking answered 70 of 111 correctly against 63 without thinking, at about 2.8x the time. 14B abstains far more often than 8B (23% against 3% of timed answers here), so some of its extra time is spent on questions it then declines. Recommended default: dense bge-base + qwen3:14b without thinking, which keeps about 21 s per question. Turn thinking on only when accuracy matters more than speed.

## Other devices

The T4 table is one device. Marceliott's Task 10 runs on an M5 MacBook Air (GPU) give a second device. They time the full 111-question dev set with the same pipeline (mean seconds per question, from `results/task10-comparison.csv`):

| Setup (Mac) | Run | Seconds per question |
|---|---|---|
| qwen3:14b, no boost | 18 | 52.1 |
| qwen3:14b + statement boost | 19 | 43.1 |
| qwen3:14b + boost + thinking | 22 | 120.5 |

The thinking penalty is 120.5 / 43.1 = 2.8x on the Mac, the same as on the T4 (59.1 / 21.0 = 2.8x). The Mac is about 2x slower than the T4 for the same model (43.1 s against 21.0 s). Absolute times differ between devices, but the ordering of setups and the size of the thinking penalty do not. The Mac figures are single runs over a different question set, so they are indicative rather than a repeated measurement.

## Caveats

- One GPU type for the repeated measurements; the Mac is a single pass per setup.
- 30 questions, not the full dev set, so type-level means (n = 20 to 30 per cell) are indicative.
- The thinking-setup rows were rebuilt from the saved run log after the Colab session was reset before the CSV was downloaded. Total time, search time, answered/abstained and question type are real; prompt-token, thinking-length and call-count columns are blank for those rows, and the warm-up row has no search time.
- Timings include Colab's shared hardware, which can vary by session.