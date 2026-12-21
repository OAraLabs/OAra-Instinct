# WP-3.3: eval harness and baselines

**Run:** 2026-09-26 01:36 UTC, on the Mac (Apple M2 Pro, 12 cores, 16 GB,
macOS 15.6.1, Python 3.12.13 arm64).
**Corpus:** the 2026-09-25 export (`docs/corpus.md`). Test is the newest 20%
of runs: 1,557 labeled rows, 88 of them none-correct, 2026-09-17 → 09-24.
**Aggregate results:** `data/results/wp33-20260926T013657Z.json`. It stays
local, like everything under `data/`.

## Read this first

This corpus holds **only what the model picked**. A row's "correct" tool is
the one the model chose that then succeeded; nothing says another tool
wouldn't have been better, or that the model should have used a tool at
all. So every number below measures **agreement with the model's own
successful picks**. This is a **pipeline smoke test**: it shows the export,
the harness, calibration, gating and the cascade work end to end on real
data. It is not evidence that anything here routes well. That proof comes
later, from the ladder.

## Protocol (fixed before any number was seen)

- **One scoring on test.** Every backend is scored on `test` exactly once,
  through the same `Engine` the daemon adapter will use. Latency is timed
  by the engine; an id outside the table can't score.
- **Fit, calibrate, threshold.** The embeddings index is fitted on `train`
  only (3,544 rows). The calibrator is fitted, and the threshold chosen, on
  `val` only (1,603 rows).
- **Threshold rule.** Maximise right answers minus wrong ones on `val`, ties
  to the higher threshold. An abstain scores 0, because it leaves the turn
  on Prometheus's default, which is today's behaviour.
- **Options.** The table is the 46-tool catalog, as `tool:<name>` ids
  (hooks/1.0 §6.3). Abstain maps to the default `auto`.
- **kNN settings.** k=15 and vote temperature 0.05 are fixed defaults, not
  tuned.

## The embedding model

| | |
|---|---|
| Repo | `BAAI/bge-small-en-v1.5` |
| Revision | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` |
| Licence | MIT (model card and `license:mit` tag) |
| `onnx/model.onnx` | 133,093,490 B, sha256 `828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35` |
| `tokenizer.json` | 711,396 B, sha256 `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66` (git blob `688882a7…`, matches the revision) |
| Total | 133.8 MB (limit 500 MB) |
| Runtime | onnxruntime 1.30.0, CPUExecutionProvider, default threads; CLS pooling, max 256 tokens |
| Where | This Mac. No hosted API. An RTX 4090 was not used. |

Both files are hashed on download and again before every load
(`embed/pins.py`).

## Results on test

"Decision accuracy" counts right answers plus abstains on none-correct rows,
over every row. On none-correct rows every answer is wrong, so their
"accuracy (answered)" is 0% by definition. Their useful number is the abstain
rate.

| Backend | Rows | n | Answered | Accuracy (answered) | Abstain rate | Right | Wrong | Decision accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| majority: always `bash` (reference) | all | 1557 | 1557 | 74.9% | 0.0% | 1166 | 391 | 74.9% |
| | has_correct | 1469 | 1469 | 79.4% | 0.0% | 1166 | 303 | 79.4% |
| | **none_correct** | 88 | 88 | — | **0.0%** | 0 | 88 | 0.0% |
| **rules** (`NamedOption`) | all | 1557 | 124 | 5.6% | 92.0% | 7 | 117 | 5.1% |
| | has_correct | 1469 | 108 | 6.5% | 92.6% | 7 | 101 | 0.5% |
| | **none_correct** | 88 | 16 | — | **81.8%** | 0 | 16 | 81.8% |
| rules + overlap (`RuleChooser` port) | all | 1557 | 1366 | 1.2% | 12.3% | 17 | 1349 | 1.4% |
| | has_correct | 1469 | 1283 | 1.3% | 12.7% | 17 | 1266 | 1.2% |
| | **none_correct** | 88 | 83 | — | **5.7%** | 0 | 83 | 5.7% |
| **embeddings kNN** (raw) | all | 1557 | 1541 | 74.6% | 1.0% | 1149 | 392 | 74.1% |
| | has_correct | 1469 | 1457 | 78.9% | 0.8% | 1149 | 308 | 78.2% |
| | **none_correct** | 88 | 84 | — | **4.5%** | 0 | 84 | 4.5% |
| embeddings kNN (calibrated + threshold 0.660) | all | 1557 | 1479 | 75.6% | 5.0% | 1118 | 361 | 72.5% |
| | has_correct | 1469 | 1402 | 79.7% | 4.6% | 1118 | 284 | 76.1% |
| | **none_correct** | 88 | 77 | — | **12.5%** | 0 | 77 | 12.5% |
| cascade: rules → kNN (calibrated + threshold) | all | 1557 | 1487 | 69.9% | 4.5% | 1040 | 447 | 67.4% |
| | has_correct | 1469 | 1409 | 73.8% | 4.1% | 1040 | 369 | 70.8% |
| | **none_correct** | 88 | 78 | — | **11.4%** | 0 | 78 | 11.4% |

Calibration alone doesn't change what kNN picks, only the confidence it
reports: its row equals the raw row except for ECE (next section).

**Abstain correctness.** Precision is the share of abstains that fell on
none-correct rows; recall is the share of none-correct rows abstained on.

| Backend | Precision | Recall |
|---|---:|---:|
| majority | — | 0.0% |
| rules | 5.0% | 81.8% |
| rules + overlap | 2.6% | 5.7% |
| kNN (raw) | 25.0% | 4.5% |
| kNN (calibrated + threshold) | 14.1% | 12.5% |
| cascade | 14.3% | 11.4% |

## Calibration

| Backend | ECE on test | Notes |
|---|---:|---|
| majority | 0.005 | Its confidence is its train share (0.744), and test happened to match |
| rules | 0.944 | Declares 1.0; right 5.6% of the time |
| rules + overlap | 0.613 | `min(1, score/10)` says 0.99 on 724 rows that are right 1% of the time |
| kNN (raw vote share) | 0.075 | On val it was 0.093 |
| kNN (Platt-calibrated on val) | **0.028** | On val, in-sample, 0.007 |

The fitted calibrator is `sigmoid(0.0867 · logit(c) + 0.653)`, from 1,597
answered val rows. It is very flat: calibrated confidences span only about
0.63–0.87.

**kNN raw vote share on test.** Informative, since accuracy rises with it,
but over-confident in the middle.

| Bin | n | Mean confidence | Accuracy |
|---|---:|---:|---:|
| 0.4–0.5 | 49 | 0.468 | 53.1% |
| 0.5–0.6 | 148 | 0.558 | 65.5% |
| 0.6–0.7 | 255 | 0.651 | 62.4% |
| 0.7–0.8 | 276 | 0.751 | 72.8% |
| 0.8–0.9 | 342 | 0.851 | 71.3% |
| 0.9–1.0 | 471 | 0.977 | 89.6% |

**kNN after calibration on test.**

| Bin | n | Mean confidence | Accuracy |
|---|---:|---:|---:|
| 0.6–0.7 | 1070 | 0.677 | 67.9% |
| 0.7–0.8 | 165 | 0.707 | 83.6% |
| 0.8–0.9 | 306 | 0.864 | 92.8% |

Platt's two parameters can't follow this shape: the top bins end up
under-confident. An isotonic calibrator is the obvious next try, fitted on
val as before.

## Latency (per call, measured by the engine, in process, on this Mac)

| Backend | p50 | p95 |
|---|---:|---:|
| majority | 0.00 ms | 0.01 ms |
| rules | 0.19 ms | 1.67 ms |
| rules + overlap | 0.28 ms | 2.67 ms |
| kNN (raw) | 9.36 ms | 33.15 ms |
| kNN (calibrated) | 11.14 ms | 32.13 ms |
| kNN (calibrated + threshold) | 8.90 ms | 30.75 ms |
| cascade (served path) | 7.51 ms | 32.46 ms |

These are **not** the p95 ≤ 50 ms end-to-end target. They leave out the
transport, the daemon's own timing, and the daemon host's CPU and its other
residents. That is WP-3.6. Almost all of the kNN time is the encoder: a
probe on synthetic text measured about 3.8 ms for a short input and 30 ms
for a full 256 tokens, with onnxruntime's default threads. One thread took
144 ms. So in process on this Mac, long goals already use about 60% of the
budget.

## Shadow measurement at work

In the cascade, the rules answered 124 test rows and were right on **7**.
The kNN classifier also ran on those rows, in shadow: it answered 116 of
them and was right on **85**. It agreed with the rules 16 times. Where the
rules abstained (1,433 rows), the classifier served 1,363 answers, 1,033 of
them right.

This is what shadow measurement is for. "Rules first" is only as good as
the rules' precision, and here the one high-precision-by-design rule is
worse than the classifier it pre-empts. Without shadow runs, that would be
invisible.

## What surprised me

1. **The embeddings baseline is the majority class.** kNN (calibrated +
   threshold) picks `bash` on 1,471 of 1,557 test rows (read_file 8,
   abstain 78). It never predicts `edit_file`: recall 0 of 178. Its 74.6% is bash's prevalence, and on
   has_correct rows it is slightly *below* always-bash (78.9% vs 79.4%).
2. **Rules keyed on the goal are nearly useless per round.** The goal is the
   same for every round of a run, and runs are long: median 3 rounds, p90
   49, and 87% of test rows are round 3 or later. `NamedOption` fired 100
   times with `write_file`, all 100 in a single run whose goal names it.
   98 of its 124 answers came at round 3+, and 1 of those was right.
3. **`RuleChooser`'s scoring doesn't transfer to tools.** It counts substring
   matches of goal words, including "the" and "for", against descriptions.
   On tool descriptions that means the longest description wins:
   `vault_read` 334 times, `web_search` 241, `memory` 159. It was built for
   short UI element labels, and it is right 1.2% of the time here.
4. **The threshold was a wash on test.** It removed 31 right answers and 31
   wrong ones (net 757 before and after). Chosen on val, it doesn't carry
   over. Val is 62% one session (`docs/corpus.md`), and a threshold picked
   there inherits that session's habits.
5. **"None correct" is nearly undetectable after round 0.** The model stops
   when a tool result says the job is done, and tool results aren't in the
   context. By round, for kNN (calibrated + threshold):
   - round 0: 18 none-correct rows, 9 abstained on, and 39 of 53 answers
     right (74%, against always-bash's 64%);
   - rounds 1–2: 34 none-correct rows, none abstained on;
   - round 3+: 36 none-correct rows, 2 abstained on.

   **Round 0 is the only place the goal text carries the signal.**
6. **142 of 1,557 test rows repeat a goal seen in train.** These are
   injected runs (task results, verifier reports) that reuse the last human
   message, plus repeated messages. It's small, but it isn't zero.

## What WP-3.4 (the Laya adapter) will need

- **Implement the `Backend` Protocol** (`backend.py`):
  - `points`, the decision points it answers;
  - `model`, a `ModelId` whose version pins everything that can change an
    answer: the weights' repo, revision and SHA-256, any prompt or template,
    any fitted index;
  - `answer(request) -> Answer`: an id from `request.options` or `abstain`,
    a confidence in [0, 1] or None, and a short reason code.

  The engine turns anything else into an abstain, but an adapter that
  relies on that is harder to debug.
- **An explicit abstain class,** trained on none-correct rows, not only a
  threshold. Report every result split by none-correct, and judge it on
  none-correct recall as well as accuracy. Always-bash is the floor on
  has_correct (79.4%). A 0% abstain recall is the failure mode to beat.
- **Calibration before any gate.** Wrap it in `Calibrated`, with the
  calibrator fitted on val. `Thresholded` refuses anything else. Pick the
  threshold on val only, and check it on test; this run shows a val-chosen
  threshold can do nothing.
- **Latency headroom.** The engine measures every call. With the encoder
  alone at ~31 ms p95 in process on this Mac, there's little room left
  under a 50 ms end-to-end budget. Options, measured before any is adopted:
  - answer only at round 0, where the signal is (above);
  - embed the goal once per run and cache it; only the structure changes
    between rounds;
  - shorter inputs;
  - run on the daemon host and measure there.
- **The context it gets,** and what it doesn't. It gets the goal, earlier
  calls with ok/err, round, surface, trigger and model. It doesn't get tool
  results or the advertised tool list, because neither is recorded.

  If the adapter needs tool results to know when to stop, that is a change
  to the daemon seam, and it would put untrusted external content into the
  request (hooks/1.0 §4.2). It needs its own decision. Also pin the goal
  definition with the daemon side: hooks/1.0 doesn't say what goal a
  `tool_choice` request carries. This corpus uses `_human_message_from`, and
  anything else means training and serving differ.
- **Local, pinned, licensed.** Same policy as `embed/pins.py`:
  - repo, revision and SHA-256;
  - Apache-2.0 or MIT;
  - runs locally on CPU or Apple Silicon, never a hosted API.

  Dedicated GPU execution is opt-in only. The
  model loads once in a warm process; `answer` is synchronous, and the
  daemon-facing server wraps it off the event loop (hooks/1.0 §10).
- **Shadow first.** Both hooks/1.0 decision flags are locked: `tool_choice`
  until the parity harness measures the prefix-cache cost, and `route` until
  connection pinning. Anything Laya decides runs in shadow for now, which
  is what the engine already records.
- **The same eval, then the ladder.** Plug it into `eval.harness.score` on
  the same test slice and compare against this table. Beating it here shows
  agreement with the model's own picks, not better routing. The ladder is
  where that gets shown.
