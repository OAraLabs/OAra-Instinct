# Result facts and the done-signal (2026-09-25)

**Run:** 2026-09-26 03:27 UTC, on this Mac (M2 Pro). The protocol is WP-3.3's
(`docs/results/WP-3.3-baselines.md`):
- fit on `train`;
- calibrate and choose the threshold on `val`;
- score `test` once.

**Corpus:** bundle `/3` (`docs/corpus.md`): conversation order by daemon
lifetime, `ok` exact from LCM, truncation facts only where known. Test is
1,551 labeled rows: 1,461 with a correct tool, 90 with none.
**The floor on `/3`:** always-`bash` scores **79.3%** on rows with a correct
tool (WP-3.3's 79.4% was on `/1`), and 0% abstain recall.
**Aggregates:** `data/results/wp33-20260926T032717Z.json`, local only.

Two decisions changed the request:
1. **Result facts.** Each earlier call carries `tool`, `ok`, `exit_nonzero`,
   `result_chars` and `truncated`, computed by open code, never the result
   text. `docs/corpus.md` ("Result facts") says what the records kept:
   - an exit code exists only for bash, and only zero vs non-zero was kept;
   - size was kept for 80% of calls;
   - truncation is known for 61%.
2. **The goal is the daemon's `_human_message_from`, mirrored exactly.**
   3.7% of rows get `""`: runs the loop injected after a turn that used
   tools.

The same kNN (bge-small, k=15, fixed) runs twice: once with WP-3.3's context
(tool and ok/err per earlier call), and once with the facts added. Each run
is fitted, calibrated and thresholded separately.

## Results on test

| Backend | Rows | n | Answered | Accuracy (answered) | Abstain rate | Right | Wrong | Decision accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| always `bash` (reference) | has_correct | 1461 | 1461 | 79.3% | 0.0% | 1158 | 303 | 79.3% |
| | **none_correct** | 90 | 90 | — | **0.0%** | 0 | 90 | 0.0% |
| kNN, no result facts (raw) | has_correct | 1461 | 1454 | 78.6% | 0.5% | 1143 | 311 | 78.2% |
| | **none_correct** | 90 | 86 | — | **4.4%** | 0 | 86 | 4.4% |
| kNN, no result facts (calibrated + threshold 0.661) | has_correct | 1461 | 1360 | 79.5% | 6.9% | 1081 | 279 | 74.0% |
| | **none_correct** | 90 | 84 | — | **6.7%** | 0 | 84 | 6.7% |
| kNN, result facts (raw) | has_correct | 1461 | 1452 | 78.9% | 0.6% | 1145 | 307 | 78.4% |
| | **none_correct** | 90 | 87 | — | **3.3%** | 0 | 87 | 3.3% |
| kNN, result facts (calibrated + threshold 0.685) | has_correct | 1461 | 1419 | 79.1% | 2.9% | 1123 | 296 | 76.9% |
| | **none_correct** | 90 | 87 | — | **3.3%** | 0 | 87 | 3.3% |
| cascade: rules → kNN, result facts | has_correct | 1461 | 1419 | 73.4% | 2.9% | 1041 | 378 | 71.3% |
| | **none_correct** | 90 | 87 | — | **3.3%** | 0 | 87 | 3.3% |

ECE is over the rows each backend answered. For a thresholded backend,
that is only the rows above its threshold. Latency is per call, in process,
on this Mac.

| Backend | ECE (test) | p50 | p95 |
|---|---:|---:|---:|
| kNN, no facts, raw | 0.089 | 9.00 ms | 32.15 ms |
| kNN, no facts, calibrated + threshold | 0.027 | 8.98 ms | 31.64 ms |
| kNN, facts, raw | 0.079 | 11.37 ms | 31.95 ms |
| kNN, facts, calibrated + threshold | 0.040 | 11.27 ms | 32.35 ms |

The rules are unchanged by the facts, since they read only the goal. They
answered 124 test rows and were right on 7. The kNN, in shadow on those same
rows, was right on 89.

## What the done-signal is worth

The probe (`eval/probe.py`) is a logistic regression that predicts "none
correct" from structure alone and never sees text:
- the round;
- the number of calls so far;
- the last call's tool and ok/err;
- whether the goal is empty, and what triggered the run.

It then does the same with the last call's result facts added. It is fitted
on train and scored on test with threshold-free measures. The base rate is
5.8%.

| Features | AUROC | Average precision |
|---|---:|---:|
| structure, no result facts | 0.848 | 0.242 |
| structure + result facts | **0.873** | **0.279** |

**The facts carry a real signal, but a modest one.** They add 0.025 AUROC and
0.037 average precision on top of what the run's structure already says.
Most of the signal is in the structure: a first round with nothing called
yet, and which tool ran last.

**The kNN doesn't exploit either signal.** It embeds the structure as text,
so a short phrase like "exit=0 short result" barely moves a 384-d vector
dominated by the goal. Its abstain recall stays at 3–7% with or without
facts, and the differences between runs come from where each val-chosen
threshold landed.

**What follows for any backend meant to abstain well:** the signal is
there, and a logistic regression with one weight per feature finds AUROC
0.87. Give the structure and the facts to a model as features, or train a
model that can learn them (WP-3.4 tries Laya).

## Caveats

- This corpus only holds what the model picked, so this remains a pipeline
  smoke test.
- `truncated` is inferred from open code's notices in stored text. In the
  daemon, open code knows it outright.
- The exit code's value was never recorded, so the probe could use only
  zero vs non-zero, and only for bash.
