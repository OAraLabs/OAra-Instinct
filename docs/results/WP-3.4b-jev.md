# WP-3.4b: Jev as the reference backend, and plug-and-play candidates

**Result, 2026-09-26.**
- **Line 1.** Calibrated Jev doesn't clear the new line 1 on corpus `/4`'s
  test split. Its top-1 is 77.8%, under always-`bash`'s 79.0%. Its macro
  accuracy is 22.9% against kNN's 22.8%: +0.1 points, 95% interval
  [−2.3, +2.8].
- **Done-signal.** Jev's score ranks the none-correct rows at AUROC 0.544,
  against 0.886 for the structure+facts probe.
- **The floor.** Plainly: Jev can't beat always-`bash` on macro either. It
  is +1.0 points, 95% interval [−0.9, +3.2], and its top-1 is below
  always-`bash`'s.
- **CLM.** CLM-8B is skipped: tool choice isn't worth a local model yet.
- **Spend.** $0.52 in total: 9,582 calls, 12.4M input tokens, under the $5 cap.

All numbers are aggregates. Result files (local only) are under
`data/results/wp34b/`; the `/3` run is in `data/results/wp34b-corpus3/` and
superseded.

## Jev setup

| | |
|---|---|
| Route | OpenRouter Decisions API, `POST https://openrouter.ai/api/alpha/decisions` |
| Model | `typesafe/jev-1.13`, pinned. **Served snapshot: `typesafe/jev-1.13-20260917`** for every call; the client stops if it ever changes. |
| Provider | `{"only": ["typesafe"], "allow_fallbacks": false, "data_collection": "deny"}`. **`deny` was accepted**, so the fallback (retry without `data_collection`) was never used. All 9,582 cached responses record `data_collection: deny`, matching the ledger's 9,582 calls. |
| Key | `OPENROUTER_API_KEY` in the gitignored `.env` (mode 600). It never appears in a repr, an error, a log line or the cache. |
| Cache | Every raw response is kept under `data/jev/`, keyed by served snapshot, criteria version and the SHA-256 of the exact input. Scoring replays the cache. |
| Spend | A $5 hard cap, with a persistent ledger. **Spent: $0.520**, for 12,388,528 input tokens over 9,582 calls, all criteria versions and both splits included. |
| Retries | 429/5xx: at most 3. There were no errors on tune or test. |
| Questions | One call per row, with two questions: `tool`, a `choice` over the offered tools, one criterion line each; and `done`, an ordered `score`. There is no native abstain. |
| State | The round, earlier calls as facts (`bash ok exit=0 short result`), and the goal after `pii-filter/1`. Never history text, never result text. |

## Rows (corpus `/4`, after the privacy filter)

| Split | Labeled | Dropped by the filter | Scored | None-correct |
|---|---:|---:|---:|---:|
| train | 3,435 | 1 | 3,434 | 295 |
| tune (`val`, time-ordered, before test) | 1,684 | 10 | 1,674 | 65 |
| test | 1,550 | 147 | 1,403 | 85 |

Every candidate is scored on the same filtered rows.

## Criteria, iterated on tune only

v1 was written from the tools' own descriptions. After v1's tune run, four
agents each wrote a full v2 from **tune aggregates only**: per-tool recall and
a confusion matrix by tool name, never a row. Each took its own angle:
- v2a: bash as the explicit default;
- v2b: situational cues from `earlier_calls` and `round`;
- v2c: a lean option set;
- v2d: the done-signal first.

All five sets are in `jev/criteria.py`. `compare --tune-only` never prepares,
sends or scores a test row.

| Criteria (tune, 1,609 rows with a correct tool) | Top-1 | Macro | Non-bash rows right | Done AUROC |
|---|---:|---:|---:|---:|
| always `bash` | 76.1% | 21.4% | 0 / 384 | — |
| v1 | 52.9% | 24.7% | 50 / 384 | 0.49 |
| **v2a**: bash as the explicit default (17 tools) | **75.8%** | **23.7%** | 9 / 384 | 0.60 |
| v2b: situational cues (10 tools) | 66.3% | 22.7% | 23 / 384 | 0.61 |
| v2c: lean option set (10 tools) | 65.8% | 22.5% | 32 / 384 | 0.58 |
| v2d: done-signal first (10 tools) | 70.6% | 22.8% | 12 / 384 | 0.59 |

**Selection rule.** It was stated in this session's log before the v2
results were read, though not committed beforehand:
1. Among the versions with tune top-1 at or above always-`bash`'s, pick the
   highest tune macro.
2. If none has it, pick the highest tune top-1 among the versions whose macro
   beats always-`bash`'s.

None reached `bash`'s top-1, so rule 2 picked **v2a**. It alone was scored on
test, once. A plain "highest tune macro" rule would have picked v1: 24.7%
macro, but 52.9% top-1.

The trade is steep for every wording that moves off `bash`. v1, v2b, v2c
and v2d each lose 6–8 `bash` rows per non-bash row won; v1, for example,
won 50 and lost 421. v2a stays close to `bash`: it won 9 and lost 15.

## Results on test (1,403 rows: 1,318 with a correct tool, 85 without)

| Candidate | Top-1 | Macro (line 1) | Non-bash rows right | Abstain recall | ECE raw → cal | p50 / p95 | $ / 1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| always `bash` (floor) | **79.0%** | 21.9% | 0 / 277 | 0% | 0.004 → 0.016 | — | local |
| kNN, bge-small | 77.9% | **22.8%** | 4 / 277 | 3.5% | 0.067 → 0.048 | 11 / 30 ms | local |
| Laya A (WP-3.4 weights) | 78.9% | 21.9% | 0 / 277 | 0% | 0.028 → 0.041 | 83 / 239 ms | local |
| **Jev v2a, calibrated** | 77.8% | 22.9% | 4 / 277 | 0% | 0.220 → **0.030** | 223 / 294 ms | $0.061 |
| **Jev v2a, calibrated + threshold 0.553** | 77.7% | 22.0% | 2 / 277 | 0% | 0.028 (gated rows) | 223 / 294 ms | $0.061 |

- **Macro groups.** Tools with at least 20 test rows are their own group:
  `bash` (1,037), `edit_file` (157), `read_file` (39) and `write_file` (38).
  The rest pool as other (47).
- **Jev's recall per group:** `bash` 98.3%, `edit_file` 0.0%, `read_file`
  2.6%, `write_file` 5.3%, other 8.5%. kNN's is 98.3%, 1.3%, 10.3%, 0.0% and
  4.3%.
- **Latency.** Jev's is the recorded OpenRouter call from this Mac, network
  included. Local latency is engine-measured on this Mac.

**Line 1 (the ship bar's primary metric).** It needs beating the stronger of
always-`bash` and kNN on macro, which is kNN here. The 95% interval must be
above zero, with top-1 not below the floor.

| | Macro margin vs kNN [95% CI, by turn] | Top-1 vs floor 79.0% | Line 1 |
|---|---|---|---|
| Jev v2a, calibrated | +0.1 [−2.3, +2.8] | 77.8% | **fail** |
| Jev v2a, calibrated + threshold | −0.8 [−3.1, +1.1] | 77.7% | **fail** |
| Laya A, calibrated | −1.0 [−2.6, +0.4] | 78.9% | **fail** |

**Recommended calibrated threshold: 0.553.** It is the one chosen on tune
(right minus wrong, ties high). On test it answers 98.9% of rows (1,388 of
1,403), at 73.8% accuracy on the rows it answers, none-correct rows
included. Over all 1,403 rows that is 73.0%. Stricter thresholds trade
coverage for accuracy:

| Jev v2a, calibrated confidence ≥ | 0.5 | 0.7 | 0.8 | 0.9 |
|---|---:|---:|---:|---:|
| coverage @ accuracy | 99.3% @ 73.6% | 91.9% @ 76.0% | 35.5% @ 80.5% | 0% |

Isotonic calibration on tune takes Jev's ECE from 0.220 to 0.030 on test. Its
raw confidence sits near 0.98 on most answers, at about 76% accuracy.

**Cascade** (rules, then Jev above 0.553): 98.9% coverage at 73.6% accuracy.
The rules answer 24 rows (6 right); Jev serves 1,364 (1,015 right). For
comparison, rules → kNN gives 96.9% at 74.0%, and rules → always-`bash` 100%
at 74.0%.

**Done-signal** ("can it reply now?", ranked against the 85 none-correct
rows):

| | AUROC | Average precision |
|---|---:|---:|
| structure + facts logistic probe (fitted on train) | **0.886** | 0.304 |
| Jev v2a `done` score | 0.544 | 0.140 |

## What this means

- **Tool choice.** On this corpus, from the goal and call facts alone, no
  candidate beats always-`bash` on top-1. None beats kNN on macro accuracy
  with confidence. That now includes Jev: it holds `bash` at 98.3% but gets
  4 of 277 non-bash rows. The same limit holds for kNN, Laya and the rules.
  The state lacks what the next step depends on: result text, and the
  conversation.
- **The done-signal** is where the signal is. A logistic regression over
  daemon facts (0.886 on test) far outranks Jev's `done` score: 0.49–0.61 on
  tune across the five wordings, and 0.544 on test.
- **CLM-8B is skipped** (gated on calibrated Jev clearing line 1). Laya's
  rescore ran locally on Apple Silicon MPS.

## What this means for Instinct

- **The labels are habits.** A tool-choice label is the tool the daemon's
  model happened to call, not the tool the step needed. The model reads,
  searches and edits through `bash` far more often than the tool table
  suggests.
  - No candidate recovers those habits from the request and the call
    facts. Jev got **0 of 157** `edit_file` rows on test, and nothing clears
    line 1.
  - Tool choice is closed as an Instinct target for now (the maintainer, 2026-09-26).
- **Act-or-abstain stays a shadow signal.** It ranks the "no tool now" rows
  well (AUROC 0.88 on test), but it can't gate. At any useful recall, most
  of its stops land on rows where a tool was right.
- **The next decisions worth testing** either have outcome labels or have
  real headroom:
  - Routing, trained on the ladder's outcome data (WP-3.5). Its labels say
    which choice worked, not which one the model made.
  - Skill surfacing, which has real headroom (pending Prometheus X.34).

## CLM-v0.1-8B: skipped

The gates, evidence and adapter are in `docs/CANDIDATES.md` and
`candidates/clm.py`.
- It passes gates 1–5 on paper, with an RTX 4090 as its hardware.
- 0 of 3,077 tune and test rows exceed its 2,048-token state limit. With
  v2a's questions, the state is p50 201, p95 792 and max 877 tokens.
- It isn't run: calibrated Jev didn't clear line 1.

## Reproducing

```bash
python -m instinct.eval.compare --candidates jev --tune-only --set jev.criteria=v2a --offline
```

```bash
python -m instinct.eval.compare --candidates majority,rules,stub,knn,laya,jev --set jev.criteria=v2a --offline
```

With `--offline`, Jev replays its cache and sends nothing.
