# The act-or-abstain detector (after WP-3.4)

**Run:** 2026-09-26 13:57 UTC, on this Mac (M2 Pro). Corpus `/4`: test is 1,550
labeled rows, 89 of them none-correct. Aggregates are in
`data/results/act-20260926T135712Z.json`, and the fitted detector is in
`data/models/act/`. Both are local only.

**Rerun on `/4`.** The first run (11:57 UTC) used corpus `/3`, which ordered
LCM by `turn_index`. That field has duplicates (a defect found 2026-09-26), so
`/4` reads persist order instead (see `docs/corpus.md` in the WP-3.4b PR). Every
number below is `/4`'s. The code is unchanged. The picture is the same:
the detector ranks well and stops almost nothing.

## What it is

`src/*/act.py`, `ActOrAbstain`, a `Backend` for `tool_choice`. It is a
logistic regression with 27 features and one weight each, fitted on train,
plus a Platt calibrator fitted on validation.

It answers one of two things:
- **"no tool now"**: a *decisive* abstain (`act.no_tool_now`, calibrated
  confidence). The engine serves it and stops looking; the backends after it
  still run, in shadow.
- **"defer"**: an ordinary abstain (`act.defer`). The rules and the others
  decide, as before.

The decisive flag is new in `types.Answer`. It defaults off, so every other
backend behaves as before. A threshold can be set only together with a
calibrator; the constructor refuses anything else.

**Inputs are daemon-computed facts only:**
- `round`;
- whether the run was started by a person or by an injected message
  (`trigger`);
- whether the turn-start goal was empty (`goal_empty`);
- per earlier call: tool, ok, exit non-zero, result size bucket, truncated.
  The model reads the last call and the number of calls.

It never reads the goal text or the history. `tests/test_act.py` checks that
changing the goal text changes nothing.

## Protocol

Fixed before any number was seen:
- fit on `train`; calibrate on `val`;
- choose the threshold on `val` by one of two declared rules;
- score every configuration once on `test`.

The two threshold rules:
- **Standalone:** maximise right minus wrong of the "no tool now" call on its
  own. A stop where some tool was right counts as wrong. Chosen: **0.362**.
- **In-cascade:** maximise the right-minus-wrong of "detector, then
  always-bash" on `val`. A stop scores 0, so it pays only where bash would
  have been wrong. Chosen: **0.184**.

## How well it ranks

| | val | test |
|---|---:|---:|
| none-correct base rate | 3.9% | 5.7% |
| AUROC | 0.746 | 0.877 |
| average precision | 0.128 | 0.284 |
| ECE, calibrated | 0.005 (in sample) | 0.028 |

## Results on test

| Backend | Rows | n | Answered | Accuracy (answered) | Abstain rate | Right | Wrong | Decision accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| always `bash` (floor) | has_correct | 1461 | 1461 | 79.3% | 0.0% | 1158 | 303 | 79.3% |
| | **none_correct** | 89 | 89 | — | **0.0%** | 0 | 89 | 0.0% |
| act (standalone, 0.362) → always bash | has_correct | 1461 | 1461 | 79.3% | 0.0% | 1158 | 303 | 79.3% |
| | **none_correct** | 89 | 89 | — | **0.0%** | 0 | 89 | 0.0% |
| act (in-cascade, 0.184) → always bash | has_correct | 1461 | 1457 | 79.3% | 0.3% | 1156 | 301 | 79.1% |
| | **none_correct** | 89 | 87 | — | **2.2%** | 0 | 87 | 2.2% |
| rules → kNN, facts (calibrated + threshold) | has_correct | 1461 | 1421 | 73.5% | 2.7% | 1045 | 376 | 71.5% |
| | **none_correct** | 89 | 86 | — | **3.4%** | 0 | 86 | 3.4% |
| act (standalone) → rules → kNN, facts | has_correct | 1461 | 1421 | 73.5% | 2.7% | 1045 | 376 | 71.5% |
| | **none_correct** | 89 | 86 | — | **3.4%** | 0 | 86 | 3.4% |

- **In-cascade:** the detector stopped 6 test rows: 2 none-correct, and 4
  where a tool was right. That is +2 right-minus-wrong over always-bash
  (768 vs 766), within noise.
- **Standalone:** its threshold equals validation's single highest score, so
  on test it never fires, and the full stack scores exactly as it did
  without it.

**It is nearly inert, and that's what the data supports.** On `val`,
catching 12.5% of the none-correct rows means stopping 55 rows at 16.4%
precision: about 5 wrong stops per right one. Catching 25% means 112 rows at
15.2%. (`/3` had 95 rows at 8.4%, and 117 at 13.7%.) The done-signal ranks well on test, but under a cost where a wrong
stop costs as much as a right one gains, no threshold chosen on `val` stops
more than a handful of rows.

## Latency (in process, this Mac, per call, engine-measured)

| | p50 | p95 | max |
|---|---:|---:|---:|
| detector alone (features, dot product, calibrator) | **0.005 ms** | **0.006 ms** | 0.055 ms |
| detector → always bash | 0.010 ms | 0.015 ms | 0.070 ms |
| detector → rules → kNN | 10.6 ms | 32.0 ms | 39.3 ms |

About 5 µs, with no model to host and no dependencies at inference. On the
50 ms end-to-end budget, the transport is the whole cost.

## What a daemon-side hook would need

**Where.** The `tool_choice` point at `before_model_call` (hooks/1.0 §6.3),
or, until that point's lock lifts, an **observe-only** subscription there,
to measure it live in shadow.

**Why it changes nothing today.** At `tool_choice`, `abstain` means the
default (`auto`), which is today's behaviour. The detector never forces
anything. A "no tool now" changes what happens only inside this pillar's
cascade, by stopping a later backend from forcing a tool. Acting on it
directly would mean answering the `none` directive instead of abstaining.
That is a forcing action under the same locks, and a separate decision.

**Inputs, all daemon-computed, no content:**

| Input | hooks/1.0 today | Needed |
|---|---|---|
| `round` | `before_model_call` facts has `round` | as is |
| trigger kind: a person, or an injected message | not sent | a new fact: the provenance of the message that started the run (`user` / injected) |
| `goal_empty` | not sent; `turn_start` carries `user_message` as *content*, and content is empty for ephemeral sessions | a new fact, computed **once at turn start**, so an ephemeral session doesn't read as "empty goal" |
| per earlier call: tool, ok | `after_tool_results` facts has `name`, `is_error` per result | carried forward into the decision request's `calls` |
| per earlier call: exit non-zero | not sent; the daemon has `ToolResult.metadata["returncode"]` (bash) | a new call fact |
| per earlier call: result size | not sent | a new call fact: characters delivered to the model after truncation |
| per earlier call: truncated | `post_tool_use` facts has `truncated` | carried forward into `calls` |

The request shape exists already: `DecisionRequest.calls` (typed
`CallFact`s), which `from_hooks` reads from an optional `calls` list,
dropping any other keys. On the daemon side it is a hooks/1.0 minor
version: new facts only, no new capability.

**Pillar side:**
- load the saved detector (`ActOrAbstain.from_dict`: weights, calibrator,
  threshold, and a feature-version check);
- answer in microseconds.

**Recorded per call:** the reason code (`act.no_tool_now` / `act.defer`),
the calibrated confidence, and the model version, which pins weights,
calibrator, threshold and feature set. No content.

## What this means

- **The detector is ready and cheap. It stops almost nothing,** because on
  this corpus the "no tool now" signal is real (AUROC 0.88 on test) but
  imprecise: 15–16% precision at 12.5–25% recall on `val`.
- **Its value depends on a forcing backend worth protecting.** None exists
  yet: nothing beats always-bash. Until the ladder gives labels that are
  not just the model's own picks, the useful deployment is **shadow**:
  observe-only at `before_model_call`, recording its calls against what the
  model then did.
- **A different cost could change the threshold.** If stopping a tool the
  model needed costs less than forcing one it didn't, the rule changes.
  That is a product decision, and it should be made, then applied on `val`,
  before a threshold is chosen for it.
