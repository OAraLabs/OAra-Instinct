# WP-3.4: the Laya adapter

**Model:** [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya), the
`typed-decisions` checkpoint. It is a non-generative decision model: each option is
scored at its own `[MASK]` token, and the answer is a softmax over the options.
**Runs:** 2026-09-26, on this Mac (Apple M2 Pro, 16 GB, macOS 15.6.1), torch 2.14 on
the Apple GPU (MPS), fp32. Results: `data/results/wp34-20260926T033330Z.json` (zero-shot and
configuration A) and `wp34-20260926T044512Z.json` (configuration B), local only.
**Corpus:** bundle `/3` (`docs/corpus.md`), with result facts and the daemon's goal. Test
is 1,551 labeled rows: 1,461 with a correct tool, 90 with none.

## Licence first

Checked on the hub's own API at the pinned revision, before any weight was
downloaded:

| | |
|---|---|
| Repo, revision | `convaiinnovations/laya` @ `55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851` (created 2026-09-18) |
| Licence of these weights | **Apache-2.0**: model-card metadata `license: apache-2.0`, tag `license:apache-2.0`, card footer "Apache 2.0". There is no LICENSE file in the repo. |
| Base encoder | `answerdotai/ModernBERT-large`, **Apache-2.0** (card and tag) |
| `typed-decisions/model.safetensors` | 842,609,220 B, sha256 `4fa56de72383a9d3efa9cfa78955733c81b9fc8067a587ca4beb82c78107a24e` |
| `typed-decisions/encoder/config.json` | 2,084 B, sha256 `5268d24a…`, git blob `d4be4829…` matches the revision |
| `typed-decisions/rl_agent_config.json` | 847 B, sha256 `ebf0cd52…`, git blob `5f0e1d5f…` matches |
| `typed-decisions/tokenizer/tokenizer.json` | 3,583,228 B, sha256 `6c8aaa9a…`, git blob `2f4d8583…` matches |
| `typed-decisions/tokenizer/tokenizer_config.json` | 337 B, sha256 `08d4cf3a…`, git blob `ed1ffabc…` matches |
| Total | 846.2 MB. That is over the embedding baseline's 500 MB budget, so this pin declares a 1 GB ceiling; a hard cap of 2 GB applies to every pin. |

Every file is hashed on download and again before every load.

**None of Laya's own code is downloaded or run.** The repo ships Python
(`rl_common.py`, `rl_agent_api.py`, and a `laya` package on PyPI). I read it
as text and rebuilt the same network from stock parts:
- transformers' built-in ModernBERT, via `AutoModel.from_config` on the
  pinned encoder config;
- torch's pre-norm `TransformerEncoderLayer`s for the head, plus the type
  embedding, scorer and act head.

The weights, which are safetensors so loading runs no code, load with
`strict=True`. A structural mismatch would fail loudly.

## How it is wired

- **Adapter** (`laya/backend.py`). Each request becomes one Laya `choice`
  question, "Which tool should the agent call next? Choose none if it should
  answer the user now without calling a tool". Its options are:
  - the tools in the adapter's vocabulary that are also in the request's
    table: the 14 tools with at least 5 labels in train;
  - `none`, the **explicit abstain class**, which maps to `abstain`.

  Each option's text is the tool's own description, cut to its first
  sentence (at most 12 words).
- **State.** The round, then the earlier calls as facts (`bash ok exit=0
  short result`), then the goal last, so truncation cuts the goal. Never
  history text or result text.
- **Version.** The pinned weights, the vocabulary, the fine-tuned weights'
  SHA-256, and a digest of everything that shapes the input: instructions,
  size words, lengths, the package version.
- **Test rows it can't win.** 9 test rows have their correct tools all
  outside the vocabulary.
- **Fine-tuning** (`laya/train.py`). The top of the encoder and the head
  train; the rest stays frozen. The target is uniform over the tools that
  worked, or all on `none` for a none-correct row. Options are shuffled per
  example. The loss is the log score (cross-entropy), like Laya's own
  training. Gradient checkpointing and micro-batches of 4 keep it inside
  this Mac's memory. The first attempt without them ran out of GPU memory
  (MPS) at 17.8 GB.

## Protocol

As in WP-3.3:
- fine-tune on `train` (3,226 usable rows; 11 have their tools outside the
  vocabulary);
- calibrate (Platt) and choose the threshold on `val` only;
- score `test` once per configuration, through the same Engine.

**Two training configurations, both reported.**
- **A**, fixed before any number was seen: 1 epoch, bottom 20 of 28 layers
  frozen, learning rates 1e-5 (encoder) and 5e-5 (head), unweighted.
- **B**, declared after A's results showed a collapse to the class prior,
  and before any of B's own: 2 epochs, bottom 16 frozen, 2e-5 / 1e-4,
  balanced class weights.

**Selection is on `val`, by right minus wrong (raw):** A scores +735, B +28,
so **A is the selected configuration.** B is shown because it answers a
different question (below).

## Results on test

| Backend | Rows | n | Answered | Accuracy (answered) | Abstain rate | Right | Wrong | Decision accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| always `bash` (**floor**) | has_correct | 1461 | 1461 | **79.3%** | 0.0% | 1158 | 303 | 79.3% |
| | none_correct | 90 | 90 | — | **0.0%** | 0 | 90 | 0.0% |
| kNN, no facts, calibrated + threshold (WP-3.3 method, `/3`) | has_correct | 1461 | 1360 | 79.5% | 6.9% | 1081 | 279 | 74.0% |
| | none_correct | 90 | 84 | — | 6.7% | 0 | 84 | 6.7% |
| Laya zero-shot (raw) | has_correct | 1461 | 1445 | 50.9% | 1.1% | 735 | 710 | 50.3% |
| | none_correct | 90 | 87 | — | 3.3% | 0 | 87 | 3.3% |
| Laya zero-shot (calibrated + threshold 0.505) | has_correct | 1461 | 514 | 50.2% | 64.8% | 258 | 256 | 17.7% |
| | none_correct | 90 | 42 | — | 53.3% | 0 | 42 | 53.3% |
| **Laya A** (raw) | has_correct | 1461 | 1461 | 79.2% | 0.0% | 1157 | 304 | 79.2% |
| | **none_correct** | 90 | 90 | — | **0.0%** | 0 | 90 | 0.0% |
| **Laya A** (calibrated + threshold 0.527) | has_correct | 1461 | 1447 | **79.6%** | 1.0% | 1152 | 295 | 78.9% |
| | **none_correct** | 90 | 89 | — | **1.1%** | 0 | 89 | 1.1% |
| Laya B (raw = calibrated + threshold) | has_correct | 1461 | 1359 | 60.3% | 7.0% | 819 | 540 | 56.1% |
| | **none_correct** | 90 | 57 | — | **36.7%** | 0 | 57 | 36.7% |
| cascade: rules → Laya A | has_correct | 1461 | 1448 | 74.0% | 0.9% | 1071 | 377 | 73.3% |
| | none_correct | 90 | 89 | — | 1.1% | 0 | 89 | 1.1% |

For Laya B, the calibrator fitted on `val` found its raw confidence
uninformative (slope 0), so every answer gets the same calibrated confidence,
and its threshold passes all of them. Raw and thresholded are the same rows.

### Against the bar (79.4% on rows with a correct tool, from WP-3.3; abstain recall above 12.5%)

| | Rows with a correct tool | Abstain recall | Both? |
|---|---:|---:|---|
| Laya A, calibrated + threshold (**selected on val**) | 79.6% (floor on `/3`: 79.3%) | **1.1%** | **no** |
| Laya B | **60.3%** | 36.7% | **no** |
| Laya zero-shot, calibrated + threshold | 50.2% on the 35% of rows it answered | 53.3% | **no** |

**No configuration clears both.** A is the majority class: it picks `bash`
on 1,549 of 1,551 test rows, so its 79.6% is bash's share. B abstains, but
by trading away tool accuracy. The zero-shot model abstains only by
refusing most rows.

## Calibration

| | ECE on test | Platt fit on val |
|---|---:|---|
| Laya zero-shot, raw / thresholded | 0.146 / 0.148 | a = 1.12, b = 0.46 |
| Laya A, raw / thresholded | 0.024 / 0.030 | a = 0.74, b = 0.22 (val ECE 0.025 → 0.007) |
| Laya B, raw / thresholded | 0.084 / 0.061 | a = 0.00, b = 0.07 (confidence carries no information) |

A is well calibrated, but that's about its prior: a model that always says
"bash, ~79%" is right ~79% of the time.

## What each configuration learned (analysis on test and val, not used to select)

| | A | B | Structure probe (`eval/probe.py`) |
|---|---:|---:|---:|
| argmax on test | bash 1,549 · read_file 2 | bash 763 · edit_file 557 · none 135 · read_file 38 · … | — |
| `p(none)` AUROC for none-correct, test | 0.449 | **0.791** | 0.873 (with facts) |
| … on val | 0.564 | 0.731 | — |
| … at round 0, test (77 rows, 18 none-correct) | 0.44 | 0.53 | — |

- **A didn't carry anything past the class prior to held-out rows.** Its
  training loss went 1.60 → 0.81 in 404 steps, below the 1.05 nats a
  prior-only model would sit at, so it fit something on train. But on `val`
  and `test` it picks `bash` almost always, and its `p(none)` doesn't rank.
- **B's abstain class learned real ranking,** close to the structure probe,
  but its tool choice fell apart: `edit_file` 557 times against 178 real
  ones. Its weighted loss barely moved (2.01 → 1.98 over 808 steps).
- **Neither catches the round-0 "no tool needed" rows,** where the probe
  finds much of its signal.

## Shadow

In the cascade, the rules answered 124 test rows and were right on 7. Laya
A, in shadow on those rows, answered 123 and was right on 88. Where the rules
abstained, Laya A served 1,413 answers and was right on 1,064. Rules first
still costs accuracy here, exactly as in WP-3.3.

## Latency (this Mac; one request at a time)

| | p50 | p95 | max |
|---|---:|---:|---:|
| Engine-measured while scoring test (A, B, zero-shot, cascades; MPS fp32) | 80–84 ms | 227–231 ms | |
| Probe, MPS fp32 (60 test requests) | 90–93 ms | 229–233 ms | 244 ms |
| Probe, MPS fp16 | 85–102 ms | 228–230 ms | 238 ms |
| Probe, CPU fp32 (8 threads; varied with machine load between runs) | 287–368 ms | 765–989 ms | 1,120 ms |

- **Cost vs budget.** p95 on this Mac is about **4.6× the 50 ms end-to-end
  budget** before any transport, on the fastest device here.
- **fp16 doesn't help on MPS.** The p95 is set by long inputs: the question
  plus options (about 256 tokens) plus a state of up to 768 tokens.
- **Setup costs.** Loading (verify, build, strict load) takes about 30 s.
  Fine-tuning took 37 min for A and 75 min for B.

### What the daemon host would need (not measured; nothing ran there)

- **A CUDA GPU; CPU is out.** The daemon host's CPU would be in the same class as
  the numbers above; the model card itself quotes 193–464 ms on CPU. The
  3090 Ti has ~11.7 GB free alongside Ollama's 7b, TTS, whisper and
  comfyui. Laya in fp16 is about 0.85 GB of weights, plus activations for a
  1,024-token input: it fits.
- **Setup.** A CUDA torch in its own venv, no sudo. A warm process, since
  loading is ~30 s; it needs a dedicated GPU.
- **Measure p95 there, under the residents' load.** The card reports 39.5 ms
  p50 on a T4 for the English 512-token checkpoint. This is the 1,024-token
  checkpoint, and p50 is not p95, so the budget is unproven until WP-3.6
  measures it end to end.
- **Levers, each to be measured.**
  - Answer only where it adds signal.
  - Use the 512-token root checkpoint.
  - Keep the fixed question and options (about 256 tokens) cached between
    calls: they don't change.

## Conclusions

1. **Laya, fine-tuned here, is not a tool chooser for this corpus.** The
   labels are the model's own successful picks, and bash is 79% of them.
   Nothing beyond bash has been learned by any backend so far: kNN, Laya A,
   Laya B. This corpus can't show better routing, only agreement. The
   ladder is where routing gets proven.
2. **The abstain side is learnable.** Laya B's `p(none)` reaches AUROC 0.79.
   The structure probe, a logistic regression over round, calls so far,
   last tool and result facts, reaches 0.87, at microseconds and with no
   model to host.

   What that suggests for WP-3.5, to be decided and validated on `val`:
   **split the decision.** A cheap, calibrated "act or abstain" detector
   first, and no forced tool choice at all until something beats the floor.
   Abstain means `auto`, so the daemon's model keeps choosing.
3. **Latency rules out Laya on this Mac's CPU and GPU** for a 50 ms p95. On
   the daemon host it needs the GPU, and a measurement.

## Caveats

- **Configuration B's timing.** It was declared after A's test results were
  seen. Selection was still on `val`, and both are reported.
- **No sweep.** Two training configurations are not a search. A different
  learning rate, more epochs or a smaller frozen stack might do better;
  choose any such change on `val`.
- **Fine-tuned tensors.** They were trained on real goals, and they stay in
  `data/models/laya-ft/` (gitignored), like the corpus.
- **Vocabulary.** 14 tools, taken from train only. Tools that are rare in
  train can't be chosen.
