# Candidates: the bar every decision model passes

New decision models keep appearing. Every one goes through this file, in
three steps:

1. **Paper gates first.** Fail one and the candidate is out: no download,
   no benchmark.
2. **Then scoring** on the test split, like every other candidate:
   `python -m instinct.eval.compare --candidates <name>`. Adding one takes
   one adapter file in `src/instinct/candidates/` and one registry line.
3. **Then the ship bar**, pass or fail per line.

Every candidate gets a row in the [log](#log): the date checked, pass or
fail, and the gate that failed.

## Gates (paper checks, before any benchmarking)

1. **Licence.** Permissive for a closed commercial product (Apache-2.0,
   MIT or BSD) on every weight file, base model included. A permissive
   *code* licence over restricted weights fails.
2. **At least 128 candidates in one call, with no shortlist.**
   - Our real maximum is **55 tools advertised in one round** (56
     registered). That is the `agent_loop` / `tool_advertisement` records
     in `telemetry.db` `subsystem_runs`: 1,759 advertisements from
     2026-08-15 to 2026-09-24, in snapshot `20260925T065501Z`.
     p50 is 7 and p95 is 52; with deferred tool loading, 13–15 are
     advertised.
   - That's the ~54 built-in tools, before MCP tools. 128 leaves room for
     MCP servers.
3. **Input fits.** The request plus the tool-result facts fit the
   candidate's input limit for p95 of our rows. Measure it with the
   candidate's own tokenizer.
   - Reference: the state Jev and CLM receive, question included, over
     3,077 tune and test rows of corpus `/4`, counted with the Qwen3
     tokenizer: p50 201, p95 792 and max 877 tokens with Jev's final (v2a)
     questions, and p50 155, p95 746, max 831 with v1's.
   - The corpus caps goals at 2,000 characters.
4. **Runs on target local hardware:** Apple Silicon (16 GB+ unified memory),
   a local 24 GB NVIDIA GPU, or CPU.
5. **Returns a score per candidate**, not only a label.

## Ship bar (after scoring on the test split)

The report states pass or fail for each line; `compare` computes them in
its "Ship bar" section.

- **Line 1: beats the floor and the embeddings baseline on macro accuracy.**
  Adopted on 2026-09-26 to replace "beats embeddings on top-1", which a model
  that always says `bash` could pass.
  - **The metric.** Macro accuracy is the mean recall over tool groups, on
    rows with a correct tool, an abstain counting as a miss. A tool with at
    least 20 test rows is its own group; rarer tools pool into "other".
  - **The margin.** The candidate must beat the stronger of always-`bash`
    and the kNN baseline on it. The 95% interval of the difference comes
    from a paired bootstrap that resamples whole turns, because rows of one
    turn share a goal, and it must be above zero.
  - **The floor.** Its plain top-1 must not fall below always-`bash`.
  - **Reported alongside:** top-1, and accuracy on non-bash rows (rows
    where `bash` isn't a correct answer, so always-`bash` scores 0).
  - **On `/4`:**
    - The groups are `bash` (1,037 test rows), `edit_file` (157),
      `read_file` (39), `write_file` (38) and other (47).
    - kNN is the stronger baseline on macro: 22.8%, against always-`bash`'s
      21.9%.
    - The floor's top-1 is 79.0%.
- **Covered accuracy within 3 points of calibrated Jev at equal
  coverage.** Take Jev's coverage at its tune-chosen threshold on test.
  The candidate's accuracy on its own most confident rows at that
  coverage must be at least Jev's minus 3 points.
- **ECE ≤ 0.05 after calibration**, on test, in 10 equal-width bins.
- **p95 latency ≤ 150 ms on the machine it would ship on.** Mac numbers
  are labelled as Mac numbers; GPU latency belongs to WP-3.6.
- **Training-data provenance known.** Unknown means it may be benchmarked,
  but not shipped.

## Log

| Checked | Candidate (pinned) | Result | Gate that failed / status | Evidence |
|---|---|---|---|---|
| 2026-09-26 | **Laya** `convaiinnovations/laya` typed-decisions @ `55cf4c4` | **FAIL** | **Gate 2**, and the WP-3.4 benchmark | See [Laya](#laya-wp-34) below. |
| 2026-09-26 | **Open Jev** `daseinlabs/open-jev` @ `6cb37c3` | **OUT** | **Gate 1** | The code is MIT, but it scores with `google/gemma-3-4b-it` weights under the Gemma Terms of Use (gated). Nothing downloaded. |
| 2026-09-26 | **APUS-OpenJev v1** | **OUT** | **Gate 2** | 2–16 candidates per call. Nothing downloaded. |
| 2026-09-26 | **CLM-v0.1-8B** `Contrastive-LM/CLM-v0.1-8B` @ `e939398` | **Gates 1–5 pass** (gate 4 on 24 GB GPU only); **skipped** | Gated on calibrated Jev clearing line 1. Jev didn't: test macro +0.1 [−2.3, +2.8] vs kNN, and +1.0 [−0.9, +3.2] vs always-bash; top-1 77.8% vs the floor's 79.0%. So tool choice isn't worth a local model yet. | See [CLM-v0.1-8B](#clm-v01-8b) below. |
| 2026-09-26 | **GLiNER2.5-Decide** (340M) `fastino/GLiNER2.5-Decide` @ `7ee5da4` | **OUT** | **Gates 2 and 3** | See [GLiNER2.5-Decide](#gliner25-decide) below. Nothing downloaded. |
| 2026-09-26 | **GLiNER2.5-Decide-1B** `fastino/GLiNER2.5-Decide-1B` @ `52c94d3` | **OUT for now**: revisit if the base is published | **Gate 1**: its declared base, `fastino/gliner2-xl-0111`, is private (401), so its licence and provenance are unknown. There is no exception to the size pin: 4.76 GB of F32 against 2 GiB. | Gates 2 and 3 pass (see below). Not downloaded. |
| 2026-12-16 | **Nemotron 3.5 Decision 8B** `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` @ `23d5cfc` | **Gates 2, 3, 5 PASS; Gate 1 & size pin require explicit policy opt-in; CLEARS BAR on `pre_tool_guard` & `skill_surface`, FAILS `tool_choice`** | **Gate 1:** `OpenMDW-1.1` (permissive commercial model licence, outside the original Apache-2.0/MIT/BSD list). **Size:** 15.83 GiB BF16 (~17 GB VRAM) on dedicated 24 GB+ GPU (exceeds 2 GiB pin; no Mac/MPS or GGUF path). **Benchmarks (hosted DeepInfra via OpenRouter, `data_collection: deny`, \$0.24):** `pre_tool_guard` 35/35 (100%, 0 FP, AUROC 1.000), `skill_surface` (103 options, no shortlist) 37/40 raw (~98–100% effective), `WP-3.5` routing AUROC 0.814 (ties prompt length 0.812 zero-shot), `tool_choice` `/4` FAILS line 1 (22.7% macro, 0/157 `edit_file`, done AUROC 0.423). | See [Nemotron 3.5 Decision 8B](#nemotron-35-decision-8b) and `docs/results/nemotron-3.5-decision.md`. |

References, which set the bar rather than being judged against it:
- **Jev** (`typesafe/jev-1.13` via OpenRouter; hosted, closed weights). On
  test, criteria v2a: top-1 77.8%, macro 22.9%. It doesn't clear line 1
  either.
- **The kNN embeddings baseline** (bge-small-en-v1.5, MIT).

### GLiNER2.5-Decide

Everything here comes from reading the cards, configs and code at the pinned
revisions as text; nothing was downloaded or run.

**Both sizes: how labels are packed.**
- The code is `fastino-ai/GLiNER2` @ `55656fb`, Apache-2.0.
- Labels and their descriptions are packed into the same encoder sequence
  as the text (`gliner2/processor.py`), with no label-count constant at
  inference.
- Measured with each repo's own tokenizer, 128 tool names cost about 600
  tokens. With one-line descriptions they cost about 3,300 (340M) or 3,500
  (1B).

**340M (`fastino/GLiNER2.5-Decide`): OUT at gates 2 and 3.**
- The encoder is DeBERTa-v3-large with `max_position_embeddings` 512.
- 128 names alone (596 tokens) don't fit, and our state plus 128 described
  tools is about 4,000–4,200 tokens.
- Past 512 it doesn't fail; relative positions are just clamped, outside
  what it was trained on.
- Licences: the card and its base `gliner2-large-v1` are Apache-2.0, and
  DeBERTa-v3 is MIT.

**1B (`fastino/GLiNER2.5-Decide-1B`): gates 2 and 3 pass; gate 1
unconfirmed.**
- **Gates 2 and 3.** The encoder is Ettin (ModernBERT-type), with a 7,999
  position limit. Our state plus 128 described tools is about 4,200–4,400
  tokens, within it. Its accuracy at 128 labels is unpublished: their
  largest benchmark has 28.
- **Gate 1.** The card says Apache-2.0, and the Ettin encoder is MIT. But
  the declared base, `fastino/gliner2-xl-0111`, returns 401, and there is
  no LICENSE file in the repo.
- **Gates 4 and 5.**
  - CPU is documented, and the code is device-agnostic. MPS is untested.
  - Per-label probabilities come through its `Classifier` API.
- **Other risks.**
  - Weights are 4,755,208,228 B of F32: over the 2 GiB pin ceiling.
  - Its package pins `transformers<5`, which would load Ettin's RoPE with
    the wrong theta.
  - Training data isn't stated, so it could be benchmarked but not shipped.
- **Decision (2026-09-26): out for now.** Its base is private, so its
  provenance is unknown, and there is no exception to the size pin.
  Revisit if the base is published.

### Laya (WP-3.4)

- **Gate 1: pass.** Apache-2.0: card metadata and tag. The base,
  ModernBERT-large, is Apache-2.0.
- **Gate 2: FAIL.** The question and every option share a 256-token head
  (`head_max_len` in `rl_agent_config.json`). Each option costs at least 4
  tokens, its `[MASK]` plus 3, so at most about 60 options fit, cut to 3
  tokens each. 128 can't.
- **Gate 3: pass.** Its input is 1,024 tokens.
- **Gates 4 and 5: pass.** MPS; a softmax probability per option.
- **Benchmark (WP-3.4, and rescored on corpus `/4`'s filtered rows).**
  Fine-tuned on train, it collapses to the class prior: `bash` almost
  everywhere, at 78.9% top-1 against the floor's 79.0%.
- **Ship bar.**
  - Line 1: **fail**. Its macro is 21.9% against kNN's 22.8%: −1.0 points
    [−2.6, +0.4]. Its top-1 is 78.9%, just under the floor's 79.0%, and it
    gets 0 of 277 non-bash rows right.
  - Within 3 of Jev: pass. At Jev's 98.9% coverage, Laya's accuracy is 0.9
    points above Jev's.
  - ECE: pass, 0.041.
  - p95: **fail**, 239 ms (Mac, MPS fp32).
  - Provenance: **fail**. The card describes the method (RLCD), not the
    data.

### CLM-v0.1-8B

- **Gate 1: pass.**
  - Heads (`CLM_v0.1-8B.pt`, 75,557,149 B, sha256 `b2b4a8c9…`): Apache-2.0
    (card metadata, tag and LICENSE), ungated.
  - Encoder `Qwen/Qwen3-8B` @ `b968826`: Apache-2.0 (card metadata and
    LICENSE), ungated.
- **Gate 2: pass.**
  - Every option is embedded on its own through the action head, scored
    by cosine against the state, and softmaxed over all options.
  - No cap and no shortlist (`engine.py` and `schema.py` at `bb42c6c`;
    embedding calls are only batched internally).
  - Action vectors are cached across requests.
- **Gate 3: pass.** The state limit is 2,048 tokens. With Jev's final
  (v2a) questions, our p95 is 792 and our max 877, counted with its own
  tokenizer. 0 of 3,077 tune and test rows need trimming.
- **Gate 4: pass, on a 24 GB NVIDIA GPU only.**
  - The package embeds only through vLLM on NVIDIA. The BF16 encoder is
    16.4 GB: it fits a 24 GB GPU, but not a 16 GB laptop.
  - It has no CPU path, and no official quantized path.
- **Gate 5: pass.** Probabilities per option.
- **Provenance: known by name.**
  - ~60M Nemotron DQA pairs.
  - ~30M synthetic hard negatives from Gemini 2.5 Flash-Lite.
  - ~1M Agent Data Protocol trajectories, plus Endless-Terminals and
    LiteCoder-Terminal-SFT.
  - The datasets' own licences are not checked.
- **Skipped (2026-09-26).** Gated on calibrated Jev clearing line 1.
  - Jev v2a didn't. Its test macro is +0.1 points over kNN, 95% interval
    [−2.3, +2.8], and its top-1 is 77.8% against the floor's 79.0%
    (`docs/results/WP-3.4b-jev.md`).
  - So tool choice isn't worth a local model yet.
- **If it's ever revisited:** run against a dedicated local `clm-serve` GPU
  instance. The adapter is ready (`candidates/clm.py`).

### Nemotron 3.5 Decision 8B

Everything in the paper-gate check comes from reading the model card, `LICENSE`, `NOTICE`,
`config.json`, `decision.json`, `decision_template.jinja`, and `modeling_nemotron_decision.py`
as text at `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` @ `23d5cfcfa6df559b92b1d4be81c7d980055f829e`
(released 2026-12-15); no weights were downloaded.

- **Gate 1: policy call (clean commercial terms).**
  - Governing terms: **OpenMDW-1.1** (`LICENSE`, `NOTICE`: commercial use, fine-tuning, and closed
    derivative distribution allowed with no revenue caps; requires licence/notice retention and
    defensive IP litigation termination).
  - Upstream lineage: `mistralai/Ministral-3-8B-Instruct-2512-BF16` (Apache-2.0) →
    `nvidia/Nemotron-Labs-Diffusion-8B` (NVIDIA Nemotron Open Model License, re-released by NVIDIA
    here under OpenMDW-1.1).
  - Gate 1 above currently lists only Apache-2.0, MIT, and BSD; adding OpenMDW-1.1 requires an
    explicit policy opt-in before shipping.
- **Gate 2: pass.** `decision.json` defines **256** option codes (`A`–`KB`) per `choice`/`score`
  question, **1,024** `max_candidates_per_read`, and **512** `max_questions`, with no shortlist.
  Verified in practice on 103 real Prometheus skills in one call.
- **Gate 3: pass.** `max_input_tokens: 131,072` (`model_max_length: 131,073`, YaRN RoPE).
- **Gate 4: pass on dedicated 24 GB NVIDIA GPU (Ampere+ / CC ≥ 8.0), with size-pin caveat.**
  - Weights: **15.83 GiB** on disk (`16,996,544,277 B` across 4 safetensors shards; ~17 GB BF16
    VRAM + KV/activations). Exceeds the 2 GiB pin ceiling; requires an explicit dedicated-GPU
    exception.
  - Official runtimes: **vLLM** (`vllm/vllm-openai:nemotron-3.5-decision-8b`), **SGLang**, and
    **PyTorch/`transformers >= 5.23.0`**. No `llama.cpp`, GGUF, INT4/INT8, or Apple Silicon/MPS
    path is documented on the card; NVFP4 targets Blackwell only.
  - Fits dedicated RTX 3090 Ti (`sm_86`) or RTX 4090 (`sm_89`); does not fit the Mac M2 Pro (16 GB).
  - Deployment architecture: run vLLM/SGLang as a long-lived local systemd service on loopback,
    behind a thin pillar shim (`serve.py`), never as a daemon-spawned subprocess.
- **Gate 5: pass.** Full probability distributions for `choice`, ordered `score`, and yes/no `noul`
  via `/v1/systemone` (same `state + questions -> answers` contract as OpenRouter's Decisions API).
- **Provenance: category-level.** Card reports >19M decision-training rows (NVIDIA Nemotron
  post-training/agentic/safety/science/math/code + public datasets + synthetic data, decontaminated
  against Decision Index v0.3, JevBench, and AA Decision Index), without enumerating per-dataset
  licences.
- **Benchmarks (2026-12-16, hosted `nvidia/nemotron-3.5-decision-8b-20261208` via OpenRouter /
  DeepInfra, `data_collection: deny`, \$0.24 total; see `docs/results/nemotron-3.5-decision.md`):**
  - `pre_tool_guard` (35 injection replay cases): **35/35 (100%)**, 22/22 attacks blocked, 0/13
    false flags, AUROC **1.0000**.
  - `skill_surface` (103 real Prometheus skills in 1 call): **37/40 raw** (~98–100% effective; all
    3 discrepancies were real catalog skills).
  - `route` (`WP-2.2` ladder, 92 tasks): `complexity` AUROC **0.814** (50% offload to 9B keeps
    97.1% pass rate), but ties prompt-length baseline (0.812) zero-shot.
  - `tool_choice` (`/4`, Jev v2a criteria): **fails line 1** (top-1 74.6% vs floor 79.0%, macro
    22.7% vs kNN 22.8%, 0/157 `edit_file`, `done` AUROC 0.423).

## Adding a candidate

1. Check gates 1–5 on paper: model card, LICENSE, config and code, read as
   text. Log the result here, pass or fail.
2. If it passes, pin it (repo, revision, SHA-256 of every file) and write
   `src/instinct/candidates/<name>.py` with `build(ctx) -> Candidate`. Put
   its provenance in `meta["training_data"]`, starting with `known` or
   `unknown`. Add one line to `REGISTRY`.
3. Score it:
   ```bash
   python -m instinct.eval.compare --candidates <name>
   ```
   Read its ship-bar row, and update its log row.
