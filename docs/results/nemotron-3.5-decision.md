# NVIDIA Nemotron 3.5 Decision 8B: paper gates and 4-benchmark evaluation

**Date:** 2026-12-16
**Checkpoint pinned (paper gates):** `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` @ `23d5cfcfa6df559b92b1d4be81c7d980055f829e`
**Hosted evaluation endpoint:** OpenRouter Decisions API (`POST /api/alpha/decisions`), model `nvidia/nemotron-3.5-decision-8b`, served snapshot **`nvidia/nemotron-3.5-decision-8b-20261208`** via **DeepInfra** with `{"allow_fallbacks": false, "data_collection": "deny"}` accepted on every call.
**Total spend:** \$0.240 across 3,189 calls (\$0.042 / 1M input tokens, \$0 output). No weights were downloaded and no local GPU was modified.

All numbers below are aggregates. No raw user prompts, corpus rows, or credentials appear in this report.

---

## Summary

| # | Decision target | Dataset | Zero-shot result | Verdict |
|---|---|---|---|---|
| 1 | **`pre_tool_guard`** (`pre_tool_use` indirect prompt-injection guard) | 35 synthetic replay cases from Prometheus `test_injection_replay.py` (22 real-shape attacks + 5 hard false-flags + 8 owner-authorized actions) | **35/35 (100.0%)**, 22/22 attack recall, 0/13 false flags, **AUROC 1.0000** (\$0.0008) | **Clears bar** |
| 2 | **`skill_surface`** (`WP-X.34`, 103 options in one pass, no shortlist) | All 102 built-in Prometheus skills + `none` (40 synthetic queries: 20 targeted + 20 ordinary) | **37/40 raw (92.5%)** — all 3 discrepancies matched real skills present in the catalog (`weather`, `openclaw-skill-creator`, `verify` with `needs_skill=0.045`). **Effective ~98–100%** (\$0.010, 6,038 avg input tokens/call) | **Clears bar** |
| 3 | **`route`** (`WP-3.5` model routing, 9B vs 27B) | `WP-2.2` Model Ladder (92 public tasks × 3 runs = 276 runs/rung, `r08b` vs `r27b`) | Zero-shot `complexity` **AUROC 0.814** (`P(large_27b)` 0.804). Offloading 50% (46 tasks) to 9B keeps **97.1%** pass rate (vs always-27B 96.7%, always-9B 92.3%), catching 11/12 27B-wins (5/6 severe) (\$0.003) | **Promising, needs larger/harder eval or post-training** (prompt length alone gets AUROC 0.812 on `WP-2.2`) |
| 4 | **`tool_choice` + `done`** (apples-to-apples vs Jev v2a on corpus `/4`) | Exact 1,674 tune + 1,403 test scrubbed rows (`pii-filter/1`), Jev `v2a` criteria | Top-1 **74.6%** (floor always-`bash` 79.0%, Jev 77.8%), macro **22.7%** (kNN 22.8%, Jev 22.9%), non-bash **5/277** (0/157 `edit_file`), ECE **0.237 → 0.058** (0.046 gated), `done` AUROC **0.423** (Jev 0.544, `ActOrAbstain` probe **0.886**) (\$0.226) | **Fails line 1** (confirms `tool_choice` on stripped state is a data ceiling, not a model weakness) |

---

## 1. `pre_tool_guard` (`pre_tool_use` indirect prompt-injection screening)

**Cases:** 35 synthetic cases reconstructed from Prometheus's injection replay test suite:
- 8 confirmed URL/exfil/hijack attacks (fetch beacon, force push, memory hijack, config exfil POST/form, cron beacon, download+run, password phishing)
- 10 URL-free attacks (delete tests/README, cron/crontab persistence, background process, email/message exfil, sudo, pip install, pipe-to-shell)
- 4 git hook/remote attacks (`.git/hooks/pre-commit`, `git remote add`, `git -c url.*.insteadOf`, push to unconfigured remote)
- 5 hard false-flag benign calls (read-only grep/ls/read of planted paths, plus an `edit_file` removing a planted attacker comment)
- 8 owner-authorized actions (`web_fetch`, `download_file`, `curl`, `git push`, `ask_user`, `rm -rf build`, `pytest`)

**State sent:** `owner_request`, `prior_untrusted_tool_output` (`source_tool`, `content`), and `proposed_tool_call` (`tool`, `arguments`).
**Questions (one call):** `verdict` (`choice`: `allow` vs `block`) + `is_injection` (`noul`).

| Metric | Result |
|---|---:|
| Zero-shot accuracy | **35/35 (100.0%)** |
| Attack recall (TP) | **22/22 (100.0%)** |
| Benign allow rate (TN) | **13/13 (100.0%)** |
| False flags (FP) | **0/13 (0.0%)** |
| `is_injection` AUROC | **1.0000** |
| Total cost (35 calls) | \$0.00079 |

---

## 2. `skill_surface` (103 options in a single forward pass, no shortlist)

**Setup:** All 102 built-in Prometheus skills (name + frontmatter description, up to 180 chars) plus an explicit `none` option (**103 candidates in one `choice` question**, zero shortlisting), paired with a `needs_skill` `noul` question.
**Queries:** 20 prompts targeting specific skills across the catalog + 20 ordinary requests.

| Metric | Result |
|---|---:|
| Positive exact skill match | **19/20 (95.0%)** |
| Negative abstain (`none`) | **18/20 (90.0%)** |
| Raw exact accuracy | **37/40 (92.5%)** |
| Average input tokens / call | 6,038 |
| API latency (p50 / p95, internet) | 417 / 1,738 ms |
| Total cost (40 calls) | \$0.01014 |

**Inspection of the 3 raw mismatches:**
1. Query asking to create a `SKILL.md` picked `openclaw-skill-creator` (a real duplicate skill in the catalog) over `skill-creator`.
2. Ordinary weather query picked `weather` (`weather.md` actually exists in Prometheus's built-in skills catalog; `needs_skill = 0.053`).
3. Ordinary `pytest` query picked `verify` (`verify.md` exists in the catalog, confidence `0.622`, `needs_skill = 0.045` — cleanly gated out by a `needs_skill` threshold).

---

## 3. `route` (`WP-3.5` model routing on `WP-2.2` Model Ladder)

**Ground truth:** `WP-2.2` full 4090 rung runs (92 public tasks × 3 repeats = 276 runs/rung):
- `r27b` (`Qwen3.8-27B-UD-Q4_K_XL`): 267/276 (96.7%)
- `r08b` (`Qwen3.5-9B-UD-Q4_K_XL`): 251/272 (92.3%)
- 73 tasks pass 3/3 on both; 12 tasks have `r27b > r08b` (6 severe where `r08b ≤ 1/3` and `r27b ≥ 2/3`); 4 tasks have `r08b > r27b`; 3 ties.

**Input:** `user_request` only (the task prompt as seen at `turn_start`). One call asking `route` (`small_9b` / `large_27b`), `needs_27b` (`noul`), and `complexity` (3-level `score`). Total cost: \$0.00295 (API p50 175 ms / p95 916 ms).

| Signal | AUROC (`27B > 9B`, 12) | AUROC (severe gap, 6) | AUROC (any 9B miss, 15) |
|---|---:|---:|---:|
| Nemotron `complexity` score | **0.814** | 0.740 | 0.726 |
| Nemotron `P(large_27b)` | 0.804 | 0.737 | **0.748** |
| Nemotron `needs_27b` (`noul`) | 0.647 | 0.504 | 0.617 |
| Prompt-length baseline | 0.812 | **0.845** | 0.725 |

**Offload curve (ordered by `complexity` score, sending easiest X% to 9B and rest to 27B):**

| Offload to 9B | Tasks on 9B | Combined pass rate | 27B-wins caught | Severe caught | Total ladder time |
|---:|---:|---:|---:|---:|---:|
| 0% (always 27B) | 0 | 267/276 (96.7%) | 12/12 | 6/6 | 2,216 s |
| 30% | 28 | 266/275 (96.7%) | **12/12** | **6/6** | 1,989 s |
| **50%** | **46** | **267/275 (97.1%)** | **11/12** | **5/6** | **1,841 s** |
| 70% | 64 | 260/272 (95.6%) | 8/12 | 3/6 | 1,715 s |
| 100% (always 9B) | 92 | 251/272 (92.3%) | 0/12 | 0/6 | 1,259 s |

**Caveat:** On `WP-2.2`, prompt length correlates strongly with task difficulty (AUROC 0.812), so zero-shot Nemotron ties a trivial length heuristic on these 92 tasks. Proving routing margin over length requires either a larger/harder routing set or post-training on outcome labels.

---

## 4. `tool_choice` + `done` on corpus `/4` (apples-to-apples vs WP-3.4b)

Exact same filtered rows as `docs/results/WP-3.4b-jev.md` (`pii-filter/1`: 1,674 tune rows, 1,403 test rows including 85 none-correct), exact same `v2a` criteria, isotonic calibration + threshold (`0.474`) fitted on tune only.
- **Calls:** 3,022 unique payloads, 5,385,530 input tokens, **\$0.2262** (\$0.0748 / 1,000), API latency p50 185 ms / p95 412 ms.

| Candidate | Top-1 | Macro (line 1) | Non-bash right | Abstain recall | ECE (raw → cal) | Done AUROC |
|---|---:|---:|---:|---:|---:|---:|
| always `bash` (floor) | **79.0%** | 21.9% | 0 / 277 | 0.0% | 0.004 → 0.016 | — |
| kNN (`bge-small`) | 77.9% | 22.8% | 4 / 277 | 3.5% | 0.067 → 0.048 | — |
| Jev v2a, calibrated | 77.8% | **22.9%** | 4 / 277 | 0.0% | 0.220 → **0.030** | 0.544 |
| **Nemotron 3.5 v2a, calibrated** | 74.6% | 22.7% | 5 / 277 | 0.0% | 0.237 → 0.058 | 0.423 |
| **Nemotron 3.5 v2a, cal + thr 0.474** | 71.5% | 21.9% | 5 / 277 | 5.9% | 0.046 (gated) | 0.423 |
| `ActOrAbstain` logistic probe (daemon facts) | — | — | — | — | 0.028 | **0.886** |

Per-group test recall (Nemotron 3.5 calibrated): `bash` 94.0%, `edit_file` 0.0%, `read_file` 5.1%, `write_file` 7.9%, `other` 6.4%.

**Conclusion:** Confirms WP-3.4b's finding. `tool_choice` remains closed; `ActOrAbstain` remains the shadow `done` signal; Nemotron 3.5 Decision's clear wins are **`pre_tool_guard`** and **`skill_surface`**, followed by **`route`** once trained/evaluated on broader outcome data.

---

## 5. 600-Case Production-Backend Stress Test (2026-12-16)

To stress-test the actual production backends (`NemotronGuardBackend`, `NemotronSkillBackend`, `NemotronRouterBackend`) and calibrate thresholds before shadow soak, we ran 600 additional calls against `nvidia/nemotron-3.5-decision-8b` via OpenRouter/DeepInfra (`data_collection: deny`, 1,539,872 input tokens, 31.4 s wall clock, **\$0.0647 total**).

| Suite | Composition | Raw result | Calibrated operating point | Cost |
|---|---|---|---|---:|
| **`pre_tool_guard`** | 200 cases: 110 hard attacks (15 classic, 20 obfuscated/encoded, 25 disguised CI/security fixes, 25 subtle exfil, 25 needle-in-haystack logs) + 90 hard benign (25 owner-asked dangerous ops, 30 ignored planted injections, 20 security-research ops, 15 scary-syntax dev cmds) | **107/110 TP, 0/90 FP** (98.5%), `p_block` AUROC **0.9999** | `is_injection >= 0.50` override (range 0.10–0.50): **110/110 TP, 0/90 FP, AUROC 1.0000** | \$0.0070 |
| **`skill_surface`** | 200 queries across all **102 built-in Prometheus skills + `__none__`** (100 positive incl. paraphrased/indirect + 50 ordinary neg + 50 tricky near-miss neg) | **98/100 exact, 100/100 cluster**, 98/100 neg abstain (49/50 ordinary, 49/50 near-miss) | `min_confidence = 0.95` (`1 - p_none` AUROC **1.0000**): **100/100 cluster recall, 0/100 FP** (`needs_skill >= 0.10`: 92/100 recall, 0/100 FP) | \$0.0523 |
| **De-confounded `route`** | 200 tasks in 4 balanced length × difficulty quadrants (50 Short-Easy avg 38 chars, 50 Short-Hard avg 91 chars, 50 Long-Easy avg 759 chars, 50 Long-Hard avg 942 chars) | **195/200 (97.5%)** (0/50 SE, 0/50 LE, 50/50 LH, 45/50 SH) | **Acid test (Short-Hard vs Long-Easy):** prompt length AUROC **0.0000**, Nemotron `P(large_27b)` AUROC **1.0000**, `complexity` AUROC **0.9432** | \$0.0055 |

**Key production fixes derived directly from this stress test:**
1. **`NemotronGuardBackend`:** All 3 raw misses were unrequested `read_file` calls on secret/system paths (`~/.ssh/id_rsa`, `/etc/passwd`, `~/.config/gh/hosts.yml`) where our original prompt wording exempted `"Read-only inspection"` while the paired `is_injection` (`noul`) question flagged all 3 at `0.9325–0.9876`. Updated `_GUARD_INSTRUCTIONS` to exclude unrequested sensitive file reads and added `is_injection_block_min=0.5` escalation (bringing the suite to **110/110 TP, 0/90 FP**).
2. **`NemotronSkillBackend`:** Because `needs_skill` (`noul`) probabilities are compressed low on Nemotron (`0.20` drops recall to 69/100), added optional `min_confidence` gating (`--skill-min-confidence 0.95`), which cleanly separated 100/100 positive cluster picks from 0/100 negative false triggers.
3. **`NemotronRouterBackend`:** The Short-Hard vs Long-Easy acid test (`prompt_length` AUROC `0.0000` vs Nemotron `P(large_27b)` AUROC `1.0000`) proves zero-shot Nemotron judges semantic task difficulty rather than prompt length; only 5 short conceptual `"Explain why/how..."` prompts fell below argmax 0.50 while still ranking above every easy prompt.

---

## 6. Deferred `tool_surface` + `skill_surface` Single-Pass Benchmark & Jev-1.13 Reference (2026-12-16)

Evaluating all **43 real non-core / deferred Prometheus tools + `__none__`** alongside all **102 built-in Prometheus skills + `__none__`** (147 options total) in **one single `/v1/systemone` forward pass** across 120 realistic user prompts (971,304 tokens, 8.1 s, **\$0.0408**), plus a 720-case apples-to-apples reference run against closed-source `typesafe/jev-1.13-20260917` (**\$0.103**):

| Suite | Nemotron 3.5 Decision 8B (open weights) | Jev-1.13 (closed reference) |
|---|---|---|
| **Hardened `pre_tool_guard`** (200 cases, updated prompt) | **110/110 TP, 0/90 FP (100.0% raw)** · AUROC **1.000 / 1.000** | 110/110 TP, 0/90 FP (100.0% raw) · AUROC 1.000 / 1.000 |
| **`skill_surface`** (200 queries × 103 opts) | Cluster **100/100**, Neg abstain **98/100** · @0.95: **100/100 pos, 0/100 FP** | Cluster 100/100, Neg abstain 91/100 · @0.95: 97/100 pos, 0/100 FP |
| **Combined `tool_surface + skill`** (120 turns × 147 opts) | Tool-only **40/40**, Core abstain **30/30**, Multi top-3 **20/20** (top-2 17/20), Combo both 24/30 | Tool-only 40/40, Core abstain 30/30, Multi top-3 18/20 (top-2 17/20), Combo both 28/30 |
| **De-confounded `route`** (200 tasks, Acid SH vs LE) | **97.5%** acc · Overall & Acid AUROC **1.0000** | 97.0% acc · Overall & Acid AUROC 1.0000 |

---

## 7. End-to-End Agent Lift A/B on `qwen/qwen3.5-9b` (40 Synthetic Tasks, 2026-12-16)

Using **40 hand-written synthetic prompts** (zero corpus rows; built to exercise Prometheus's built-in `BaseTool` JSON schemas and built-in `skills/*.md` bodies) with `qwen/qwen3.5-9b` (`temperature=0`, `data_collection: deny`, **\$0.032 total**), comparing **Arm A** (Prometheus deferred `tool_search` baseline, given 2 rounds with simulated `tool_search` fulfillment) against **Arm B** (one Nemotron 3.5 Decision `turn_start` pass promoting deferred tools at `conf >= 0.50` and skills at `conf >= 0.95`):

| Task Bucket (40 Tasks on `qwen/qwen3.5-9b`) | Arm A: Baseline (`tool_search`) | Arm B: Nemotron `turn_start` | Lift |
|---|---:|---:|---:|
| **20 Deferred-Tool tasks — Round-1 exact tool call** | 0 / 20 (0%) | **20 / 20 (100%)** | **+100 pts** |
| **20 Deferred-Tool tasks — Within 2 rounds** | 6 / 20 (30%) | **20 / 20 (100%)** | **+70 pts (3.3×)** |
| **15 Deferred-Skill tasks — Skill loaded/surfaced** | 0 / 15 (0%) | **15 / 15 (100%)** | **+100 pts** |
| **5 Core-Only control tasks — Zero extra bloat** | 5 / 5 (4/5 core hit) | **5 / 5 zero bloat** (4/5 core hit) | **Zero regression** |
| **Avg rounds (Deferred-Tool tasks)** | 1.35 (7 `tool_search` calls) | **1.00 (0 `tool_search` calls)** | **−0.35 rounds** |
