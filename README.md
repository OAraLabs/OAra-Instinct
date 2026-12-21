# OAra Instinct

Fast, bounded, local System-1 decisions for the [OAra Prometheus](https://github.com/OAraLabs/Prometheus) daemon — an Apache-2.0 decision pillar that handles tool surfacing, skill surfacing, pre-tool prompt-injection guarding, and complexity routing. **It advises; open Prometheus decides.**

> **Pre-trained Apache-2.0 models on Hugging Face:**
> - [`OAraLabs/OAra-Instinct-0.6B`](https://huggingface.co/OAraLabs/OAra-Instinct-0.6B) (`1.17 GB` Safetensors)
> - [`OAraLabs/OAra-Instinct-1.7B`](https://huggingface.co/OAraLabs/OAra-Instinct-1.7B) (`3.39 GB` Safetensors)
> - Both `OAra-Instinct-0.6B` and `OAra-Instinct-1.7B` were trained solely on public datasets and synthetic public-tool/security/routing data — zero corpus rows, zero daemon telemetry, and zero company or private user data.
> - Also compatible with any loopback `/v1/systemone` decision server (e.g. `NVIDIA-Nemotron-3.5-Decision-8B` via vLLM or SGLang).

It speaks Prometheus's `hooks/1.0` decision shape (`docs/contracts/hooks.md`, section 6.1): a request carries an option table that open daemon code built, and the answer is an option id or `abstain`, with a confidence score and the name and version of what decided.

## Principles

1. **Pillar advises, open Prometheus decides.** A backend can only pick an id from the option table it was handed. The engine turns any id outside the table into an abstain (`engine.py`), and the daemon validates again on its side.
2. **Additive by construction.** Deterministic rules answer first; learned backends act only where rules abstain. Every backend can run in **shadow** (measured and recorded, never applied) before opt-in activation (`engine.Engine`).
3. **Abstaining is mandatory.** Every decision point supports an explicit `abstain` answer (`types.ABSTAIN`). Results are split by **"none correct"** so a backend cannot game accuracy by never abstaining.
4. **Calibrate before you threshold.** An answer records whether its confidence went through a calibrator fitted on held-out data (`Answer.calibrated`), and thresholds are chosen on validation splits, never test.
5. **Claim only what's measured.** Every decision records per-call latency (`Decision.latency_ms`, `Outcome.latency_ms`) and exact model id + version.
6. **No content in decision logs.** Decision records carry ids, choices, confidences, reason codes, and latencies — never the goal, history, or option descriptions.
7. **Loopback-only by default.** The `/v1/systemone` client enforces loopback-only endpoints (`127.0.0.1` / `localhost` / `::1`) and fails closed on userinfo URLs or remote hosts unless explicitly overridden.

## Quickstart: Serving as a Prometheus Pillar (NDJSON)

### Mode 1: Loopback HTTP server (zero-dependency core)

Install the zero-dependency core package from PyPI or a local checkout:

```bash
pip install oara-instinct
oara-instinct serve \
  --endpoint http://127.0.0.1:8097/v1/systemone \
  --model OAraLabs/OAra-Instinct-1.7B

# Or from a local checkout:
uv sync
uv run oara-instinct serve \
  --endpoint http://127.0.0.1:8097/v1/systemone \
  --model OAraLabs/OAra-Instinct-1.7B
```

### Mode 2: Single-process local runtime (optional `[local]` extra)

Run a pinned Apache-2.0 checkpoint directly in-process with no separate HTTP server. Checkpoints download and verify strictly through `embed/pins.py` (pinned repo, commit SHA, SHA-256, and exact byte size per file); `serve --local` verifies on disk and makes zero network calls:

```bash
pip install 'oara-instinct[local]'
oara-instinct fetch 1.7b        # or 0.6b
oara-instinct serve --local 1.7b
```

`oara-instinct serve` (also runnable as `python -m instinct.serve`) speaks Prometheus's line-delimited JSON (`hooks/1.0`) protocol over `stdin`/`stdout`, emits a fail-closed `hello` handshake (advertising `"network": "loopback-only"` only when every backend is pinned to loopback or in-process), and handles `skill_surface`, `tool_surface`, `pre_tool_guard`, and `route` hooks.

## Privacy & Repository Guards

- Real daemon telemetry/corpus exports stay in the gitignored `data/` directory on your local machine: rows never go in git or PRs, and leave the machine only after `pii-filter/1`, only with the owner's explicit approval, and only with `data_collection: deny`, as in the hosted evaluations in `docs/results/`.
- `scripts/check_no_data.py` refuses commits staging any file under `data/`, data extensions, SQLite databases, corpus bundles, or files over 2 MiB.
- `scripts/check_no_secrets.py` refuses commits staging API keys/tokens (OpenRouter, Anthropic, GitHub, Hugging Face, AWS, Slack, Telegram, etc.), private key material, `100.x.x.x` Tailscale addresses, or `.env` files.

Enable both pre-commit checks once per clone:

```bash
git config core.hooksPath scripts/hooks
```

## Layout

| Path | What |
|---|---|
| `src/*/types.py` | Decision interface: `DecisionRequest`, `Option`, `Answer`, `Decision`, `ModelId`, `ABSTAIN` |
| `src/*/backend.py` | Adapter seam: `Backend` Protocol |
| `src/*/engine.py` | Additive cascade, shadow runs, option validation, per-call latency, content-free recorders |
| `src/*/cli.py` | Console entrypoint (`oara-instinct serve`, `fetch`, `--version`) |
| `src/*/local/` | Optional `[local]` single-process runtime and pinned Apache-2.0 checkpoints (`0.6b`, `1.7b`) |
| `src/*/serve.py` | Loopback-only / in-process NDJSON `hooks/1.0` pillar server for Prometheus |
| `src/*/nemotron/` | Loopback `/v1/systemone` HTTP client (`client.py`) and `pre_tool_guard` / `skill_surface` / `tool_surface` / `route` backends (`backends.py`) |
| `src/*/rules.py` | Deterministic `rules` backend (`NamedOption`, `DescriptionOverlap`) |
| `src/*/act.py` | Calibrated `ActOrAbstain` ("no tool now") detector over daemon facts |
| `src/*/calibration.py` | Reliability tables, ECE, Platt & isotonic calibration; `Calibrated` and `Thresholded` |
| `src/*/privacy.py` | Default PII & sensitive-domain redaction/drop filter (`pii-filter/1`) |
| `src/*/corpus/export.py` | Read-only snapshot corpus exporter (stdlib only, time-ordered splits) |
| `src/*/embed/` | Optional ONNX local embedding baseline (`bge-small-en-v1.5`) |
| `src/*/eval/` | Evaluation harness, calibration gates, comparison runner, markdown tables |
| `scripts/check_no_data.py` | Pre-commit guard against data files |
| `scripts/check_no_secrets.py` | Pre-commit guard against secrets and private addresses |

## Development

```bash
uv sync --group dev
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

## Changelog

See [CHANGELOG.md](https://github.com/OAraLabs/OAra-Instinct/blob/main/CHANGELOG.md) for release notes (including `0.2.0`: `oara-instinct` CLI, optional `[local]` single-process mode, and fail-closed privacy terms).

## License

Licensed under the [Apache License, Version 2.0](https://github.com/OAraLabs/OAra-Instinct/blob/main/LICENSE). See [NOTICE](https://github.com/OAraLabs/OAra-Instinct/blob/main/NOTICE) for attribution details.
