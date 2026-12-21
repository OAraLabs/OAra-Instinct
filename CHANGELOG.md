# Changelog

## 0.2.1

- **Single-process `--local` pre-`hello` kernel warmup (#5):** `_DualEncoderRuntime.warmup()` runs one tiny dummy forward pass (turn + option shapes) and synchronizes CUDA/MPS inside `LocalSystemOneClient.from_pin()` before `serve_stdio()` emits `hello`. Eliminates cold Metal/CUDA shader compilation stalls on consult #1 (`1.7b` consult #1 drops from `>2.0s` to `~184 ms` on Apple Silicon MPS) while keeping the `hello` payload unchanged.

## 0.2.0

First PyPI release of `oara-instinct` (Apache-2.0, zero-dependency core).

- **PyPI packaging & `oara-instinct` CLI (#2):** Published under `oara-instinct` while keeping the core strictly zero-dependency (`dependencies = []`) and the Python import package as `instinct`. Added the `oara-instinct serve` / `--version` console entrypoint, dynamic `importlib.metadata` resolution (including Hatchling editable installs), explicit sdist inclusion excluding `data/`, and a two-job OIDC Trusted Publishing workflow (`.github/workflows/publish.yml`).
- **Optional `[local]` single-process mode (#3):** Added an optional `[local]` extra (`torch`, `transformers`, `safetensors`, `tokenizers`; no `huggingface_hub`) with `oara-instinct fetch <0.6b|1.7b>` and `oara-instinct serve --local <0.6b|1.7b>`. Checkpoints load strictly through `embed/pins.py` (pinned repo, full commit SHA, Apache-2.0 license, exact byte size, and SHA-256 per file; `local_files_only=True`, `trust_remote_code=False`, Safetensors `strict=True`, zero network I/O during `serve`). Loopback HTTP mode (`--endpoint http://127.0.0.1:...`) is unchanged.
- **Fail-closed privacy terms for off-machine paths (#1):** Resolved site privacy terms from `INSTINCT_PRIVACY_TERMS` or `<repo_root>/data/privacy_terms.txt` (independent of CWD), failing closed (`PrivacyTermsMissing` / `PrivacyTermsInvalid`) on every off-machine path (`jev`, `clm`, `compare` with off-machine candidates, and remote `SystemOneClient` / `Nemotron*Backend` screening with defense in depth), while leaving local-only scoring and loopback inference unaffected and recording content-free `site_terms_loaded` / `site_terms_sha256` provenance.

## 0.1.0

- Initial public Apache-2.0 release (`2e48c03`): bounded `hooks/1.0` decision engine, loopback-only NDJSON `serve` seam for Prometheus, `/v1/systemone` client and `skill_surface` / `tool_surface` / `pre_tool_guard` / `route` backends, deterministic rules, calibration/thresholding, privacy filter (`pii-filter/1`), and evaluation harness.
