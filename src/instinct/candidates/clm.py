"""CLM-v0.1-8B (Contrastive-LM), through its own server, ``clm-serve``.

**Not run (2026-09-26).** The package embeds with its Qwen3-8B encoder only
through vLLM on Linux with an NVIDIA GPU. It has no transformers path, and
the BF16 weights (16.4 GB) exceed a 16 GB laptop's memory. A quantized path
would be unofficial, with fidelity unestablished. This adapter is ready for
an explicitly started ``clm-serve`` instance.

**Shape.** ``clm-serve`` takes TypeSafe's state, question and answer
objects at ``POST /v1/systemone`` with model ``clm-latest``
(``src/clm/server.py`` and ``schema.py`` at bb42c6c): the same fields as
Jev, but a different path and model id. So this is a thin client behind the
Jev backend, with the same criteria, state and privacy filter, and the
same cache discipline under ``data/``.

**State limit.** The server embeds ``"<state as text>\\n\\n<instructions>"``
and truncates at 2,048 tokens, from the right on newer vLLM, which would cut
the question. This client trims the goal instead, so each question's text
fits. It counts with Qwen3-8B's own tokenizer (pinned) and reports how many
rows needed it.

**No native abstain.** The probabilities are a softmax over the candidates
given; abstaining comes from the calibrated threshold.

**Licences.**
- Heads: Contrastive-LM/CLM-v0.1-8B @ e939398d…, Apache-2.0 (card and LICENSE).
- Encoder: Qwen/Qwen3-8B @ b968826d…, Apache-2.0 (card and LICENSE).

The head checkpoint is a pickle (``CLM_v0.1-8B.pt``) and nothing here loads
it.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from ..embed.pins import ModelPin, PinnedFile, fetch, model_dir, verify
from ..eval.harness import Item
from ..jev.backend import JevBackend
from ..jev.client import (
    JevNotCached,
    JevResult,
    JevUnavailable,
    Transport,
    input_digest,
    urllib_transport,
)
from ..jev.criteria import VERSIONS
from ..privacy import require_site_terms, site_terms_metadata
from ..types import Answer
from .base import Candidate, Context

SENDS_OFF_MACHINE: Final[bool] = True

SERVE_PATH: Final = "/v1/systemone"
SERVE_MODEL: Final = "clm-latest"
STATE_TOKEN_LIMIT: Final = 2048
#: Tokens kept free under the limit: the separator, and slack for the
#: server's own tokenisation of the rendered text.
_MARGIN: Final = 16
HEADS: Final = "Contrastive-LM/CLM-v0.1-8B@e939398d4556fcd9400c76fa8c5a513202f42b0a"
QWEN3_8B_TOKENIZER: Final = ModelPin(
    repo="Qwen/Qwen3-8B",
    revision="b968826d9c46dd6066d109eabc6255188de91218",
    license="apache-2.0",
    files=(
        PinnedFile(
            "tokenizer.json",
            "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
            11_422_654,
        ),
    ),
)


def to_text(x: Any, indent: int = 0) -> str:
    """How ``clm-serve`` renders a state (``schema.to_text``, bb42c6c), so counts match."""
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int | float):
        return str(x)
    pad = " " * indent
    if isinstance(x, dict):
        parts = []
        for k, v in x.items():
            if isinstance(v, dict | list) and v:
                parts.append(f"{pad}{k}:\n{to_text(v, indent + 2)}")
            else:
                parts.append(f"{pad}{k}: {to_text(v)}")
        return ("\n\n" if indent == 0 else "\n").join(parts)
    if isinstance(x, list | tuple):
        parts = []
        for v in x:
            if isinstance(v, dict | list) and v:
                parts.append(f"{pad}-\n{to_text(v, indent + 2)}")
            else:
                parts.append(f"{pad}- {to_text(v)}")
        return "\n".join(parts)
    return json.dumps(x, ensure_ascii=False)


def state_text(state: Any, instructions: Any) -> str:
    s, i = to_text(state).strip(), to_text(instructions).strip()
    return f"{s}\n\n{i}" if s and i else (s or i)


class Trimmer:
    """Cuts ``state.request`` (the goal) until every question's text fits the limit."""

    def __init__(
        self,
        count: Callable[[str], int],
        encode_decode: Callable[[str, int], str],
        limit: int = STATE_TOKEN_LIMIT,
    ) -> None:
        self._count = count
        self._cut = encode_decode
        self._limit = limit - _MARGIN

    def __call__(self, payload: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
        state = dict(payload["state"])
        worst = max(
            self._count(state_text(state, q.get("instructions")))
            for q in payload["questions"].values()
        )
        if worst <= self._limit:
            return dict(payload), False
        request = str(state.get("request") or "")
        keep = max(0, self._count(request) - (worst - self._limit))
        state["request"] = self._cut(request, keep)
        return {**payload, "state": state}, True


def qwen_trimmer(models_root: Path) -> Trimmer:
    from tokenizers import Tokenizer

    directory = model_dir(QWEN3_8B_TOKENIZER, models_root)
    if not (directory / "tokenizer.json").is_file():
        fetch(QWEN3_8B_TOKENIZER, models_root)
    verify(QWEN3_8B_TOKENIZER, directory)
    tok = Tokenizer.from_file(str(directory / "tokenizer.json"))

    def count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False).ids)

    def cut(text: str, keep: int) -> str:
        ids = tok.encode(text, add_special_tokens=False).ids[:keep]
        return str(tok.decode(ids))

    return Trimmer(count, cut)


class ClmClient:
    """``clm-serve``'s ``/v1/systemone`` behind a cache under ``data/``. No bill."""

    def __init__(
        self,
        base_url: str | None,
        cache_dir: Path,
        trim: Callable[[Mapping[str, Any]], tuple[dict[str, Any], bool]],
        *,
        api_key: str | None = None,
        transport: Transport = urllib_transport,
        timeout: float = 120.0,
        terms_path: Path | None = None,
    ) -> None:
        if "data" not in Path(cache_dir).resolve().parts:
            raise ValueError(f"the CLM cache must live under data/, not {cache_dir}")
        self._url = None if base_url is None else base_url.rstrip("/") + SERVE_PATH
        self._terms_path = terms_path
        terms_meta = (
            site_terms_metadata(terms_path) if self._url is None else require_site_terms(terms_path)
        )
        self._site_terms_loaded: bool = bool(terms_meta["site_terms_loaded"])
        self._site_terms_sha256: str | None = terms_meta["site_terms_sha256"]
        self._cache_dir = Path(cache_dir)
        self._trim = trim
        self._key = api_key
        self._transport = transport
        self._timeout = timeout
        recorded = self._cache_dir / "version.json"
        self._version: str | None = (
            json.loads(recorded.read_text())["version"] if recorded.is_file() else None
        )
        self.trimmed: set[str] = set()

    def __repr__(self) -> str:
        return f"ClmClient({'offline' if self._url is None else 'online'}, {self._version})"

    @property
    def version(self) -> str | None:
        return self._version

    @property
    def spent_usd(self) -> float:
        return 0.0

    @property
    def site_terms_loaded(self) -> bool:
        return self._site_terms_loaded

    @property
    def site_terms_sha256(self) -> str | None:
        return self._site_terms_sha256

    def _path(self, criteria_key: str, digest: str) -> Path:
        version = (self._version or "unknown").replace("/", "_")
        leaf = Path(criteria_key) / digest[:2] / f"{digest}.json"
        return self._cache_dir / "responses" / version / leaf

    def _prepare(self, payload: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
        trimmed, cut = self._trim(payload)
        digest = input_digest(trimmed)
        if cut:
            self.trimmed.add(digest)
        return trimmed, digest

    def lookup(self, criteria_key: str, payload: Mapping[str, Any]) -> JevResult | None:
        _, digest = self._prepare(payload)
        path = self._path(criteria_key, digest)
        if self._version is None or not path.is_file():
            return None
        entry = json.loads(path.read_text())
        return JevResult(
            entry["response"]["answers"],
            entry["version"],
            0,
            0.0,
            float(entry["latency_ms"]),
            cached=True,
        )

    def decide(self, criteria_key: str, payload: Mapping[str, Any]) -> JevResult:
        hit = self.lookup(criteria_key, payload)
        if hit is not None:
            return hit
        if self._url is None:
            raise JevNotCached(f"no cached CLM response for {criteria_key} (offline)")
        require_site_terms(self._terms_path)
        trimmed, digest = self._prepare(payload)
        body = json.dumps({"model": SERVE_MODEL, **trimmed}, ensure_ascii=False).encode()
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        started = time.perf_counter()
        try:
            status, raw = self._transport(self._url, body, headers, self._timeout)
        except (OSError, TimeoutError) as error:
            raise JevUnavailable(f"clm-serve unreachable ({type(error).__name__})") from None
        latency_ms = (time.perf_counter() - started) * 1000
        if status != 200:
            raise JevUnavailable(f"clm-serve answered HTTP {status}")
        response = json.loads(raw)
        if not isinstance(response.get("answers"), dict) or not isinstance(
            response.get("model"), str
        ):
            raise JevUnavailable("clm-serve's response breaks its documented shape")
        version = response["model"]
        if self._version is None:
            self._version = version
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            (self._cache_dir / "version.json").write_text(json.dumps({"version": version}))
        elif version != self._version:
            raise JevUnavailable(f"clm-serve now serves {version}, not {self._version}")
        path = self._path(criteria_key, digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"version": version, "response": response, "latency_ms": latency_ms})
        )
        return JevResult(response["answers"], version, 0, 0.0, latency_ms, cached=False)


def trim_report(
    items: Sequence[Item], trimmer: Trimmer, criteria_version: str = "v1"
) -> dict[str, int]:
    """How many requests the 2,048-token state limit would force a trim on. Counts only."""
    backend = JevBackend(
        _NullDecider(), VERSIONS[criteria_version], name="clm", require_terms=False
    )
    sent = trimmed = 0
    for item in items:
        payload = backend.payload(item.request)
        if isinstance(payload, Answer):
            continue
        sent += 1
        trimmed += trimmer(payload)[1]
    return {"requests": sent, "trimmed": trimmed, "limit_tokens": STATE_TOKEN_LIMIT}


class _NullDecider:
    version: str | None = None
    spent_usd = 0.0

    def decide(self, criteria_key: str, payload: Mapping[str, Any]) -> JevResult:
        raise JevNotCached("no CLM server")

    def lookup(self, criteria_key: str, payload: Mapping[str, Any]) -> JevResult | None:
        return None


def build(ctx: Context) -> Candidate:
    terms_meta = site_terms_metadata() if ctx.offline else require_site_terms()
    trimmer = qwen_trimmer(ctx.data_dir / "models")
    url = None if ctx.offline else ctx.setting("clm", "url", "http://127.0.0.1:8700")
    client = ClmClient(url, ctx.data_dir / "clm", trimmer, api_key=os.environ.get("CLM_API_KEY"))
    criteria = VERSIONS[ctx.setting("clm", "criteria", "v1")]
    backend = JevBackend(client, criteria, name="clm", require_terms=not ctx.offline)

    def prefetch(items: Sequence[Item]) -> Mapping[str, Any]:
        for item in items:
            payload = backend.payload(item.request)
            if not isinstance(payload, Answer):
                client.decide(criteria.key, payload)
        return {**trim_report(items, trimmer), **terms_meta, "served": client.version}

    def latency(request: Any) -> float | None:
        result = backend.recorded(request)
        return None if result is None else result.latency_ms

    return Candidate(
        "clm",
        backend,
        prepare=prefetch,
        done_score=backend.done_score,
        call_latency_ms=latency,
        latency_label="clm-serve round trip, wherever it runs (see meta)",
        meta={
            "heads": HEADS,
            "encoder": QWEN3_8B_TOKENIZER.model_id,
            "license": "apache-2.0 (heads and encoder)",
            "server": url,
            "criteria": criteria.key,
            "native_abstain": "none: a softmax over the candidates given",
            "training_data": (
                "known (named on the card and README): ~60M Nemotron DQA Q&A pairs, ~30M "
                "synthetic hard negatives from Gemini 2.5 Flash-Lite, ~1M Agent Data Protocol "
                "trajectories plus Endless-Terminals and LiteCoder-Terminal-SFT; those "
                "datasets' own licences not checked"
            ),
            **terms_meta,
        },
    )
