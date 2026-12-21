"""The Jev call through OpenRouter: request, cache, spend cap, version.

The shape is OpenRouter's Decisions API reference (``POST
/api/alpha/decisions``, read 2026-09-26)::

    POST https://openrouter.ai/api/alpha/decisions
    Authorization: Bearer <OPENROUTER_API_KEY>
    {"model": "typesafe/jev-1.13", "state": ..., "questions": {...},
     "provider": {...}}

    -> {"answers": {...}, "id": ..., "model": "typesafe/jev-1.13-20260917",
        "provider": "TypeSafe",
        "usage": {"cost": ..., "input_tokens": n, "output_tokens": m}}

Rules this module enforces, so no caller can forget them:

- **Key.** ``OPENROUTER_API_KEY`` comes from the environment or the
  gitignored ``.env``. It never appears in a repr, an error, a log line or
  the cache.
- **Pinned.** Only ``typesafe/jev-1.13``: no ``-latest`` alias, no router.
  The provider is TypeSafe only, with no fallback to another provider and
  none that collects data (``data_collection: deny``). A response naming
  another model is refused.
- **Version.** The served snapshot (``typesafe/jev-1.13-20260917``) is
  recorded with the first response. A different one later stops the run
  (:class:`JevVersionChanged`), so tune and test can't straddle a model
  update.
- **Cache.** Every raw response is kept under ``data/`` (gitignored), keyed
  by served version, criteria version and a hash of the exact input (the
  row as sent). A hit costs nothing and is never re-sent.
- **Spend.** Each response reports its cost; without one, it is priced from
  ``input_tokens`` at the listed $0.042 per million (output is free). A
  persistent ledger holds what was spent; before each call an upper
  estimate is reserved, so the cap can't be crossed, not even by calls in
  flight.
- **Retries.** 408, 429 and 5xx (and network errors) back off and retry,
  three times at most. Auth, credit and provider errors stop at once: a
  person has to act on them.
- **Data policy.** If OpenRouter refuses Jev
  *only* for ``data_collection: deny``, the call is sent once more without
  it. The client then keeps the fallback, flags it in the ledger, and
  records the provider in every cache entry. Account privacy settings are
  not that refusal and still stop the run.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from ..privacy import require_site_terms

DECISIONS_URL: Final = "https://openrouter.ai/api/alpha/decisions"
PINNED_MODEL: Final = "typesafe/jev-1.13"
PROVIDER: Final[dict[str, Any]] = {
    "only": ["typesafe"],
    "allow_fallbacks": False,
    "data_collection": "deny",
}
#: If OpenRouter refuses Jev *only* because of ``data_collection: deny``,
#: retry once without it, for Jev only, and record the fallback in the report.
PROVIDER_WITHOUT_DATA_POLICY: Final[dict[str, Any]] = {
    "only": ["typesafe"],
    "allow_fallbacks": False,
}
_DATA_POLICY_REFUSAL = re.compile(r"data policy", re.IGNORECASE)
KEY_ENV: Final = "OPENROUTER_API_KEY"
#: The listed price (OpenRouter's endpoint list, 2026-09-26): $0.042 per
#: million input tokens; output is free. Used only when a response doesn't
#: report its cost.
PRICE_PER_INPUT_TOKEN_USD: Final = 0.042 / 1_000_000
SPEND_CAP_USD: Final = 5.0
MAX_RETRIES: Final = 3
#: Jev bills the state plus the questions plus its own framing. The docs'
#: example bills 476 tokens for about 700 bytes of input JSON; half a token
#: per byte plus 1,000 stays well above that, so a reservation errs high.
_ESTIMATE_TOKENS_PER_BYTE: Final = 0.5
_ESTIMATE_OVERHEAD_TOKENS: Final = 1000
_SAFE = re.compile(r"[^A-Za-z0-9._@-]")

#: ``(url, body, headers, timeout) -> (status, response body)``. Raises
#: only for a transport failure (no HTTP status).
Transport = Callable[[str, bytes, Mapping[str, str], float], tuple[int, bytes]]


class JevKeyMissing(RuntimeError):
    """The key isn't set. Stop and ask the maintainer; never guess one."""


class JevAccessError(RuntimeError):
    """Auth, credits, provider or data policy refused the call. Stop for operator review."""


class JevRequestError(RuntimeError):
    """OpenRouter refused the request itself (a 4xx that isn't access): our bug."""


class JevUnavailable(RuntimeError):
    """No usable response after the retries, or one that breaks the documented shape."""


class JevVersionChanged(RuntimeError):
    """The served snapshot differs from the one this cache recorded."""


class JevNotCached(LookupError):
    """Offline, and this input has no cached response."""


class SpendCapReached(RuntimeError):
    """The next call could cross the spend cap."""


def _read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def load_api_key(env: Mapping[str, str] | None = None, dotenv: Path | None = Path(".env")) -> str:
    """From the environment, else from the ``.env`` file."""
    env = os.environ if env is None else env
    key = env.get(KEY_ENV)
    if not key and dotenv is not None and dotenv.is_file():
        key = _read_dotenv(dotenv).get(KEY_ENV)
    if not key:
        raise JevKeyMissing(f"{KEY_ENV} not set: put it in the environment or the gitignored .env")
    return key


def urllib_transport(
    url: str, body: bytes, headers: Mapping[str, str], timeout: float
) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read()
    except urllib.error.HTTPError as error:
        return int(error.code), error.read()


@dataclass(frozen=True, slots=True)
class JevResult:
    answers: Mapping[str, Mapping[str, Any]]
    #: The served snapshot the response reported in ``model``.
    version: str
    input_tokens: int
    cost_usd: float
    #: Wall time of the call that produced it, network included. A cache hit
    #: carries the original call's time, never the cache read's.
    latency_ms: float
    cached: bool


def input_digest(payload: Mapping[str, Any]) -> str:
    """The row hash: the exact input as sent, canonically serialised."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def _error(payload: Any) -> str:
    """OpenRouter's ``{"error": {"code", "message"}}``, as one short line."""
    error = payload.get("error") if isinstance(payload, Mapping) else None
    if not isinstance(error, Mapping):
        return ""
    return str(error.get("message") or "")[:300]


def _check_schema(payload: Any) -> None:
    """The documented output schema's required parts."""
    if not isinstance(payload, Mapping):
        raise JevUnavailable("response breaks the documented schema: not an object")
    answers, usage = payload.get("answers"), payload.get("usage")
    if not isinstance(answers, Mapping) or not all(
        isinstance(a, Mapping) and isinstance(a.get("type"), str) for a in answers.values()
    ):
        raise JevUnavailable("response breaks the documented schema: answers")
    if not isinstance(usage, Mapping) or not isinstance(usage.get("input_tokens"), int):
        raise JevUnavailable("response breaks the documented schema: usage.input_tokens")
    if not isinstance(payload.get("model"), str) or not payload["model"]:
        raise JevUnavailable("response breaks the documented schema: model")
    if not payload["model"].startswith(PINNED_MODEL + "-"):
        raise JevUnavailable(
            f"response came from {payload['model']}, not the pinned {PINNED_MODEL}"
        )


class JevClient:
    """Jev on OpenRouter, pinned, behind a cache and a spend cap.

    ``api_key=None`` is offline: cache hits only, :class:`JevNotCached`
    otherwise. Thread-safe, so a prefetch can run calls concurrently.
    """

    def __init__(
        self,
        api_key: str | None,
        cache_dir: Path,
        *,
        model: str = PINNED_MODEL,
        transport: Transport = urllib_transport,
        spend_cap_usd: float = SPEND_CAP_USD,
        sleep: Callable[[float], None] = time.sleep,
        timeout: float = 60.0,
        backoff_s: float = 2.0,
        terms_path: Path | None = None,
    ) -> None:
        if model != PINNED_MODEL:
            raise ValueError(f"only the pinned {PINNED_MODEL}, not {model!r}")
        if "data" not in Path(cache_dir).resolve().parts:
            raise ValueError(
                f"the Jev cache must live under a gitignored data/ directory, not {cache_dir}"
            )
        self._key = api_key
        self._terms_path = terms_path
        self._cache_dir = Path(cache_dir)
        self._transport = transport
        self._cap = float(spend_cap_usd)
        self._sleep = sleep
        self._timeout = timeout
        self._backoff_s = backoff_s
        self._lock = threading.Lock()
        self._ledger_path = self._cache_dir / "spend.json"
        self._version_path = self._cache_dir / "version.json"
        ledger = self._read(self._ledger_path) or {}
        self._spent = float(ledger.get("spent_usd", 0.0))
        self._tokens = int(ledger.get("input_tokens", 0))
        self._calls = int(ledger.get("calls", 0))
        self._reserved = 0.0
        self._provider: dict[str, Any] = dict(PROVIDER)
        self._data_collection_fallback = False
        recorded = self._read(self._version_path)
        self._version: str | None = recorded.get("version") if recorded else None

    def __repr__(self) -> str:
        mode = "online" if self._key else "offline"
        return (
            f"JevClient({mode}, cache={self._cache_dir}, version={self._version}, "
            f"spent=${self._spent:.4f} of ${self._cap:.2f})"
        )

    __str__ = __repr__

    @property
    def offline(self) -> bool:
        return self._key is None

    @property
    def version(self) -> str | None:
        """The served snapshot this cache recorded, once a call has reported one."""
        return self._version

    @property
    def spent_usd(self) -> float:
        return self._spent

    @property
    def provider(self) -> dict[str, Any]:
        """The provider routing this client sends now."""
        return dict(self._provider)

    @property
    def data_collection_fallback(self) -> bool:
        """True once OpenRouter refused ``data_collection: deny`` and it was dropped."""
        return self._data_collection_fallback

    @property
    def ledger(self) -> dict[str, Any]:
        return {
            "spent_usd": self._spent,
            "input_tokens": self._tokens,
            "calls": self._calls,
            "cap_usd": self._cap,
            "data_collection_fallback": self._data_collection_fallback,
        }

    # -- cache ----------------------------------------------------------------------------

    @staticmethod
    def _read(path: Path) -> dict[str, Any] | None:
        try:
            data = json.loads(path.read_text())
        except FileNotFoundError:
            return None
        return data if isinstance(data, dict) else None

    @staticmethod
    def _write(path: Path, data: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as handle:
                json.dump(data, handle, sort_keys=True)
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            raise

    def _entry_path(self, version: str, criteria_key: str, digest: str) -> Path:
        return (
            self._cache_dir
            / "responses"
            / _SAFE.sub("_", version)
            / _SAFE.sub("_", criteria_key)
            / digest[:2]
            / f"{digest}.json"
        )

    def _cached(self, criteria_key: str, digest: str) -> JevResult | None:
        if self._version is None:
            return None
        entry = self._read(self._entry_path(self._version, criteria_key, digest))
        if entry is None:
            return None
        return JevResult(
            answers=entry["response"]["answers"],
            version=entry["version"],
            input_tokens=int(entry["input_tokens"]),
            cost_usd=float(entry["cost_usd"]),
            latency_ms=float(entry["latency_ms"]),
            cached=True,
        )

    def lookup(self, criteria_key: str, payload: Mapping[str, Any]) -> JevResult | None:
        """The cached result for this input, without calling."""
        return self._cached(criteria_key, input_digest(payload))

    def has(self, criteria_key: str, payload: Mapping[str, Any]) -> bool:
        return self.lookup(criteria_key, payload) is not None

    # -- spend ----------------------------------------------------------------------------

    def _reserve(self, estimate: float) -> None:
        with self._lock:
            if self._spent + self._reserved + estimate > self._cap:
                raise SpendCapReached(
                    f"the next call could cross the ${self._cap:.2f} cap: "
                    f"${self._spent:.4f} spent, ${self._reserved:.4f} in flight"
                )
            self._reserved += estimate

    def _settle(self, estimate: float, cost: float | None, input_tokens: int) -> None:
        with self._lock:
            self._reserved -= estimate
            if cost is None:
                return
            self._spent += cost
            self._tokens += input_tokens
            self._calls += 1
            self._write(self._ledger_path, self.ledger)

    # -- the call -------------------------------------------------------------------------

    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "<hidden>") if self._key else text

    def _body(self, payload: Mapping[str, Any]) -> bytes:
        return json.dumps(
            {
                "model": PINNED_MODEL,
                "state": payload["state"],
                "questions": payload["questions"],
                "provider": self._provider,
            },
            ensure_ascii=False,
        ).encode()

    def _post(self, payload: Mapping[str, Any]) -> tuple[Mapping[str, Any], float]:
        """One request, with retries. Returns the response and its latency."""
        assert self._key is not None
        require_site_terms(self._terms_path)
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        last = ""
        fallback_tried = False
        attempt = 0
        while attempt <= MAX_RETRIES:
            if attempt:
                self._sleep(self._backoff_s * 2 ** (attempt - 1))
            attempt += 1
            body = self._body(payload)
            started = time.perf_counter()
            try:
                status, raw = self._transport(DECISIONS_URL, body, headers, self._timeout)
            except (OSError, TimeoutError) as error:
                # Never the error's text: a transport error can quote headers.
                last = f"network error ({type(error).__name__})"
                continue
            latency_ms = (time.perf_counter() - started) * 1000
            try:
                reply: Any = json.loads(raw) if raw else {}
            except ValueError:
                reply = {}
            detail = self._scrub(f"HTTP {status}: {_error(reply)}")
            if status == 200 and "error" not in reply:
                _check_schema(reply)
                return reply, latency_ms
            if (
                status == 404
                and _DATA_POLICY_REFUSAL.search(_error(reply))
                and "data_collection" in self._provider
                and not fallback_tried
            ):
                # Refused only for data_collection: deny. Once, without it.
                fallback_tried = True
                with self._lock:
                    self._provider = dict(PROVIDER_WITHOUT_DATA_POLICY)
                    self._data_collection_fallback = True
                attempt -= 1  # the fallback is not one of the three retries
                continue
            if status in (401, 402, 403, 404):
                raise JevAccessError(
                    f"OpenRouter refused {PINNED_MODEL} via TypeSafe ({detail}). It may need "
                    "a valid key, credits, or account privacy settings that allow TypeSafe "
                    "without data collection. Stopping for operator review."
                )
            if status in (408, 429) or status >= 500:
                last = detail
                continue
            raise JevRequestError(f"OpenRouter refused the request: {detail}")
        raise JevUnavailable(f"no response after {MAX_RETRIES} retries: {last}")

    def decide(self, criteria_key: str, payload: Mapping[str, Any]) -> JevResult:
        """Jev's answers for one input (``state`` and ``questions``): cached, or one call."""
        digest = input_digest(payload)
        hit = self._cached(criteria_key, digest)
        if hit is not None:
            return hit
        if self._key is None:
            raise JevNotCached(f"no cached response for {criteria_key}/{digest[:12]} (offline)")
        body = self._body(payload)
        estimate = (
            len(body) * _ESTIMATE_TOKENS_PER_BYTE + _ESTIMATE_OVERHEAD_TOKENS
        ) * PRICE_PER_INPUT_TOKEN_USD
        self._reserve(estimate)
        cost: float | None = None
        input_tokens = 0
        try:
            response, latency_ms = self._post(payload)
            usage = response["usage"]
            input_tokens = int(usage["input_tokens"])
            reported = usage.get("cost")
            cost = (
                float(reported)
                if isinstance(reported, int | float)
                else input_tokens * PRICE_PER_INPUT_TOKEN_USD
            )
        finally:
            self._settle(estimate, cost, input_tokens)
        assert cost is not None
        version = str(response["model"])
        self._write(
            self._entry_path(version, criteria_key, digest),
            {
                "version": version,
                "criteria": criteria_key,
                "input_sha256": digest,
                "provider": self.provider,
                "response": dict(response),
                "input_tokens": input_tokens,
                "cost_usd": cost,
                "latency_ms": latency_ms,
                "fetched_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        )
        with self._lock:
            if self._version is None:
                self._version = version
                self._write(
                    self._version_path,
                    {
                        "version": version,
                        "first_seen": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    },
                )
            elif version != self._version:
                raise JevVersionChanged(
                    f"Jev served {version}; this cache recorded {self._version}. Tune and "
                    "test must come from one snapshot: start a fresh cache and rescore both."
                )
        return JevResult(
            answers=response["answers"],
            version=version,
            input_tokens=input_tokens,
            cost_usd=cost,
            latency_ms=latency_ms,
            cached=False,
        )
