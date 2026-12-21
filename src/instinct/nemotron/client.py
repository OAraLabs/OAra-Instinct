"""HTTP client for System One decision endpoints (local vLLM/SGLang or OpenRouter).

Speaks the shared ``{"model", "state", "questions"} -> {"answers"}`` contract:

- **Local server** (default for production): ``POST http://127.0.0.1:8000/v1/systemone``
  (vLLM ``vllm/vllm-openai:nemotron-3.5-decision-8b`` or SGLang). Loopback-only by
  default unless ``allow_remote=True`` is explicitly passed for hosted evaluation.
- **OpenRouter Decisions API** (hosted evaluation only):
  ``POST https://openrouter.ai/api/alpha/decisions`` with
  ``provider: {"allow_fallbacks": false, "data_collection": "deny"}``.

Stdlib only, zero external dependencies. Secrets are never included in ``repr``,
error messages, or logs.
"""

from __future__ import annotations

import ipaddress
import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

from ..privacy import require_site_terms, screen, site_terms_metadata

DEFAULT_LOCAL_ENDPOINT: Final = "http://127.0.0.1:8000/v1/systemone"
OPENROUTER_DECISIONS_ENDPOINT: Final = "https://openrouter.ai/api/alpha/decisions"
DEFAULT_LOCAL_MODEL: Final = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
DEFAULT_OPENROUTER_MODEL: Final = "nvidia/nemotron-3.5-decision-8b"
OPENROUTER_KEY_ENV: Final = "OPENROUTER_API_KEY"
OPENROUTER_PROVIDER: Final[dict[str, Any]] = {
    "allow_fallbacks": False,
    "data_collection": "deny",
}

#: ``(url, body, headers, timeout_s) -> (status_code, response_bytes)``
Transport = Callable[[str, bytes, Mapping[str, str], float], tuple[int, bytes]]


class SystemOneError(RuntimeError):
    """Base error for System One endpoint calls."""


class SystemOneConfigError(SystemOneError):
    """Invalid endpoint or missing credentials."""


class SystemOneUnavailable(SystemOneError):
    """Endpoint timed out, errored, or returned a malformed reply."""


class SystemOnePrivacyError(SystemOneError):
    """Refused to send unscreened or sensitive state to a remote endpoint."""


def _assert_remote_state_screened(obj: Any, *, terms_path: Path | None) -> None:
    """Defense-in-depth check: every string in a remote state must pass ``screen()``."""
    if isinstance(obj, str):
        screened = screen(obj, terms_path=terms_path, require_terms=True)
        if not screened.keep or screened.text != obj:
            raise SystemOnePrivacyError("refused remote send: state failed privacy screening")
        return
    if isinstance(obj, Mapping):
        for value in obj.values():
            _assert_remote_state_screened(value, terms_path=terms_path)
        return
    if isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            _assert_remote_state_screened(item, terms_path=terms_path)


@dataclass(frozen=True, slots=True)
class SystemOneResponse:
    """Parsed answer payload from a System One endpoint."""

    answers: Mapping[str, Mapping[str, Any]]
    model: str
    provider: str
    input_tokens: int
    cost_usd: float
    latency_ms: float


class SystemOneDecider(Protocol):
    """Shared contract for loopback HTTP and in-process System One clients."""

    @property
    def model(self) -> str: ...

    @property
    def allow_remote(self) -> bool: ...

    @property
    def terms_path(self) -> Path | None: ...

    @property
    def is_loopback_only(self) -> bool: ...

    def decide(
        self,
        state: Mapping[str, Any],
        questions: Mapping[str, Mapping[str, Any]],
    ) -> SystemOneResponse: ...


def _parse_loopback_url(url: str) -> str | None:
    """Validate *url* as strictly loopback and return a canonical IP-literal URL, or None.

    Refuses any URL carrying userinfo (``user@host``), backslashes, whitespace,
    non-HTTP(S) schemes, out-of-range/invalid ports, or non-loopback hosts.
    ``localhost`` is resolved once at validation time; every returned address
    must be loopback, and the returned connect URL pins the resolved literal IP
    so downstream ``urllib`` connects directly without DNS rebinding or parser
    differentials.
    """
    try:
        parsed = urllib.parse.urlparse(url)
        port = parsed.port
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return None
    if not parsed.netloc or not parsed.hostname:
        return None
    if (
        parsed.username is not None
        or parsed.password is not None
        or "@" in parsed.netloc
        or "\\" in parsed.netloc
        or any(ch.isspace() for ch in parsed.netloc)
    ):
        return None
    if port is not None and not (1 <= port <= 65535):
        return None

    host = parsed.hostname.lower()
    if host == "localhost":
        default_port = 443 if scheme == "https" else 80
        try:
            infos = socket.getaddrinfo(
                "localhost",
                port if port is not None else default_port,
                type=socket.SOCK_STREAM,
            )
        except OSError:
            return None
        if not infos:
            return None
        resolved_ips: list[str] = []
        for _family, _socktype, _proto, _canon, sockaddr in infos:
            raw_ip = str(sockaddr[0])
            ip_no_zone = raw_ip.split("%", 1)[0]
            try:
                addr = ipaddress.ip_address(ip_no_zone)
            except ValueError:
                return None
            if not addr.is_loopback:
                return None
            resolved_ips.append(raw_ip)
        chosen = next((ip for ip in resolved_ips if ":" not in ip), resolved_ips[0])
        netloc_host = f"[{chosen}]" if ":" in chosen else chosen
    else:
        ip_no_zone = host.split("%", 1)[0]
        try:
            addr = ipaddress.ip_address(ip_no_zone)
        except ValueError:
            return None
        if not addr.is_loopback:
            return None
        expected_host = f"[{host}]" if ":" in host else host
        expected_netloc = f"{expected_host}:{port}" if port is not None else expected_host
        if parsed.netloc.lower() != expected_netloc:
            return None
        netloc_host = expected_host

    netloc = f"{netloc_host}:{port}" if port is not None else netloc_host
    return urllib.parse.urlunparse((scheme, netloc, parsed.path, parsed.params, parsed.query, ""))


def _is_loopback_url(url: str) -> bool:
    return _parse_loopback_url(url) is not None


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all 30x redirects so a loopback call can never be bounced off-host."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.HTTPError(req.full_url, code, msg, headers, fp)


#: Dedicated loopback opener: ignores HTTP_PROXY/HTTPS_PROXY and macOS system
#: proxies (ProxyHandler({})) and refuses all 30x redirects (_NoRedirectHandler).
_LOOPBACK_OPENER: Final = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    _NoRedirectHandler(),
)


def _loopback_urllib_transport(
    url: str,
    body: bytes,
    headers: Mapping[str, str],
    timeout_s: float,
) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with _LOOPBACK_OPENER.open(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()


def _urllib_transport(
    url: str,
    body: bytes,
    headers: Mapping[str, str],
    timeout_s: float,
) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()


class SystemOneClient:
    """Stateless client for a local vLLM/SGLang or hosted OpenRouter decision endpoint."""

    def __init__(
        self,
        *,
        endpoint: str = DEFAULT_LOCAL_ENDPOINT,
        model: str = DEFAULT_LOCAL_MODEL,
        api_key: str | None = None,
        timeout_s: float = 2.0,
        allow_remote: bool = False,
        openrouter_provider: Mapping[str, Any] | None = None,
        attention_layout: str | None = None,
        transport: Transport | None = None,
        terms_path: Path | None = None,
    ) -> None:
        if not endpoint:
            raise SystemOneConfigError("endpoint must be non-empty")
        pinned_url: str | None = None
        if not allow_remote:
            pinned_url = _parse_loopback_url(endpoint)
            if pinned_url is None:
                raise SystemOneConfigError(
                    "non-loopback endpoint refused unless allow_remote=True is set explicitly"
                )
        if timeout_s <= 0:
            raise SystemOneConfigError("timeout_s must be positive")
        self._terms_path = terms_path
        terms_meta = (
            require_site_terms(terms_path) if allow_remote else site_terms_metadata(terms_path)
        )
        self._site_terms_loaded: bool = bool(terms_meta["site_terms_loaded"])
        self._site_terms_sha256: str | None = terms_meta["site_terms_sha256"]
        self._endpoint = endpoint
        self._allow_remote = bool(allow_remote)
        self._connect_url = endpoint if allow_remote else (pinned_url or endpoint)
        self._model = model
        self._api_key = api_key
        self._timeout_s = float(timeout_s)
        self._openrouter_provider = (
            dict(openrouter_provider) if openrouter_provider is not None else None
        )
        self._attention_layout = attention_layout
        default_transport = _urllib_transport if allow_remote else _loopback_urllib_transport
        self._transport: Transport = transport or default_transport
        self._served_model: str | None = None

    @classmethod
    def openrouter(
        cls,
        *,
        model: str = DEFAULT_OPENROUTER_MODEL,
        api_key: str | None = None,
        timeout_s: float = 15.0,
        transport: Transport | None = None,
        terms_path: Path | None = None,
    ) -> SystemOneClient:
        """Build a client pinned to OpenRouter Decisions API with ``data_collection: deny``."""
        resolved_key = api_key if api_key is not None else os.environ.get(OPENROUTER_KEY_ENV)
        if not resolved_key:
            raise SystemOneConfigError(f"{OPENROUTER_KEY_ENV} is not set")
        return cls(
            endpoint=OPENROUTER_DECISIONS_ENDPOINT,
            model=model,
            api_key=resolved_key,
            timeout_s=timeout_s,
            allow_remote=True,
            openrouter_provider=OPENROUTER_PROVIDER,
            transport=transport,
            terms_path=terms_path,
        )

    def __repr__(self) -> str:
        return (
            f"SystemOneClient(endpoint={self._endpoint!r}, model={self._model!r}, "
            f"auth={'set' if self._api_key else 'none'})"
        )

    @property
    def model(self) -> str:
        return self._served_model or self._model

    @property
    def endpoint(self) -> str:
        return self._endpoint

    @property
    def is_loopback_only(self) -> bool:
        """True only when remote is disabled, the built-in loopback transport is used,
        and the connect URL is verified loopback."""
        return (
            not self._allow_remote
            and self._transport is _loopback_urllib_transport
            and _parse_loopback_url(self._connect_url) is not None
        )

    @property
    def allow_remote(self) -> bool:
        return self._allow_remote

    @property
    def terms_path(self) -> Path | None:
        return self._terms_path

    @property
    def site_terms_loaded(self) -> bool:
        return self._site_terms_loaded

    @property
    def site_terms_sha256(self) -> str | None:
        return self._site_terms_sha256

    def site_terms_metadata(self) -> dict[str, Any]:
        """Content-free site-terms provenance recorded for hosted runs."""
        return {
            "site_terms_loaded": self._site_terms_loaded,
            "site_terms_sha256": self._site_terms_sha256,
        }

    def decide(
        self,
        state: Mapping[str, Any],
        questions: Mapping[str, Mapping[str, Any]],
    ) -> SystemOneResponse:
        """Send one state + questions request and parse the ``answers`` mapping."""
        if self._allow_remote:
            terms_meta = require_site_terms(self._terms_path)
            self._site_terms_loaded = bool(terms_meta["site_terms_loaded"])
            self._site_terms_sha256 = terms_meta["site_terms_sha256"]
            _assert_remote_state_screened(state, terms_path=self._terms_path)
        payload: dict[str, Any] = {
            "model": self._model,
            "state": dict(state),
            "questions": {k: dict(v) for k, v in questions.items()},
        }
        if self._openrouter_provider is not None:
            payload["provider"] = dict(self._openrouter_provider)
        if self._attention_layout is not None:
            payload["read_kwargs"] = {"decision_attention_layout": self._attention_layout}

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        raw_body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        started = time.perf_counter()
        try:
            status, resp_bytes = self._transport(
                self._connect_url, raw_body, headers, self._timeout_s
            )
        except Exception as exc:
            raise SystemOneUnavailable(f"transport failed: {type(exc).__name__}") from None
        latency_ms = (time.perf_counter() - started) * 1000.0

        if status != 200:
            raise SystemOneUnavailable(f"endpoint returned HTTP {status}")

        try:
            data = json.loads(resp_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise SystemOneUnavailable("endpoint returned non-JSON body") from None

        if not isinstance(data, Mapping):
            raise SystemOneUnavailable("endpoint response is not a JSON object")
        raw_answers = data.get("answers")
        if not isinstance(raw_answers, Mapping):
            raise SystemOneUnavailable("endpoint response has no 'answers' mapping")

        answers: dict[str, Mapping[str, Any]] = {}
        for key, value in raw_answers.items():
            if isinstance(key, str) and isinstance(value, Mapping):
                answers[key] = value

        served_model = str(data.get("model") or self._model)
        self._served_model = served_model
        provider = str(data.get("provider") or "local")
        raw_usage = data.get("usage")
        usage = raw_usage if isinstance(raw_usage, Mapping) else {}
        input_tokens = int(usage.get("input_tokens") or 0)
        cost_usd = float(usage.get("cost") or 0.0)
        return SystemOneResponse(
            answers=answers,
            model=served_model,
            provider=provider,
            input_tokens=input_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
        )
