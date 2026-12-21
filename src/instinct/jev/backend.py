"""Jev behind the Backend seam, for the ``tool_choice`` point.

One call per request asks two questions about the same state:

- ``tool``, a ``choice`` over the tools the criteria describe that are also
  in the request's table. Its answer is the backend's answer. Jev's
  ``confidence`` ranks answers but is not a probability: wrap the backend
  in ``calibration.Calibrated`` before any threshold means anything.
- ``done``, a ``score`` on "can it reply now?", for the done-signal
  comparison. :meth:`JevBackend.done_score` reads it from the same response.

**No native abstain.** There is no "none" option; abstaining comes only
from a calibrated threshold (or from a request it can't send).

**The state is facts and the goal only:** the round, earlier calls as facts
(never result text), and the goal after the privacy filter. ``history`` is
conversation content and is never read. A goal the filter would drop is
never sent (``jev.filtered``); emails and phones in the rest are redacted.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .._name import PACKAGE, VERSION
from ..privacy import FILTER_VERSION, require_site_terms, screen
from ..render import SIZE_WORDS, call_text
from ..rules import TOOL_PREFIX
from ..types import Answer, DecisionPoint, DecisionRequest, ModelId
from .client import JevResult, input_digest
from .criteria import DONE_QUESTION, TOOL_QUESTION, Criteria

#: Earlier calls shown in the state, most recent last (as for Laya).
PRIOR_SHOWN = 8


class Decider(Protocol):
    """A System One endpoint behind a cache: Jev's client, or one for a local server."""

    @property
    def version(self) -> str | None: ...

    @property
    def spent_usd(self) -> float: ...

    def decide(self, criteria_key: str, payload: Mapping[str, Any]) -> JevResult: ...

    def lookup(self, criteria_key: str, payload: Mapping[str, Any]) -> JevResult | None: ...


@dataclass(frozen=True, slots=True)
class PrefetchReport:
    #: Distinct inputs sent now.
    fresh: int
    #: Requests answered by the cache, or by a duplicate sent in this batch.
    cached: int
    #: Requests the privacy filter kept from being sent.
    filtered: int
    #: Requests with fewer than two tools the criteria describe.
    skipped: int
    spent_usd: float


class JevBackend:
    points = frozenset({DecisionPoint.TOOL_CHOICE})

    def __init__(
        self,
        client: Decider,
        criteria: Criteria,
        *,
        name: str = "jev",
        require_terms: bool = True,
        terms_path: Path | None = None,
    ) -> None:
        self._client = client
        self._criteria = criteria
        self._name = name
        self._require_terms = require_terms
        self._terms_path = terms_path
        spec = {
            "prior_shown": PRIOR_SHOWN,
            "size_words": SIZE_WORDS,
            "filter": FILTER_VERSION,
            "package": VERSION,
        }
        self._input_digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[
            :8
        ]

    @property
    def model(self) -> ModelId:
        """The served version (once known), the criteria and the input shape."""
        served = self._client.version or "unknown"
        return ModelId(
            f"{PACKAGE}.{self._name}",
            f"{served}+crit.{self._criteria.key}+in.{self._input_digest}",
        )

    @property
    def criteria(self) -> Criteria:
        return self._criteria

    @property
    def client(self) -> Decider:
        return self._client

    def offered(self, request: DecisionRequest) -> list[str]:
        return [n for n in self._criteria.tool_names if request.accepts(TOOL_PREFIX + n)]

    def questions(self, request: DecisionRequest) -> dict[str, Any]:
        return self._criteria.questions(self.offered(request))

    def payload(self, request: DecisionRequest) -> dict[str, Any] | Answer:
        """The exact input for Jev, or the abstain that stands in for sending it."""
        screened = screen(
            request.goal,
            terms_path=self._terms_path,
            require_terms=self._require_terms,
        )
        if not screened.keep:
            return Answer.abstain("jev.filtered")
        offered = self.offered(request)
        if len(offered) < 2:
            return Answer.abstain("jev.no_options")
        state = {
            "round": request.facts.get("round", len(request.calls)),
            "earlier_calls": [call_text(c) for c in request.calls[-PRIOR_SHOWN:]],
            "request": screened.text,
        }
        return {"state": state, "questions": self._criteria.questions(offered)}

    def answer(self, request: DecisionRequest) -> Answer:
        payload = self.payload(request)
        if isinstance(payload, Answer):
            return payload
        result = self._client.decide(self._criteria.key, payload)
        tool = result.answers.get(TOOL_QUESTION) or {}
        choice = tool.get("choice")
        if (
            not isinstance(choice, str)
            or choice not in payload["questions"][TOOL_QUESTION]["criteria"]
        ):
            return Answer.abstain("jev.invalid_choice")
        confidence = float(tool.get("confidence", 0.0))
        return Answer(TOOL_PREFIX + choice, min(1.0, max(0.0, confidence)), "jev.choice")

    def recorded(self, request: DecisionRequest) -> JevResult | None:
        """The cached response for this request, without calling. None if not sent."""
        payload = self.payload(request)
        if isinstance(payload, Answer):
            return None
        return self._client.lookup(self._criteria.key, payload)

    def done_score(self, request: DecisionRequest) -> float | None:
        """Jev's "can it reply now?" as 0..1 (0 = needs a tool). None if not sent."""
        payload = self.payload(request)
        if isinstance(payload, Answer):
            return None
        done = self._client.decide(self._criteria.key, payload).answers.get(DONE_QUESTION)
        if not done or not isinstance(done.get("score"), int | float):
            return None
        top = len(self._criteria.done_levels) - 1
        return min(1.0, max(0.0, float(done["score"]) / top))

    def prefetch(
        self,
        requests: Sequence[DecisionRequest],
        *,
        workers: int = 4,
        progress: Callable[[int, int], None] | None = None,
    ) -> PrefetchReport:
        """Send every distinct uncached input once, concurrently.

        The first error stops the rest: no new call starts after it, and it
        is raised. Access, spend and version errors need a person.
        """
        if self._require_terms:
            require_site_terms(self._terms_path)
        spent_before = self._client.spent_usd
        filtered = skipped = cached = 0
        todo: dict[str, dict[str, Any]] = {}
        for request in requests:
            payload = self.payload(request)
            if isinstance(payload, Answer):
                filtered += payload.reason == "jev.filtered"
                skipped += payload.reason == "jev.no_options"
                continue
            digest = input_digest(payload)
            if digest in todo or self._client.lookup(self._criteria.key, payload) is not None:
                cached += 1
            else:
                todo[digest] = payload
        stop = threading.Event()
        done = [0]
        lock = threading.Lock()

        def fetch(payload: dict[str, Any]) -> None:
            if stop.is_set():
                return
            try:
                self._client.decide(self._criteria.key, payload)
            except BaseException:
                stop.set()
                raise
            with lock:
                done[0] += 1
                if progress is not None:
                    progress(done[0], len(todo))

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(fetch, p) for p in todo.values()]
            finished, _ = wait(futures, return_when=FIRST_EXCEPTION)
            for future in finished:
                error = future.exception()
                if error is not None:
                    stop.set()
                    for pending in futures:
                        pending.cancel()
                    raise error
        return PrefetchReport(
            fresh=done[0],
            cached=cached,
            filtered=filtered,
            skipped=skipped,
            spent_usd=self._client.spent_usd - spent_before,
        )
