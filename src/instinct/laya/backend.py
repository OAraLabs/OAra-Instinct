"""Laya behind the Backend seam, for the ``tool_choice`` point.

Each request becomes one ``choice`` question. The options are the tools in
the adapter's vocabulary that are also in the request's table, plus an
explicit ``none`` option: "answer the user now without calling a tool".
``none`` is the abstain class, trained on the corpus's none-correct rows, and
it maps to ``abstain``. The state carries only facts and the goal: the
round, earlier calls as facts (never result text), then the goal last, so
truncation cuts the goal, not the structure.

Confidence is the winner's softmax probability. It is not calibrated; wrap
the backend in ``calibration.Calibrated`` before thresholding it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

import torch

from .._name import VERSION
from ..render import SIZE_WORDS, call_text
from ..rules import TOOL_PREFIX
from ..types import Answer, DecisionPoint, DecisionRequest, ModelId
from .model import OPTION_TOKENS, PAD, Question, build_sequence, collate

NONE_KEY = "none"
NONE_TEXT = "no tool: answer the user now"
INSTRUCTIONS = (
    "Which tool should the agent call next? Choose none if it should answer the user now "
    "without calling a tool."
)
#: Earlier calls shown in the state, most recent last.
PRIOR_SHOWN = 8


def render_state(request: DecisionRequest) -> str:
    """Facts and the goal only. ``history`` is conversation content and is never read."""
    calls = [call_text(c) for c in request.calls[-PRIOR_SHOWN:]]
    round_ = request.facts.get("round", len(request.calls))
    return json.dumps(
        {"round": round_, "earlier_calls": calls, "request": request.goal}, ensure_ascii=False
    )


class LayaBackend:
    points = frozenset({DecisionPoint.TOOL_CHOICE})

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        vocabulary: Sequence[tuple[str, str]],
        model_id: ModelId,
        max_len: int = 1024,
        head_max_len: int = 256,
        device: str | torch.device = "cpu",
    ) -> None:
        self._model = model
        self._tok = tokenizer
        self._vocabulary = tuple(vocabulary)
        # The version pins what it would answer: the given id (weights) plus
        # everything that shapes the input it is handed.
        spec = {
            "instructions": INSTRUCTIONS,
            "none": [NONE_KEY, NONE_TEXT],
            "prior_shown": PRIOR_SHOWN,
            "option_tokens": OPTION_TOKENS,
            "size_words": SIZE_WORDS,
            "max_len": max_len,
            "head_max_len": head_max_len,
            "vocabulary": self._vocabulary,
            "package": VERSION,
        }
        digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:10]
        self._model_id = ModelId(model_id.name, f"{model_id.version}+in.{digest}")
        self._max_len = max_len
        self._head_max_len = head_max_len
        self._device = device
        pad = tokenizer.token_to_id(PAD)
        self._pad_id = 0 if pad is None else int(pad)

    @property
    def model(self) -> ModelId:
        return self._model_id

    @property
    def vocabulary(self) -> tuple[tuple[str, str], ...]:
        return self._vocabulary

    def question(self, request: DecisionRequest) -> Question:
        offered = [
            (name, text) for name, text in self._vocabulary if request.accepts(TOOL_PREFIX + name)
        ]
        return Question(INSTRUCTIONS, (*offered, (NONE_KEY, NONE_TEXT)))

    @torch.no_grad()
    def answer(self, request: DecisionRequest) -> Answer:
        question = self.question(request)
        keys = [key for key, _ in question.options]
        if len(keys) == 1:
            return Answer.abstain("laya.no_options")
        ids, markers = build_sequence(
            self._tok,
            render_state(request),
            question,
            max_len=self._max_len,
            head_max_len=self._head_max_len,
        )
        if len(markers) != len(keys):
            return Answer.abstain("laya.options_do_not_fit")
        batch = collate([(ids, markers)], self._pad_id, self._device)
        logits = self._model(**batch)[0, : len(keys)].float()
        probs = torch.softmax(logits, dim=-1)
        best = int(torch.argmax(probs))
        confidence = min(1.0, max(0.0, float(probs[best])))
        if keys[best] == NONE_KEY:
            return Answer.abstain("laya.none", confidence)
        return Answer(TOOL_PREFIX + keys[best], confidence, "laya.choice")
