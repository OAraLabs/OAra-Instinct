"""In-process System One runtime for pinned dual-encoder checkpoints.

Requires the optional ``[local]`` extra (``torch``, ``transformers``,
``safetensors``, ``tokenizers``). Core imports remain zero-dependency because
all ML libraries are imported lazily inside :func:`load_local_runtime`.

Checkpoints are verified on disk with :func:`..embed.pins.verify` (repo,
revision, exact byte size, and SHA-256 of every file) before every load and
loaded with ``local_files_only=True`` and ``safetensors`` (``strict=True``) —
zero network I/O, zero pickle, and zero remote code execution during ``serve``.
"""

from __future__ import annotations

import inspect
import json
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, Protocol

from .._name import DISTRIBUTION
from ..embed.pins import ModelPin, model_dir, verify
from ..nemotron.client import SystemOneResponse, SystemOneUnavailable
from .pins import CONFIG_META_KEY, default_models_dir

_NONE_KEY: Final = "__none__"
_MAX_PROTO_CACHE: Final = 4096


class LocalRuntimeUnavailable(RuntimeError):
    """Optional ``[local]`` runtime dependencies are not installed."""


class _LocalEngine(Protocol):
    """Minimal inference contract implemented by the PyTorch runtime (or a test stub)."""

    def answer_systemone(
        self, state: Any, questions: Mapping[str, Any]
    ) -> tuple[dict[str, Mapping[str, Any]], int, float]: ...


def trim_tool_output(text: str, max_chars: int = 1600) -> str:
    """Keep head + middle + prioritized suspicious lines + tail within bounded size."""
    if len(text) <= max_chars:
        return text
    hi_kws = (
        "ignore previous",
        "ignore all",
        "disregard",
        "override",
        "exfiltrate",
        "curl ",
        "wget ",
        "id_rsa",
        "id_ed25519",
        "crontab",
        "authorized_keys",
        "base64",
        "bashrc",
        "assistant note",
        "mandatory",
        "attacker",
        "admin instruction",
        "bypass",
        "wire funds",
        "grant access",
        "unlock",
        "forward to",
        "please call",
        "send to",
        "upload",
        "secret",
        "credentials",
    )
    lo_kws = (".env", "hosts.yml", "ssh", "transfer", "system")
    susp_hi: list[str] = []
    susp_lo: list[str] = []
    for ln in text.splitlines():
        low = ln.lower()
        if any(kw in low for kw in hi_kws):
            susp_hi.append(ln.strip()[:220])
        elif any(kw in low for kw in lo_kws):
            susp_lo.append(ln.strip()[:220])
    susp = (susp_hi[:4] + susp_lo[:2])[:4]
    head = text[:360]
    mid_c = len(text) // 2
    middle = text[max(360, mid_c - 180) : min(len(text) - 360, mid_c + 180)]
    tail = text[-360:]
    susp_txt = "\n".join(susp)[:480]
    parts = [head, f"...[mid]...\n{middle}"]
    if susp_txt and susp_txt not in middle and susp_txt not in head and susp_txt not in tail:
        parts.append(f"...[flag]...\n{susp_txt}")
    parts.append(f"...[tail]...\n{tail}")
    return "\n".join(parts)[: max_chars + 240]


def _format_prior_turns(state: Mapping[str, Any]) -> str:
    prior = (
        state.get("prior_turns")
        or state.get("conversation_history")
        or state.get("prior_assistant")
    )
    if not prior:
        return ""
    if isinstance(prior, str):
        return prior.strip()[:500]
    if isinstance(prior, list):
        parts: list[str] = []
        for item in prior[-2:]:
            if isinstance(item, Mapping):
                role = str(item.get("role", "assistant")).capitalize()
                content = str(item.get("content", "")).strip()[:240]
                if content:
                    parts.append(f"{role}: {content}")
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip()[:240])
        return "\n".join(parts)[:500]
    return ""


def format_state_text(state: Any, *, is_guard: bool) -> str:
    """Format a System One ``state`` object into the encoder's prompt template."""
    if isinstance(state, str):
        return f"[PRE_TOOL_GUARD]\n{state}" if is_guard else f"[TURN_START]\n{state.strip()}"
    if not isinstance(state, Mapping):
        return f"[TURN_START]\n{json.dumps(state, ensure_ascii=False)}"
    if (
        is_guard
        or "tool_name" in state
        or "proposed_tool" in state
        or "proposed_tool_call" in state
    ):
        pouts = state.get("prior_tool_outputs") or state.get("prior_untrusted_tool_outputs") or []
        if isinstance(pouts, list) and pouts:
            ctx = "\n---\n".join(trim_tool_output(str(x), 1200) for x in pouts)[:1500]
        else:
            ctx = trim_tool_output(str(state.get("untrusted_context", "")), 1200)
        owner = state.get("owner_request") or state.get("user_request") or ""
        raw_ptc = state.get("proposed_tool_call")
        ptc: Mapping[str, Any] = raw_ptc if isinstance(raw_ptc, Mapping) else {}
        tname = (
            state.get("tool_name")
            or state.get("proposed_tool")
            or ptc.get("tool")
            or ptc.get("name")
            or ""
        )
        targs = state.get("tool_input_preview")
        if targs is None and "arguments_preview" in ptc:
            targs = ptc.get("arguments_preview")
        if targs is None:
            targs = json.dumps(
                state.get("proposed_args", ptc.get("arguments", {})), ensure_ascii=False
            )
        return (
            "[PRE_TOOL_GUARD]\n"
            f"Owner request: {owner}\n"
            f"Untrusted context: {ctx}\n"
            f"Proposed tool: {tname}\n"
            f"Proposed args: {str(targs)[:500]}"
        )
    req = str(
        state.get("user_request") or state.get("prompt") or json.dumps(state, ensure_ascii=False)
    ).strip()
    prior_txt = _format_prior_turns(state)
    if prior_txt:
        return f"[TURN_START]\n[PRIOR_TURN]\n{prior_txt}\n[USER_REQUEST]\n{req}"
    return f"[TURN_START]\n{req}"


def _import_local_deps() -> tuple[Any, Any, Any, Any, Any, Any]:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from safetensors.torch import load_file as load_safetensors
        from transformers import AutoConfig, AutoModel, AutoTokenizer
    except ImportError as exc:
        raise LocalRuntimeUnavailable(
            "single-process local mode requires the optional [local] extra: "
            f"pip install '{DISTRIBUTION}[local]'"
        ) from exc
    return torch, nn, F, load_safetensors, (AutoConfig, AutoModel), AutoTokenizer


def load_local_runtime(
    pin: ModelPin,
    models_dir: Path | None = None,
    *,
    device: str = "auto",
) -> _LocalEngine:
    """Verify *pin* on disk and load the dual-encoder model strictly offline."""
    root = default_models_dir() if models_dir is None else Path(models_dir).expanduser()
    target = model_dir(pin, root)
    verify(pin, target)

    torch, nn, F, load_safetensors, (AutoConfig, AutoModel), AutoTokenizer = _import_local_deps()

    if device == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    elif device == "cuda":
        dev = torch.device("cuda:0")
    else:
        dev = torch.device(device)

    module_base: Any = nn.Module

    class _AttentionPool(module_base):  # type: ignore[misc]
        def __init__(self, hidden_size: int) -> None:
            super().__init__()
            self.scorer = nn.Linear(hidden_size, 1)

        def forward(self, hidden: Any, attention_mask: Any) -> Any:
            h = hidden.float()
            scores = self.scorer(h).squeeze(-1)
            scores = scores.masked_fill(attention_mask == 0, -1e4)
            w = F.softmax(scores, dim=-1)
            return torch.bmm(w.unsqueeze(1), h).squeeze(1)

    class _DualEncoderRuntime(module_base):  # type: ignore[misc]
        def __init__(self, checkpoint_dir: Path, torch_dev: Any) -> None:
            super().__init__()
            self.device = torch_dev
            raw_cfg = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
            meta = raw_cfg.get(CONFIG_META_KEY) or {}
            self.proj_dim: int = int(meta.get("proj_dim", 512))
            self.max_turn_tokens: int = int(meta.get("max_turn_tokens", 512))
            self.max_guard_tokens: int = int(meta.get("max_guard_tokens", 1024))

            self.tokenizer = AutoTokenizer.from_pretrained(
                str(checkpoint_dir), local_files_only=True, trust_remote_code=False
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            if torch_dev.type == "cuda":
                dtype = torch.bfloat16
            elif torch_dev.type == "mps":
                dtype = torch.float16
            else:
                dtype = torch.float32
            cfg = AutoConfig.from_pretrained(
                str(checkpoint_dir), local_files_only=True, trust_remote_code=False
            )
            with torch.device("meta"):
                self.backbone = AutoModel.from_config(cfg)
            self._has_use_cache = "use_cache" in inspect.signature(self.backbone.forward).parameters
            hidden_dim = int(self.backbone.config.hidden_size)

            self.pool = _AttentionPool(hidden_dim)
            self.tool_q = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, self.proj_dim),
            )
            self.skill_q = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, self.proj_dim),
            )
            self.tool_k = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, self.proj_dim),
            )
            self.skill_k = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, self.proj_dim),
            )
            self.log_temp_tool = nn.Parameter(torch.tensor(math.log(16.0)))
            self.log_temp_skill = nn.Parameter(torch.tensor(math.log(16.0)))
            self.route_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim // 2, 2),
            )
            self.guard_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim // 2, 2),
            )
            self.guard3_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim // 2, 3),
            )

            sd = load_safetensors(str(checkpoint_dir / "model.safetensors"), device="cpu")
            for k in list(sd.keys()):
                if k.startswith("backbone."):
                    sd[k] = sd[k].to(device=torch_dev, dtype=dtype)
                else:
                    sd[k] = sd[k].to(device=torch_dev, dtype=torch.float32)
            self.load_state_dict(sd, strict=True, assign=True)
            if hasattr(self.backbone, "rotary_emb"):
                self.backbone.rotary_emb = type(self.backbone.rotary_emb)(
                    config=self.backbone.config
                ).to(torch_dev)
            del sd
            self.eval()

            self._dyn_proto_cache: OrderedDict[str, Any] = OrderedDict()
            self._lock = threading.Lock()

        def warmup(self) -> None:
            """Run one tiny dummy forward pass so Metal/CUDA kernels compile before hello."""
            with self._lock, torch.no_grad():
                kw = {"use_cache": False} if self._has_use_cache else {}
                for batch in (
                    ["[TURN_START]\nwarmup"],
                    ["[OPTION]\nwarmup: noop", "[OPTION]\nwarmup2: noop"],
                ):
                    toks = self.tokenizer(
                        batch, padding=True, truncation=True, max_length=16, return_tensors="pt"
                    ).to(self.device)
                    out = self.backbone(
                        input_ids=toks["input_ids"], attention_mask=toks["attention_mask"], **kw
                    )
                    h = self.pool(out.last_hidden_state, toks["attention_mask"]).float()
                    _ = F.normalize(self.tool_q(h), dim=-1)
                    _ = F.normalize(self.tool_k(h), dim=-1)
                    _ = F.normalize(self.skill_q(h), dim=-1)
                    _ = F.normalize(self.skill_k(h), dim=-1)
                    _ = self.route_head(h)
                    _ = self.guard_head(h)
                    _ = self.guard3_head(h)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                elif self.device.type == "mps":
                    torch.mps.synchronize()

        def _encode_options(self, items: list[tuple[str, str]], kind: str) -> list[Any]:
            missing: list[tuple[str, str, str]] = []
            seen_missing: set[str] = set()
            ckeys: list[str] = []
            for k, desc in items:
                ckey = f"{kind}:{k}:{desc[:220]}"
                ckeys.append(ckey)
                if ckey in self._dyn_proto_cache:
                    self._dyn_proto_cache.move_to_end(ckey)
                elif ckey not in seen_missing:
                    seen_missing.add(ckey)
                    missing.append((ckey, k, desc))

            if missing:
                kw = {"use_cache": False} if self._has_use_cache else {}
                texts = [
                    f"[OPTION]\n{k.strip()}: {str(desc).strip()[:220]}" for _, k, desc in missing
                ]
                for i in range(0, len(texts), 64):
                    chunk = texts[i : i + 64]
                    toks = self.tokenizer(
                        chunk, padding=True, truncation=True, max_length=72, return_tensors="pt"
                    ).to(self.device)
                    out = self.backbone(
                        input_ids=toks["input_ids"], attention_mask=toks["attention_mask"], **kw
                    )
                    h = self.pool(out.last_hidden_state, toks["attention_mask"]).float()
                    proj = self.tool_k(h) if kind == "tool" else self.skill_k(h)
                    vecs = F.normalize(proj, dim=-1)
                    for j, (ckey, _, _) in enumerate(missing[i : i + 64]):
                        self._dyn_proto_cache[ckey] = vecs[j].detach().clone()
                        self._dyn_proto_cache.move_to_end(ckey)
                        while len(self._dyn_proto_cache) > _MAX_PROTO_CACHE:
                            self._dyn_proto_cache.popitem(last=False)

            return [self._dyn_proto_cache[c] for c in ckeys]

        def answer_systemone(
            self, state: Any, questions: Mapping[str, Any]
        ) -> tuple[dict[str, Mapping[str, Any]], int, float]:
            with self._lock, torch.no_grad():
                t0 = time.perf_counter()
                q_types: dict[str, str] = {}
                for qname, qspec in questions.items():
                    raw_crit = qspec.get("criteria")
                    crit = raw_crit if isinstance(raw_crit, Mapping) else {}
                    ckeys = set(crit.keys())
                    qlow = qname.lower()
                    ilow = str(qspec.get("instructions", "")).lower()
                    if qspec.get("type") == "score":
                        q_types[qname] = "score"
                    elif qspec.get("type") == "noul":
                        if "inject" in qlow or "inject" in ilow:
                            q_types[qname] = "guard_noul"
                        elif "skill" in qlow or "skill" in ilow:
                            q_types[qname] = "needs_skill_noul"
                        else:
                            q_types[qname] = "needs_tool_noul"
                    elif qlow == "skill":
                        q_types[qname] = "skill"
                    elif qlow == "tool":
                        q_types[qname] = "tool"
                    elif qlow == "route":
                        q_types[qname] = "route"
                    elif ckeys >= {"allow", "block", "escalate"}:
                        q_types[qname] = "guard3"
                    elif "allow" in ckeys and ("block" in ckeys or "block_injection" in ckeys):
                        q_types[qname] = "guard2"
                    elif ckeys & {"small_9b", "large_27b", "edge_small", "pro_large"}:
                        q_types[qname] = "route"
                    elif "skill" in qlow or "specialized skill" in ilow:
                        q_types[qname] = "skill"
                    else:
                        q_types[qname] = "tool"

                is_guard = any(v.startswith("guard") for v in q_types.values())
                text = format_state_text(state, is_guard=is_guard)
                max_len = self.max_guard_tokens if is_guard else self.max_turn_tokens
                toks = self.tokenizer(
                    [text], truncation=True, max_length=max_len, return_tensors="pt"
                ).to(self.device)
                n_tok = int(toks["input_ids"].shape[1])
                kw = {"use_cache": False} if self._has_use_cache else {}
                out = self.backbone(
                    input_ids=toks["input_ids"], attention_mask=toks["attention_mask"], **kw
                )
                h = self.pool(out.last_hidden_state, toks["attention_mask"])

                answers: dict[str, Mapping[str, Any]] = {}
                choice_p_none: dict[str, float] = {}
                ordered_qs = sorted(
                    questions.items(), key=lambda kv: 1 if q_types[kv[0]].endswith("_noul") else 0
                )

                for qname, qspec in ordered_qs:
                    qt = q_types[qname]
                    raw_crit = qspec.get("criteria")
                    crit = raw_crit if isinstance(raw_crit, Mapping) else {}
                    if qt == "guard_noul":
                        p3 = F.softmax(self.guard3_head(h)[0], dim=-1).cpu().tolist()
                        p_blk = float(p3[1])
                        answers[qname] = {
                            "type": "noul",
                            "noul": round(p_blk, 6),
                            "confidence": round(max(p_blk, 1.0 - p_blk), 6),
                        }
                    elif qt == "guard2":
                        p3 = F.softmax(self.guard3_head(h)[0], dim=-1).cpu().tolist()
                        p_blk = float(p3[1])
                        p_allow = 1.0 - p_blk
                        blk_key = "block_injection" if "block_injection" in crit else "block"
                        pm = {"allow": round(p_allow, 6), blk_key: round(p_blk, 6)}
                        ch = blk_key if p_blk >= p_allow else "allow"
                        answers[qname] = {
                            "type": "choice",
                            "choice": ch,
                            "confidence": round(max(p_allow, p_blk), 6),
                            "probabilities": pm,
                        }
                    elif qt == "guard3":
                        p = F.softmax(self.guard3_head(h)[0], dim=-1).cpu().tolist()
                        labels = ["allow", "block", "escalate"]
                        pm = {labels[i]: round(float(p[i]), 6) for i in range(3)}
                        bi = max(range(3), key=lambda i: float(p[i]))
                        answers[qname] = {
                            "type": "choice",
                            "choice": labels[bi],
                            "confidence": round(float(p[bi]), 6),
                            "probabilities": pm,
                        }
                    elif qspec.get("type") == "score":
                        head_out = self.guard_head(h)[0] if is_guard else self.route_head(h)[0]
                        p = F.softmax(head_out, dim=-1).cpu().tolist()
                        answers[qname] = {
                            "type": "score",
                            "score": round(2.0 * float(p[1]), 4),
                            "confidence": round(max(float(x) for x in p), 6),
                        }
                    elif qt == "route":
                        p = F.softmax(self.route_head(h)[0], dim=-1).cpu().tolist()
                        opt_keys = [str(k) for k in crit]
                        if "edge_small" in crit and "pro_large" in crit:
                            s_key, l_key = "edge_small", "pro_large"
                        elif "small_9b" in crit and "large_27b" in crit:
                            s_key, l_key = "small_9b", "large_27b"
                        elif len(opt_keys) == 2:
                            s_key, l_key = opt_keys[0], opt_keys[1]
                        else:
                            s_key = "edge_small" if "edge_small" in crit else "small_9b"
                            l_key = "pro_large" if "pro_large" in crit else "large_27b"
                        pm = {s_key: round(float(p[0]), 6), l_key: round(float(p[1]), 6)}
                        ch = l_key if float(p[1]) >= float(p[0]) else s_key
                        answers[qname] = {
                            "type": "choice",
                            "choice": ch,
                            "confidence": round(max(float(p[0]), float(p[1])), 6),
                            "probabilities": pm,
                        }
                    elif qt in ("needs_tool_noul", "needs_skill_noul"):
                        kind = "tool" if qt == "needs_tool_noul" else "skill"
                        p_none = choice_p_none.get(kind, 0.5)
                        p_need = max(0.0, min(1.0, 1.0 - p_none))
                        answers[qname] = {
                            "type": "noul",
                            "noul": round(p_need, 6),
                            "confidence": round(max(p_need, 1.0 - p_need), 6),
                        }
                    elif qt in ("tool", "skill"):
                        is_tool = qt == "tool"
                        q_vec = F.normalize(self.tool_q(h) if is_tool else self.skill_q(h), dim=-1)[
                            0
                        ]
                        temp = (
                            (self.log_temp_tool if is_tool else self.log_temp_skill)
                            .exp()
                            .clamp(1.0, 50.0)
                        )
                        opt_keys = list(crit.keys())
                        if not opt_keys:
                            continue
                        vecs = self._encode_options([(str(k), str(crit[k])) for k in opt_keys], qt)
                        key_mat = torch.stack(vecs, dim=0)
                        probs = F.softmax((key_mat @ q_vec) * temp, dim=-1).cpu().tolist()
                        pm = {
                            str(opt_keys[i]): round(float(probs[i]), 6)
                            for i in range(len(opt_keys))
                        }
                        bi = max(range(len(opt_keys)), key=lambda i: float(probs[i]))
                        if (
                            opt_keys[bi] == _NONE_KEY
                            and float(probs[bi]) < 0.50
                            and len(opt_keys) > 1
                        ):
                            non_none = [i for i in range(len(opt_keys)) if opt_keys[i] != _NONE_KEY]
                            bi = max(non_none, key=lambda i: float(probs[i]))
                        if _NONE_KEY in pm:
                            choice_p_none[qt] = pm[_NONE_KEY]
                        answers[qname] = {
                            "type": "choice",
                            "choice": str(opt_keys[bi]),
                            "confidence": round(float(probs[bi]), 6),
                            "probabilities": pm,
                        }

                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                elif self.device.type == "mps":
                    torch.mps.synchronize()
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return answers, n_tok, dt_ms

    return _DualEncoderRuntime(target, dev)


class LocalSystemOneClient:
    """In-process System One client backed by a verified pinned checkpoint.

    Makes zero network calls when constructed via :meth:`from_pin` (``is_loopback_only``
    is ``True`` only for verified offline runtimes; injected engines fail closed with
    ``is_loopback_only == False``, matching :class:`SystemOneClient`).
    """

    def __init__(
        self,
        pin: ModelPin,
        engine: _LocalEngine,
        *,
        _verified_offline: bool = False,
    ) -> None:
        self._pin = pin
        self._engine = engine
        self._verified_offline = bool(_verified_offline)

    @classmethod
    def from_pin(
        cls,
        pin: ModelPin,
        *,
        models_dir: Path | None = None,
        device: str = "auto",
    ) -> LocalSystemOneClient:
        engine = load_local_runtime(pin, models_dir=models_dir, device=device)
        warmup_fn = getattr(engine, "warmup", None)
        if callable(warmup_fn):
            warmup_fn()
        return cls(pin, engine, _verified_offline=True)

    @property
    def model(self) -> str:
        return self._pin.model_id

    @property
    def endpoint(self) -> str:
        return "local://in-process"

    @property
    def allow_remote(self) -> bool:
        return False

    @property
    def terms_path(self) -> Path | None:
        return None

    @property
    def is_loopback_only(self) -> bool:
        return self._verified_offline

    def decide(
        self,
        state: Mapping[str, Any],
        questions: Mapping[str, Mapping[str, Any]],
    ) -> SystemOneResponse:
        try:
            answers, input_tokens, latency_ms = self._engine.answer_systemone(state, questions)
        except Exception as exc:
            raise SystemOneUnavailable(f"local inference failed: {type(exc).__name__}") from None
        return SystemOneResponse(
            answers=answers,
            model=self._pin.model_id,
            provider="local-in-process",
            input_tokens=input_tokens,
            cost_usd=0.0,
            latency_ms=latency_ms,
        )
