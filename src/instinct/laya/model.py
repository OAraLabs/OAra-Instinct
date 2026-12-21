"""Laya's decision model, re-implemented from its documented architecture.

The checkpoint ships its own Python (rl_common.py), which is not run here.
This module rebuilds the same network from stock parts and loads the pinned
weights with ``strict=True``, so any mismatch in structure fails loudly:

- the encoder is transformers' built-in ModernBERT (``AutoModel.from_config``
  on the pinned encoder config; no remote code);
- the head is ``head_layers`` pre-norm ``nn.TransformerEncoderLayer``\\ s, a
  question-type embedding, a per-option scorer and an act head;
- every option gets its own ``[MASK]`` marker; the scorer reads the hidden
  state there, and the answer is a softmax over the question's options.

Input layout (``build_sequence``, a port of the documented format):
``[CLS] <type> question: <instructions> [SEP] [MASK] opt0 [MASK] opt1 ... [SEP]
<state> [SEP]``. When the whole thing is too long, the state is cut, never
the options.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.utils.checkpoint
from torch import nn

from ..embed.pins import ModelPin, model_dir, verify

QTYPES = {"choice": 0, "score": 1, "noul": 2}
MASK, CLS, SEP, PAD = "[MASK]", "[CLS]", "[SEP]", "[PAD]"
#: Tokens kept per option text, as in the reference format.
OPTION_TOKENS = 48


class Encoding(Protocol):
    @property
    def ids(self) -> list[int]: ...


class TokenizerLike(Protocol):
    def encode(self, sequence: str, *, add_special_tokens: bool = ...) -> Encoding: ...

    def token_to_id(self, token: str) -> int | None: ...


@dataclass(frozen=True, slots=True)
class Question:
    instructions: str
    #: (key, description) pairs, in the order they are offered.
    options: tuple[tuple[str, str], ...]
    type: str = "choice"

    def rendered(self) -> list[str]:
        return [key if not text else f"{key}: {text}" for key, text in self.options]


def _special(tok: TokenizerLike, token: str) -> int:
    value = tok.token_to_id(token)
    if value is None:
        raise ValueError(f"tokenizer has no {token}")
    return value


def build_sequence(
    tok: TokenizerLike,
    state: str,
    question: Question,
    *,
    max_len: int,
    head_max_len: int,
    option_order: Sequence[int] | None = None,
) -> tuple[list[int], list[int]]:
    """Token ids, and the position of each option's ``[MASK]`` (in ``option_order``)."""

    def enc(text: str) -> list[int]:
        return list(tok.encode(text.replace(MASK, " "), add_special_tokens=False).ids)

    mask_id, cls_id, sep_id = _special(tok, MASK), _special(tok, CLS), _special(tok, SEP)
    options = question.rendered()
    order = list(option_order) if option_order is not None else list(range(len(options)))
    head_ids = enc(f"{question.type} question: {question.instructions}")
    option_ids = [[mask_id, *enc(" " + options[i])[:OPTION_TOKENS]] for i in order]
    budget = head_max_len - sum(len(o) for o in option_ids)
    if budget < 16:  # too many or too long options: shrink every option evenly
        per = max(4, (head_max_len - 16) // max(1, len(option_ids)))
        option_ids = [o[:per] for o in option_ids]
        budget = head_max_len - sum(len(o) for o in option_ids)
    head_ids = head_ids[: max(8, budget)]
    ids = [cls_id, *head_ids, sep_id]
    markers = []
    for option in option_ids:
        markers.append(len(ids))
        ids.extend(option)
    ids.append(sep_id)
    room = max(0, max_len - len(ids) - 1)
    ids = [*ids, *enc(state)[:room], sep_id]
    return ids[:max_len], [m for m in markers if m < max_len]


class DecisionModel(nn.Module):
    """Encoder + decision head, laid out exactly like the checkpoint's state dict."""

    def __init__(
        self, encoder: Any, head_layers: int = 2, n_act: int = 2, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.encoder = encoder
        d = int(encoder.config.hidden_size)
        layer = nn.TransformerEncoderLayer(
            d, max(1, d // 64), 4 * d, dropout, batch_first=True, norm_first=True
        )
        self.head = (
            nn.TransformerEncoder(layer, head_layers, enable_nested_tensor=False)
            if head_layers > 0
            else None
        )
        self.type_emb = nn.Embedding(3, d)
        self.scorer = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        # Loaded for strict key matching; its output is not used (the model card
        # reports act_probability carries no usable signal, issue #185).
        self.act_head = nn.Sequential(nn.Linear(d + 4, 256), nn.GELU(), nn.Linear(256, n_act))
        self.register_buffer("temperature", torch.ones(3))
        #: Recompute the head's activations in backward instead of storing them.
        self.head_checkpointing = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        marker_pos: torch.Tensor,
        marker_mask: torch.Tensor,
        qtype: torch.Tensor,
    ) -> torch.Tensor:
        """Per-option logits, ``-1e4`` where there is no option."""
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = h + self.type_emb(qtype)[:, None, :]
        if self.head is not None:
            pad = ~attention_mask.bool()
            for layer in self.head.layers:
                if self.head_checkpointing and self.training and torch.is_grad_enabled():
                    h = torch.utils.checkpoint.checkpoint(layer, h, None, pad, use_reentrant=False)
                else:
                    h = layer(h, src_key_padding_mask=pad)
        index = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, h.size(-1))
        logits: torch.Tensor = self.scorer(torch.gather(h, 1, index)).squeeze(-1).float()
        return logits.masked_fill(~marker_mask, -1e4)


def collate(
    sequences: Sequence[tuple[list[int], list[int]]], pad_id: int, device: str | torch.device
) -> dict[str, torch.Tensor]:
    n = len(sequences)
    length = max(len(ids) for ids, _ in sequences)
    kmax = max(len(markers) for _, markers in sequences)
    input_ids = torch.full((n, length), pad_id, dtype=torch.long)
    attention = torch.zeros((n, length), dtype=torch.long)
    marker_pos = torch.zeros((n, kmax), dtype=torch.long)
    marker_mask = torch.zeros((n, kmax), dtype=torch.bool)
    for i, (ids, markers) in enumerate(sequences):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        attention[i, : len(ids)] = 1
        marker_pos[i, : len(markers)] = torch.tensor(markers)
        marker_mask[i, : len(markers)] = True
    batch = {
        "input_ids": input_ids,
        "attention_mask": attention,
        "marker_pos": marker_pos,
        "marker_mask": marker_mask,
        "qtype": torch.full((n,), QTYPES["choice"], dtype=torch.long),
    }
    return {k: v.to(device) for k, v in batch.items()}


def load_checkpoint(
    pin: ModelPin, root: Path, *, subfolder: str = "typed-decisions"
) -> tuple[DecisionModel, Any, dict[str, Any]]:
    """Verify the pinned files, build the network, load its weights strictly."""
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from transformers import AutoConfig, AutoModel

    base = model_dir(pin, root)
    verify(pin, base)
    directory = base / subfolder
    cfg: dict[str, Any] = json.loads((directory / "rl_agent_config.json").read_text())
    encoder_config = AutoConfig.from_pretrained(str(directory / "encoder"))
    encoder_config.reference_compile = False
    encoder = AutoModel.from_config(  # type: ignore[no-untyped-call]
        encoder_config, attn_implementation="sdpa"
    )
    model = DecisionModel(encoder, int(cfg["head_layers"]), len(cfg["act_costs"]) + 1)
    state = load_file(str(directory / "model.safetensors"))
    model.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    model.eval()
    tok = Tokenizer.from_file(str(directory / "tokenizer" / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    return model, tok, cfg
