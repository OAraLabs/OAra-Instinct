"""Fine-tune Laya on the train slice, with ``none`` as an explicit abstain class.

The target for a row is a distribution over the question's options:
uniform over the tools that succeeded that round (the corpus's label), or
all mass on ``none`` for a none-correct row. Rows whose successful tools are
all outside the vocabulary are skipped and counted. Options are shuffled per
example, as in the reference training, so position carries no signal. The
loss is the log score (cross-entropy against that distribution), a strictly
proper scoring rule, like the checkpoint's own training.

Only the top of the encoder and the head train: the embeddings and the first
``freeze_layers`` encoder layers stay frozen. That keeps it inside this
Mac's memory and time, and keeps most of what the checkpoint already knows.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from ..rules import TOOL_PREFIX
from ..types import DecisionRequest
from .backend import INSTRUCTIONS, NONE_KEY, NONE_TEXT, render_state
from .model import PAD, DecisionModel, Question, build_sequence, collate


@dataclass(frozen=True, slots=True)
class Example:
    request: DecisionRequest
    #: Option ids ("tool:<name>") that were right.
    correct: frozenset[str]
    none_correct: bool


@dataclass(frozen=True, slots=True)
class TrainConfig:
    epochs: int = 1
    batch_size: int = 8
    #: Examples per forward/backward; gradients accumulate to batch_size.
    micro_batch: int = 4
    #: Recompute activations in backward (encoder and head) to save memory.
    checkpointing: bool = True
    #: "none", or "balanced": each class (first correct tool, or none) weighs
    #: the same in the loss, whatever its share of the rows.
    class_weighting: str = "none"
    lr_encoder: float = 1e-5
    lr_head: float = 5e-5
    weight_decay: float = 0.01
    freeze_layers: int = 20
    warmup_frac: float = 0.06
    seed: int = 0
    max_len: int = 1024
    head_max_len: int = 256

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


def _target(example: Example, keys: Sequence[str]) -> list[float] | None:
    if example.none_correct:
        return [1.0 if k == NONE_KEY else 0.0 for k in keys]
    hits = [TOOL_PREFIX + k in example.correct for k in keys]
    if not any(hits):
        return None
    return [float(h) / sum(hits) for h in hits]


def class_weights(examples: Sequence[Example], mode: str) -> list[float]:
    """Per-example loss weights, mean 1. "balanced" = N / (classes * rows in class)."""
    if mode == "none":
        return [1.0] * len(examples)
    if mode != "balanced":
        raise ValueError(f"unknown class weighting {mode!r}")
    keys = [NONE_KEY if e.none_correct else min(e.correct) for e in examples]
    counts: dict[str, int] = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    return [len(keys) / (len(counts) * counts[key]) for key in keys]


def _freeze(model: DecisionModel, layers: int) -> None:
    encoder: Any = model.encoder
    for p in encoder.embeddings.parameters():
        p.requires_grad = False
    for layer in list(encoder.layers)[:layers]:
        for p in layer.parameters():
            p.requires_grad = False


def fine_tune(
    model: DecisionModel,
    tokenizer: Any,
    examples: Sequence[Example],
    vocabulary: Sequence[tuple[str, str]],
    config: TrainConfig,
    *,
    device: str | torch.device,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    rng = random.Random(config.seed)
    torch.manual_seed(config.seed)
    _freeze(model, config.freeze_layers)
    if config.checkpointing:
        model.head_checkpointing = True
        encoder: Any = model.encoder
        if hasattr(encoder, "gradient_checkpointing_enable"):
            encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
    model.to(device)
    model.train()
    pad = tokenizer.token_to_id(PAD)
    pad_id = 0 if pad is None else int(pad)
    options = [*vocabulary, (NONE_KEY, NONE_TEXT)]
    usable = [e for e in examples if _target(e, [k for k, _ in options]) is not None]
    weight_of = dict(
        zip(map(id, usable), class_weights(usable, config.class_weighting), strict=True)
    )
    head_params = [
        p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad
    ]
    encoder_params = [
        p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": config.lr_encoder},
            {"params": head_params, "lr": config.lr_head},
        ],
        weight_decay=config.weight_decay,
    )
    steps = config.epochs * math.ceil(len(usable) / config.batch_size)
    warmup = int(steps * config.warmup_frac)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (
            (s + 1) / max(1, warmup)
            if s < warmup
            else max(0.0, (steps - s) / max(1, steps - warmup))
        ),
    )
    losses: list[float] = []
    step = 0
    for epoch in range(config.epochs):
        order = list(usable)
        rng.shuffle(order)
        for start in range(0, len(order), config.batch_size):
            batch_examples = order[start : start + config.batch_size]
            sequences, targets, weights = [], [], []
            for example in batch_examples:
                weights.append(weight_of[id(example)])
                perm = list(range(len(options)))
                rng.shuffle(perm)
                question = Question(INSTRUCTIONS, tuple(options[i] for i in perm))
                ids, markers = build_sequence(
                    tokenizer,
                    render_state(example.request),
                    question,
                    max_len=config.max_len,
                    head_max_len=config.head_max_len,
                )
                target = _target(example, [options[i][0] for i in perm])
                assert target is not None
                sequences.append((ids, markers))
                targets.append(target[: len(markers)])
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for lo in range(0, len(sequences), max(1, config.micro_batch)):
                chunk = sequences[lo : lo + max(1, config.micro_batch)]
                chunk_targets = targets[lo : lo + max(1, config.micro_batch)]
                chunk_weights = torch.tensor(
                    weights[lo : lo + max(1, config.micro_batch)], device=device
                )
                batch = collate(chunk, pad_id, device)
                kmax = batch["marker_mask"].shape[1]
                target_tensor = torch.zeros((len(chunk_targets), kmax), device=device)
                for i, t in enumerate(chunk_targets):
                    target_tensor[i, : len(t)] = torch.tensor(t, device=device)
                logits = model(**batch)
                per_example = -(target_tensor * torch.log_softmax(logits, dim=-1)).sum(-1)
                # Weighted so the accumulated gradient is the whole batch's mean.
                loss = (per_example * chunk_weights).sum() / len(sequences)
                loss.backward()  # type: ignore[no-untyped-call]
                step_loss += float(loss.detach())
            torch.nn.utils.clip_grad_norm_([*encoder_params, *head_params], 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(step_loss)
            if str(device).startswith("mps"):
                torch.mps.empty_cache()
            step += 1
            if log is not None and (step % 25 == 0 or step == steps):
                recent = losses[-25:]
                log(f"epoch {epoch + 1} step {step}/{steps} loss {sum(recent) / len(recent):.4f}")
    model.eval()
    return {
        "losses": losses,
        "steps": step,
        "examples": len(usable),
        "skipped": len(examples) - len(usable),
        "trainable_parameters": sum(p.numel() for p in [*encoder_params, *head_params]),
    }


def save_trained(model: DecisionModel, path: Path) -> str:
    """Save the trainable tensors (the rest is the pinned checkpoint). Returns sha256."""
    from safetensors.torch import save_file

    trained = {
        n: p.detach().to("cpu").contiguous() for n, p in model.named_parameters() if p.requires_grad
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(trained, str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_trained(model: DecisionModel, path: Path, sha256: str) -> None:
    """Overlay saved trainable tensors, after checking the file is the one recorded."""
    from safetensors.torch import load_file

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise ValueError(f"{path}: sha256 {digest} != recorded {sha256}")
    missing = set(load_file(str(path))) - set(model.state_dict())
    if missing:
        raise ValueError(f"{path}: tensors the model doesn't have: {sorted(missing)[:3]}")
    model.load_state_dict(load_file(str(path)), strict=False)
