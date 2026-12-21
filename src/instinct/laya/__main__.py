"""WP-3.4: the Laya adapter, zero-shot and fine-tuned, on the held-out slice.

    uv run --extra laya python -m <package>.laya --device mps

Protocol, the same as WP-3.3 and fixed before any number was seen:

- **Train and calibrate.** Fine-tune on ``train`` only. Fit the calibrator
  and choose the threshold on ``val`` only (right minus wrong, ties high).
  Score ``test`` once per configuration, through the same Engine.
- **Vocabulary.** The tools with at least ``--min-count`` first-correct
  labels in ``train``, plus ``none``, the explicit abstain class.
- **Context.** Every request carries structured result facts.

Writes aggregates only (JSON and markdown) under ``data/results/``; the
trained tensors go under ``data/models/``. No row, goal or example is
written or printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from .._name import PACKAGE, VERSION
from ..backend import Backend
from ..calibration import Calibrated, PlattCalibrator, Thresholded, choose_threshold, ece
from ..corpus.export import read_bundle
from ..eval.harness import (
    Item,
    ScoreResult,
    items_from_rows,
    percentile,
    score,
    shadow_breakdown,
    summarize,
)
from ..eval.report import render_markdown
from ..rules import TOOL_PREFIX, NamedOption, RulesBackend
from ..types import ABSTAIN, ModelId
from .backend import LayaBackend
from .model import load_checkpoint
from .pins import LAYA_TYPED_DECISIONS
from .train import Example, TrainConfig, fine_tune, load_trained, save_trained

MAX_WORDS = 12


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _short(description: str) -> str:
    """The first sentence of a tool's own description, at most 12 words."""
    first = " ".join(description.split()).split(". ")[0].rstrip(".")
    words = first.split()
    return " ".join(words[:MAX_WORDS]) + ("…" if len(words) > MAX_WORDS else "")


def vocabulary(
    train: Sequence[Item], catalog: Sequence[dict[str, str]], min_count: int
) -> list[tuple[str, str]]:
    counts = Counter(i.label for i in train if i.label != ABSTAIN)
    descriptions = {c["id"]: c.get("description", "") for c in catalog}
    return [
        (
            label.removeprefix(TOOL_PREFIX),
            _short(descriptions.get(label.removeprefix(TOOL_PREFIX), "")),
        )
        for label, n in counts.most_common()
        if n >= min_count
    ]


def _pairs(result: ScoreResult) -> list[tuple[float, bool]]:
    return [
        (s.confidence, bool(s.right))
        for s in result.scored
        if s.right is not None and s.confidence is not None
    ]


def _calibrate(
    backend: Backend, val: Sequence[Item]
) -> tuple[Calibrated, Thresholded, dict[str, Any]]:
    val_raw = score([backend], val)
    pairs = _pairs(val_raw)
    calibrator = PlattCalibrator.fit(pairs)
    cal_pairs = [(calibrator(c), ok) for c, ok in pairs]
    threshold = choose_threshold(cal_pairs)
    calibrated = Calibrated(backend, calibrator)
    meta = {
        "a": calibrator.a,
        "b": calibrator.b,
        "n": calibrator.n,
        "val_ece_raw": ece(pairs),
        "val_ece_calibrated": ece(cal_pairs),
        "threshold": threshold,
        "val_raw": summarize(val_raw.scored),
    }
    return calibrated, Thresholded(calibrated, threshold), meta


def _latency_probe(backend: LayaBackend, items: Sequence[Item], n: int) -> dict[str, Any]:
    """Per-call time for ``n`` test requests, spread evenly across the slice."""
    step = max(1, len(items) // n)
    sample = list(items)[::step][:n]
    backend.answer(sample[0].request)  # warm-up, not measured
    times = []
    for item in sample:
        start = time.perf_counter_ns()
        backend.answer(item.request)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "n": len(times),
        "p50": percentile(times, 0.5),
        "p95": percentile(times, 0.95),
        "max": max(times),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=f"{PACKAGE}.laya", description=__doc__.split("\n")[0])
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus/tool_choice.jsonl"))
    parser.add_argument("--models-root", type=Path, default=Path("data/models"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/results"))
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--class-weighting", choices=("none", "balanced"), default="none")
    parser.add_argument("--lr-encoder", type=float, default=1e-5)
    parser.add_argument("--lr-head", type=float, default=5e-5)
    parser.add_argument("--freeze-layers", type=int, default=20)
    parser.add_argument("--max-train", type=int, default=0, help="0 = all (smoke tests only)")
    parser.add_argument("--skip-zero-shot", action="store_true")
    parser.add_argument("--cpu-latency-n", type=int, default=60)
    args = parser.parse_args(argv)

    header, rows = read_bundle(args.corpus)
    catalog = header["catalog"]
    train, val, test = (items_from_rows(rows, catalog, s) for s in ("train", "val", "test"))
    vocab = vocabulary(train, catalog, args.min_count)
    vocab_digest = hashlib.sha256(json.dumps(vocab).encode()).hexdigest()[:8]
    pin = LAYA_TYPED_DECISIONS
    model, tok, cfg = load_checkpoint(pin, args.models_root)
    model.to(args.device)
    in_vocab = {TOOL_PREFIX + name for name, _ in vocab}
    results: dict[str, Any] = {
        "meta": {
            "run_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "package_version": VERSION,
            "corpus_created_at": header["created_at"],
            "items": {"train": len(train), "val": len(val), "test": len(test)},
            "none_correct": {
                s: sum(i.none_correct for i in part)
                for s, part in (("train", train), ("val", val), ("test", test))
            },
            "test_rows_whose_correct_tools_are_all_outside_the_vocabulary": sum(
                1 for i in test if i.correct and not (i.correct & in_vocab)
            ),
            "machine": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": args.device,
            "laya": {
                "repo": pin.repo,
                "revision": pin.revision,
                "checkpoint": "typed-decisions",
                "license": pin.license,
                "base_encoder": "answerdotai/ModernBERT-large (Apache-2.0)",
                "files": [{"path": f.path, "sha256": f.sha256, "size": f.size} for f in pin.files],
                "max_len": cfg["max_len"],
                "head_max_len": cfg["head_max_len"],
            },
            "vocabulary": vocab,
            "calibration": {},
        },
        "backends": {},
    }
    base_id = ModelId(f"{PACKAGE}.laya", f"{pin.model_id}/typed-decisions+vocab.{vocab_digest}")
    stamp = results["meta"]["run_at"].replace(":", "").replace("-", "")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / f"wp34-{stamp}.json"

    def write() -> None:
        """After every stage, so a later failure never loses a finished one."""
        json_path.write_text(json.dumps(results, indent=1, sort_keys=True, default=str) + "\n")
        (args.out_dir / f"wp34-{stamp}.md").write_text(render_markdown(results))

    rules = RulesBackend([NamedOption()])

    def backend_for(model_id: ModelId) -> LayaBackend:
        return LayaBackend(
            model,
            tok,
            vocabulary=vocab,
            model_id=model_id,
            max_len=int(cfg["max_len"]),
            head_max_len=int(cfg["head_max_len"]),
            device=args.device,
        )

    def evaluate(tag: str, laya: LayaBackend, cascade: bool) -> None:
        started = time.perf_counter()
        _calibrated, gated, meta = _calibrate(laya, val)
        results["meta"]["calibration"][tag] = meta
        log(
            f"[{tag}] calibrated on val in {time.perf_counter() - started:.0f}s; "
            f"threshold {meta['threshold']:.4f}"
        )
        configs: list[tuple[str, list[Backend]]] = [
            (f"Laya {tag} (raw)", [laya]),
            (f"Laya {tag} (calibrated + threshold)", [gated]),
        ]
        if cascade:
            configs.append((f"cascade: rules -> Laya {tag}", [rules, gated]))
        for name, backends in configs:
            started = time.perf_counter()
            result = score(backends, test)
            entry = {"models": result.models, "test": summarize(result.scored)}
            if len(backends) == 2:
                entry["shadow"] = shadow_breakdown(result, test)
            results["backends"][name] = entry
            write()
            log(f"scored {name} in {time.perf_counter() - started:.0f}s")

    if not args.skip_zero_shot:
        evaluate("zero-shot", backend_for(base_id), cascade=False)

    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        micro_batch=args.micro_batch,
        class_weighting=args.class_weighting,
        lr_encoder=args.lr_encoder,
        lr_head=args.lr_head,
        freeze_layers=args.freeze_layers,
        max_len=int(cfg["max_len"]),
        head_max_len=int(cfg["head_max_len"]),
    )
    examples = [Example(i.request, i.correct, i.none_correct) for i in train]
    if args.max_train:
        examples = examples[: args.max_train]
    started = time.perf_counter()
    report = fine_tune(model, tok, examples, vocab, config, device=args.device, log=log)
    train_s = time.perf_counter() - started
    ft_path = (
        args.models_root / "laya-ft" / f"{config.digest}-{vocab_digest}" / "trainable.safetensors"
    )
    sha = save_trained(model, ft_path)
    load_trained(model, ft_path, sha)  # what is scored is exactly what was saved
    losses = report["losses"]
    results["meta"]["fine_tune"] = {
        "config": asdict(config),
        "examples": report["examples"],
        "skipped_outside_vocabulary": report["skipped"],
        "steps": report["steps"],
        "trainable_parameters": report["trainable_parameters"],
        "seconds": round(train_s, 1),
        "loss_first_25": sum(losses[:25]) / max(1, len(losses[:25])),
        "loss_last_25": sum(losses[-25:]) / max(1, len(losses[-25:])),
        "weights_sha256": sha,
        "weights_path": str(ft_path),
    }
    write()
    log(f"fine-tuned {report['examples']} examples in {train_s:.0f}s; sha256 {sha[:12]}")
    tuned = backend_for(ModelId(base_id.name, f"{base_id.version}+ft.{sha[:12]}"))
    evaluate("fine-tuned", tuned, cascade=True)

    # Latency, one call at a time, on a spread of test requests: the evaluated
    # configuration (fp32 on --device), then fp32 on CPU, then fp16 on --device.
    probes: dict[str, Any] = {"cpu_threads": torch.get_num_threads()}
    probes[f"{args.device} fp32"] = _latency_probe(tuned, test, args.cpu_latency_n)
    model.to("cpu")
    probes["cpu fp32"] = _latency_probe(
        LayaBackend(
            model,
            tok,
            vocabulary=vocab,
            model_id=tuned.model,
            max_len=int(cfg["max_len"]),
            head_max_len=int(cfg["head_max_len"]),
            device="cpu",
        ),
        test,
        args.cpu_latency_n,
    )
    if args.device != "cpu":
        model.half().to(args.device)
        probes[f"{args.device} fp16"] = _latency_probe(tuned, test, args.cpu_latency_n)
    results["meta"]["latency_probe"] = probes
    log("latency probe: " + json.dumps(probes))

    write()
    markdown = render_markdown(results)
    print(markdown)
    log(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
