"""Run the WP-3.3 baselines on the held-out slice.

    uv run --extra embed python -m <package>.eval --corpus data/corpus/tool_choice.jsonl

Protocol, fixed before any number was seen:

- every backend is scored on ``test``, the newest runs, exactly once;
- the embeddings index is fitted on ``train`` only;
- the calibrator is fitted, and the threshold chosen, on ``val`` only;
- the threshold maximises right answers minus wrong ones on ``val``
  (``calibration.choose_threshold``); an abstain scores zero because it
  leaves the turn on Prometheus's own default;
- k=15 and temperature=0.05 are fixed defaults, not tuned.

Writes aggregate results (JSON and markdown) under ``data/results/`` and
prints the markdown. No row, goal or example is written or printed.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .._name import PACKAGE, VERSION
from ..backend import Backend
from ..calibration import Calibrated, PlattCalibrator, Thresholded, choose_threshold, ece
from ..corpus.export import read_bundle
from ..rules import DescriptionOverlap, NamedOption, RulesBackend
from ..types import ABSTAIN
from .baselines import Constant
from .harness import ScoreResult, items_from_rows, score, shadow_breakdown, summarize
from .probe import done_signal_probe
from .report import render_markdown


def _pairs(result: ScoreResult) -> list[tuple[float, bool]]:
    return [
        (s.confidence, bool(s.right))
        for s in result.scored
        if s.right is not None and s.confidence is not None
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=f"{PACKAGE}.eval", description=__doc__.split("\n")[0])
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus/tool_choice.jsonl"))
    parser.add_argument("--models-root", type=Path, default=Path("data/models"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/results"))
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--threads", type=int, default=None, help="onnxruntime intra-op threads")
    parser.add_argument("--no-embed", action="store_true", help="rules and references only")
    args = parser.parse_args(argv)

    header, rows = read_bundle(args.corpus)
    catalog = header["catalog"]
    train, val, test = (items_from_rows(rows, catalog, s) for s in ("train", "val", "test"))
    results: dict[str, Any] = {
        "meta": {
            "run_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "package_version": VERSION,
            "corpus_created_at": header["created_at"],
            "corpus_sources": header["sources"],
            "split_boundaries": header["splits"],
            "items": {"train": len(train), "val": len(val), "test": len(test)},
            "none_correct": {
                "train": sum(i.none_correct for i in train),
                "val": sum(i.none_correct for i in val),
                "test": sum(i.none_correct for i in test),
            },
            "options": len(catalog),
            "machine": platform.platform(),
            "python": platform.python_version(),
        },
        "backends": {},
    }

    labels = Counter(i.label for i in train if i.label != ABSTAIN)
    top, top_n = labels.most_common(1)[0]
    majority = Constant(top, top_n / len(train))
    rules = RulesBackend([NamedOption()])
    rules_overlap = RulesBackend([NamedOption(), DescriptionOverlap()])
    for name, backend in (
        ("majority (reference)", majority),
        ("rules", rules),
        ("rules + overlap (RuleChooser port)", rules_overlap),
    ):
        result = score([backend], test)
        results["backends"][name] = {"models": result.models, "test": summarize(result.scored)}
        print(f"scored {name}", file=sys.stderr)

    if not args.no_embed:
        import onnxruntime

        from ..embed.encoder import OnnxEncoder
        from ..embed.knn import KnnBackend
        from ..embed.pins import BGE_SMALL_EN_V15, model_dir

        pin = BGE_SMALL_EN_V15
        encoder = OnnxEncoder(pin, model_dir(pin, args.models_root), threads=args.threads)
        results["meta"]["embeddings"] = {
            "repo": pin.repo,
            "revision": pin.revision,
            "license": pin.license,
            "files": [{"path": f.path, "sha256": f.sha256, "size": f.size} for f in pin.files],
            "total_bytes": pin.total_size,
            "pooling": pin.pooling,
            "max_length": encoder.max_length,
            "runtime": f"onnxruntime {onnxruntime.__version__}, CPUExecutionProvider",
            "threads": args.threads if args.threads is not None else "onnxruntime default",
            "k": args.k,
            "temperature": args.temperature,
        }
        results["meta"]["calibration"] = {}
        # The same kNN twice: with WP-3.3's context (tool and ok/err per
        # earlier call), and with structured result facts added. Each is fitted,
        # calibrated and thresholded on its own; test is scored once each.
        for facts in (False, True):
            tag = "result facts" if facts else "no result facts"
            f_train, f_val, f_test = (
                items_from_rows(rows, catalog, s, facts=facts) for s in ("train", "val", "test")
            )
            knn = KnnBackend(encoder, k=args.k, temperature=args.temperature)
            started = time.perf_counter()
            knn.fit([(item.request, item.label) for item in f_train])
            fit_s = time.perf_counter() - started
            print(f"[{tag}] fitted kNN on {len(f_train)} rows in {fit_s:.1f}s", file=sys.stderr)
            val_raw = score([knn], f_val)
            val_pairs = _pairs(val_raw)
            calibrator = PlattCalibrator.fit(val_pairs)
            val_cal_pairs = [(calibrator(c), ok) for c, ok in val_pairs]
            threshold = choose_threshold(val_cal_pairs)
            calibrated = Calibrated(knn, calibrator)
            gated = Thresholded(calibrated, threshold)
            results["meta"]["calibration"][tag] = {
                "method": "Platt scaling on logit(confidence), fitted on val",
                "a": calibrator.a,
                "b": calibrator.b,
                "n": calibrator.n,
                "fit_seconds": round(fit_s, 1),
                "val_ece_raw": ece(val_pairs),
                "val_ece_calibrated": ece(val_cal_pairs),
                "val_raw": summarize(val_raw.scored),
                "threshold": threshold,
                "threshold_rule": "maximise right - wrong on val; ties to the higher threshold",
            }
            configs: list[tuple[str, list[Backend]]] = [
                (f"kNN, {tag} (raw)", [knn]),
                (f"kNN, {tag} (calibrated + threshold)", [gated]),
            ]
            if facts:
                configs.append((f"cascade: rules -> kNN, {tag}", [rules, gated]))
            for name, backends in configs:
                result = score(backends, f_test)
                entry = results["backends"].setdefault(name, {})
                entry["models"] = result.models
                entry["test"] = summarize(result.scored)
                if len(backends) == 2:
                    entry["shadow"] = shadow_breakdown(result, f_test)
                print(f"scored {name}", file=sys.stderr)

    probe_train = items_from_rows(rows, catalog, "train")
    results["done_signal_probe"] = [
        done_signal_probe(probe_train, test, facts=False),
        done_signal_probe(probe_train, test, facts=True),
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = results["meta"]["run_at"].replace(":", "").replace("-", "")
    json_path = args.out_dir / f"wp33-{stamp}.json"
    json_path.write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")
    markdown = render_markdown(results)
    (args.out_dir / f"wp33-{stamp}.md").write_text(markdown)
    print(markdown)
    print(f"wrote {json_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
