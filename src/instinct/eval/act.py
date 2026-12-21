"""The act-or-abstain detector on the held-out slice.

    uv run --extra embed python -m <package>.eval.act

Protocol (fixed before any number was seen):

- The detector is fitted on ``train``. Its Platt calibrator is fitted, and
  its threshold chosen, on ``val`` only, by two declared rules:
  - **standalone:** maximise right minus wrong for the detector's own "no
    tool now" call. An abstain where some tool was right counts as wrong;
  - **in-cascade:** maximise the right-minus-wrong of "detector, then
    always-bash" on ``val``. An abstain scores 0, so it pays only where bash
    would be wrong.
- Every configuration is scored on ``test`` once, through the Engine.

Writes aggregates only under ``data/results/``, and the fitted detector (a
few dozen numbers) under ``data/models/act/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .._name import PACKAGE, VERSION
from ..act import ActOrAbstain, cascade_pairs, standalone_pairs
from ..backend import Backend
from ..calibration import Calibrated, PlattCalibrator, Thresholded, choose_threshold, ece
from ..corpus.export import read_bundle
from ..rules import TOOL_PREFIX, NamedOption, RulesBackend
from ..types import ABSTAIN
from .baselines import Constant
from .harness import Item, items_from_rows, score, shadow_breakdown, summarize
from .probe import auroc, average_precision
from .report import render_markdown


def _decisive_counts(result_scored: Sequence[Any]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for s in result_scored:
        if s.reason == "act.no_tool_now":
            counts[
                "no_tool_now_on_none_correct" if s.none_correct else "no_tool_now_on_has_correct"
            ] += 1
    return dict(counts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=f"{PACKAGE}.eval.act", description=__doc__.split("\n")[0])
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus/tool_choice.jsonl"))
    parser.add_argument("--models-root", type=Path, default=Path("data/models"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/results"))
    args = parser.parse_args(argv)

    header, rows = read_bundle(args.corpus)
    catalog = header["catalog"]
    train, val, test = (items_from_rows(rows, catalog, s) for s in ("train", "val", "test"))

    def split(items: Sequence[Item]) -> tuple[list[Any], list[bool]]:
        return [i.request for i in items], [i.none_correct for i in items]

    raw = ActOrAbstain.fit(*split(train))
    val_r, val_y = split(val)
    calibrator = PlattCalibrator.fit(standalone_pairs(raw, val_r, val_y, calibrated=False))
    calibrated = raw.with_calibration(calibrator, threshold=2.0)  # a probe: never fires
    bash = TOOL_PREFIX + "bash"
    thresholds = {
        "standalone": choose_threshold(standalone_pairs(calibrated, val_r, val_y)),
        "in-cascade": choose_threshold(
            cascade_pairs(calibrated, val_r, [bash in i.correct for i in val])
        ),
    }
    detectors = {rule: raw.with_calibration(calibrator, t) for rule, t in thresholds.items()}
    print(f"thresholds chosen on val: {thresholds}", file=sys.stderr)

    test_r, test_y = split(test)
    p_test = [calibrated.probability(r) for r in test_r]
    p_val = [calibrated.probability(r) for r in val_r]
    train_labels = Counter(i.label for i in train if i.label != ABSTAIN)
    top, top_n = train_labels.most_common(1)[0]
    majority = Constant(top, top_n / len(train))
    rules = RulesBackend([NamedOption()])

    from ..embed.encoder import OnnxEncoder
    from ..embed.knn import KnnBackend
    from ..embed.pins import BGE_SMALL_EN_V15, model_dir

    encoder = OnnxEncoder(BGE_SMALL_EN_V15, model_dir(BGE_SMALL_EN_V15, args.models_root))
    knn = KnnBackend(encoder)
    knn.fit([(i.request, i.label) for i in train])
    knn_val = score([knn], val)
    knn_pairs = [
        (s.confidence, bool(s.right))
        for s in knn_val.scored
        if s.right is not None and s.confidence is not None
    ]
    knn_cal = PlattCalibrator.fit(knn_pairs)
    knn_gated = Thresholded(
        Calibrated(knn, knn_cal),
        choose_threshold([(knn_cal(c), ok) for c, ok in knn_pairs]),
    )
    print("kNN fitted and calibrated", file=sys.stderr)

    results: dict[str, Any] = {
        "meta": {
            "run_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "package_version": VERSION,
            "corpus_created_at": header["created_at"],
            "items": {"train": len(train), "val": len(val), "test": len(test)},
            "none_correct": {
                "train": sum(i.none_correct for i in train),
                "val": sum(val_y),
                "test": sum(test_y),
            },
            "detector": {
                "model": calibrated.model.to_dict(),
                "features": len(raw.weights),
                "calibrator": {"a": calibrator.a, "b": calibrator.b, "n": calibrator.n},
                "thresholds": thresholds,
                "val": {
                    "auroc": auroc(p_val, [int(y) for y in val_y]),
                    "average_precision": average_precision(p_val, [int(y) for y in val_y]),
                    "ece_raw": ece(standalone_pairs(raw, val_r, val_y, calibrated=False)),
                    "ece_calibrated": ece(standalone_pairs(calibrated, val_r, val_y)),
                },
                "test": {
                    "auroc": auroc(p_test, [int(y) for y in test_y]),
                    "average_precision": average_precision(p_test, [int(y) for y in test_y]),
                    "ece_calibrated": ece(standalone_pairs(calibrated, test_r, test_y)),
                    "base_rate": sum(test_y) / len(test_y),
                },
            },
        },
        "backends": {},
    }
    configs: list[tuple[str, list[Backend]]] = [
        ("always bash (floor)", [majority]),
        ("act (standalone threshold) -> always bash", [detectors["standalone"], majority]),
        ("act (in-cascade threshold) -> always bash", [detectors["in-cascade"], majority]),
        ("rules -> kNN, facts (calibrated + threshold)", [rules, knn_gated]),
        ("act (standalone) -> rules -> kNN, facts", [detectors["standalone"], rules, knn_gated]),
        ("act (standalone) alone: latency", [detectors["standalone"]]),
    ]
    for name, backends in configs:
        result = score(backends, test)
        entry: dict[str, Any] = {
            "models": result.models,
            "test": summarize(result.scored),
            "act": _decisive_counts(result.scored),
        }
        if len(backends) == 2 and name.startswith("rules"):
            entry["shadow"] = shadow_breakdown(result, test)
        results["backends"][name] = entry
        print(f"scored {name}", file=sys.stderr)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = results["meta"]["run_at"].replace(":", "").replace("-", "")
    (args.out_dir / f"act-{stamp}.json").write_text(
        json.dumps(results, indent=1, sort_keys=True, default=str) + "\n"
    )
    markdown = render_markdown(results)
    (args.out_dir / f"act-{stamp}.md").write_text(markdown)
    saved = args.models_root / "act" / f"act-or-abstain-{stamp}.json"
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps({rule: d.to_dict() for rule, d in detectors.items()}, indent=1))
    print(markdown)
    print(f"wrote {args.out_dir / f'act-{stamp}.json'} and {saved}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
