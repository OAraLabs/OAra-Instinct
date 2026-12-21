"""Markdown tables from a results dict. Aggregates only, by construction."""

from __future__ import annotations

from typing import Any


def _pct(value: Any) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"


def _num(value: Any, digits: int = 1) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def render_markdown(results: dict[str, Any], split: str = "test") -> str:
    lines = [
        f"### Results on `{split}`",
        "",
        "| Backend | Rows | n | Answered | Accuracy (answered) | Abstain rate | Right | Wrong "
        "| Decision accuracy | ECE | p50 ms | p95 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, entry in results["backends"].items():
        summary = entry.get(split)
        if summary is None:
            continue
        for subset in ("all", "has_correct", "none_correct"):
            s = summary[subset]
            show_extras = subset == "all"
            lines.append(
                f"| {name} | {subset} | {s['n']} | {s['answered']} | "
                f"{_pct(s['accuracy_answered'])} | {_pct(s['abstain_rate'])} | {s['right']} | "
                f"{s['wrong']} | {_pct(s['decision_accuracy'])} | "
                f"{_num(summary['calibration']['ece'], 3) if show_extras else ''} | "
                f"{_num(summary['latency_ms']['p50'], 2) if show_extras else ''} | "
                f"{_num(summary['latency_ms']['p95'], 2) if show_extras else ''} |"
            )
    lines += [
        "",
        "Abstain correctness (precision: abstains on none-correct rows; "
        "recall: none-correct rows abstained on):",
        "",
    ]
    lines += ["| Backend | Precision | Recall |", "|---|---:|---:|"]
    for name, entry in results["backends"].items():
        summary = entry.get(split)
        if summary is not None:
            a = summary["abstain"]
            lines.append(f"| {name} | {_pct(a['precision'])} | {_pct(a['recall'])} |")
    lines += ["", "Models:", ""]
    for name, entry in results["backends"].items():
        joined = "; ".join(f"{m['name']} {m['version']}" for m in entry["models"])
        lines.append(f"- **{name}**: {joined}")
    for name, entry in results["backends"].items():
        summary = entry.get(split)
        if summary is None:
            continue
        calibration = summary["calibration"]
        lines += [
            "",
            f"#### Reliability: {name} ({'calibrated' if calibration['calibrated'] else 'raw'} "
            f"confidence, {calibration['n']} answered rows)",
            "",
            "| Bin | n | Mean confidence | Accuracy |",
            "|---|---:|---:|---:|",
        ]
        for b in calibration["bins"]:
            if b["n"]:
                lines.append(
                    f"| {b['lo']:.1f}-{b['hi']:.1f} | {b['n']} | "
                    f"{_num(b['mean_confidence'], 3)} | {_pct(b['accuracy'])} |"
                )
    return "\n".join(lines) + "\n"
