#!/usr/bin/env python3
"""Print the README benchmark tables from bench/results/*.json (no API calls).

Usage:
    python bench/summarize.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

RESULTS_DIR = Path(__file__).resolve().parent / "results"
ARM_LABELS = {
    "raw": "Raw (no plugin)",
    "headroom_media": "`headroom-media` default (native ceiling)",
    "headroom_media_max1568": "`HEADROOM_MEDIA_MAX_EDGE=1568` (opt-in, lossy)",
    "legacy_headroom": "History-mutating compression (reference)",
}


def _delta(reduction_pct: float) -> str:
    """Format a reduction percentage as a signed change (-29.1% = cheaper)."""
    return f"{-reduction_pct + 0.0:+.1f}%"


def _load(name: str) -> dict[str, Any]:
    return json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def single_image_table(name: str, metric: str) -> str:
    data = _load(name)
    summary = data["summary"]
    lines = [
        f"`{data['model']}`, n={summary['n']}, run {data['timestamp_utc'][:10]}, transform v{data['transform_version']}",
        "",
        (f"| Arm | {metric} (95% CI) | Paired vs raw (raw-only / arm-only hits, McNemar p) "
        "| Billed input tokens vs raw (paired) | Upload bytes vs raw | Failed requests |"),
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, s in summary["arms"].items():
        vs = summary["vs_raw"].get(arm)
        lo, hi = s["accuracy_ci95_all"]
        acc = f"{s['hits']}/{summary['n']} = {s['accuracy_pct_all']}% ({lo}-{hi})"
        if vs is None:
            lines.append(f"| {ARM_LABELS[arm]} | {acc} | - | - | - | {s['requests_failed']} |")
            continue
        paired = f"{vs['raw_only_hits']} / {vs['arm_only_hits']}, p={vs['mcnemar_exact_p']}"
        lines.append(
            f"| {ARM_LABELS[arm]} | {acc} | {paired} | {_delta(vs['input_token_reduction_pct_paired'])} "
            f"| {_delta(vs['payload_reduction_pct_all'])} | {s['requests_failed']} |"
        )
    return "\n".join(lines)


def mind2web_table() -> str:
    data = _load("mind2web-multiturn")
    lines = [
        (f"`{data['model']}`, {data['num_sessions']} sessions x {data['turns_per_session']} turns, "
        f"run {data['timestamp_utc'][:10]}, transform v{data['transform_version']}"),
        "",
        "| Arm | Billed USD | vs raw | Cache write | Cache read | Warm-turn cache read % | Upload | Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    comps = data["comparisons"]
    for arm, res in data["arms"].items():
        s = res["summary"]
        vs = comps.get(f"{arm}_vs_raw", {}).get("cost_savings_pct")
        vs_txt = "-" if vs is None else _delta(vs)
        lines.append(
            f"| {ARM_LABELS[arm]} | ${s['total_cost_usd']:.4f} | {vs_txt} | {s['total_cache_creation_input_tokens']:,} "
            f"| {s['total_cache_read_input_tokens']:,} | {s['warm_turn_cache_read_pct']}% "
            f"| {s['total_payload_bytes'] / 1e6:.2f} MB | {s['task_accuracy_pct']}% |"
        )
    return "\n".join(lines)


def main() -> None:
    sections = [
        "### ScreenSpot-Pro grounding",
        single_image_table("screenspot-pro-grounding", "Click inside target bbox"),
        "### DocVQA",
        single_image_table("docvqa", "Exact match"),
        "### Multimodal-Mind2Web multi-turn sessions",
        mind2web_table(),
    ]
    sys.stdout.write("\n\n".join(sections) + "\n")


if __name__ == "__main__":
    main()
