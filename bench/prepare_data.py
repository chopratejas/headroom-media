#!/usr/bin/env python3
"""Download public Hugging Face datasets and generate portable manifests for bench/public_benchmark.py.

Usage:
    pip install datasets pillow huggingface_hub
    python bench/prepare_data.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import load_dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "bench" / "data"


def prepare_screenspot_pro(limit: int = 12) -> None:
    out_dir = DATA_DIR / "screenspot_pro"
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("likaixin/ScreenSpot-Pro", split="train", streaming=True)
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(ds):
        img = item["image"]
        w, h = img.size
        if max(w, h) <= 2048:
            continue
        img_name = f"sample_{len(rows):02d}.png"
        img_path = out_dir / img_name
        img.save(img_path, format="PNG")
        rows.append({
            "id": str(item.get("id", f"ss_{idx}")),
            "application": str(item.get("application", "desktop")),
            "instruction": str(item.get("instruction", "")),
            "bbox": list(item["bbox"]),
            "width": w,
            "height": h,
            "image_path": str(img_path),
        })
        if len(rows) >= limit:
            break
    (out_dir / "manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Prepared {len(rows)} ScreenSpot-Pro samples in {out_dir}")


def prepare_docvqa(limit: int = 12) -> None:
    out_dir = DATA_DIR / "docvqa"
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("nielsr/docvqa_1200_examples", split="test", streaming=True)
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(ds):
        img = item["image"]
        w, h = img.size
        if max(w, h) <= 2048:
            continue
        img_name = f"val_{idx}.png"
        img_path = out_dir / img_name
        img.save(img_path, format="PNG")
        query = item.get("query", {})
        question = query.get("en", str(query)) if isinstance(query, dict) else str(query)
        rows.append({
            "id": f"val_{idx}",
            "question": question,
            "answers": list(item.get("answers", [])),
            "width": w,
            "height": h,
            "image_path": str(img_path),
        })
        if len(rows) >= limit:
            break
    (out_dir / "manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Prepared {len(rows)} DocVQA samples in {out_dir}")


def prepare_mind2web(num_sessions: int = 3, steps_per_session: int = 4) -> None:
    out_dir = DATA_DIR / "mind2web"
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("osunlp/Multimodal-Mind2Web", split="test_task", streaming=True)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in ds:
        ann_id = str(item.get("annotation_id", "sess"))
        bucket = grouped.setdefault(ann_id, [])
        if len(bucket) >= steps_per_session:
            continue
        img = item.get("screenshot")
        if img is None:
            continue
        img_name = f"{ann_id}_{len(bucket)}.png"
        img_path = out_dir / img_name
        img.save(img_path, format="PNG")
        w, h = img.size
        action_reprs = item.get("action_reprs") or []
        t_idx = int(item.get("target_action_index", len(bucket)) or 0)
        target_repr = (
            str(action_reprs[t_idx])
            if isinstance(action_reprs, list) and 0 <= t_idx < len(action_reprs)
            else str(item.get("target_action_reprs") or f"action_{len(bucket)}")
        )
        bucket.append({
            "action_uid": str(item.get("action_uid", len(bucket))),
            "website": str(item.get("website", "")),
            "confirmed_task": str(item.get("confirmed_task", "")),
            "target_action_reprs": target_repr,
            "width": w,
            "height": h,
            "image_path": str(img_path),
        })
        ready = [k for k, v in grouped.items() if len(v) >= steps_per_session]
        if len(ready) >= num_sessions:
            break

    sessions = []
    for s_idx, (ann_id, turns) in enumerate(
        [(k, v) for k, v in grouped.items() if len(v) >= steps_per_session][:num_sessions]
    ):
        sessions.append({
            "session_id": f"session_{s_idx}",
            "annotation_id": ann_id,
            "website": turns[0]["website"],
            "confirmed_task": turns[0]["confirmed_task"],
            "turns": turns,
        })
    (out_dir / "manifest.json").write_text(json.dumps(sessions, indent=2), encoding="utf-8")
    print(f"Prepared {len(sessions)} Mind2Web sessions in {out_dir}")


def main() -> None:
    prepare_screenspot_pro()
    prepare_docvqa()
    prepare_mind2web()


if __name__ == "__main__":
    main()
