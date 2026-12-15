#!/usr/bin/env python3
"""Download public Hugging Face datasets and generate portable manifests for bench/public_benchmark.py.

Usage:
    pip install pillow httpx datasets   # datasets only for DocVQA / Mind2Web
    python bench/prepare_data.py [--only screenspot_pro] [--screenspot-n 60]
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "bench" / "data"


SCREENSPOT_PRO_URL = "https://huggingface.co/datasets/likaixin/ScreenSpot-Pro"


def prepare_screenspot_pro(n: int = 60, seed: int = 0) -> None:
    """Download a seeded, app-stratified sample of ScreenSpot-Pro (all ~1.6k items are 2.5K-5K screenshots).

    Uses plain HTTPS (no ``datasets`` needed): the annotation JSONs, then only the
    sampled images. Re-running with the same ``n``/``seed`` selects the same items.
    """
    import random

    import httpx

    out_dir = DATA_DIR / "screenspot_pro"
    out_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        tree = client.get(f"{SCREENSPOT_PRO_URL.replace('/datasets/', '/api/datasets/')}/tree/main/annotations")
        tree.raise_for_status()
        by_app: dict[str, list[dict[str, Any]]] = {}
        for entry in sorted(tree.json(), key=lambda e: e["path"]):
            resp = client.get(f"{SCREENSPOT_PRO_URL}/resolve/main/{entry['path']}")
            resp.raise_for_status()
            app = Path(entry["path"]).stem
            by_app[app] = resp.json()

        rng = random.Random(seed)
        for items in by_app.values():
            rng.shuffle(items)
        picked: list[tuple[str, dict[str, Any]]] = []
        apps = sorted(by_app)
        available = sum(len(items) for items in by_app.values())
        if not 1 <= n <= available:
            raise ValueError(f"--screenspot-n must be between 1 and {available}; got {n}")
        depth = 0
        while len(picked) < n:
            for app in apps:
                if depth < len(by_app[app]) and len(picked) < n:
                    picked.append((app, by_app[app][depth]))
            depth += 1

        rows: list[dict[str, Any]] = []
        for app, item in picked:
            img_path = out_dir / item["img_filename"]
            if not img_path.exists():
                img_path.parent.mkdir(parents=True, exist_ok=True)
                resp = client.get(f"{SCREENSPOT_PRO_URL}/resolve/main/images/{item['img_filename']}")
                resp.raise_for_status()
                img_path.write_bytes(resp.content)
            from PIL import Image

            with Image.open(img_path) as im:
                width, height = im.size
            rows.append({
                "id": item["id"],
                "app": app,
                "image_path": str(img_path),
                "width": width,
                "height": height,
                "bytes": img_path.stat().st_size,
                "instruction": item["instruction"],
                "bbox": list(item["bbox"]),
                "ui_type": item.get("ui_type", ""),
            })
    (out_dir / "manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Prepared {len(rows)} ScreenSpot-Pro samples (seed={seed}) in {out_dir}")


def prepare_docvqa(limit: int = 12) -> None:
    from datasets import load_dataset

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
    from datasets import load_dataset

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
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("screenspot_pro", "docvqa", "mind2web"), default=None)
    parser.add_argument("--screenspot-n", type=int, default=60)
    args = parser.parse_args()
    if args.only in (None, "screenspot_pro"):
        prepare_screenspot_pro(n=args.screenspot_n)
    if args.only in (None, "docvqa"):
        prepare_docvqa()
    if args.only in (None, "mind2web"):
        prepare_mind2web()


if __name__ == "__main__":
    main()
