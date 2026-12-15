#!/usr/bin/env python3
"""Live public benchmark for headroom-media (Anthropic, no mocks).

Workloads (each writes its own JSON under ``bench/results/``):

  a  ScreenSpot-Pro grounding (likaixin/ScreenSpot-Pro, MIT): seeded app-stratified
     sample of 2.5K-5K desktop screenshots. The model returns a click point in
     pixels of the image it processed; the point is mapped back to the original
     resolution and scored as a hit when it lies inside the ground-truth bbox.
  b  DocVQA (nielsr/docvqa_1200_examples): exact-match answers on large scans.
  c  Multimodal-Mind2Web 5-turn agent sessions with prompt caching (cost, cache).

Arms for a and b: ``raw`` (request as the client sent it), ``headroom_media``
(default: resize only to the model's native ceiling) and ``headroom_media_max1568``
(opt-in lossy cap, the previous default). Workload c adds a history-mutating
``legacy_headroom`` arm for reference.

Usage (keys come from the environment, never from a file read here):
    python3 -I ~/headroom-ops/lib/with_env.py ANTHROPIC_API_KEY -- \
        .venv/bin/python bench/public_benchmark.py --workloads a,b,c --budget-usd 8
"""

from __future__ import annotations

import argparse
import base64
import copy
import io
import json
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from headroom_media import (
    TRANSFORM_VERSION,
    __version__,
    fit_size,
    image_target,
    optimize_request_images,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "bench" / "data"
RESULTS_DIR = ROOT_DIR / "bench" / "results"

ANTHROPIC_MODEL = "claude-sonnet-5-5"

# Claude Sonnet 5.5 list prices (USD per 1M tokens): input $2, 5-minute cache
# write 1.25x input, cache read $0.10, output $10.
ANTHROPIC_PRICING_PER_M = {
    "input": 2.00,
    "cache_write": 2.50,
    "cache_read": 0.10,
    "output": 10.00,
}

# Single-image arms: name -> max_edge passed to optimize_request_images (None arm = raw).
SINGLE_IMAGE_ARMS: dict[str, int | None] = {
    "raw": None,
    "headroom_media": None,
    "headroom_media_max1568": 1568,
}


CONCURRENCY = 8


class BudgetExceeded(RuntimeError):
    """Raised when cumulative live spend passes ``--budget-usd``."""


class Spend:
    def __init__(self, budget_usd: float) -> None:
        self.budget_usd = budget_usd
        self.total_usd = 0.0
        self._lock = threading.Lock()

    def add(self, usd: float) -> None:
        with self._lock:
            self.total_usd += usd
        self.check()

    def check(self) -> None:
        """Raise before a paid call once the budget is spent (shared across worker threads)."""
        if self.total_usd > self.budget_usd:
            raise BudgetExceeded(f"live spend ${self.total_usd:.2f} passed --budget-usd {self.budget_usd}")


def require_key(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        sys.exit(f"{name} is not set; run under ~/headroom-ops/lib/with_env.py {name} -- ...")
    return value


def anthropic_cost_usd(usage: dict[str, Any]) -> float:
    inp = int(usage.get("input_tokens", 0) or 0)
    cw = int(usage.get("cache_creation_input_tokens", 0) or 0)
    cr = int(usage.get("cache_read_input_tokens", 0) or 0)
    out = int(usage.get("output_tokens", 0) or 0)
    return (
        inp * ANTHROPIC_PRICING_PER_M["input"]
        + cw * ANTHROPIC_PRICING_PER_M["cache_write"]
        + cr * ANTHROPIC_PRICING_PER_M["cache_read"]
        + out * ANTHROPIC_PRICING_PER_M["output"]
    ) / 1_000_000.0


def anthropic_total_input_tokens(usage: dict[str, Any]) -> int:
    return (
        int(usage.get("input_tokens", 0) or 0)
        + int(usage.get("cache_creation_input_tokens", 0) or 0)
        + int(usage.get("cache_read_input_tokens", 0) or 0)
    )


def guess_mime(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    return "image/png"


def encode_image_b64(path: str | Path) -> tuple[str, str]:
    raw = Path(path).read_bytes()
    return base64.b64encode(raw).decode("ascii"), guess_mime(path)


def crop_viewport_bytes(path: str | Path, width: int = 1280, height: int = 1024) -> tuple[bytes, int, int]:
    """Crop a full-page web screenshot to a standard desktop browser viewport (<=1568px)."""
    with Image.open(path) as im:
        w, h = im.size
        crop_w = min(w, width)
        crop_h = min(h, height)
        cropped = im.crop((0, 0, crop_w, crop_h))
        if cropped.mode not in ("RGB", "L"):
            cropped = cropped.convert("RGB")
        buf = io.BytesIO()
        cropped.save(buf, format="JPEG", quality=90, optimize=True)
        return buf.getvalue(), crop_w, crop_h


def legacy_compress_image_b64(b64_data: str, max_edge: int = 768, quality: int = 65) -> tuple[str, str]:
    """Simulate legacy Headroom OSS history-mutating image compression on older turns."""
    raw = base64.b64decode(b64_data)
    with Image.open(io.BytesIO(raw)) as im:
        w, h = im.size
        longest = max(w, h)
        if longest > max_edge:
            scale = max_edge / float(longest)
            im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"


def call_anthropic(
    client: httpx.Client,
    api_key: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    t0 = time.perf_counter()
    resp = None
    for attempt in range(3):
        t0 = time.perf_counter()
        try:
            resp = client.post("https://api.anthropic.com/v1/messages", headers=headers, content=body_bytes, timeout=120)
            if resp.status_code < 500 or attempt == 2:
                break
        except httpx.TransportError:
            if attempt == 2:
                raise
        time.sleep(2 * (attempt + 1))
    assert resp is not None
    latency_ms = (time.perf_counter() - t0) * 1000.0
    if resp.status_code != 200:
        return {
            "ok": False,
            "status_code": resp.status_code,
            "error": resp.text[:400],
            "payload_bytes": len(body_bytes),
            "latency_ms": round(latency_ms, 1),
        }
    data = resp.json()
    text_parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
    usage = data.get("usage", {})
    return {
        "ok": True,
        "status_code": 200,
        "text": "\n".join(text_parts).strip(),
        "stop_reason": data.get("stop_reason"),
        "usage": usage,
        "input_tokens_billed": anthropic_total_input_tokens(usage),
        "output_tokens": int(usage.get("output_tokens", 0) or 0),
        "cost_usd": round(anthropic_cost_usd(usage), 6),
        "payload_bytes": len(body_bytes),
        "latency_ms": round(latency_ms, 1),
    }


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def parse_xy_px(text: str) -> tuple[float, float] | None:
    """Parse a finite, non-negative pixel point ``{"x": .., "y": ..}`` from model text."""
    for m in re.finditer(r"\{[^{}]*\}", text, re.DOTALL):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "x" in obj and "y" in obj:
            try:
                x, y = float(obj["x"]), float(obj["y"])
            except (TypeError, ValueError):
                continue
            if math.isfinite(x) and math.isfinite(y) and x >= 0 and y >= 0:
                return x, y
    return None


def score_grounding(
    text: str,
    bbox: list[int],
    orig_size: tuple[int, int],
    processed_size: tuple[int, int],
) -> dict[str, Any]:
    """Map a click point from the processed image back to the original and test the bbox."""
    xy = parse_xy_px(text)
    if xy is None:
        return {"parsed": False, "hit": False, "pred_orig_px": None}
    pw, ph = processed_size
    ow, oh = orig_size
    x = min(xy[0], pw) * ow / pw
    y = min(xy[1], ph) * oh / ph
    x1, y1, x2, y2 = bbox
    hit = x1 <= x <= x2 and y1 <= y <= y2
    return {"parsed": True, "hit": hit, "pred_orig_px": [round(x, 1), round(y, 1)]}


def wilson_ci(hits: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = hits / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half) * 100, 1), round(min(1.0, centre + half) * 100, 1)]


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return round(min(1.0, 2 * tail), 4)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _norm_docvqa(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[\s]+", " ", s)
    s = s.strip(".,;:!?\"'`")
    return s


def score_docvqa(pred: str, answers: list[str]) -> dict[str, Any]:
    p = _norm_docvqa(pred)
    p_num = p.lstrip("$").rstrip("%").replace(",", "").strip()
    best_anls = 0.0
    exact = False
    for ans in answers:
        a = _norm_docvqa(ans)
        a_num = a.lstrip("$").rstrip("%").replace(",", "").strip()
        if p == a or (p_num and p_num == a_num):
            exact = True
            best_anls = 1.0
            break
        max_len = max(len(p), len(a), 1)
        sim = 1.0 - (_levenshtein(p, a) / max_len)
        anls = sim if sim >= 0.5 else 0.0
        if anls > best_anls:
            best_anls = anls
    return {"exact_match": exact, "anls": round(best_anls, 4)}


def parse_mc_letter(text: str) -> str:
    m = re.search(r"\b([ABCD])\b", text.strip().upper())
    return m.group(1) if m else ""


# ---------------------------------------------------------------------------
# Workloads A and B: one image per request, paired arms
# ---------------------------------------------------------------------------

def _image_dims_b64(b64: str) -> tuple[int, int]:
    with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
        return im.size


def _single_image_request(b64: str, mime: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    return {
        "model": ANTHROPIC_MODEL,
        "max_tokens": max_tokens,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}},
                {"type": "text", "text": prompt},
            ],
        }],
    }


def _run_single_image_arms(
    client: httpx.Client,
    api_key: str,
    spend: Spend,
    manifest: list[dict[str, Any]],
    *,
    label: str,
    prompt_for: Any,
    score_for: Any,
    hit_key: str,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """Send each item once per arm and score it; arms see identical prompts.

    Items run concurrently (``CONCURRENCY`` threads); arms of one item run in order.
    """
    model_target = image_target("anthropic", ANTHROPIC_MODEL)
    done = 0
    done_lock = threading.Lock()

    def run_item(item: dict[str, Any]) -> dict[str, Any]:
        nonlocal done
        b64, mime = encode_image_b64(item["image_path"])
        orig_size = (item["width"], item["height"])
        req_raw = _single_image_request(b64, mime, prompt_for(item), max_tokens)
        row: dict[str, Any] = {"id": item["id"], "resolution": f"{orig_size[0]}x{orig_size[1]}", "arms": {}}
        for arm, max_edge in SINGLE_IMAGE_ARMS.items():
            if arm == "raw":
                req, rep = req_raw, None
            else:
                req, rep = optimize_request_images(req_raw, "anthropic", max_edge=max_edge)
            sent_b64 = req["messages"][0]["content"][0]["source"]["data"]
            sent_size = orig_size if sent_b64 is b64 else _image_dims_b64(sent_b64)
            processed = fit_size(sent_size[0], sent_size[1], model_target)
            spend.check()
            res = call_anthropic(client, api_key, req)
            if res["ok"]:
                spend.add(res["cost_usd"])
            score = score_for(res.get("text", ""), item, orig_size, processed) if res["ok"] else None
            res.pop("usage", None)
            row["arms"][arm] = {
                **res,
                "sent_size": list(sent_size),
                "processed_size": list(processed),
                "resized": rep.oversized_resized if rep else 0,
                "score": score,
            }
        marks = " ".join(
            f"{arm}={'ERR' if not r['ok'] else int(bool(r['score'][hit_key]))}" for arm, r in row["arms"].items()
        )
        with done_lock:
            done += 1
            print(f"  [{label} {done:03d}/{len(manifest)}] {row['resolution']} {marks} spend=${spend.total_usd:.2f}", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        return list(pool.map(run_item, manifest))


def _summarize_arms(rows: list[dict[str, Any]], hit_key: str) -> dict[str, Any]:
    n = len(rows)
    summary: dict[str, Any] = {"n": n, "arms": {}, "vs_raw": {}}
    for arm in SINGLE_IMAGE_ARMS:
        cells = [r["arms"][arm] for r in rows]
        ok = [c for c in cells if c["ok"]]
        hits = sum(1 for c in ok if c["score"][hit_key])
        summary["arms"][arm] = {
            "requests_ok": len(ok),
            "requests_failed": n - len(ok),
            "images_resized": sum(c["resized"] for c in cells),
            "hits": hits,
            "accuracy_pct_all": round(hits / max(n, 1) * 100, 1),
            "accuracy_ci95_all": wilson_ci(hits, n),
            "input_tokens_ok": sum(c["input_tokens_billed"] for c in ok),
            "output_tokens_ok": sum(c["output_tokens"] for c in ok),
            "payload_bytes_all": sum(c["payload_bytes"] for c in cells),
            "avg_latency_ms_ok": round(sum(c["latency_ms"] for c in ok) / max(len(ok), 1), 1),
            "cost_usd_ok": round(sum(c["cost_usd"] for c in ok), 4),
        }
    raw = summary["arms"]["raw"]
    for arm in SINGLE_IMAGE_ARMS:
        if arm == "raw":
            continue
        both = [r for r in rows if r["arms"]["raw"]["ok"] and r["arms"][arm]["ok"]]
        b = sum(1 for r in both if r["arms"]["raw"]["score"][hit_key] and not r["arms"][arm]["score"][hit_key])
        c = sum(1 for r in both if not r["arms"]["raw"]["score"][hit_key] and r["arms"][arm]["score"][hit_key])
        raw_tok = sum(r["arms"]["raw"]["input_tokens_billed"] for r in both)
        arm_tok = sum(r["arms"][arm]["input_tokens_billed"] for r in both)
        summary["vs_raw"][arm] = {
            "paired_n": len(both),
            "raw_hits_paired": sum(1 for r in both if r["arms"]["raw"]["score"][hit_key]),
            "arm_hits_paired": sum(1 for r in both if r["arms"][arm]["score"][hit_key]),
            "raw_only_hits": b,
            "arm_only_hits": c,
            "mcnemar_exact_p": mcnemar_exact_p(b, c),
            "input_token_reduction_pct_paired": round((1 - arm_tok / max(raw_tok, 1)) * 100, 1),
            "payload_reduction_pct_all": round(
                (1 - summary["arms"][arm]["payload_bytes_all"] / max(raw["payload_bytes_all"], 1)) * 100, 1
            ),
            "raw_failed_arm_ok": sum(1 for r in rows if not r["arms"]["raw"]["ok"] and r["arms"][arm]["ok"]),
        }
    return summary


def run_workload_a(client: httpx.Client, api_key: str, spend: Spend) -> dict[str, Any]:
    manifest = json.loads((DATA_DIR / "screenspot_pro" / "manifest.json").read_text())

    def prompt_for(item: dict[str, Any]) -> str:
        return (
            f"Find the UI element for this instruction: \"{item['instruction']}\".\n"
            "Reply with ONLY a JSON object {\"x\": <int>, \"y\": <int>} giving the absolute pixel "
            "coordinates of the element's center in the image as you see it (origin top-left)."
        )

    def score_for(text: str, item: dict[str, Any], orig: tuple[int, int], processed: tuple[int, int]) -> dict[str, Any]:
        return score_grounding(text, item["bbox"], orig, processed)

    print(f"\n=== Workload A: ScreenSpot-Pro grounding ({len(manifest)} samples) ===", flush=True)
    rows = _run_single_image_arms(
        client, api_key, spend, manifest,
        label="A", prompt_for=prompt_for, score_for=score_for, hit_key="hit", max_tokens=2048,
    )
    return {
        "dataset_id": "likaixin/ScreenSpot-Pro",
        "license": "MIT",
        "sampling": "bench/prepare_data.py prepare_screenspot_pro(n, seed=0): seeded, round-robin over 26 apps",
        "scoring": "click point (pixels of the image the model processed, per Anthropic's resize rule) "
                   "mapped to original resolution; hit if inside ground-truth bbox; failed request = miss",
        "summary": _summarize_arms(rows, "hit"),
        "samples": rows,
    }


def run_workload_b(client: httpx.Client, api_key: str, spend: Spend) -> dict[str, Any]:
    manifest = json.loads((DATA_DIR / "docvqa" / "manifest.json").read_text())

    def prompt_for(item: dict[str, Any]) -> str:
        return (
            "Answer the question based strictly on the document image. "
            "Return ONLY the exact short answer (no explanation, no extra words).\n"
            f"Question: {item['question']}"
        )

    def score_for(text: str, item: dict[str, Any], orig: tuple[int, int], processed: tuple[int, int]) -> dict[str, Any]:
        return score_docvqa(text, item["answers"])

    print(f"\n=== Workload B: DocVQA ({len(manifest)} samples) ===", flush=True)
    rows = _run_single_image_arms(
        client, api_key, spend, manifest,
        label="B", prompt_for=prompt_for, score_for=score_for, hit_key="exact_match", max_tokens=2048,
    )
    return {
        "dataset_id": "nielsr/docvqa_1200_examples",
        "license": "DocVQA (UCSF Industry Documents Library) research benchmark",
        "summary": _summarize_arms(rows, "exact_match"),
        "samples": rows,
    }


# ---------------------------------------------------------------------------
# Workload C: Multi-Turn Agent Session (3-arm Anthropic Prefix-Cache Benchmark)
# ---------------------------------------------------------------------------

def _strip_cache_control(messages: list[dict[str, Any]]) -> None:
    """Remove cache_control from message content blocks so we place <=3 clean breakpoints."""
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for blk in content:
                if isinstance(blk, dict) and "cache_control" in blk:
                    del blk["cache_control"]


def _apply_turn_cache_breakpoints(messages: list[dict[str, Any]]) -> None:
    """Keep cache_control on the previous user turn (if any) and the final user turn.

    Anthropic allows up to 4 cache_control blocks total. Using 1 on system + 1 on the
    previous user turn + 1 on the current user turn (= 3 max) guarantees prefix cache
    hits on turns 2..N whenever turns[0..target-1] are NOT mutated.
    """
    _strip_cache_control(messages)
    user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    targets = user_indices[-2:] if len(user_indices) >= 2 else user_indices
    for idx in targets:
        content = messages[idx].get("content")
        if isinstance(content, list) and content:
            content[-1]["cache_control"] = {"type": "ephemeral"}


def run_workload_c(client: httpx.Client, api_key: str, spend: Spend) -> dict[str, Any]:
    manifest = json.loads((DATA_DIR / "mind2web" / "manifest.json").read_text())
    run_nonce = f"run_{int(time.time())}"

    # Pool of real Mind2Web actions for multiple-choice distractors
    all_actions = [
        t["target_action_reprs"]
        for s in manifest
        for t in s["turns"]
        if t.get("target_action_reprs")
    ]

    # Build 5-turn sessions:
    # - session_0 & session_1 (tiktok.music): standard 1280x1024 desktop browser viewport
    #   (<=1568px, demonstrating exact-duplicate omission + prefix-cache preservation)
    # - session_2 (nba): full-page stitched screenshots (1280x4977..5207, >1568px,
    #   demonstrating oversized downscaling + prefix-cache preservation)
    # Turn 4 in each session is a realistic unchanged-screen verification turn.
    rng = random.Random(42)
    sessions_prepared = []
    for s_idx, sess in enumerate(manifest):
        mode = "viewport_1280x1024" if s_idx < 2 else "fullpage_oversized"
        turns_spec = []
        last_b64 = ""
        last_mime = "image/jpeg"
        last_correct_letter = "A"
        for t_idx, t in enumerate(sess["turns"]):
            if mode == "viewport_1280x1024":
                img_bytes, w, h = crop_viewport_bytes(t["image_path"], 1280, 1024)
                b64 = base64.b64encode(img_bytes).decode("ascii")
                mime = "image/jpeg"
            else:
                b64, mime = encode_image_b64(t["image_path"])
                w, h = t["width"], t["height"]

            correct_act = t["target_action_reprs"]
            distractors = [a for a in all_actions if a != correct_act]
            rng.shuffle(distractors)
            options = [correct_act] + distractors[:3]
            rng.shuffle(options)
            letters = ["A", "B", "C", "D"]
            correct_letter = letters[options.index(correct_act)]
            opts_text = "\n".join(f"{L}. {opt}" for L, opt in zip(letters, options))

            turns_spec.append({
                "turn_index": t_idx,
                "is_verify_duplicate_turn": False,
                "resolution": f"{w}x{h}",
                "b64": b64,
                "mime": mime,
                "prompt": (
                    f"Task: {sess['confirmed_task']}\n"
                    f"Step {t_idx + 1}: Based on the current webpage screenshot, which candidate action "
                    f"should be executed next?\n{opts_text}\n"
                    "Reply with ONLY the single letter (A, B, C, or D)."
                ),
                "expected_letter": correct_letter,
            })
            last_b64 = b64
            last_mime = mime
            last_correct_letter = correct_letter

        # Turn 4: realistic unchanged-screen verification turn (re-attaches Turn 3's exact screenshot)
        turns_spec.append({
            "turn_index": 4,
            "is_verify_duplicate_turn": True,
            "resolution": turns_spec[-1]["resolution"],
            "b64": last_b64,
            "mime": last_mime,
            "prompt": (
                "The page screenshot is unchanged after observation. Confirm the target action letter "
                "from the previous step before committing. Reply with ONLY the single letter (A, B, C, or D)."
            ),
            "expected_letter": last_correct_letter,
        })

        sessions_prepared.append({
            "session_id": sess["session_id"],
            "annotation_id": sess["annotation_id"],
            "website": sess["website"],
            "confirmed_task": sess["confirmed_task"],
            "screenshot_mode": mode,
            "turns": turns_spec,
        })

    arms = ("raw", "legacy_headroom", "headroom_media", "headroom_media_max1568")
    arm_results: dict[str, Any] = {}

    for arm in arms:
        print(f"\n=== Workload C (Mind2Web 5-turn sessions) — Arm: {arm} ===", flush=True)
        sess_logs = []
        for sess in sessions_prepared:
            # Unique per-arm+session system prompt (~1,250 tokens) so each arm starts from a cold cache
            # and strictly measures prefix-cache behavior within its own session.
            sys_text = (
                f"[BenchSession={sess['session_id']} Arm={arm} Run={run_nonce}]\n"
                "You are an autonomous web navigation agent operating on real webpage screenshots. "
                "Follow these operating rules strictly:\n"
                + (
                    "1. Carefully inspect the visible DOM layout, navigation bars, filters, buttons, "
                    "search boxes, and links in the screenshot before selecting an action.\n"
                    "2. Match the user's confirmed task goal against the candidate UI actions provided.\n"
                    "3. Maintain full continuity across multi-turn steps and verify unchanged screens accurately.\n"
                    "4. Respond concisely with ONLY the requested single action letter (A, B, C, or D).\n"
                ) * 18
            )
            system_blocks = [{"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral"}}]

            messages: list[dict[str, Any]] = []
            turn_logs = []

            for t in sess["turns"]:
                user_turn = {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": t["mime"],
                                "data": t["b64"],
                            },
                        },
                        {"type": "text", "text": t["prompt"]},
                    ],
                }
                messages.append(user_turn)

                if arm == "raw":
                    payload = {
                        "model": ANTHROPIC_MODEL,
                        "max_tokens": 256,
                        "system": system_blocks,
                        "messages": copy.deepcopy(messages),
                    }
                    _apply_turn_cache_breakpoints(payload["messages"])
                    opt_report = None
                    sent_messages = payload["messages"]

                elif arm == "legacy_headroom":
                    # Legacy Headroom OSS style: mutates earlier user turns in history by
                    # re-compressing older screenshots (each turn degrades earlier images
                    # by an age-dependent quality/size step, simulating rolling history compression
                    # that breaks Anthropic's byte-identical prefix cache!).
                    mutated = copy.deepcopy(messages)
                    user_idxs = [i for i, m in enumerate(mutated) if m.get("role") == "user"]
                    # Mutate all earlier user turns before the current final turn
                    for rank, u_idx in enumerate(user_idxs[:-1]):
                        age = len(user_idxs) - 1 - rank
                        target_edge = max(512, 1024 - 128 * age)
                        target_q = max(45, 75 - 10 * age)
                        for blk in mutated[u_idx]["content"]:
                            if isinstance(blk, dict) and blk.get("type") == "image":
                                src = blk["source"]
                                new_b64, new_mime = legacy_compress_image_b64(
                                    src["data"], max_edge=target_edge, quality=target_q
                                )
                                src["data"] = new_b64
                                src["media_type"] = new_mime
                    _apply_turn_cache_breakpoints(mutated)
                    payload = {
                        "model": ANTHROPIC_MODEL,
                        "max_tokens": 256,
                        "system": system_blocks,
                        "messages": mutated,
                    }
                    opt_report = None
                    sent_messages = payload["messages"]

                else:  # headroom_media / headroom_media_max1568
                    # Prefix-monotonic deterministic optimization: even when the client
                    # replays the raw unmodified transcript on every turn, Turn k's prefix
                    # is bit-for-bit identical to Turn k-1's cached prefix!
                    req_in = {
                        "model": ANTHROPIC_MODEL,
                        "max_tokens": 256,
                        "system": system_blocks,
                        "messages": copy.deepcopy(messages),
                    }
                    _apply_turn_cache_breakpoints(req_in["messages"])
                    max_edge = 1568 if arm == "headroom_media_max1568" else None
                    payload, rep = optimize_request_images(req_in, "anthropic", max_edge=max_edge)
                    opt_report = rep.__dict__ if rep else None
                    sent_messages = payload["messages"]

                spend.check()
                res = call_anthropic(client, api_key, payload)
                if res["ok"]:
                    spend.add(res["cost_usd"])
                pred_letter = parse_mc_letter(res.get("text", "")) if res["ok"] else ""
                correct = (pred_letter == t["expected_letter"]) if res["ok"] else False

                # Append non-empty assistant reply to conversation history
                asst_text = (res.get("text") or "").strip() if res["ok"] else "A"
                if not asst_text:
                    asst_text = "A"
                messages.append({"role": "assistant", "content": [{"type": "text", "text": asst_text}]})

                usage = res.get("usage", {})
                turn_log = {
                    "turn_index": t["turn_index"],
                    "is_verify_duplicate_turn": t["is_verify_duplicate_turn"],
                    "resolution": t["resolution"],
                    "expected_letter": t["expected_letter"],
                    "predicted_letter": pred_letter,
                    "correct": correct,
                    "opt_report": opt_report,
                    "payload_bytes": res["payload_bytes"],
                    "latency_ms": res["latency_ms"],
                    "input_tokens": int(usage.get("input_tokens", 0) or 0),
                    "cache_creation_input_tokens": int(usage.get("cache_creation_input_tokens", 0) or 0),
                    "cache_read_input_tokens": int(usage.get("cache_read_input_tokens", 0) or 0),
                    "output_tokens": int(usage.get("output_tokens", 0) or 0),
                    "cost_usd": res.get("cost_usd", 0.0),
                    "ok": res["ok"],
                }
                turn_logs.append(turn_log)
                print(
                    f"  {sess['session_id']} ({sess['screenshot_mode']}) T{t['turn_index']} | "
                    f"bytes={turn_log['payload_bytes']//1024}KB | "
                    f"in={turn_log['input_tokens']} cw={turn_log['cache_creation_input_tokens']} "
                    f"cr={turn_log['cache_read_input_tokens']} | "
                    f"${turn_log['cost_usd']:.5f} | lat={turn_log['latency_ms']:.0f}ms | "
                    f"acc={pred_letter}/{t['expected_letter']} "
                    f"{'(DUP_OMITTED)' if opt_report and opt_report['exact_duplicates_removed'] > 0 else ''}",
                    flush=True,
                )

            sess_logs.append({
                "session_id": sess["session_id"],
                "website": sess["website"],
                "screenshot_mode": sess["screenshot_mode"],
                "turns": turn_logs,
            })

        all_turns = [tl for sl in sess_logs for tl in sl["turns"]]
        tot_inp = sum(t["input_tokens"] for t in all_turns)
        tot_cw = sum(t["cache_creation_input_tokens"] for t in all_turns)
        tot_cr = sum(t["cache_read_input_tokens"] for t in all_turns)
        tot_out = sum(t["output_tokens"] for t in all_turns)
        tot_cost = sum(t["cost_usd"] for t in all_turns)
        tot_bytes = sum(t["payload_bytes"] for t in all_turns)
        avg_lat = sum(t["latency_ms"] for t in all_turns) / max(len(all_turns), 1)
        acc = sum(1 for t in all_turns if t["correct"]) / max(len(all_turns), 1) * 100.0
        # Cache hit rate across turns 1..4 (turns after Turn 0 cold start)
        warm_turns = [t for t in all_turns if t["turn_index"] > 0]
        warm_cr = sum(t["cache_read_input_tokens"] for t in warm_turns)
        warm_total_in = sum(
            t["input_tokens"] + t["cache_creation_input_tokens"] + t["cache_read_input_tokens"]
            for t in warm_turns
        )
        cache_hit_ratio = (warm_cr / max(warm_total_in, 1)) * 100.0

        arm_results[arm] = {
            "summary": {
                "total_turns": len(all_turns),
                "total_input_tokens_uncached": tot_inp,
                "total_cache_creation_input_tokens": tot_cw,
                "total_cache_read_input_tokens": tot_cr,
                "total_output_tokens": tot_out,
                "total_billed_input_tokens": tot_inp + tot_cw + tot_cr,
                "warm_turn_cache_read_pct": round(cache_hit_ratio, 1),
                "total_cost_usd": round(tot_cost, 6),
                "total_payload_bytes": tot_bytes,
                "avg_latency_ms": round(avg_lat, 1),
                "task_accuracy_pct": round(acc, 1),
                "duplicates_omitted": sum(
                    (t["opt_report"]["exact_duplicates_removed"] if t["opt_report"] else 0)
                    for t in all_turns
                ),
                "oversized_resized": sum(
                    (t["opt_report"]["oversized_resized"] if t["opt_report"] else 0)
                    for t in all_turns
                ),
            },
            "sessions": sess_logs,
        }

    # Compute relative savings vs Raw and vs Legacy Headroom

    def _vs(arm_s: dict[str, Any], base_s: dict[str, Any]) -> dict[str, Any]:
        return {
            "cost_savings_pct": round((1 - arm_s["total_cost_usd"] / max(base_s["total_cost_usd"], 1e-9)) * 100, 1),
            "payload_reduction_pct": round((1 - arm_s["total_payload_bytes"] / max(base_s["total_payload_bytes"], 1)) * 100, 1),
            "billed_input_token_reduction_pct": round(
                (1 - arm_s["total_billed_input_tokens"] / max(base_s["total_billed_input_tokens"], 1)) * 100, 1
            ),
            "cache_write_reduction_pct": round(
                (1 - arm_s["total_cache_creation_input_tokens"] / max(base_s["total_cache_creation_input_tokens"], 1)) * 100, 1
            ),
            "latency_reduction_pct": round((1 - arm_s["avg_latency_ms"] / max(base_s["avg_latency_ms"], 1)) * 100, 1),
        }

    sums = {arm: arm_results[arm]["summary"] for arm in arms}
    comparisons = {
        "headroom_media_vs_raw": _vs(sums["headroom_media"], sums["raw"]),
        "headroom_media_max1568_vs_raw": _vs(sums["headroom_media_max1568"], sums["raw"]),
        "legacy_headroom_vs_raw": _vs(sums["legacy_headroom"], sums["raw"]),
    }

    return {
        "dataset_id": "osunlp/Multimodal-Mind2Web",
        "license": "OpenRAIL",
        "model": ANTHROPIC_MODEL,
        "pricing_usd_per_1m_tokens": ANTHROPIC_PRICING_PER_M,
        "num_sessions": len(sessions_prepared),
        "turns_per_session": 5,
        "arms": arm_results,
        "comparisons": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Live headroom-media benchmark (Anthropic).")
    parser.add_argument("--workloads", default="a,b,c", help="Comma list of a,b,c.")
    parser.add_argument("--budget-usd", type=float, default=8.0, help="Abort when live spend passes this.")
    args = parser.parse_args()
    api_key = require_key("ANTHROPIC_API_KEY")
    spend = Spend(args.budget_usd)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    runners = {
        "a": ("screenspot-pro-grounding", run_workload_a),
        "b": ("docvqa", run_workload_b),
        "c": ("mind2web-multiturn", run_workload_c),
    }
    with httpx.Client() as client:
        for key in args.workloads.split(","):
            name, runner = runners[key.strip()]
            spent_before = spend.total_usd
            result = runner(client, api_key, spend)
            out = {
                "benchmark": f"headroom-media/{name}",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "headroom_media_version": __version__,
                "transform_version": TRANSFORM_VERSION,
                "model": ANTHROPIC_MODEL,
                "pricing_usd_per_1m_tokens": ANTHROPIC_PRICING_PER_M,
                "live_spend_usd": round(spend.total_usd - spent_before, 4),
                **result,
            }
            path = RESULTS_DIR / f"{name}.json"
            path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(f"Saved {path} (spend so far ${spend.total_usd:.2f})", flush=True)


if __name__ == "__main__":
    main()
