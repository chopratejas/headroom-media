#!/usr/bin/env python3
"""Real, live, zero-mock public benchmark suite for headroom-media.

Evaluates headroom-media (prefix-cache-preserving OSS image optimizer) against
live Anthropic (claude-sonnet-5-5) and OpenAI (gpt-5.6-sol) APIs across three
public Hugging Face datasets:

  - Workload A: likaixin/ScreenSpot-Pro (MIT) — 12 high-res 2.5K–5K UI/IDE screenshots
  - Workload B: nielsr/docvqa_1200_examples (DocVQA / UCSF Industry Docs) — 12 >2048px documents
  - Workload C: osunlp/Multimodal-Mind2Web (OpenRAIL) — 3 real multi-turn web agent sessions
                running a 3-arm live comparison on Anthropic with prompt caching:
                  1. Raw (no Headroom, prompt caching enabled)
                  2. Legacy Headroom OSS style (mutates earlier turns, breaking prefix cache)
                  3. headroom-media (prefix-cache-preserving final-turn opt + duplicate omission)

Reads API keys ONLY from ~/env.txt (never prints or logs keys).
"""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from headroom_media import optimize_request_images

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "bench" / "data"
RESULTS_PATH = ROOT_DIR / "bench" / "results" / "public-media-benchmark.json"

ANTHROPIC_MODEL = "claude-sonnet-5-5"
OPENAI_MODEL = "gpt-5.6-sol"

# Anthropic Claude Sonnet published pricing (USD per 1M tokens)
# Standard input: $3.00, 5m cache write (1.25x): $3.75, cache read (0.10x): $0.30, output: $15.00
ANTHROPIC_PRICING_PER_M = {
    "input": 3.00,
    "cache_write": 3.75,
    "cache_read": 0.30,
    "output": 15.00,
}


def load_env_keys() -> dict[str, str]:
    """Load key=value pairs from ~/env.txt without ever echoing values."""
    env: dict[str, str] = {}
    env_file = Path.home() / "env.txt"
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        env[key.strip()] = val.strip().strip('"').strip("'")
    return env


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
        "content": data.get("content", []),
        "usage": usage,
        "input_tokens_billed": anthropic_total_input_tokens(usage),
        "output_tokens": int(usage.get("output_tokens", 0) or 0),
        "cost_usd": round(anthropic_cost_usd(usage), 6),
        "payload_bytes": len(body_bytes),
        "latency_ms": round(latency_ms, 1),
    }


def call_openai(
    client: httpx.Client,
    api_key: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "content-type": "application/json",
    }
    resp = None
    for attempt in range(3):
        t0 = time.perf_counter()
        try:
            resp = client.post("https://api.openai.com/v1/chat/completions", headers=headers, content=body_bytes, timeout=120)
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
    text = (data["choices"][0]["message"].get("content") or "").strip()
    usage = data.get("usage", {})
    return {
        "ok": True,
        "status_code": 200,
        "text": text,
        "usage": usage,
        "input_tokens_billed": int(usage.get("prompt_tokens", 0) or 0),
        "output_tokens": int(usage.get("completion_tokens", 0) or 0),
        "payload_bytes": len(body_bytes),
        "latency_ms": round(latency_ms, 1),
    }


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def parse_xy_norm(text: str) -> tuple[float, float] | None:
    """Parse finite normalized (x, y) in [0, 1000] from JSON in model text."""
    for m in re.finditer(r"\{[^{}]*\}", text, re.DOTALL):
        try:
            obj = json.loads(m.group(0))
            if "x" in obj and "y" in obj:
                x = float(obj["x"])
                y = float(obj["y"])
                if math.isfinite(x) and math.isfinite(y) and 0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0:
                    return x, y
        except Exception:
            continue
    # Fallback keyed x/y only when finite and within [0, 1000]
    mx = re.search(r'"?x"?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)', text)
    my = re.search(r'"?y"?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)', text)
    if mx and my:
        x = float(mx.group(1))
        y = float(my.group(1))
        if math.isfinite(x) and math.isfinite(y) and 0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0:
            return x, y
    return None


def score_screenspot(text: str, bbox: list[int], width: int, height: int) -> dict[str, Any]:
    xy = parse_xy_norm(text)
    if xy is None:
        return {"parsed": False, "strict_hit": False, "relaxed_hit": False, "pred_px": None}
    nx, ny = xy
    px = (nx / 1000.0) * width
    py = (ny / 1000.0) * height
    x1, y1, x2, y2 = bbox
    strict = (x1 <= px <= x2) and (y1 <= py <= y2)
    # Distance to bbox edge
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    dist = math.hypot(dx, dy)
    diag = math.hypot(width, height)
    relaxed = strict or (dist <= 0.03 * diag)
    return {
        "parsed": True,
        "strict_hit": strict,
        "relaxed_hit": relaxed,
        "pred_px": [round(px, 1), round(py, 1)],
        "dist_pct_diag": round((dist / diag) * 100.0, 2),
    }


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
# Workload A: ScreenSpot-Pro (Anthropic + OpenAI)
# ---------------------------------------------------------------------------

def run_workload_a(client: httpx.Client, env: dict[str, str]) -> dict[str, Any]:
    manifest = json.loads((DATA_DIR / "screenspot_pro" / "manifest.json").read_text())
    results: dict[str, Any] = {
        "dataset_id": "likaixin/ScreenSpot-Pro",
        "license": "MIT",
        "num_samples": len(manifest),
        "providers": {},
    }

    for provider in ("anthropic", "openai"):
        print(f"\n=== Workload A (ScreenSpot-Pro) — {provider} ({len(manifest)} samples) ===", flush=True)
        rows = []
        for idx, item in enumerate(manifest):
            b64, mime = encode_image_b64(item["image_path"])
            prompt = (
                f"Locate the exact UI element for this instruction: \"{item['instruction']}\".\n"
                "Return ONLY a JSON object with normalized integer coordinates from 0 to 1000 "
                "(0,0 is top-left; 1000,1000 is bottom-right): {\"x\": <int>, \"y\": <int>}."
            )
            if provider == "anthropic":
                req_raw = {
                    "model": ANTHROPIC_MODEL,
                    "max_tokens": 64,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}},
                            {"type": "text", "text": prompt},
                        ],
                    }],
                }
                req_opt, rep = optimize_request_images(req_raw, "anthropic")
                res_raw = call_anthropic(client, env["ANTHROPIC_API_KEY"], req_raw)
                res_opt = call_anthropic(client, env["ANTHROPIC_API_KEY"], req_opt)
            else:
                req_raw = {
                    "model": OPENAI_MODEL,
                    "reasoning_effort": "none",
                    "max_completion_tokens": 64,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"}},
                            {"type": "text", "text": prompt},
                        ],
                    }],
                }
                req_opt, rep = optimize_request_images(req_raw, "openai")
                res_raw = call_openai(client, env["OPENAI_API_KEY"], req_raw)
                res_opt = call_openai(client, env["OPENAI_API_KEY"], req_opt)

            sc_raw = score_screenspot(res_raw.get("text", ""), item["bbox"], item["width"], item["height"]) if res_raw["ok"] else None
            sc_opt = score_screenspot(res_opt.get("text", ""), item["bbox"], item["width"], item["height"]) if res_opt["ok"] else None

            row = {
                "id": item["id"],
                "app": item["app"],
                "resolution": f"{item['width']}x{item['height']}",
                "raw_file_bytes": item["bytes"],
                "opt_report": rep.__dict__ if rep else None,
                "raw": {**res_raw, "score": sc_raw},
                "headroom_media": {**res_opt, "score": sc_opt},
            }
            rows.append(row)
            r_tok = res_raw.get("input_tokens_billed", "ERR")
            o_tok = res_opt.get("input_tokens_billed", "ERR")
            r_hit = sc_raw["strict_hit"] if sc_raw else "ERR"
            o_hit = sc_opt["strict_hit"] if sc_opt else "ERR"
            print(
                f"  [{idx+1:02d}/{len(manifest)}] {item['app']} {item['width']}x{item['height']} | "
                f"bytes {res_raw['payload_bytes']//1024}KB->{res_opt['payload_bytes']//1024}KB | "
                f"tok {r_tok}->{o_tok} | lat {res_raw['latency_ms']:.0f}->{res_opt['latency_ms']:.0f}ms | "
                f"hit {r_hit}->{o_hit}",
                flush=True,
            )

        # Aggregate summary
        paired = [r for r in rows if r["raw"]["ok"] and r["headroom_media"]["ok"]]
        all_opt_ok = [r for r in rows if r["headroom_media"]["ok"]]
        raw_bytes_sum = sum(r["raw"]["payload_bytes"] for r in rows)
        opt_bytes_sum = sum(r["headroom_media"]["payload_bytes"] for r in rows)
        paired_raw_bytes = sum(r["raw"]["payload_bytes"] for r in paired)
        paired_opt_bytes = sum(r["headroom_media"]["payload_bytes"] for r in paired)
        paired_raw_tok = sum(r["raw"]["input_tokens_billed"] for r in paired)
        paired_opt_tok = sum(r["headroom_media"]["input_tokens_billed"] for r in paired)
        paired_raw_lat = sum(r["raw"]["latency_ms"] for r in paired) / max(len(paired), 1)
        paired_opt_lat = sum(r["headroom_media"]["latency_ms"] for r in paired) / max(len(paired), 1)

        results["providers"][provider] = {
            "model": ANTHROPIC_MODEL if provider == "anthropic" else OPENAI_MODEL,
            "summary": {
                "total_samples": len(rows),
                "raw_succeeded": sum(1 for r in rows if r["raw"]["ok"]),
                "raw_rejected_errors": sum(1 for r in rows if not r["raw"]["ok"]),
                "headroom_media_succeeded": len(all_opt_ok),
                "paired_samples": len(paired),
                "all_samples_raw_payload_bytes": raw_bytes_sum,
                "all_samples_opt_payload_bytes": opt_bytes_sum,
                "all_samples_payload_reduction_pct": round((1 - opt_bytes_sum / max(raw_bytes_sum, 1)) * 100, 1),
                "paired_raw_payload_bytes": paired_raw_bytes,
                "paired_opt_payload_bytes": paired_opt_bytes,
                "paired_payload_reduction_pct": round((1 - paired_opt_bytes / max(paired_raw_bytes, 1)) * 100, 1),
                "paired_raw_input_tokens": paired_raw_tok,
                "paired_opt_input_tokens": paired_opt_tok,
                "paired_token_reduction_pct": round((1 - paired_opt_tok / max(paired_raw_tok, 1)) * 100, 1),
                "paired_raw_avg_latency_ms": round(paired_raw_lat, 1),
                "paired_opt_avg_latency_ms": round(paired_opt_lat, 1),
                "paired_latency_reduction_pct": round((1 - paired_opt_lat / max(paired_raw_lat, 1)) * 100, 1),
                "paired_raw_strict_acc": round(sum(1 for r in paired if r["raw"]["score"]["strict_hit"]) / max(len(paired), 1) * 100, 1),
                "paired_opt_strict_acc": round(sum(1 for r in paired if r["headroom_media"]["score"]["strict_hit"]) / max(len(paired), 1) * 100, 1),
                "paired_raw_relaxed_acc": round(sum(1 for r in paired if r["raw"]["score"]["relaxed_hit"]) / max(len(paired), 1) * 100, 1),
                "paired_opt_relaxed_acc": round(sum(1 for r in paired if r["headroom_media"]["score"]["relaxed_hit"]) / max(len(paired), 1) * 100, 1),
                "all_opt_strict_acc": round(sum(1 for r in all_opt_ok if r["headroom_media"]["score"]["strict_hit"]) / max(len(all_opt_ok), 1) * 100, 1),
            },
            "samples": rows,
        }
    return results


# ---------------------------------------------------------------------------
# Workload B: DocVQA (Anthropic + OpenAI)
# ---------------------------------------------------------------------------

def run_workload_b(client: httpx.Client, env: dict[str, str]) -> dict[str, Any]:
    manifest = json.loads((DATA_DIR / "docvqa" / "manifest.json").read_text())
    results: dict[str, Any] = {
        "dataset_id": "nielsr/docvqa_1200_examples",
        "upstream_dataset": "DocVQA (UCSF Industry Documents Library, public research benchmark)",
        "license": "Public Research / UCSF Industry Documents Library",
        "num_samples": len(manifest),
        "providers": {},
    }

    for provider in ("anthropic", "openai"):
        print(f"\n=== Workload B (DocVQA >2048px) — {provider} ({len(manifest)} samples) ===", flush=True)
        rows = []
        for idx, item in enumerate(manifest):
            b64, mime = encode_image_b64(item["image_path"])
            prompt = (
                "Answer the question based strictly on the document image. "
                "Return ONLY the exact short answer (no explanation, no extra words).\n"
                f"Question: {item['question']}"
            )
            if provider == "anthropic":
                req_raw = {
                    "model": ANTHROPIC_MODEL,
                    "max_tokens": 64,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}},
                            {"type": "text", "text": prompt},
                        ],
                    }],
                }
                req_opt, rep = optimize_request_images(req_raw, "anthropic")
                res_raw = call_anthropic(client, env["ANTHROPIC_API_KEY"], req_raw)
                res_opt = call_anthropic(client, env["ANTHROPIC_API_KEY"], req_opt)
            else:
                req_raw = {
                    "model": OPENAI_MODEL,
                    "reasoning_effort": "none",
                    "max_completion_tokens": 64,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"}},
                            {"type": "text", "text": prompt},
                        ],
                    }],
                }
                req_opt, rep = optimize_request_images(req_raw, "openai")
                res_raw = call_openai(client, env["OPENAI_API_KEY"], req_raw)
                res_opt = call_openai(client, env["OPENAI_API_KEY"], req_opt)

            sc_raw = score_docvqa(res_raw.get("text", ""), item["answers"]) if res_raw["ok"] else None
            sc_opt = score_docvqa(res_opt.get("text", ""), item["answers"]) if res_opt["ok"] else None

            row = {
                "id": item["id"],
                "resolution": f"{item['width']}x{item['height']}",
                "question": item["question"],
                "answers": item["answers"],
                "opt_report": rep.__dict__ if rep else None,
                "raw": {**res_raw, "score": sc_raw},
                "headroom_media": {**res_opt, "score": sc_opt},
            }
            rows.append(row)
            print(
                f"  [{idx+1:02d}/{len(manifest)}] {item['id']} {item['width']}x{item['height']} | "
                f"bytes {res_raw['payload_bytes']//1024}KB->{res_opt['payload_bytes']//1024}KB | "
                f"tok {res_raw.get('input_tokens_billed')}->{res_opt.get('input_tokens_billed')} | "
                f"lat {res_raw['latency_ms']:.0f}->{res_opt['latency_ms']:.0f}ms | "
                f"exact {sc_raw['exact_match']}->{sc_opt['exact_match']}",
                flush=True,
            )

        paired = [r for r in rows if r["raw"]["ok"] and r["headroom_media"]["ok"]]
        raw_bytes_sum = sum(r["raw"]["payload_bytes"] for r in paired)
        opt_bytes_sum = sum(r["headroom_media"]["payload_bytes"] for r in paired)
        raw_tok_sum = sum(r["raw"]["input_tokens_billed"] for r in paired)
        opt_tok_sum = sum(r["headroom_media"]["input_tokens_billed"] for r in paired)
        raw_lat = sum(r["raw"]["latency_ms"] for r in paired) / max(len(paired), 1)
        opt_lat = sum(r["headroom_media"]["latency_ms"] for r in paired) / max(len(paired), 1)

        results["providers"][provider] = {
            "model": ANTHROPIC_MODEL if provider == "anthropic" else OPENAI_MODEL,
            "summary": {
                "paired_samples": len(paired),
                "raw_payload_bytes": raw_bytes_sum,
                "opt_payload_bytes": opt_bytes_sum,
                "payload_reduction_pct": round((1 - opt_bytes_sum / max(raw_bytes_sum, 1)) * 100, 1),
                "raw_input_tokens": raw_tok_sum,
                "opt_input_tokens": opt_tok_sum,
                "token_reduction_pct": round((1 - opt_tok_sum / max(raw_tok_sum, 1)) * 100, 1),
                "raw_avg_latency_ms": round(raw_lat, 1),
                "opt_avg_latency_ms": round(opt_lat, 1),
                "latency_reduction_pct": round((1 - opt_lat / max(raw_lat, 1)) * 100, 1),
                "raw_exact_acc": round(sum(1 for r in paired if r["raw"]["score"]["exact_match"]) / max(len(paired), 1) * 100, 1),
                "opt_exact_acc": round(sum(1 for r in paired if r["headroom_media"]["score"]["exact_match"]) / max(len(paired), 1) * 100, 1),
                "raw_mean_anls": round(sum(r["raw"]["score"]["anls"] for r in paired) / max(len(paired), 1), 4),
                "opt_mean_anls": round(sum(r["headroom_media"]["score"]["anls"] for r in paired) / max(len(paired), 1), 4),
            },
            "samples": rows,
        }
    return results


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


def run_workload_c(client: httpx.Client, env: dict[str, str]) -> dict[str, Any]:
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

    arms = ("raw", "legacy_headroom", "headroom_media")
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

                else:  # headroom_media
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
                    payload, rep = optimize_request_images(req_in, "anthropic")
                    opt_report = rep.__dict__ if rep else None
                    sent_messages = payload["messages"]

                res = call_anthropic(client, env["ANTHROPIC_API_KEY"], payload)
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
    raw_s = arm_results["raw"]["summary"]
    leg_s = arm_results["legacy_headroom"]["summary"]
    hm_s = arm_results["headroom_media"]["summary"]

    comparisons = {
        "headroom_media_vs_raw": {
            "cost_savings_pct": round((1 - hm_s["total_cost_usd"] / max(raw_s["total_cost_usd"], 1e-9)) * 100, 1),
            "payload_reduction_pct": round((1 - hm_s["total_payload_bytes"] / max(raw_s["total_payload_bytes"], 1)) * 100, 1),
            "cache_write_reduction_pct": round((1 - hm_s["total_cache_creation_input_tokens"] / max(raw_s["total_cache_creation_input_tokens"], 1)) * 100, 1),
            "latency_reduction_pct": round((1 - hm_s["avg_latency_ms"] / max(raw_s["avg_latency_ms"], 1)) * 100, 1),
        },
        "headroom_media_vs_legacy_headroom": {
            "cost_savings_pct": round((1 - hm_s["total_cost_usd"] / max(leg_s["total_cost_usd"], 1e-9)) * 100, 1),
            "cache_write_reduction_pct": round((1 - hm_s["total_cache_creation_input_tokens"] / max(leg_s["total_cache_creation_input_tokens"], 1)) * 100, 1),
            "cache_read_tokens_gained": hm_s["total_cache_read_input_tokens"] - leg_s["total_cache_read_input_tokens"],
            "latency_reduction_pct": round((1 - hm_s["avg_latency_ms"] / max(leg_s["avg_latency_ms"], 1)) * 100, 1),
        },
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
    env = load_env_keys()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with httpx.Client() as client:
        wl_a = run_workload_a(client, env)
        wl_b = run_workload_b(client, env)
        wl_c = run_workload_c(client, env)

    report = {
        "benchmark": "headroom-media-public-live-benchmark",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "models": {
            "anthropic": ANTHROPIC_MODEL,
            "openai": OPENAI_MODEL,
        },
        "datasets": [
            {
                "workload": "A_screenspot_pro",
                "huggingface_id": "likaixin/ScreenSpot-Pro",
                "license": "MIT",
                "description": "12 real 2.5K–5K Retina UI/IDE screenshots with bounding-box grounding labels",
            },
            {
                "workload": "B_docvqa",
                "huggingface_id": "nielsr/docvqa_1200_examples",
                "license": "Public Research / UCSF Industry Documents Library (DocVQA)",
                "description": "12 real >2048px scanned document images with exact ground-truth QA answers",
            },
            {
                "workload": "C_multimodal_mind2web",
                "huggingface_id": "osunlp/Multimodal-Mind2Web",
                "license": "OpenRAIL",
                "description": "3 real multi-turn web agent sessions (5 turns each) testing prefix-cache preservation + duplicate omission + oversized downscaling",
            },
        ],
        "workload_a_screenspot_pro": wl_a,
        "workload_b_docvqa": wl_b,
        "workload_c_mind2web_multiturn": wl_c,
    }

    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark results to {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
