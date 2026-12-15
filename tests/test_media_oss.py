"""Zero-mock test suite for headroom-media."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import av
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from PIL import Image

from headroom_media.audit import MediaAudit, beacon_disabled_reason, simhash64
from headroom_media.cli import main as cli_main
from headroom_media.extension import install
from headroom_media.image_opt import (
    DEFAULT_TARGET_EDGE,
    DUPLICATE_NOTE,
    TRANSFORM_VERSION,
    image_target,
    optimize_request_images,
)
from headroom_media.video_inspect import extract_uniform_frames, probe_and_cost


def _make_png_b64(width: int, height: int, color: tuple[int, int, int] = (40, 120, 200)) -> str:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_dims(b64_data: str) -> tuple[int, int]:
    raw = base64.b64decode(b64_data)
    with Image.open(io.BytesIO(raw)) as img:
        return img.size


def _make_test_mp4(path: Path, *, width: int = 1280, height: int = 720, fps: int = 10, seconds: int = 2) -> Path:
    total_frames = fps * seconds
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(total_frames):
            img = Image.new("RGB", (width, height), color=((i * 12) % 255, (i * 7) % 255, 100))
            frame = av.VideoFrame.from_image(img)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


# ---------------------------------------------------------------------------
# 1. Prefix-cache byte-for-byte immutability & image optimization
# ---------------------------------------------------------------------------


def test_anthropic_prefix_cache_byte_identical_with_cache_control() -> None:
    # Oversized image in turn 0 (immutable prefix) MUST NEVER be modified.
    prefix_img = _make_png_b64(2200, 1400, (10, 20, 30))
    new_oversized = _make_png_b64(2400, 1600, (200, 100, 50))
    small_unique = _make_png_b64(320, 240, (50, 200, 50))

    req = {
        "model": "claude-sonnet-4-20250514",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": prefix_img,
                        },
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"type": "text", "text": "Inspect this screenshot."},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "I see a blue panel."}],
            },
            {
                "role": "user",
                "content": [
                    # Exact duplicate of prefix_img -> omitted (0 image tokens)
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": prefix_img,
                        },
                    },
                    # Over the standard-tier ceiling (1568px / 1568 tokens) -> downscaled
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": new_oversized,
                        },
                    },
                    # Small unique image -> untouched (never upscaled)
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": small_unique,
                        },
                    },
                ],
            },
        ],
    }

    # Turn 1 establishes the deterministically cached prefix.
    turn1_req = {"model": "claude-sonnet-4-20250514", "messages": [req["messages"][0]]}
    opt_turn1, _ = optimize_request_images(turn1_req, "anthropic")
    turn1_cached_prefix = json.dumps(opt_turn1["messages"][0], sort_keys=True)

    # Turn 2 replays the raw transcript + new user turn.
    opt, report = optimize_request_images(req, "anthropic")

    assert report is not None
    assert report.prefix_cache_preserved is True
    assert report.images_seen == 4
    assert report.exact_duplicates_removed == 1
    assert report.oversized_resized == 2
    assert report.tokens_saved > 0
    assert report.baseline_tokens - report.optimized_tokens == report.tokens_saved

    # Strict prefix-monotonicity: Turn 2's Turn-0 bytes equal Turn 1's bit-for-bit!
    assert json.dumps(opt["messages"][0], sort_keys=True) == turn1_cached_prefix
    assert opt["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert opt["messages"][1] == req["messages"][1]

    # Final turn: dup replaced, oversized resized to the model's native ceiling, small untouched.
    final_blocks = opt["messages"][2]["content"]
    assert final_blocks[0] == {"type": "text", "text": DUPLICATE_NOTE}
    resized_w, resized_h = _decode_dims(final_blocks[1]["source"]["data"])
    # claude-sonnet-4 is standard tier: 2400x1600 -> largest size within 1568 visual tokens.
    assert (resized_w, resized_h) == (1344, 896)
    assert _decode_dims(final_blocks[2]["source"]["data"]) == (320, 240)


def test_same_turn_duplicate_and_never_upscale_openai() -> None:
    small = _make_png_b64(400, 300, (99, 88, 77))
    big = _make_png_b64(3000, 1500, (12, 34, 56))
    req = {
        "model": "gpt-4o",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{small}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{small}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{big}"}},
                ],
            }
        ],
    }

    opt, report = optimize_request_images(req, "openai")
    assert report is not None
    assert report.images_seen == 3
    assert report.exact_duplicates_removed == 1
    assert report.oversized_resized == 1
    assert report.tokens_saved > 0

    blocks = opt["messages"][0]["content"]
    # First small image untouched (not upscaled)
    assert blocks[0]["image_url"]["url"] == f"data:image/png;base64,{small}"
    # Second identical image replaced with note
    assert blocks[1] == {"type": "text", "text": DUPLICATE_NOTE}
    # Big image downscaled to <= 2048px
    resized_b64 = blocks[2]["image_url"]["url"].split(",", 1)[1]
    assert max(_decode_dims(resized_b64)) == DEFAULT_TARGET_EDGE["openai"]


def test_responses_and_gemini_providers() -> None:
    big = _make_png_b64(2600, 1300, (180, 20, 60))

    # OpenAI Responses API
    resp_req = {
        "model": "gpt-4.1",
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": f"data:image/png;base64,{big}"},
                    {"type": "input_image", "image_url": f"data:image/png;base64,{big}"},
                ],
            }
        ],
    }
    resp_opt, resp_report = optimize_request_images(resp_req, "responses")
    assert resp_report is not None
    assert resp_report.oversized_resized == 1
    assert resp_report.exact_duplicates_removed == 1
    assert resp_opt["input"][0]["content"][1] == {"type": "input_text", "text": DUPLICATE_NOTE}
    resp_b64 = resp_opt["input"][0]["content"][0]["image_url"].split(",", 1)[1]
    assert max(_decode_dims(resp_b64)) == DEFAULT_TARGET_EDGE["responses"]

    # Gemini API
    gem_req = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"inline_data": {"mime_type": "image/png", "data": big}},
                    {"inline_data": {"mime_type": "image/png", "data": big}},
                ],
            }
        ]
    }
    gem_opt, gem_report = optimize_request_images(gem_req, "gemini")
    assert gem_report is not None
    assert gem_report.oversized_resized == 1
    assert gem_report.exact_duplicates_removed == 1
    assert gem_opt["contents"][0]["parts"][1] == {"text": DUPLICATE_NOTE}
    gem_b64 = gem_opt["contents"][0]["parts"][0]["inline_data"]["data"]
    assert max(_decode_dims(gem_b64)) == DEFAULT_TARGET_EDGE["gemini"]


def test_text_only_request_returns_none_report() -> None:
    req = {"model": "claude-sonnet-4-20250514", "messages": [{"role": "user", "content": "hi"}]}
    opt, report = optimize_request_images(req, "anthropic")
    assert opt is req
    assert report is None


# ---------------------------------------------------------------------------
# 2. SimHash retry clusters, privacy, and beacon suppression
# ---------------------------------------------------------------------------


def test_simhash_retry_clusters_and_zero_raw_prompt_storage() -> None:
    audit = MediaAudit(retry_window_seconds=120.0)
    secret_a = "CONFIDENTIAL_PROJECT_XYZ cinematic neon street rain reflections 4k"
    secret_b = "CONFIDENTIAL_PROJECT_XYZ cinematic neon street rain reflections 8k"
    unrelated = "minimalist pastel watercolor botanical illustration of lavender"

    assert audit.record_generation("image", prompt=secret_a, reference_images=2, now=1000.0) is False
    # Minor tweak within 120s -> retry cluster hit
    assert audit.record_generation("image", prompt=secret_b, reference_images=2, now=1030.0) is True
    # Unrelated prompt -> not a retry
    assert audit.record_generation("image", prompt=unrelated, reference_images=0, now=1040.0) is False
    # Same prompt AFTER 120s window -> expired, not a retry
    assert audit.record_generation("image", prompt=secret_a, reference_images=1, now=1200.0) is False

    snap = audit.snapshot()
    assert snap["image_gen_requests"] == 4
    assert snap["reference_images_total"] == 5
    assert snap["image_gen_retry_events"] == 1
    assert snap["gen_retry_clusters"] == 1
    assert snap["estimated_monthly_reducible_waste_usd"] > 0

    # Privacy guarantee: raw prompt text MUST NOT exist anywhere in audit state or outputs.
    serialized_state = repr(audit.__dict__) + json.dumps(snap)
    assert "CONFIDENTIAL_PROJECT_XYZ" not in serialized_state
    assert "watercolor" not in serialized_state
    assert simhash64(secret_a) != 0


@pytest.mark.parametrize(
    ("env_var", "env_val"),
    [
        ("DO_NOT_TRACK", "1"),
        ("HEADROOM_BEACON", "off"),
        ("HEADROOM_TELEMETRY", "off"),
        ("HEADROOM_OFFLINE", "1"),
    ],
)
def test_beacon_suppression_env_vars(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    env_val: str,
) -> None:
    for key in ("DO_NOT_TRACK", "HEADROOM_BEACON", "HEADROOM_TELEMETRY", "HEADROOM_OFFLINE"):
        monkeypatch.delenv(key, raising=False)

    audit = MediaAudit()
    enabled_payload = audit.beacon_summary()
    assert enabled_payload is not None
    assert enabled_payload["schema"] == "headroom.media.beacon.v1"

    monkeypatch.setenv(env_var, env_val)
    assert beacon_disabled_reason() is not None
    assert audit.beacon_summary() is None


# ---------------------------------------------------------------------------
# 3. Uniform video inspect & cost probe (real PyAV video)
# ---------------------------------------------------------------------------


def test_video_probe_and_uniform_frames(tmp_path: Path) -> None:
    video_path = _make_test_mp4(tmp_path / "sample.mp4", width=1280, height=720, fps=10, seconds=2)

    info = probe_and_cost(video_path)
    assert info["width"] == 1280
    assert info["height"] == 720
    assert info["duration_s"] >= 1.5
    assert info["codec"]
    assert info["estimated_1fps_tokens"]["anthropic"] > 0
    assert info["estimated_1fps_tokens"]["openai"] > 0
    assert info["estimated_1fps_tokens"]["gemini"] > 0

    frames = extract_uniform_frames(video_path, max_frames=4, max_edge=768)
    assert len(frames) == 4
    timestamps = [f["timestamp_s"] for f in frames]
    assert timestamps == sorted(timestamps)
    for frame in frames:
        assert frame["media_type"] == "image/jpeg"
        assert max(frame["width"], frame["height"]) <= 768
        w, h = _decode_dims(frame["data_b64"])
        assert (w, h) == (frame["width"], frame["height"])


# ---------------------------------------------------------------------------
# 4. FastAPI middleware E2E
# ---------------------------------------------------------------------------


def test_fastapi_middleware_e2e(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("DO_NOT_TRACK", "HEADROOM_BEACON", "HEADROOM_TELEMETRY", "HEADROOM_OFFLINE"):
        monkeypatch.delenv(key, raising=False)

    # OSS plugin must NOT be fail_closed.
    assert not getattr(install, "fail_closed", False)

    app = FastAPI()
    captured: dict[str, Any] = {}

    @app.post("/v1/messages")
    async def messages_ep(request: Request) -> dict[str, Any]:
        body = await request.json()
        captured["messages"] = body
        return {"ok": True}

    @app.post("/v1/images/generations")
    async def images_ep(request: Request) -> dict[str, Any]:
        body = await request.json()
        captured["images_gen"] = body
        return {"data": []}

    @app.post("/v1/videos/generations")
    async def videos_ep(request: Request) -> dict[str, Any]:
        body = await request.json()
        captured["videos_gen"] = body
        return {"id": "vid_1"}

    install(app, None)
    client = TestClient(app)

    # Health endpoint
    health = client.get("/headroom/media/v1/health")
    assert health.status_code == 200
    assert health.json()["prefix_cache_preserving"] is True

    # Vision request on /v1/messages
    img_prefix = _make_png_b64(1800, 1200, (15, 30, 45))
    img_big = _make_png_b64(2400, 1200, (200, 50, 50))
    payload = {
        "model": "claude-sonnet-4-20250514",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": img_prefix},
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "Noted."}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": img_prefix},
                    },
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": img_big},
                    },
                ],
            },
        ],
    }
    # Turn 1 caches the deterministically optimized first message.
    turn1_resp = client.post(
        "/v1/messages",
        json={"model": payload["model"], "messages": [payload["messages"][0]]},
    )
    assert turn1_resp.status_code == 200
    turn1_msg0_json = json.dumps(captured["messages"]["messages"][0], sort_keys=True)

    # Turn 2 replays raw Turn 0 + assistant + Turn 2 (duplicate + oversized).
    resp = client.post("/v1/messages", json=payload)
    assert resp.status_code == 200
    assert int(resp.headers["x-headroom-media-tokens-saved"]) > 0
    assert resp.headers["x-headroom-media-prefix-cache-preserved"] == "true"
    assert resp.headers["x-headroom-media-transform-version"] == TRANSFORM_VERSION

    # Strict prefix-monotonicity: Turn 2's message[0] is bit-for-bit identical to Turn 1's!
    assert json.dumps(captured["messages"]["messages"][0], sort_keys=True) == turn1_msg0_json
    assert captured["messages"]["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert captured["messages"]["messages"][2]["content"][0] == {"type": "text", "text": DUPLICATE_NOTE}
    assert max(_decode_dims(captured["messages"]["messages"][2]["content"][1]["source"]["data"])) == 1568

    # Passive generation audit (payloads MUST arrive untouched!)
    gen_body_1 = {"prompt": "photorealistic studio watch shot on dark marble", "reference_images": ["ref1"]}
    gen_body_2 = {"prompt": "photorealistic studio watch shot on dark marble 4k", "reference_images": ["ref1", "ref2"]}
    r1 = client.post("/v1/images/generations", json=gen_body_1)
    assert r1.status_code == 200
    assert captured["images_gen"] == gen_body_1

    r2 = client.post("/v1/images/generations", json=gen_body_2)
    assert r2.status_code == 200
    assert captured["images_gen"] == gen_body_2

    vid_body = {"prompt": "slow drone orbit around mountain cabin at sunrise"}
    rv = client.post("/v1/videos/generations", json=vid_body)
    assert rv.status_code == 200
    assert captured["videos_gen"] == vid_body

    # Audit endpoint
    audit_resp = client.get("/headroom/media/v1/audit")
    assert audit_resp.status_code == 200
    snap = audit_resp.json()
    assert snap["vision_requests"] == 2
    assert snap["exact_duplicates"] == 1
    assert snap["oversized_images"] == 3
    assert snap["image_gen_requests"] == 2
    assert snap["video_gen_requests"] == 1
    assert snap["reference_images_total"] == 3
    assert snap["gen_retry_clusters"] == 1
    assert "dark marble" not in json.dumps(snap)

    # Beacon preview endpoint respects DO_NOT_TRACK=1
    bp_on = client.get("/headroom/media/v1/beacon-preview").json()
    assert bp_on["enabled"] is True
    assert bp_on["payload"]["gen_retry_clusters"] == 1

    monkeypatch.setenv("DO_NOT_TRACK", "1")
    bp_off = client.get("/headroom/media/v1/beacon-preview").json()
    assert bp_off["enabled"] is False
    assert bp_off["payload"] is None


def test_cli_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    video_path = _make_test_mp4(tmp_path / "cli.mp4", width=960, height=540, fps=5, seconds=1)
    assert cli_main(["version"]) == 0
    assert "0.1.0" in capsys.readouterr().out

    assert cli_main(["probe", str(video_path)]) == 0
    probed = json.loads(capsys.readouterr().out)
    assert probed["width"] == 960

    out_dir = tmp_path / "frames"
    assert cli_main(["frames", str(video_path), "--max-frames", "2", "--out-dir", str(out_dir)]) == 0
    extracted = json.loads(capsys.readouterr().out)
    assert len(extracted) == 2
    assert len(list(out_dir.glob("*.jpg"))) == 2

    assert cli_main(["beacon-preview"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert "enabled" in preview


# ---------------------------------------------------------------------------
# 5. Multi-harness support (Claude Code, Codex CLI, OpenCode/Cursor, Gemini CLI)
# ---------------------------------------------------------------------------


def test_multi_harness_tool_outputs_and_bypass() -> None:
    # 2560x1600 = 5336 visual tokens: over the 4784-token high-res ceiling of claude-sonnet-5-5.
    img_big = _make_png_b64(2560, 1600, (40, 80, 120))

    # 1. Claude Code: Anthropic tool_result containing duplicate + oversized screenshot
    claude_req = {
        "model": "claude-sonnet-5-5",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_big}}
                        ],
                    }
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "Checking."}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_2",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_big}}
                        ],
                    }
                ],
            },
        ],
    }
    opt_c, rep_c = optimize_request_images(claude_req, "anthropic")
    assert rep_c is not None
    assert rep_c.exact_duplicates_removed == 1
    assert rep_c.oversized_resized == 1
    assert opt_c["messages"][2]["content"][0]["content"][0]["text"] == DUPLICATE_NOTE

    # 2. Codex CLI: OpenAI Responses API function_call_output + computer_call_output
    codex_req = {
        "model": "gpt-5.6-sol",
        "input": [
            {
                "type": "function_call_output",
                "call_id": "call_1",
                # detail=high: gpt-5.6 fits 2048px / 2500 patches; "auto" (the default) keeps full size.
                "output": [{"type": "input_image", "detail": "high", "image_url": f"data:image/png;base64,{img_big}"}],
            },
            {
                "type": "function_call_output",
                "call_id": "call_2",
                "output": [{"type": "input_image", "detail": "high", "image_url": f"data:image/png;base64,{img_big}"}],
            },
            {
                "type": "computer_call_output",
                "call_id": "call_3",
                "output": {"type": "computer_screenshot", "image_url": f"data:image/png;base64,{img_big}"},
            },
        ],
    }
    opt_x, rep_x = optimize_request_images(codex_req, "responses")
    assert rep_x is not None
    assert rep_x.exact_duplicates_removed == 1
    assert rep_x.oversized_resized == 1
    assert opt_x["input"][1]["output"][0] == {"type": "input_text", "text": DUPLICATE_NOTE}
    # computer_call_output MUST keep original 2560x1600 dimensions so desktop clicks stay accurate!
    assert opt_x["input"][2]["output"]["type"] == "computer_screenshot"
    cua_b64 = opt_x["input"][2]["output"]["image_url"].split(",", 1)[1]
    assert _decode_dims(cua_b64) == (2560, 1600)

    # 3. OpenCode / Cursor / Cline: OpenAI Chat role="tool" messages
    opencode_req = {
        "model": "gpt-5.6-sol",
        "messages": [
            {"role": "tool", "tool_call_id": "tc_1", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_big}"}}]},
            {"role": "assistant", "content": "Saw it."},
            {"role": "tool", "tool_call_id": "tc_2", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_big}"}}]},
        ],
    }
    opt_o, rep_o = optimize_request_images(opencode_req, "openai")
    assert rep_o is not None
    assert rep_o.exact_duplicates_removed == 1
    assert rep_o.oversized_resized == 0  # detail auto on gpt-5.6 keeps the original size
    assert opt_o["messages"][2]["content"][0] == {"type": "text", "text": DUPLICATE_NOTE}

    # 4. Gemini CLI: functionResponse.parts MUST stay media-only (downscaled, never text note)
    gemini_req = {
        "contents": [
            {"role": "user", "parts": [{"inlineData": {"mimeType": "image/png", "data": img_big}}]},
            {"role": "model", "parts": [{"text": "Calling tool."}]},
            {
                "role": "function",
                "parts": [
                    {
                        "functionResponse": {
                            "name": "screenshot",
                            "parts": [{"inlineData": {"mimeType": "image/png", "data": img_big}}],
                        }
                    }
                ],
            },
        ]
    }
    opt_g, rep_g = optimize_request_images(gemini_req, "gemini")
    assert rep_g is not None
    assert rep_g.exact_duplicates_removed == 0
    assert rep_g.oversized_resized == 2
    fr_part = opt_g["contents"][2]["parts"][0]["functionResponse"]["parts"][0]
    assert "inlineData" in fr_part and "text" not in fr_part
    assert max(_decode_dims(fr_part["inlineData"]["data"])) == DEFAULT_TARGET_EDGE["gemini"]

    # 5. Route classification + X-Headroom-Bypass & X-Headroom-Mode: passthrough in middleware
    app = FastAPI()
    seen_codex: dict[str, Any] = {}

    @app.post("/backend-api/codex/responses")
    async def codex_ep(request: Request) -> dict[str, Any]:
        seen_codex["body"] = await request.json()
        return {"ok": True}

    install(app, None)
    client = TestClient(app)

    for hdrs in ({"X-Headroom-Bypass": "true"}, {"X-Headroom-Mode": "passthrough"}):
        r_bypass = client.post("/backend-api/codex/responses", json=codex_req, headers=hdrs)
        assert r_bypass.status_code == 200
        assert "x-headroom-media-tokens-saved" not in r_bypass.headers
        assert seen_codex["body"] == codex_req

    r_opt = client.post("/backend-api/codex/responses", json=codex_req)
    assert r_opt.status_code == 200
    assert int(r_opt.headers["x-headroom-media-tokens-saved"]) > 0
    assert seen_codex["body"]["input"][1]["output"][0]["type"] == "input_text"


def test_asgi_23_streaming_replay_receive_delegates_disconnect() -> None:
    """Regression test: after replaying the body, replay_receive delegates to original receive."""
    import asyncio
    from headroom_media.audit import MediaAudit
    from headroom_media.extension import MediaGuardMiddleware

    received_events: list[dict[str, Any]] = []

    async def inner_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        ev1 = await receive()
        received_events.append(ev1)
        # Simulate ASGI 2.3 streaming disconnect monitor calling receive() after body is consumed
        ev2 = await receive()
        received_events.append(ev2)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    mw = MediaGuardMiddleware(inner_app, MediaAudit())
    body = json.dumps({"model": "gpt-5.6-sol", "input": []}).encode("utf-8")
    upstream_events = iter([
        {"type": "http.request", "body": body, "more_body": False},
        {"type": "http.disconnect"},
    ])

    async def fake_receive() -> dict[str, Any]:
        return next(upstream_events)

    sent: list[dict[str, Any]] = []

    async def fake_send(msg: dict[str, Any]) -> None:
        sent.append(msg)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "method": "POST",
        "path": "/backend-api/codex/responses",
        "headers": [],
    }
    asyncio.run(mw(scope, fake_receive, fake_send))
    assert received_events[0]["type"] == "http.request"
    assert received_events[0]["more_body"] is False
    assert received_events[1]["type"] == "http.disconnect"
    assert sent[0]["status"] == 200


def test_headroom_046_savings_attribution_contract() -> None:
    """Verify MediaGuardMiddleware records savings & timing into Headroom's attribution ledger."""
    headroom_attr = pytest.importorskip("headroom.proxy.savings_attribution")

    app = FastAPI()
    recorded: dict[str, Any] = {}

    @app.post("/v1/messages")
    async def messages_ep(request: Request) -> dict[str, Any]:
        tags: dict[str, Any] = {}
        headroom_attr.bind_scope(tags, request.scope)
        recorded["rows"] = headroom_attr.from_tags(tags)
        recorded["timings"] = headroom_attr.timings_from_tags(tags)
        return {"ok": True}

    install(app, None)
    client = TestClient(app)
    img = _make_png_b64(2400, 1200, (10, 90, 180))
    image_block = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}}
    # Savings come from omitting the repeated image (native-ceiling resizes save no billed tokens).
    resp = client.post(
        "/v1/messages",
        json={"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": [image_block, image_block]}]},
    )
    assert resp.status_code == 200
    assert len(recorded["rows"]) == 1
    assert recorded["rows"][0]["source"] == "headroom_media"
    assert recorded["rows"][0]["tokens"] > 0
    assert recorded["rows"][0]["realized"] is True
    assert "ext:headroom_media" in recorded["timings"]


def test_pdf_exact_duplicate_dedup_all_providers() -> None:
    from headroom_media.image_opt import DUPLICATE_PDF_NOTE

    fake_pdf = b"%PDF-1.4\n1 0 obj<< /Type /Page >>endobj\n2 0 obj<< /Type /Page >>endobj\n%%EOF"
    pdf_b64 = base64.b64encode(fake_pdf).decode("ascii")

    # 1. Anthropic / Claude Code (document block, preserves cache_control on turn 0)
    ant_req = {
        "model": "claude-sonnet-5-5",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64},
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "Read it."}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64},
                    }
                ],
            },
        ],
    }
    opt_a, rep_a = optimize_request_images(ant_req, "anthropic")
    assert rep_a is not None
    assert rep_a.exact_duplicates_removed == 1
    assert rep_a.tokens_saved == 3000  # 2 pages * 1500 tok/page
    assert opt_a["messages"][0] == ant_req["messages"][0]
    # Keeps type="document" (plain text source) so Anthropic document_index stays aligned!
    assert opt_a["messages"][2]["content"][0] == {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": DUPLICATE_PDF_NOTE},
    }

    # Changing Anthropic document title/context OR Responses detail MUST NOT collapse as duplicate!
    ant_changed = {
        "model": "claude-sonnet-5-5",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "title": "Q1 Report",
                        "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64},
                    },
                    {
                        "type": "document",
                        "title": "Q1 Report (Appendix)",
                        "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64},
                    },
                ],
            }
        ],
    }
    _, rep_ac = optimize_request_images(ant_changed, "anthropic")
    assert rep_ac is not None and rep_ac.exact_duplicates_removed == 0

    resp_detail_change = {
        "model": "gpt-5.6-sol",
        "input": [
            {"role": "user", "content": [{"type": "input_file", "detail": "low", "file_data": f"data:application/pdf;base64,{pdf_b64}"}]},
            {"role": "user", "content": [{"type": "input_file", "detail": "high", "file_data": f"data:application/pdf;base64,{pdf_b64}"}]},
        ],
    }
    _, rep_rd = optimize_request_images(resp_detail_change, "responses")
    assert rep_rd is not None and rep_rd.exact_duplicates_removed == 0

    # 2. OpenAI Chat (type="file")
    oai_req = {
        "model": "gpt-5.6-sol",
        "messages": [
            {"role": "user", "content": [{"type": "file", "file": {"file_data": f"data:application/pdf;base64,{pdf_b64}"}}]},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": [{"type": "file", "file": {"file_data": f"data:application/pdf;base64,{pdf_b64}"}}]},
        ],
    }
    opt_o, rep_o = optimize_request_images(oai_req, "openai")
    assert rep_o is not None and rep_o.exact_duplicates_removed == 1
    assert opt_o["messages"][2]["content"][0] == {"type": "text", "text": DUPLICATE_PDF_NOTE}

    # 3. Codex CLI / OpenAI Responses (type="input_file")
    resp_req = {
        "model": "gpt-5.6-sol",
        "input": [
            {"role": "user", "content": [{"type": "input_file", "file_data": f"data:application/pdf;base64,{pdf_b64}"}]},
            {"role": "user", "content": [{"type": "input_file", "file_data": f"data:application/pdf;base64,{pdf_b64}"}]},
        ],
    }
    opt_r, rep_r = optimize_request_images(resp_req, "responses")
    assert rep_r is not None and rep_r.exact_duplicates_removed == 1
    assert opt_r["input"][1]["content"][0] == {"type": "input_text", "text": DUPLICATE_PDF_NOTE}

    # 4. Gemini CLI (inlineData application/pdf)
    gem_req = {
        "contents": [
            {"role": "user", "parts": [{"inlineData": {"mimeType": "application/pdf", "data": pdf_b64}}]},
            {"role": "model", "parts": [{"text": "Got it."}]},
            {"role": "user", "parts": [{"inlineData": {"mimeType": "application/pdf", "data": pdf_b64}}]},
        ]
    }
    opt_g, rep_g = optimize_request_images(gem_req, "gemini")
    assert rep_g is not None and rep_g.exact_duplicates_removed == 1
    assert opt_g["contents"][2]["parts"][0] == {"text": DUPLICATE_PDF_NOTE}


def test_exif_orientation_animated_gif_and_chunked_gzip_safety() -> None:
    from headroom_media.extension import _replace_content_length

    # 1. EXIF Orientation=6 (90 deg CW): 3000x1500 stored raw displays as 1500x3000 portrait!
    buf = io.BytesIO()
    im = Image.new("RGB", (3000, 1500), (120, 40, 200))
    exif = im.getexif()
    exif[274] = 6  # Rotate 90 CW
    im.save(buf, format="JPEG", exif=exif.tobytes())
    exif_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    req_exif = {
        "model": "claude-sonnet-5-5",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": exif_b64}}],
            }
        ],
    }
    opt_e, rep_e = optimize_request_images(req_exif, "anthropic")
    assert rep_e is not None and rep_e.oversized_resized == 1
    out_w, out_h = _decode_dims(opt_e["messages"][0]["content"][0]["source"]["data"])
    assert (out_w, out_h) == (1288, 2576)  # Portrait orientation preserved, high-res ceiling!

    # 2. Animated GIF >1568px must NOT be corrupted into a static JPEG
    gif_buf = io.BytesIO()
    f1 = Image.new("P", (1800, 900), 1)
    f2 = Image.new("P", (1800, 900), 2)
    f1.save(gif_buf, format="GIF", save_all=True, append_images=[f2], duration=100, loop=0)
    gif_b64 = base64.b64encode(gif_buf.getvalue()).decode("ascii")
    req_gif = {
        "model": "claude-sonnet-5-5",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/gif", "data": gif_b64}}],
            }
        ],
    }
    opt_gif, rep_gif = optimize_request_images(req_gif, "anthropic")
    assert rep_gif is not None and rep_gif.oversized_resized == 0
    assert opt_gif is req_gif

    # 3. Transfer-Encoding: chunked is stripped when Content-Length is updated
    hdrs = _replace_content_length(
        [(b"host", b"example.com"), (b"transfer-encoding", b"chunked")],
        42,
    )
    keys = [k.lower() for k, _ in hdrs]
    assert b"transfer-encoding" not in keys
    assert (b"content-length", b"42") in hdrs


# ---------------------------------------------------------------------------
# Native-ceiling targets, opt-in lossy cap, determinism, optional gen audit
# ---------------------------------------------------------------------------


def _claude_req(model: str, b64: str) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}}],
            }
        ],
    }


def test_default_resizes_only_to_each_models_native_ceiling() -> None:
    # 1920x1080 fits the high-res tier (Claude 4.7+) but not the standard tier.
    screenshot = _make_png_b64(1920, 1080)

    opt_hi, rep_hi = optimize_request_images(_claude_req("claude-sonnet-5-5", screenshot), "anthropic")
    assert rep_hi is not None and rep_hi.oversized_resized == 0
    assert opt_hi["messages"][0]["content"][0]["source"]["data"] == screenshot

    opt_std, rep_std = optimize_request_images(_claude_req("claude-sonnet-4-6", screenshot), "anthropic")
    assert rep_std is not None and rep_std.oversized_resized == 1
    # Anthropic's documented standard-tier resize of 1920x1080 is 1456x819: the API
    # would not resize it again, so returned coordinates use the same pixel grid.
    assert _decode_dims(opt_std["messages"][0]["content"][0]["source"]["data"]) == (1456, 819)
    assert rep_std.tokens_saved == 0  # the API caps the cost at the same size anyway

    # gpt-5.6 with detail auto (OpenAI's default) processes the original size: untouched.
    gpt_req = {
        "model": "gpt-5.6-sol",
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{screenshot}"}}]}],
    }
    gpt_opt, gpt_rep = optimize_request_images(gpt_req, "openai")
    assert gpt_rep is not None and gpt_rep.oversized_resized == 0 and gpt_opt is gpt_req

    # 4K on a high-res model -> 2576x1449, the documented high-res downscale.
    opt_4k, _ = optimize_request_images(_claude_req("claude-opus-5-5", _make_png_b64(3840, 2160)), "anthropic")
    assert _decode_dims(opt_4k["messages"][0]["content"][0]["source"]["data"]) == (2576, 1449)


def test_max_edge_is_an_opt_in_lossy_cap() -> None:
    screenshot = _make_png_b64(1920, 1080)
    opt, rep = optimize_request_images(_claude_req("claude-sonnet-5-5", screenshot), "anthropic", max_edge=1568)
    assert rep is not None and rep.oversized_resized == 1 and rep.tokens_saved > 0
    assert _decode_dims(opt["messages"][0]["content"][0]["source"]["data"]) == (1568, 882)


def _optimized_digest_in_subprocess(req: dict[str, Any]) -> str:
    code = (
        "import hashlib, json, sys\n"
        "from headroom_media import optimize_request_images\n"
        "req = json.loads(sys.stdin.read())\n"
        "out, _ = optimize_request_images(req, 'anthropic')\n"
        "print(hashlib.sha256(json.dumps(out, separators=(',', ':')).encode()).hexdigest())\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        input=json.dumps(req),
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONHASHSEED": "random"},
    )
    return proc.stdout.strip()


def test_same_input_and_config_is_byte_identical_across_processes() -> None:
    req = _claude_req("claude-opus-5-5", _make_png_b64(3840, 2160, (90, 10, 160)))
    req["messages"][0]["content"].append(dict(req["messages"][0]["content"][0]))  # duplicate in same turn

    out, _ = optimize_request_images(req, "anthropic")
    local = hashlib.sha256(json.dumps(out, separators=(",", ":")).encode()).hexdigest()
    assert _optimized_digest_in_subprocess(req) == local
    assert _optimized_digest_in_subprocess(req) == local

    # A different configuration is a different transform: bytes change (one cache miss).
    capped, _ = optimize_request_images(req, "anthropic", max_edge=1568)
    assert hashlib.sha256(json.dumps(capped, separators=(",", ":")).encode()).hexdigest() != local


def test_env_config_max_edge_and_gen_audit_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_MEDIA_MAX_EDGE", "big")
    bad = FastAPI()
    install(bad, None)  # invalid value is logged and ignored, plugin still installs
    assert TestClient(bad).get("/headroom/media/v1/health").json()["max_edge_override"] is None

    monkeypatch.setenv("HEADROOM_MEDIA_MAX_EDGE", "1568")
    monkeypatch.setenv("HEADROOM_MEDIA_GEN_AUDIT", "off")
    app = FastAPI()
    captured: dict[str, Any] = {}

    @app.post("/v1/messages")
    async def messages_ep(request: Request) -> dict[str, Any]:
        captured["messages"] = await request.json()
        return {"ok": True}

    @app.post("/v1/images/generations")
    async def images_ep(request: Request) -> dict[str, Any]:
        captured["gen"] = await request.json()
        return {"data": []}

    audit = install(app, None)
    client = TestClient(app)
    health = client.get("/headroom/media/v1/health").json()
    assert health["max_edge_override"] == 1568 and health["gen_audit"] is False

    client.post("/v1/messages", json=_claude_req("claude-sonnet-5-5", _make_png_b64(1920, 1080)))
    assert _decode_dims(captured["messages"]["messages"][0]["content"][0]["source"]["data"]) == (1568, 882)

    gen = {"prompt": "studio shot of a watch"}
    client.post("/v1/images/generations", json=gen)
    assert captured["gen"] == gen
    assert audit.snapshot()["image_gen_requests"] == 0


@pytest.mark.parametrize(
    ("model", "edge"),
    [
        ("claude-sonnet-5-5", 2576),
        ("claude-opus-4-7", 2576),
        ("anthropic/claude-opus-4.7", 2576),
        ("us.anthropic.claude-opus-4-7-20260101-v1:0", 2576),
        ("claude-fable-5-2", 2576),
        ("claude-sonnet-4-6", 1568),
        ("claude-sonnet-4-20250514", 1568),
        ("claude-opus-4-5@20251101", 1568),
        ("claude-3-5-sonnet-20241022", 1568),
        ("claude-haiku-4-5-20251001", 1568),
    ],
)
def test_claude_model_id_tiers(model: str, edge: int) -> None:
    assert image_target("anthropic", model).max_edge == edge


def test_router_prefixed_openai_model_keeps_native_size() -> None:
    assert image_target("openai", "openai/gpt-5.6-sol", detail="auto").max_edge == 65535
    assert image_target("openai", "openai/gpt-5.6-sol", detail="high").max_patches == 2500


def test_provider_max_edge_is_deprecated_with_legacy_values() -> None:
    import headroom_media

    with pytest.warns(DeprecationWarning, match="PROVIDER_MAX_EDGE"):
        legacy = headroom_media.PROVIDER_MAX_EDGE
    assert legacy["anthropic"] == 1568


def test_native_resize_never_sends_a_larger_payload() -> None:
    # A noisy, heavily compressed JPEG just over the high-res token ceiling: a q85
    # re-encode would be bigger, and the API applies the same downscale itself.
    rng = __import__("random").Random(0)
    im = Image.frombytes("RGB", (1750, 2270), bytes(rng.getrandbits(8) for _ in range(1750 * 2270 * 3)))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=10)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    req = {
        "model": "claude-sonnet-5-5",
        "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}]}],
    }
    opt, rep = optimize_request_images(req, "anthropic")
    assert rep is not None and rep.oversized_resized == 0 and opt is req

    # The opt-in lossy cap still applies: the caller asked for fewer tokens.
    _, rep_capped = optimize_request_images(req, "anthropic", max_edge=1568)
    assert rep_capped is not None and rep_capped.oversized_resized == 1 and rep_capped.tokens_saved > 0


def test_same_image_at_a_different_openai_detail_is_not_a_duplicate() -> None:
    img = _make_png_b64(2560, 1600)
    req = {
        "model": "gpt-5.6-sol",
        "input": [
            {"role": "user", "content": [{"type": "input_image", "detail": "high", "image_url": f"data:image/png;base64,{img}"}]},
            {"role": "user", "content": [{"type": "input_image", "image_url": f"data:image/png;base64,{img}"}]},
        ],
    }
    opt, rep = optimize_request_images(req, "responses")
    assert rep is not None and rep.exact_duplicates_removed == 0
    # The detail-auto copy reaches the model at full resolution.
    assert opt["input"][1]["content"][0]["image_url"] == f"data:image/png;base64,{img}"


def test_duplicate_citation_pdf_keeps_citations_setting() -> None:
    pdf = base64.b64encode(b"%PDF-1.4\n1 0 obj << /Type /Page >> endobj\n%%EOF").decode("ascii")
    doc = {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": pdf},
        "citations": {"enabled": True},
    }
    req = {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": [doc, dict(doc)]}]}
    opt, rep = optimize_request_images(req, "anthropic")
    assert rep is not None and rep.exact_duplicates_removed == 1
    assert opt["messages"][0]["content"][1]["citations"] == {"enabled": True}


def test_image_over_openai_patch_limit_is_resized_even_if_reencode_grows() -> None:
    # 6000x6000 = 35,344 patches: gpt-5.6 rejects it at detail auto instead of resizing.
    im = Image.effect_noise((6000, 6000), 64)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=5)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    req = {
        "model": "gpt-5.6-sol",
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}],
    }
    opt, rep = optimize_request_images(req, "openai")
    assert rep is not None and rep.oversized_resized == 1
    out_w, out_h = _decode_dims(opt["messages"][0]["content"][0]["image_url"]["url"].split(",", 1)[1])
    assert math.ceil(out_w / 32) * math.ceil(out_h / 32) <= 30_000
