"""Zero-mock test suite for headroom-media."""

from __future__ import annotations

import base64
import io
import json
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
    DUPLICATE_NOTE,
    PROVIDER_MAX_EDGE,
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
                    # Oversized >1568px -> downscaled cleanly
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

    prefix_before = json.dumps(req["messages"][:2], sort_keys=True)
    opt, report = optimize_request_images(req, "anthropic")

    assert report is not None
    assert report.prefix_cache_preserved is True
    assert report.images_seen == 4
    assert report.exact_duplicates_removed == 1
    assert report.oversized_resized == 1
    assert report.tokens_saved > 0
    assert report.baseline_tokens - report.optimized_tokens == report.tokens_saved

    # Turns 0..1 (including oversized image and cache_control) are 100% byte-identical.
    assert json.dumps(opt["messages"][:2], sort_keys=True) == prefix_before
    assert opt["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}

    # Final turn: dup replaced, oversized resized <= 1568px, small untouched.
    final_blocks = opt["messages"][2]["content"]
    assert final_blocks[0] == {"type": "text", "text": DUPLICATE_NOTE}
    resized_w, resized_h = _decode_dims(final_blocks[1]["source"]["data"])
    assert max(resized_w, resized_h) == PROVIDER_MAX_EDGE["anthropic"]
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
    assert max(_decode_dims(resized_b64)) == PROVIDER_MAX_EDGE["openai"]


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
    assert max(_decode_dims(resp_b64)) == PROVIDER_MAX_EDGE["responses"]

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
    assert max(_decode_dims(gem_b64)) == PROVIDER_MAX_EDGE["gemini"]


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
    prefix_json = json.dumps(payload["messages"][:2], sort_keys=True)

    resp = client.post("/v1/messages", json=payload)
    assert resp.status_code == 200
    assert int(resp.headers["x-headroom-media-tokens-saved"]) > 0
    assert resp.headers["x-headroom-media-prefix-cache-preserved"] == "true"

    # Verify downstream received untouched prefix + optimized final turn
    assert json.dumps(captured["messages"]["messages"][:2], sort_keys=True) == prefix_json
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
    assert snap["vision_requests"] == 1
    assert snap["exact_duplicates"] == 1
    assert snap["oversized_images"] == 1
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
