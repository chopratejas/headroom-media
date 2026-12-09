"""Basic OSS video inspection helper (uniform frame sampling + cost probe).

Intentionally lightweight: uniform timestamp sampling for MCP tools like
``headroom_inspect_video`` in Claude Code / Cursor / Codex. Does not perform
motion-vector analysis or adaptive screen-detail packing.
"""

from __future__ import annotations

import base64
import io
import math
from pathlib import Path
from typing import Any

from PIL import Image

from headroom_media.image_opt import estimate_image_tokens


def _import_av() -> Any:
    try:
        import av  # type: ignore[import-not-found]

        return av
    except ImportError as exc:
        raise ImportError(
            "PyAV ('av') is required for video inspection. "
            "Install with: pip install 'headroom-media[video]'"
        ) from exc


def probe_and_cost(path: str | Path) -> dict[str, Any]:
    """Probe a video file and estimate 1-FPS vision token costs per provider."""
    av = _import_av()
    video_path = Path(path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    with av.open(str(video_path)) as container:
        video_streams = [s for s in container.streams if s.type == "video"]
        if not video_streams:
            raise ValueError(f"No video stream found in: {video_path}")
        stream = video_streams[0]

        width = int(stream.width or 0)
        height = int(stream.height or 0)
        codec = str(stream.codec_context.name or "unknown")
        fps = float(stream.average_rate) if stream.average_rate else 0.0

        duration_s: float = 0.0
        if container.duration is not None:
            duration_s = float(container.duration) / float(av.time_base)
        elif stream.duration is not None and stream.time_base is not None:
            duration_s = float(stream.duration * stream.time_base)
        elif stream.frames and fps > 0:
            duration_s = float(stream.frames) / fps

    frames_1fps = max(1, math.ceil(duration_s)) if duration_s > 0 else 1
    per_frame_tokens = {
        "anthropic": estimate_image_tokens(width, height, "anthropic"),
        "openai": estimate_image_tokens(width, height, "openai"),
        "gemini": estimate_image_tokens(width, height, "gemini"),
    }
    estimated_1fps_tokens = {
        prov: tok * frames_1fps for prov, tok in per_frame_tokens.items()
    }

    return {
        "duration_s": round(duration_s, 3),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "codec": codec,
        "frames_at_1fps": frames_1fps,
        "estimated_1fps_tokens": estimated_1fps_tokens,
    }


def extract_uniform_frames(
    path: str | Path,
    *,
    max_frames: int = 6,
    max_edge: int = 768,
    jpeg_quality: int = 80,
) -> list[dict[str, Any]]:
    """Extract up to ``max_frames`` uniformly spaced JPEG frames (``<= max_edge``)."""
    av = _import_av()
    if max_frames < 1:
        return []

    video_path = Path(path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    decoded: list[tuple[float, Image.Image]] = []
    with av.open(str(video_path)) as container:
        video_streams = [s for s in container.streams if s.type == "video"]
        if not video_streams:
            raise ValueError(f"No video stream found in: {video_path}")
        stream = video_streams[0]
        time_base = float(stream.time_base) if stream.time_base else (1.0 / 30.0)
        fps = float(stream.average_rate) if stream.average_rate else 30.0

        for idx, frame in enumerate(container.decode(stream)):
            ts = float(frame.pts * time_base) if frame.pts is not None else (idx / fps)
            decoded.append((ts, frame.to_image()))

    if not decoded:
        return []

    total = len(decoded)
    count = min(max_frames, total)
    if count == 1:
        indices = [0]
    else:
        indices = [round(i * (total - 1) / (count - 1)) for i in range(count)]

    results: list[dict[str, Any]] = []
    for out_idx, frame_idx in enumerate(indices):
        ts, img = decoded[frame_idx]
        w, h = img.size
        longest = max(w, h)
        if longest > max_edge:
            scale = max_edge / float(longest)
            new_w = max(1, round(w * scale))
            new_h = max(1, round(h * scale))
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            w, h = new_w, new_h
        if img.mode != "RGB":
            img = img.convert("RGB")

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        raw = buf.getvalue()
        results.append(
            {
                "index": out_idx,
                "timestamp_s": round(ts, 3),
                "width": w,
                "height": h,
                "media_type": "image/jpeg",
                "bytes": len(raw),
                "data_b64": base64.b64encode(raw).decode("ascii"),
            }
        )

    return results
