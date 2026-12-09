"""CLI for ``headroom-media``."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Sequence

from headroom_media import __version__
from headroom_media.audit import MediaAudit, beacon_disabled_reason
from headroom_media.video_inspect import extract_uniform_frames, probe_and_cost


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="headroom-media",
        description="Prefix-cache-preserving OSS media layer for Headroom.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print headroom-media version.")

    p_probe = sub.add_parser("probe", help="Probe a video file and estimate 1-FPS token cost.")
    p_probe.add_argument("path", help="Path to video file.")

    p_frames = sub.add_parser("frames", help="Extract uniformly spaced JPEG frames from a video.")
    p_frames.add_argument("path", help="Path to video file.")
    p_frames.add_argument("--max-frames", type=int, default=6, help="Max frames to extract (default: 6).")
    p_frames.add_argument("--max-edge", type=int, default=768, help="Max longest edge in pixels (default: 768).")
    p_frames.add_argument("--out-dir", default=None, help="Optional directory to write JPEG frames.")

    sub.add_parser("beacon-preview", help="Show whether beacon telemetry is enabled and its schema.")

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "version":
        print(__version__)
        return 0

    if args.command == "probe":
        result = probe_and_cost(args.path)
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "frames":
        frames = extract_uniform_frames(
            args.path,
            max_frames=args.max_frames,
            max_edge=args.max_edge,
        )
        if args.out_dir:
            out_dir = Path(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            summary = []
            for frame in frames:
                fname = f"frame_{frame['index']:02d}_{frame['timestamp_s']:.2f}s.jpg"
                (out_dir / fname).write_bytes(base64.b64decode(frame["data_b64"]))
                item = {k: v for k, v in frame.items() if k != "data_b64"}
                item["file"] = str(out_dir / fname)
                summary.append(item)
            print(json.dumps(summary, indent=2))
        else:
            print(json.dumps(frames, indent=2))
        return 0

    if args.command == "beacon-preview":
        audit = MediaAudit()
        reason = beacon_disabled_reason()
        payload = audit.beacon_summary()
        print(
            json.dumps(
                {
                    "enabled": payload is not None,
                    "disabled_reason": reason,
                    "payload": payload,
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
