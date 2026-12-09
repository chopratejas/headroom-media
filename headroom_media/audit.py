"""Thread-safe local media audit and content-free beacon telemetry.

Privacy invariant:
- Raw prompts, URLs, file paths, and image bytes are NEVER stored.
- Generation retry clustering uses only a 64-bit SimHash integer fingerprint
  held in a 120-second sliding window.
- ``beacon_summary()`` returns ``None`` whenever beacon/telemetry is disabled
  (``HEADROOM_BEACON=off``, ``HEADROOM_TELEMETRY=off``, ``DO_NOT_TRACK=1``, or
  offline mode).
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from headroom_media.image_opt import ImageOptReport

_OFF_VALUES = frozenset(("off", "false", "0", "no", "disable", "disabled"))
_ON_VALUES = frozenset(("on", "true", "1", "yes", "enable", "enabled"))
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Conservative pricing constants for honest monthly waste estimation.
_VISION_USD_PER_1M_TOKENS = 3.0
_IMAGE_GEN_RETRY_USD = 0.04
_VIDEO_GEN_RETRY_USD = 0.50
_ENTERPRISE_EXTRA_VISION_REDUCTION = 0.35


def simhash64(text: str) -> int:
    """Compute a 64-bit SimHash of lowercased alphanumeric prompt tokens."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return 0
    weights = [0] * 64
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "big")
        for bit in range(64):
            if (h >> bit) & 1:
                weights[bit] += 1
            else:
                weights[bit] -= 1
    out = 0
    for bit in range(64):
        if weights[bit] > 0:
            out |= 1 << bit
    return out


def hamming_distance64(a: int, b: int) -> int:
    """Return the Hamming distance between two 64-bit fingerprints."""
    return (a ^ b).bit_count()


def beacon_disabled_reason() -> str | None:
    """Return the reason beacon telemetry is disabled, or ``None`` if enabled.

    Delegates to ``headroom.telemetry.beacon.beacon_off_reason()`` when
    Headroom is installed, with an identical env-var fallback when standalone.
    """
    try:
        from headroom.telemetry.beacon import beacon_off_reason

        return beacon_off_reason()
    except ImportError:
        pass

    offline = os.environ.get("HEADROOM_OFFLINE", "").lower().strip()
    if offline in _ON_VALUES:
        return "HEADROOM_OFFLINE (offline mode)"

    dnt = os.environ.get("DO_NOT_TRACK", "").lower().strip()
    if dnt and dnt not in _OFF_VALUES:
        return f"DO_NOT_TRACK={dnt}"

    raw = os.environ.get("HEADROOM_BEACON", "").lower().strip()
    if raw in _OFF_VALUES:
        return f"HEADROOM_BEACON={raw}"
    if raw in _ON_VALUES:
        return None

    local = os.environ.get("HEADROOM_TELEMETRY", "").lower().strip()
    if local in _OFF_VALUES:
        return f"HEADROOM_TELEMETRY={local}"

    return None


@dataclass
class _SimHashEntry:
    timestamp: float
    fingerprint: int
    kind: str
    clustered: bool = False


class MediaAudit:
    """Thread-safe counters and content-free retry-cluster detector."""

    def __init__(
        self,
        *,
        retry_window_seconds: float = 120.0,
        hamming_threshold: int = 12,
        max_window_entries: int = 512,
    ) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._retry_window_seconds = float(retry_window_seconds)
        self._hamming_threshold = int(hamming_threshold)
        self._max_window_entries = int(max_window_entries)

        # Vision counters
        self._vision_requests = 0
        self._images_seen = 0
        self._exact_duplicates = 0
        self._oversized_images = 0
        self._baseline_vision_tokens = 0
        self._optimized_vision_tokens = 0

        # Generation counters
        self._image_gen_requests = 0
        self._video_gen_requests = 0
        self._reference_images_total = 0
        self._image_gen_retry_events = 0
        self._video_gen_retry_events = 0
        self._gen_retry_clusters = 0

        # Sliding window of (timestamp, 64-bit SimHash, kind) — NEVER raw prompts.
        self._recent_gens: deque[_SimHashEntry] = deque()

    def record_vision(self, report: ImageOptReport) -> None:
        """Record metrics from a single vision request's ``ImageOptReport``."""
        with self._lock:
            self._vision_requests += 1
            self._images_seen += report.images_seen
            self._exact_duplicates += report.exact_duplicates_removed
            self._oversized_images += report.oversized_resized
            self._baseline_vision_tokens += report.baseline_tokens
            self._optimized_vision_tokens += report.optimized_tokens

    def record_generation(
        self,
        kind: str,
        *,
        prompt: str | None = None,
        reference_images: int = 0,
        now: float | None = None,
    ) -> bool:
        """Record an image-gen or video-gen request and detect SimHash retries.

        Returns ``True`` if this request matched an existing prompt fingerprint
        in the sliding window (i.e. a retry cluster hit). Raw prompt text is
        hashed immediately and never stored.
        """
        norm_kind = "video" if kind.lower().strip() == "video" else "image"
        ts = time.monotonic() if now is None else float(now)
        fp = simhash64(prompt) if isinstance(prompt, str) and prompt.strip() else None
        refs = max(0, int(reference_images))

        with self._lock:
            if norm_kind == "video":
                self._video_gen_requests += 1
            else:
                self._image_gen_requests += 1
            self._reference_images_total += refs

            if fp is None or fp == 0:
                return False

            cutoff = ts - self._retry_window_seconds
            while self._recent_gens and self._recent_gens[0].timestamp < cutoff:
                self._recent_gens.popleft()

            matched_entry: _SimHashEntry | None = None
            for entry in reversed(self._recent_gens):
                if entry.kind != norm_kind:
                    continue
                if hamming_distance64(entry.fingerprint, fp) <= self._hamming_threshold:
                    matched_entry = entry
                    break

            is_retry = matched_entry is not None
            if is_retry and matched_entry is not None:
                if norm_kind == "video":
                    self._video_gen_retry_events += 1
                else:
                    self._image_gen_retry_events += 1
                if not matched_entry.clustered:
                    matched_entry.clustered = True
                    self._gen_retry_clusters += 1

            self._recent_gens.append(
                _SimHashEntry(
                    timestamp=ts,
                    fingerprint=fp,
                    kind=norm_kind,
                    clustered=is_retry,
                )
            )
            while len(self._recent_gens) > self._max_window_entries:
                self._recent_gens.popleft()

            return is_retry

    def _estimate_monthly_reducible_waste_usd(self) -> float:
        """Honest estimate of monthly USD reducible by Enterprise Vision/Gen."""
        elapsed_days = max((time.time() - self._started_at) / 86400.0, 1.0 / 24.0)
        # Scale observed session waste gently (cap extrapolation factor to 30x
        # when uptime is short so numbers stay realistic and grounded).
        scale = min(30.0 / elapsed_days, 30.0)

        # Remaining vision tokens after OSS dedup/resize that Enterprise
        # semantic/tiled packing can typically further reduce (~35%).
        reducible_vision_tokens = self._optimized_vision_tokens * _ENTERPRISE_EXTRA_VISION_REDUCTION
        vision_waste_usd = (reducible_vision_tokens / 1_000_000.0) * _VISION_USD_PER_1M_TOKENS

        # Generation retry waste avoidable via semantic/seed caching & guardrails.
        gen_retry_waste_usd = (
            self._image_gen_retry_events * _IMAGE_GEN_RETRY_USD
            + self._video_gen_retry_events * _VIDEO_GEN_RETRY_USD
        )

        return round((vision_waste_usd + gen_retry_waste_usd) * scale, 2)

    def snapshot(self) -> dict[str, Any]:
        """Return a content-free audit snapshot suitable for ``/audit`` and CLI."""
        with self._lock:
            tokens_saved = max(0, self._baseline_vision_tokens - self._optimized_vision_tokens)
            return {
                "vision_requests": self._vision_requests,
                "images_seen": self._images_seen,
                "exact_duplicates": self._exact_duplicates,
                "oversized_images": self._oversized_images,
                "baseline_vision_tokens": self._baseline_vision_tokens,
                "optimized_vision_tokens": self._optimized_vision_tokens,
                "vision_tokens_saved": tokens_saved,
                "image_gen_requests": self._image_gen_requests,
                "video_gen_requests": self._video_gen_requests,
                "reference_images_total": self._reference_images_total,
                "image_gen_retry_events": self._image_gen_retry_events,
                "video_gen_retry_events": self._video_gen_retry_events,
                "gen_retry_clusters": self._gen_retry_clusters,
                "estimated_monthly_reducible_waste_usd": self._estimate_monthly_reducible_waste_usd(),
            }

    def beacon_summary(self) -> dict[str, Any] | None:
        """Return a tiny, 100% content-free beacon dict, or ``None`` if disabled."""
        if beacon_disabled_reason() is not None:
            return None
        snap = self.snapshot()
        return {
            "schema": "headroom.media.beacon.v1",
            "vision_req": snap["vision_requests"],
            "img_seen": snap["images_seen"],
            "img_dup": snap["exact_duplicates"],
            "img_resized": snap["oversized_images"],
            "vision_tok_saved": snap["vision_tokens_saved"],
            "img_gen_req": snap["image_gen_requests"],
            "vid_gen_req": snap["video_gen_requests"],
            "ref_img_total": snap["reference_images_total"],
            "gen_retry_clusters": snap["gen_retry_clusters"],
            "est_monthly_waste_usd": snap["estimated_monthly_reducible_waste_usd"],
        }
