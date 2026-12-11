"""Headroom proxy extension for prefix-cache-preserving media optimization.

Registered via ``[project.entry-points."headroom.proxy_extension"]``:

    media = "headroom_media.extension:install"

Intentionally NOT ``fail_closed``: as an OSS plugin, it fails open safely.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

from headroom_media import __version__
from headroom_media.audit import _OFF_VALUES, MediaAudit, beacon_disabled_reason
from headroom_media.image_opt import (
    TRANSFORM_VERSION,
    ImageOptReport,
    optimize_request_images,
)

log = logging.getLogger("headroom_media.extension")

_USD_PER_1M_VISION_TOKENS = 3.0


def _max_edge_from_env() -> int | None:
    """Read the opt-in lossy resize cap ``HEADROOM_MEDIA_MAX_EDGE`` (pixels).

    An invalid value is logged and ignored (the lossless default applies), so a
    typo never disables the whole fail-open plugin.
    """
    raw = os.environ.get("HEADROOM_MEDIA_MAX_EDGE", "").strip()
    if not raw:
        return None
    if not (raw.isascii() and raw.isdigit()) or int(raw) < 64:
        log.error(
            "ignoring HEADROOM_MEDIA_MAX_EDGE=%r: expected a pixel count >= 64 such as 1568; "
            "resizing only to each model's native ceiling",
            raw,
        )
        return None
    return int(raw)


def _gen_audit_enabled() -> bool:
    """Generation retry audit is on unless ``HEADROOM_MEDIA_GEN_AUDIT`` is an off value."""
    return os.environ.get("HEADROOM_MEDIA_GEN_AUDIT", "").strip().lower() not in _OFF_VALUES


def _classify_route(path: str) -> tuple[str, str] | None:
    """Classify a proxy path into ``("vision", provider)`` or ``("gen", kind)``.

    Matches standard and prefixed routes across Claude Code, Codex CLI,
    Gemini CLI, OpenCode, Cursor, Cline, and gateway proxies.
    """
    norm = path.rstrip("/")
    if norm == "/messages" or norm.endswith("/messages"):
        return ("vision", "anthropic")
    if norm == "/chat/completions" or norm.endswith("/chat/completions"):
        return ("vision", "openai")
    if norm == "/responses" or norm.endswith("/responses"):
        return ("vision", "responses")
    if norm.endswith(":generateContent") or norm.endswith(":streamGenerateContent"):
        return ("vision", "gemini")
    if "/images/" in norm or norm.endswith("/images"):
        return ("gen", "image")
    if "/videos/" in norm or norm.endswith("/videos"):
        return ("gen", "video")
    return None


def _is_bypass_requested(headers: list[tuple[bytes, bytes]]) -> bool:
    """Honor Headroom bypass/passthrough headers (matching headroom 0.46.0)."""
    for k, v in headers:
        kl = k.lower()
        val = v.decode("latin-1", errors="ignore").strip().lower()
        if kl == b"x-headroom-mode" and val == "passthrough":
            return True
        if kl in (b"x-headroom-bypass", b"x-headroom-skip"):
            if val in ("1", "true", "yes", "on", "all", "image", "media"):
                return True
    return False


def _count_reference_images(payload: dict[str, Any]) -> int:
    count = 0
    for key in ("image", "input_reference", "reference_image", "mask"):
        val = payload.get(key)
        if val:
            count += len(val) if isinstance(val, list) else 1
    for key in ("images", "reference_images", "image_urls"):
        val = payload.get(key)
        if isinstance(val, list):
            count += len(val)
        elif val:
            count += 1
    return count


def _extract_gen_prompt(payload: dict[str, Any]) -> str | None:
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        return prompt
    nested = payload.get("input")
    if isinstance(nested, dict) and isinstance(nested.get("prompt"), str):
        return nested["prompt"]
    return None


def _record_headroom_attribution(
    scope: dict[str, Any],
    report: ImageOptReport,
    elapsed_ms: float,
) -> None:
    """Record realized savings and timing into Headroom's proxy ledger if installed."""
    try:
        from headroom.proxy.savings_attribution import (
            record_scope_savings,
            record_scope_timing,
        )
    except ImportError:
        return

    try:
        record_scope_timing(scope, "headroom_media", elapsed_ms)
        if report.tokens_saved > 0:
            est_usd = (report.tokens_saved / 1_000_000.0) * _USD_PER_1M_VISION_TOKENS
            record_scope_savings(
                scope,
                "headroom_media",
                tokens=report.tokens_saved,
                usd=est_usd,
                realized=True,
                details={
                    "exact_duplicates": report.exact_duplicates_removed,
                    "oversized_resized": report.oversized_resized,
                    "prefix_cache_preserved": True,
                },
            )
    except Exception:
        log.debug("failed to record headroom savings attribution", exc_info=True)


def _replace_content_length(
    headers: list[tuple[bytes, bytes]],
    new_length: int,
) -> list[tuple[bytes, bytes]]:
    """Set ``content-length`` and strip any conflicting ``transfer-encoding``."""
    updated: list[tuple[bytes, bytes]] = []
    replaced = False
    for k, v in headers:
        kl = k.lower()
        if kl == b"transfer-encoding":
            continue
        if kl == b"content-length":
            updated.append((k, str(new_length).encode("ascii")))
            replaced = True
        else:
            updated.append((k, v))
    if not replaced:
        updated.append((b"content-length", str(new_length).encode("ascii")))
    return updated


def _has_non_identity_encoding(headers: list[tuple[bytes, bytes]]) -> bool:
    for k, v in headers:
        if k.lower() == b"content-encoding":
            val = v.decode("latin-1", errors="ignore").strip().lower()
            if val and val != "identity":
                return True
    return False


class MediaGuardMiddleware:
    """Pure ASGI middleware for prefix-safe image optimization and passive gen audit."""

    def __init__(
        self,
        app: Any,
        audit: MediaAudit,
        max_edge: int | None = None,
        gen_audit: bool = True,
    ) -> None:
        self.app = app
        self.audit = audit
        self.max_edge = max_edge
        self.gen_audit = gen_audit

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method", "").upper() != "POST":
            await self.app(scope, receive, send)
            return

        route = _classify_route(scope.get("path", ""))
        req_headers = list(scope.get("headers", []))
        if (
            route is None
            or (route[0] == "gen" and not self.gen_audit)
            or _is_bypass_requested(req_headers)
            or _has_non_identity_encoding(req_headers)
        ):
            await self.app(scope, receive, send)
            return

        # Buffer request body so we can inspect/optimize it safely.
        chunks: list[bytes] = []
        disconnected_event: dict[str, Any] | None = None
        while True:
            message = await receive()
            if message.get("type") == "http.request":
                body_chunk = message.get("body", b"")
                if body_chunk:
                    chunks.append(body_chunk)
                if not message.get("more_body", False):
                    break
            elif message.get("type") == "http.disconnect":
                disconnected_event = message
                break
        raw_body = b"".join(chunks)

        out_body = raw_body
        out_scope = scope
        extra_headers: list[tuple[bytes, bytes]] = []

        kind, target = route
        t0 = time.perf_counter()

        try:
            if raw_body:
                parsed = json.loads(raw_body)
            else:
                parsed = None
        except Exception:
            parsed = None

        if isinstance(parsed, dict):
            try:
                if kind == "vision":
                    optimized, report = optimize_request_images(parsed, target, max_edge=self.max_edge)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if report is not None:
                        self.audit.record_vision(report)
                        _record_headroom_attribution(scope, report, elapsed_ms)
                        extra_headers = [
                            (
                                b"x-headroom-media-tokens-saved",
                                str(report.tokens_saved).encode("ascii"),
                            ),
                            (b"x-headroom-media-prefix-cache-preserved", b"true"),
                            (b"x-headroom-media-transform-version", TRANSFORM_VERSION.encode("ascii")),
                        ]
                        if optimized is not parsed:
                            out_body = json.dumps(
                                optimized,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ).encode("utf-8")
                            out_scope = dict(scope)
                            out_scope["headers"] = _replace_content_length(
                                list(scope.get("headers", [])),
                                len(out_body),
                            )
                elif kind == "gen":
                    # Passive audit only — NEVER alter generation payloads!
                    prompt = _extract_gen_prompt(parsed)
                    refs = _count_reference_images(parsed)
                    self.audit.record_generation(target, prompt=prompt, reference_images=refs)
            except Exception:
                # Fail open: pass original request untouched.
                log.debug("MediaGuardMiddleware failed open on %s", scope.get("path"), exc_info=True)
                out_body = raw_body
                out_scope = scope
                extra_headers = []

        body_sent = False
        disconnect_sent = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal body_sent, disconnect_sent
            if not body_sent:
                body_sent = True
                if disconnected_event is not None and not out_body:
                    disconnect_sent = True
                    return disconnected_event
                return {"type": "http.request", "body": out_body, "more_body": False}
            if disconnected_event is not None and not disconnect_sent:
                disconnect_sent = True
                return disconnected_event
            # Delegate to original ASGI receive for streaming disconnect monitoring (ASGI 2.3+).
            return await receive()

        async def send_with_headers(message: dict[str, Any]) -> None:
            if extra_headers and message.get("type") == "http.response.start":
                headers = list(message.get("headers", []))
                headers.extend(extra_headers)
                message = {**message, "headers": headers}
            await send(message)

        await self.app(out_scope, replay_receive, send_with_headers)


def install(app: Any, config: Any = None) -> MediaAudit:
    """Install ``headroom-media`` middleware and diagnostic endpoints on ``app``.

    Explicitly fails open (does NOT set ``install.fail_closed = True``).

    Environment:
    - ``HEADROOM_MEDIA_MAX_EDGE``: opt-in lossy cap on the resize long edge (pixels).
      Unset (default) resizes only to each model's native ceiling.
    - ``HEADROOM_MEDIA_GEN_AUDIT=off``: disable the passive image/video generation
      retry audit; vision optimization is unaffected.
    """
    max_edge = _max_edge_from_env()
    gen_audit = _gen_audit_enabled()
    audit = MediaAudit()
    state = getattr(app, "state", None)
    if state is not None:
        state.headroom_media_audit = audit

    app.add_middleware(MediaGuardMiddleware, audit=audit, max_edge=max_edge, gen_audit=gen_audit)

    @app.get("/headroom/media/v1/health")
    async def headroom_media_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "plugin": "headroom-media",
            "version": __version__,
            "transform_version": TRANSFORM_VERSION,
            "max_edge_override": max_edge,
            "gen_audit": gen_audit,
            "prefix_cache_preserving": True,
        }

    @app.get("/headroom/media/v1/audit")
    async def headroom_media_audit() -> dict[str, Any]:
        return audit.snapshot()

    @app.get("/headroom/media/v1/beacon-preview")
    async def headroom_media_beacon_preview() -> dict[str, Any]:
        reason = beacon_disabled_reason()
        payload = audit.beacon_summary()
        return {
            "enabled": payload is not None,
            "disabled_reason": reason,
            "payload": payload,
        }

    return audit
