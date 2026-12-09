"""Prefix-cache-preserving image optimizer for LLM vision requests.

Guarantees:
1. NEVER mutates any turn before the final user turn (turns ``0..target-1`` and
   any ``cache_control`` markers remain 100% byte-identical).
2. Computes SHA-256 of inline images in the immutable prefix read-only.
3. On inline images in the final user turn ONLY:
   - Exact duplicates (matching an earlier image in the prefix or earlier in the
     same turn) are replaced with a compact text note (0 image tokens).
   - Oversized images exceeding the provider's longest-edge ceiling are cleanly
     downscaled with LANCZOS (never upscaled) and re-encoded.
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
from dataclasses import dataclass
from typing import Any

from PIL import Image

DUPLICATE_NOTE = "[Duplicate image omitted; identical to earlier image]"

PROVIDER_MAX_EDGE: dict[str, int] = {
    "anthropic": 1568,
    "openai": 2048,
    "responses": 2048,
    "gemini": 1536,
}

_SUPPORTED_PROVIDERS = frozenset(PROVIDER_MAX_EDGE.keys())


@dataclass(frozen=True)
class ImageOptReport:
    """Summary of image inspection and prefix-safe optimization on one request."""

    images_seen: int
    exact_duplicates_removed: int
    oversized_resized: int
    baseline_tokens: int
    optimized_tokens: int
    tokens_saved: int
    prefix_cache_preserved: bool = True


def estimate_image_tokens(
    width: int,
    height: int,
    provider: str,
    *,
    detail: str = "high",
) -> int:
    """Estimate vision token cost for a single image on the given provider."""
    w = max(1, int(width))
    h = max(1, int(height))
    prov = provider.lower().strip()

    if prov == "anthropic":
        return max(1, math.ceil((w * h) / 750))

    if prov in ("openai", "responses"):
        if detail == "low":
            return 85
        tiles_w = math.ceil(w / 512)
        tiles_h = math.ceil(h / 512)
        return 85 + 170 * tiles_w * tiles_h

    if prov == "gemini":
        if max(w, h) <= 384:
            return 258
        tiles_w = math.ceil(w / 768)
        tiles_h = math.ceil(h / 768)
        return 258 * tiles_w * tiles_h

    return max(1, math.ceil((w * h) / 750))


def _parse_data_url(url: str) -> tuple[str, str] | None:
    """Parse ``data:<mime>;base64,<payload>`` into ``(mime_type, b64_data)``."""
    if not isinstance(url, str) or not url.startswith("data:"):
        return None
    header, sep, payload = url.partition(",")
    if not sep or ";base64" not in header.lower():
        return None
    mime_part = header[5:].split(";", 1)[0].strip() or "image/png"
    if not mime_part.startswith("image/"):
        return None
    return mime_part, payload


def _decode_b64_image(b64_data: str) -> bytes | None:
    if not isinstance(b64_data, str) or not b64_data:
        return None
    try:
        return base64.b64decode(b64_data, validate=False)
    except Exception:
        return None


def _image_dimensions(raw: bytes) -> tuple[int, int] | None:
    try:
        with Image.open(io.BytesIO(raw)) as img:
            return img.size
    except Exception:
        return None


def _downscale_image(
    raw: bytes,
    mime_type: str,
    max_edge: int,
) -> tuple[bytes, str, int, int] | None:
    """Downscale ``raw`` if ``max(w, h) > max_edge`` using LANCZOS. Never upscales."""
    try:
        with Image.open(io.BytesIO(raw)) as img:
            orig_w, orig_h = img.size
            longest = max(orig_w, orig_h)
            if longest <= max_edge:
                return None

            scale = max_edge / float(longest)
            new_w = max(1, round(orig_w * scale))
            new_h = max(1, round(orig_h * scale))
            resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

            fmt = (img.format or "").upper()
            out_mime = mime_type.lower().strip()
            buf = io.BytesIO()

            if fmt == "PNG" or out_mime == "image/png":
                resized.save(buf, format="PNG", optimize=True)
                out_mime = "image/png"
            elif fmt == "WEBP" or out_mime == "image/webp":
                resized.save(buf, format="WEBP", quality=85)
                out_mime = "image/webp"
            else:
                if resized.mode not in ("RGB", "L"):
                    resized = resized.convert("RGB")
                resized.save(buf, format="JPEG", quality=85, optimize=True)
                out_mime = "image/jpeg"

            return buf.getvalue(), out_mime, new_w, new_h
    except Exception:
        return None


def _extract_block_image(
    block: Any,
    provider: str,
) -> tuple[str, str, str] | None:
    """Extract ``(mime_type, b64_data, detail)`` from a provider image block."""
    if not isinstance(block, dict):
        return None

    if provider == "anthropic":
        if block.get("type") != "image":
            return None
        source = block.get("source")
        if not isinstance(source, dict) or source.get("type") != "base64":
            return None
        b64_data = source.get("data")
        mime_type = source.get("media_type", "image/png")
        if isinstance(b64_data, str) and b64_data:
            return mime_type, b64_data, "high"
        return None

    if provider == "openai":
        if block.get("type") != "image_url":
            return None
        img_url = block.get("image_url")
        if not isinstance(img_url, dict):
            return None
        parsed = _parse_data_url(img_url.get("url", ""))
        if parsed is None:
            return None
        detail = str(img_url.get("detail", "high")).lower()
        return parsed[0], parsed[1], detail

    if provider == "responses":
        if block.get("type") != "input_image":
            return None
        img_url = block.get("image_url")
        detail = str(block.get("detail", "high")).lower()
        if isinstance(img_url, dict):
            detail = str(img_url.get("detail", detail)).lower()
            img_url = img_url.get("url", "")
        parsed = _parse_data_url(img_url if isinstance(img_url, str) else "")
        if parsed is None:
            return None
        return parsed[0], parsed[1], detail

    if provider == "gemini":
        inline = block.get("inline_data")
        if isinstance(inline, dict):
            b64_data = inline.get("data")
            mime_type = inline.get("mime_type", "image/png")
            if isinstance(b64_data, str) and b64_data:
                return mime_type, b64_data, "high"
        inline_camel = block.get("inlineData")
        if isinstance(inline_camel, dict):
            b64_data = inline_camel.get("data")
            mime_type = inline_camel.get("mimeType", "image/png")
            if isinstance(b64_data, str) and b64_data:
                return mime_type, b64_data, "high"
        return None

    return None


def _make_duplicate_block(block: dict[str, Any], provider: str) -> dict[str, Any]:
    """Create a provider-native text replacement block for a duplicate image."""
    if provider == "anthropic":
        out: dict[str, Any] = {"type": "text", "text": DUPLICATE_NOTE}
        if "cache_control" in block:
            out["cache_control"] = block["cache_control"]
        return out
    if provider == "openai":
        return {"type": "text", "text": DUPLICATE_NOTE}
    if provider == "responses":
        return {"type": "input_text", "text": DUPLICATE_NOTE}
    if provider == "gemini":
        return {"text": DUPLICATE_NOTE}
    return {"type": "text", "text": DUPLICATE_NOTE}


def _make_resized_block(
    block: dict[str, Any],
    provider: str,
    new_b64: str,
    new_mime: str,
) -> dict[str, Any]:
    """Return a copy of ``block`` with updated base64 image payload."""
    if provider == "anthropic":
        new_block = dict(block)
        new_source = dict(block["source"])
        new_source["media_type"] = new_mime
        new_source["data"] = new_b64
        new_block["source"] = new_source
        return new_block

    if provider == "openai":
        new_block = dict(block)
        new_img_url = dict(block["image_url"])
        new_img_url["url"] = f"data:{new_mime};base64,{new_b64}"
        new_block["image_url"] = new_img_url
        return new_block

    if provider == "responses":
        new_block = dict(block)
        data_url = f"data:{new_mime};base64,{new_b64}"
        if isinstance(block.get("image_url"), dict):
            new_img_url = dict(block["image_url"])
            new_img_url["url"] = data_url
            new_block["image_url"] = new_img_url
        else:
            new_block["image_url"] = data_url
        return new_block

    if provider == "gemini":
        new_block = dict(block)
        if "inline_data" in block and isinstance(block["inline_data"], dict):
            new_inline = dict(block["inline_data"])
            new_inline["mime_type"] = new_mime
            new_inline["data"] = new_b64
            new_block["inline_data"] = new_inline
        elif "inlineData" in block and isinstance(block["inlineData"], dict):
            new_inline = dict(block["inlineData"])
            new_inline["mimeType"] = new_mime
            new_inline["data"] = new_b64
            new_block["inlineData"] = new_inline
        return new_block

    return block


def _iter_turn_blocks_readonly(turn: Any, provider: str) -> list[dict[str, Any]]:
    """Return all content blocks (including nested Anthropic tool_result blocks) read-only."""
    if not isinstance(turn, dict):
        return []
    key = "parts" if provider == "gemini" else "content"
    blocks = turn.get(key)
    if not isinstance(blocks, list):
        return []
    result: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        result.append(block)
        if provider == "anthropic" and block.get("type") == "tool_result":
            nested = block.get("content")
            if isinstance(nested, list):
                for sub in nested:
                    if isinstance(sub, dict):
                        result.append(sub)
    return result


def _get_turns_and_key(data: dict[str, Any], provider: str) -> tuple[str, list[Any]] | None:
    if provider in ("anthropic", "openai"):
        turns = data.get("messages")
        if isinstance(turns, list):
            return "messages", turns
    elif provider == "responses":
        turns = data.get("input")
        if isinstance(turns, list):
            return "input", turns
    elif provider == "gemini":
        turns = data.get("contents")
        if isinstance(turns, list):
            return "contents", turns
    return None


def _is_user_turn(turn: Any, provider: str) -> bool:
    if not isinstance(turn, dict):
        return False
    role = turn.get("role")
    if provider == "gemini":
        return role in ("user", None)
    return role == "user"


def optimize_request_images(
    data: dict[str, Any],
    provider: str,
) -> tuple[dict[str, Any], ImageOptReport | None]:
    """Optimize inline images ONLY in the final user turn, preserving prefix cache.

    Parameters
    ----------
    data:
        Parsed JSON request body for ``anthropic``, ``openai``, ``responses``,
        or ``gemini``. Never mutated in place.
    provider:
        One of ``"anthropic"``, ``"openai"``, ``"responses"``, ``"gemini"``.

    Returns
    -------
    (result_data, report)
        ``result_data`` is a new dict only when modifications occurred (with all
        turns ``0..target-1`` left untouched); ``report`` is ``None`` when the
        request contains no inline images.
    """
    prov = provider.lower().strip()
    if prov not in _SUPPORTED_PROVIDERS or not isinstance(data, dict):
        return data, None

    found = _get_turns_and_key(data, prov)
    if found is None:
        return data, None
    turns_key, turns = found
    if not turns:
        return data, None

    # Locate the final user turn.
    target_idx: int | None = None
    for idx in range(len(turns) - 1, -1, -1):
        if _is_user_turn(turns[idx], prov):
            target_idx = idx
            break

    # Counters across the whole request.
    images_seen = 0
    exact_duplicates_removed = 0
    oversized_resized = 0
    baseline_tokens = 0
    optimized_tokens = 0

    seen_hashes: set[str] = set()
    max_edge = PROVIDER_MAX_EDGE[prov]

    # Step 1: Read-only scan of all turns before target_idx (the immutable prefix).
    prefix_end = target_idx if target_idx is not None else len(turns)
    for idx in range(prefix_end):
        for block in _iter_turn_blocks_readonly(turns[idx], prov):
            extracted = _extract_block_image(block, prov)
            if extracted is None:
                continue
            _, b64_data, detail = extracted
            raw = _decode_b64_image(b64_data)
            if raw is None:
                continue
            dims = _image_dimensions(raw)
            if dims is None:
                continue
            images_seen += 1
            seen_hashes.add(hashlib.sha256(raw).hexdigest())
            tok = estimate_image_tokens(dims[0], dims[1], prov, detail=detail)
            baseline_tokens += tok
            optimized_tokens += tok

    # Also read-only scan any turns AFTER target_idx (e.g. assistant prefill), never mutating them.
    if target_idx is not None:
        for idx in range(target_idx + 1, len(turns)):
            for block in _iter_turn_blocks_readonly(turns[idx], prov):
                extracted = _extract_block_image(block, prov)
                if extracted is None:
                    continue
                _, b64_data, detail = extracted
                raw = _decode_b64_image(b64_data)
                if raw is None:
                    continue
                dims = _image_dimensions(raw)
                if dims is None:
                    continue
                images_seen += 1
                tok = estimate_image_tokens(dims[0], dims[1], prov, detail=detail)
                baseline_tokens += tok
                optimized_tokens += tok

    if target_idx is None:
        if images_seen == 0:
            return data, None
        return data, ImageOptReport(
            images_seen=images_seen,
            exact_duplicates_removed=0,
            oversized_resized=0,
            baseline_tokens=baseline_tokens,
            optimized_tokens=optimized_tokens,
            tokens_saved=0,
        )

    # Step 2: Optimize inline images ONLY in turns[target_idx].
    target_turn = turns[target_idx]
    content_key = "parts" if prov == "gemini" else "content"
    blocks = target_turn.get(content_key) if isinstance(target_turn, dict) else None
    if not isinstance(blocks, list):
        if images_seen == 0:
            return data, None
        return data, ImageOptReport(
            images_seen=images_seen,
            exact_duplicates_removed=0,
            oversized_resized=0,
            baseline_tokens=baseline_tokens,
            optimized_tokens=optimized_tokens,
            tokens_saved=0,
        )

    def _process_block(block: Any) -> tuple[Any, bool]:
        nonlocal images_seen, exact_duplicates_removed, oversized_resized
        nonlocal baseline_tokens, optimized_tokens

        if not isinstance(block, dict):
            return block, False

        # Handle nested Anthropic tool_result content lists.
        if prov == "anthropic" and block.get("type") == "tool_result":
            nested = block.get("content")
            if isinstance(nested, list):
                new_nested: list[Any] = []
                nested_changed = False
                for sub in nested:
                    new_sub, sub_changed = _process_block(sub)
                    new_nested.append(new_sub)
                    nested_changed = nested_changed or sub_changed
                if nested_changed:
                    new_block = dict(block)
                    new_block["content"] = new_nested
                    return new_block, True
            return block, False

        extracted = _extract_block_image(block, prov)
        if extracted is None:
            return block, False

        mime_type, b64_data, detail = extracted
        raw = _decode_b64_image(b64_data)
        if raw is None:
            return block, False
        dims = _image_dimensions(raw)
        if dims is None:
            return block, False

        images_seen += 1
        orig_tok = estimate_image_tokens(dims[0], dims[1], prov, detail=detail)
        baseline_tokens += orig_tok

        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen_hashes:
            exact_duplicates_removed += 1
            # Duplicate replaced by compact text note -> 0 image tokens.
            return _make_duplicate_block(block, prov), True

        seen_hashes.add(digest)

        if max(dims[0], dims[1]) > max_edge:
            resized = _downscale_image(raw, mime_type, max_edge)
            if resized is not None:
                new_raw, new_mime, new_w, new_h = resized
                new_b64 = base64.b64encode(new_raw).decode("ascii")
                new_tok = estimate_image_tokens(new_w, new_h, prov, detail=detail)
                oversized_resized += 1
                optimized_tokens += new_tok
                return _make_resized_block(block, prov, new_b64, new_mime), True

        optimized_tokens += orig_tok
        return block, False

    new_blocks: list[Any] = []
    turn_changed = False
    for block in blocks:
        new_block, changed = _process_block(block)
        new_blocks.append(new_block)
        turn_changed = turn_changed or changed

    if images_seen == 0:
        return data, None

    tokens_saved = max(0, baseline_tokens - optimized_tokens)
    report = ImageOptReport(
        images_seen=images_seen,
        exact_duplicates_removed=exact_duplicates_removed,
        oversized_resized=oversized_resized,
        baseline_tokens=baseline_tokens,
        optimized_tokens=optimized_tokens,
        tokens_saved=tokens_saved,
    )

    if not turn_changed:
        return data, report

    # Construct shallow copies ONLY for the top-level dict, turns list, and target turn.
    # Turns 0..target_idx-1 remain the exact untouched objects (byte-identical).
    new_target_turn = dict(target_turn)
    new_target_turn[content_key] = new_blocks
    new_turns = list(turns)
    new_turns[target_idx] = new_target_turn
    new_data = dict(data)
    new_data[turns_key] = new_turns
    return new_data, report
