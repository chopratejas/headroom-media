"""Prefix-cache-preserving image optimizer for LLM vision requests.

Prefix-monotonicity (safe in Headroom ``cache_mode``):
- Applies a strictly left-to-right, stateless, deterministic transform across
  all turns so that for any growing conversation transcript
  ``T_k = [m_0, ..., m_k]`` replayed by the client:
      ``optimize(T_k)[:k] == optimize(T_{k-1})``  (byte-identical)
- The guarantee holds for a fixed ``TRANSFORM_VERSION``, configuration
  (``max_edge``), model id, and Pillow encoder. Changing any of these can change
  the bytes sent upstream and costs one prompt-cache miss for the conversation.
- Resize targets default to each model's documented native ceiling (the size the
  provider would downscale to anyway), so the model sees the same pixels it
  would have seen without this plugin. A lower ``max_edge`` is an opt-in,
  lossy cost/accuracy trade-off.
- Never modifies ``cache_control`` markers, tool IDs, or non-image blocks.
- Supports all major coding & agent harnesses:
  - Claude Code / Anthropic ``/v1/messages`` (``user`` + nested ``tool_result``)
  - Codex CLI / OpenAI Responses ``/v1/responses`` (``user``, ``function_call_output``,
    ``computer_call_output``)
  - OpenCode / Cursor / Cline / OpenAI Chat ``/v1/chat/completions`` (``user`` + ``tool``)
  - Gemini CLI ``:generateContent`` / ``:streamGenerateContent`` (``inline_data``,
    ``inlineData``, and nested ``functionResponse.parts``)
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import re
import warnings
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageOps

DUPLICATE_NOTE = "[Duplicate image omitted; identical to earlier image]"
DUPLICATE_PDF_NOTE = "[Duplicate PDF document omitted; identical to earlier document]"
_PDF_PAGE_RE = re.compile(rb"/Type\s*/Page\b(?!s)")
_PDF_TOKENS_PER_PAGE: dict[str, int] = {
    "anthropic": 1500,
    "openai": 1200,
    "responses": 1200,
    "gemini": 258,
}

# Bump whenever a change alters the bytes this module emits for the same input
# and configuration (resize rule, encoder settings, duplicate notes). Clients see
# it in the ``x-headroom-media-transform-version`` response header.
TRANSFORM_VERSION = "2"

# Fallback resize targets used when the request's model is unknown. These are
# chosen targets, not provider limits: for known models ``image_target`` returns
# the model's documented native ceiling instead.
DEFAULT_TARGET_EDGE: dict[str, int] = {
    "anthropic": 2576,
    "openai": 2048,
    "responses": 2048,
    "gemini": 1536,
}

# Pre-0.2 fixed targets, kept unchanged for API compatibility. Deprecated: these
# were chosen targets, not provider ceilings; use ``image_target`` instead.
_LEGACY_PROVIDER_MAX_EDGE: dict[str, int] = {
    "anthropic": 1568,
    "openai": 2048,
    "responses": 2048,
    "gemini": 1536,
}


def __getattr__(name: str) -> Any:
    if name == "PROVIDER_MAX_EDGE":
        warnings.warn(
            "PROVIDER_MAX_EDGE is deprecated: its values are fixed targets, not provider limits; "
            "use image_target(provider, model) or DEFAULT_TARGET_EDGE",
            DeprecationWarning,
            stacklevel=2,
        )
        return dict(_LEGACY_PROVIDER_MAX_EDGE)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

_SUPPORTED_PROVIDERS = frozenset(DEFAULT_TARGET_EDGE.keys())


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

# Anthropic vision tiers (platform.claude.com/docs/en/build-with-claude/vision):
# Claude 4.7 and later process up to 2576px / 4784 visual tokens; earlier models
# up to 1568px / 1568 tokens. One visual token is a 28x28 patch.
_CLAUDE_HIGH_RES = (2576, 4784)
_CLAUDE_STANDARD = (1568, 1568)
_CLAUDE_PATCH_PX = 28
_CLAUDE_VERSION_RE = re.compile(r"claude-(?:(?:opus|sonnet|haiku)-)?(\d+)(?:[-.](\d{1,2}))?(?![\d])")

# OpenAI patch models (developers.openai.com/api/docs/guides/images-vision):
# 32px patches, billed at ceil(patches * 1.2); images over 30,000 patches after
# resizing are rejected. Values: (max_edge, max_patches or None).
_OPENAI_PATCH_PX = 32
_OPENAI_PATCH_MULTIPLIER = 1.2
_OPENAI_MAX_PATCHES = 30_000
_OPENAI_PATCH_LIMITS: tuple[tuple[str, dict[str, tuple[int, int | None]]], ...] = (
    ("gpt-5.6", {"low": (512, None), "high": (2048, 2500), "original": (65535, None), "auto": (65535, None)}),
    ("gpt-5.5", {"low": (512, None), "high": (2048, 2500), "original": (6000, 10000), "auto": (6000, 10000)}),
    # gpt-5.4 "low" really is 2048px / 6144 patches per the docs (can exceed "high").
    ("gpt-5.4", {"low": (2048, 6144), "high": (2048, 2500), "original": (6000, 10000), "auto": (2048, 2500)}),
    ("gpt-5.2", {"low": (2048, 6144), "high": (2048, 6144), "original": (2048, 6144), "auto": (2048, 6144)}),
)


@dataclass(frozen=True)
class ImageTarget:
    """Largest image a model processes natively: long edge plus optional patch budget."""

    max_edge: int
    max_patches: int | None = None
    patch_px: int = 1


def _is_claude_high_res(model: str | None) -> bool:
    """Return True unless ``model`` is a known pre-4.7 Claude model (unknown -> high-res)."""
    if not model:
        return True
    m = _CLAUDE_VERSION_RE.search(model.lower())
    if m is None:
        return True
    major = int(m.group(1))
    minor = int(m.group(2)) if m.group(2) else 0
    return (major, minor) >= (4, 7)


def _openai_patch_limit(model: str | None, detail: str) -> tuple[int, int | None] | None:
    name = (model or "").lower().rsplit("/", 1)[-1]  # drop router prefixes like "openai/"
    for prefix, limits in _OPENAI_PATCH_LIMITS:
        if name.startswith(prefix):
            return limits.get(detail, limits["auto"])
    return None


def image_target(
    provider: str,
    model: str | None = None,
    *,
    detail: str = "auto",
    max_edge: int | None = None,
) -> ImageTarget:
    """Resize target for one image: the model's native ceiling, capped by ``max_edge``.

    Without ``max_edge`` the target is the size the provider would downscale to
    anyway, so resizing changes payload size but not what the model sees.
    ``max_edge`` lowers the long edge further (lossy, opt-in).
    """
    prov = provider.lower().strip()
    target = ImageTarget(DEFAULT_TARGET_EDGE.get(prov, 2048))
    if prov == "anthropic":
        edge, tokens = _CLAUDE_HIGH_RES if _is_claude_high_res(model) else _CLAUDE_STANDARD
        target = ImageTarget(edge, tokens, _CLAUDE_PATCH_PX)
    elif prov in ("openai", "responses"):
        limit = _openai_patch_limit(model, detail)
        if limit is not None:
            target = ImageTarget(limit[0], limit[1] or _OPENAI_MAX_PATCHES, _OPENAI_PATCH_PX)
    if max_edge is not None and max_edge < target.max_edge:
        target = ImageTarget(max_edge, target.max_patches, target.patch_px)
    return target


def _fits(width: int, height: int, target: ImageTarget) -> bool:
    if max(width, height) > target.max_edge:
        return False
    if target.max_patches is None:
        return True
    p = target.patch_px
    return math.ceil(width / p) * math.ceil(height / p) <= target.max_patches


def fit_size(width: int, height: int, target: ImageTarget) -> tuple[int, int]:
    """Largest aspect-preserving size within ``target``; never upscales.

    Matches Anthropic's documented resize rule (reference ``resized_size`` in the
    vision-coordinates guide), so an image resized here is not resized again by
    the API and returned coordinates refer to the same pixel grid.
    """
    if _fits(width, height, target):
        return width, height
    if height > width:
        h, w = fit_size(height, width, target)
        return w, h
    aspect = width / height
    lo, hi = 1, width  # lo always fits; hi never fits
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if _fits(mid, max(round(mid / aspect), 1), target):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


# Hard upstream limits: requests beyond these are rejected, not resized.
_CLAUDE_MAX_DIMENSION_PX = 8000
_CLAUDE_MAX_IMAGE_B64_BYTES = 10 * 1024 * 1024


def _provider_rejects(b64_len: int, dims: tuple[int, int], provider: str) -> bool:
    """Return True when the provider would reject (not downscale) this image as sent."""
    w, h = dims
    if provider == "anthropic":
        return max(w, h) > _CLAUDE_MAX_DIMENSION_PX or b64_len > _CLAUDE_MAX_IMAGE_B64_BYTES
    if provider in ("openai", "responses"):
        return math.ceil(w / _OPENAI_PATCH_PX) * math.ceil(h / _OPENAI_PATCH_PX) > _OPENAI_MAX_PATCHES
    return False


def _image_dedup_key(raw: bytes, detail: str) -> str:
    """Exact-duplicate key: image bytes plus the requested detail (OpenAI resolution mode)."""
    return f"{hashlib.sha256(raw).hexdigest()}|{detail}"


def estimate_image_tokens(
    width: int,
    height: int,
    provider: str,
    *,
    detail: str = "auto",
    model: str | None = None,
) -> int:
    """Estimate billed vision tokens for one image after the provider's own resize."""
    w = max(1, int(width))
    h = max(1, int(height))
    prov = provider.lower().strip()

    if prov == "anthropic":
        target = image_target(prov, model)
        fw, fh = fit_size(w, h, target)
        return math.ceil(fw / _CLAUDE_PATCH_PX) * math.ceil(fh / _CLAUDE_PATCH_PX)

    if prov in ("openai", "responses"):
        if _openai_patch_limit(model, detail) is not None:
            fw, fh = fit_size(w, h, image_target(prov, model, detail=detail))
            patches = math.ceil(fw / _OPENAI_PATCH_PX) * math.ceil(fh / _OPENAI_PATCH_PX)
            return math.ceil(patches * _OPENAI_PATCH_MULTIPLIER)
        # Tile-based models (gpt-4o family): fit 2048x2048, then shortest side 768.
        if detail == "low":
            return 85
        fw, fh = fit_size(w, h, ImageTarget(2048))
        short = min(fw, fh)
        if short > 768:
            scale = 768 / short
            fw, fh = math.floor(fw * scale), math.floor(fh * scale)
        return 85 + 170 * math.ceil(fw / 512) * math.ceil(fh / 512)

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
    """Header-only dimension lookup (never decodes PNG pixels via getexif())."""
    try:
        with Image.open(io.BytesIO(raw)) as img:
            return img.size
    except Exception:
        return None


def _downscale_image(
    raw: bytes,
    mime_type: str,
    target: ImageTarget,
) -> tuple[bytes, str, int, int] | None:
    """Downscale ``raw`` to ``fit_size(target)`` using LANCZOS. Never upscales."""
    try:
        with Image.open(io.BytesIO(raw)) as img:
            # Never corrupt animated GIF/WebP/APNG frames into a single static frame.
            if getattr(img, "is_animated", False) or getattr(img, "n_frames", 1) > 1:
                return None

            fmt = (img.format or "").upper()
            transposed = ImageOps.exif_transpose(img)
            orig_w, orig_h = transposed.size
            new_w, new_h = fit_size(orig_w, orig_h, target)
            if (new_w, new_h) == (orig_w, orig_h):
                return None

            resized = transposed.resize((new_w, new_h), Image.Resampling.LANCZOS)

            out_mime = mime_type.lower().strip()
            buf = io.BytesIO()

            if fmt == "PNG" or out_mime == "image/png":
                resized.save(buf, format="PNG", optimize=True)
                out_mime = "image/png"
            elif fmt == "WEBP" or out_mime == "image/webp":
                resized.save(buf, format="WEBP", quality=85)
                out_mime = "image/webp"
            elif fmt == "GIF" or out_mime == "image/gif":
                resized.save(buf, format="GIF", optimize=True)
                out_mime = "image/gif"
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
        detail = str(img_url.get("detail", "auto")).lower()
        return parsed[0], parsed[1], detail

    if provider == "responses":
        btype = block.get("type")
        if btype not in ("input_image", "computer_screenshot"):
            return None
        img_url = block.get("image_url")
        detail = str(block.get("detail", "auto")).lower()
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


def _estimate_pdf_tokens(raw: bytes, provider: str) -> int:
    """Conservatively estimate token cost of an inline PDF document."""
    pages = max(1, len(_PDF_PAGE_RE.findall(raw)))
    per_page = _PDF_TOKENS_PER_PAGE.get(provider.lower().strip(), 1500)
    return pages * per_page


def _parse_pdf_data_url(url: str) -> str | None:
    """Extract base64 payload from ``data:application/pdf;base64,<payload>``."""
    if not isinstance(url, str) or not url.startswith("data:"):
        return None
    header, sep, payload = url.partition(",")
    if not sep or ";base64" not in header.lower():
        return None
    mime_part = header[5:].split(";", 1)[0].strip().lower()
    if mime_part != "application/pdf":
        return None
    return payload or None


def _extract_block_pdf(block: Any, provider: str) -> str | None:
    """Extract base64 PDF payload from a provider document/file block."""
    if not isinstance(block, dict):
        return None

    if provider == "anthropic":
        if block.get("type") != "document":
            return None
        source = block.get("source")
        if not isinstance(source, dict) or source.get("type") != "base64":
            return None
        if str(source.get("media_type", "")).lower().strip() != "application/pdf":
            return None
        b64_data = source.get("data")
        return b64_data if isinstance(b64_data, str) and b64_data else None

    if provider == "openai":
        if block.get("type") != "file":
            return None
        fobj = block.get("file")
        if not isinstance(fobj, dict):
            return None
        return _parse_pdf_data_url(fobj.get("file_data", ""))

    if provider == "responses":
        if block.get("type") != "input_file":
            return None
        return _parse_pdf_data_url(block.get("file_data", ""))

    if provider == "gemini":
        for key, mime_key in (("inline_data", "mime_type"), ("inlineData", "mimeType")):
            inline = block.get(key)
            if isinstance(inline, dict) and str(inline.get(mime_key, "")).lower().strip() == "application/pdf":
                b64_data = inline.get("data")
                if isinstance(b64_data, str) and b64_data:
                    return b64_data
        return None

    return None


def _pdf_dedup_key(block: dict[str, Any], raw_pdf: bytes, provider: str) -> str:
    """Build a dedup key combining PDF bytes + provider-specific semantic settings."""
    digest = hashlib.sha256(raw_pdf).hexdigest()
    if provider == "anthropic":
        title = block.get("title") or ""
        context = block.get("context") or ""
        citations = block.get("citations")
        cit_enabled = bool(isinstance(citations, dict) and citations.get("enabled"))
        return f"{digest}|t={title}|c={context}|cit={int(cit_enabled)}"
    if provider == "responses":
        detail = str(block.get("detail", "auto")).lower().strip()
        filename = str(block.get("filename", ""))
        return f"{digest}|d={detail}|f={filename}"
    if provider == "openai":
        fobj = block.get("file") if isinstance(block.get("file"), dict) else {}
        filename = str(fobj.get("filename", ""))
        return f"{digest}|f={filename}"
    return digest


def _make_duplicate_pdf_block(block: dict[str, Any], provider: str) -> dict[str, Any]:
    """Create a replacement block for a duplicate PDF.

    For Anthropic, replaces with a tiny ``type="document"`` plain-text source
    so Anthropic's ``document_index`` numbering stays 100% aligned even when
    citations are enabled on other documents in the request.
    """
    if provider == "anthropic":
        out: dict[str, Any] = {
            "type": "document",
            "source": {
                "type": "text",
                "media_type": "text/plain",
                "data": DUPLICATE_PDF_NOTE,
            },
        }
        if "title" in block:
            out["title"] = block["title"]
        if "context" in block:
            out["context"] = block["context"]
        # Anthropic requires citations on all documents or none; keep the setting.
        if "citations" in block:
            out["citations"] = block["citations"]
        if "cache_control" in block:
            out["cache_control"] = block["cache_control"]
        return out
    return _make_duplicate_block(block, provider, note=DUPLICATE_PDF_NOTE)


def _make_duplicate_block(
    block: dict[str, Any],
    provider: str,
    *,
    note: str = DUPLICATE_NOTE,
) -> dict[str, Any]:
    """Create a provider-native text replacement block for a duplicate image or PDF."""
    if provider == "anthropic":
        out: dict[str, Any] = {"type": "text", "text": note}
        if "cache_control" in block:
            out["cache_control"] = block["cache_control"]
        return out
    if provider == "openai":
        return {"type": "text", "text": note}
    if provider == "responses":
        return {"type": "input_text", "text": note}
    if provider == "gemini":
        return {"text": note}
    return {"type": "text", "text": note}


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


def _is_optimizable_turn(turn: Any, provider: str) -> bool:
    """Return True if ``turn`` can carry user or tool-returned images."""
    if not isinstance(turn, dict):
        return False
    role = turn.get("role")
    if provider == "anthropic":
        return role == "user"
    if provider == "openai":
        return role in ("user", "tool")
    if provider == "responses":
        if turn.get("type") in ("function_call_output", "computer_call_output"):
            return True
        return role in ("user", "tool")
    if provider == "gemini":
        return role in ("user", "tool", "function", None)
    return False


def optimize_request_images(
    data: dict[str, Any],
    provider: str,
    *,
    max_edge: int | None = None,
) -> tuple[dict[str, Any], ImageOptReport | None]:
    """Deterministically optimize inline images left-to-right, preserving prefix cache.

    Because the transform is strictly left-to-right and deterministic (same raw
    input bytes always produce the exact same output bytes, and duplicate
    detection depends only on earlier turns), growing client transcripts satisfy
    ``optimize(T_k)[:k] == optimize(T_{k-1})`` bit-for-bit. This preserves
    prompt prefix caches across every turn — even when clients replay raw
    transcripts in Headroom ``cache_mode``.

    Supports Claude Code (Anthropic ``/v1/messages`` + ``tool_result``), Codex CLI
    (OpenAI ``/v1/responses`` + ``function_call_output`` + ``computer_call_output``),
    OpenCode / Cursor / Cline (OpenAI ``/v1/chat/completions`` ``user`` + ``tool``),
    and Gemini CLI (``:generateContent`` + ``functionResponse``).

    Oversized images are resized to ``image_target(provider, data["model"])``:
    the model's native ceiling by default, or lower when ``max_edge`` is set.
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

    images_seen = 0
    exact_duplicates_removed = 0
    oversized_resized = 0
    baseline_tokens = 0
    optimized_tokens = 0

    seen_hashes: set[str] = set()
    seen_pdf_hashes: set[str] = set()
    model = data.get("model") if isinstance(data.get("model"), str) else None

    def _process_block(block: Any, *, allow_duplicate_note: bool = True) -> tuple[Any, bool]:
        nonlocal images_seen, exact_duplicates_removed, oversized_resized
        nonlocal baseline_tokens, optimized_tokens

        if not isinstance(block, dict):
            return block, False

        # Claude Code / Anthropic nested tool_result content lists.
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

        # Gemini CLI nested functionResponse / function_response multimodal parts.
        # Gemini FunctionResponsePart only accepts media (inlineData/fileData), never text notes.
        if prov == "gemini":
            for fr_key in ("functionResponse", "function_response"):
                fr = block.get(fr_key)
                if isinstance(fr, dict) and isinstance(fr.get("parts"), list):
                    new_parts: list[Any] = []
                    parts_changed = False
                    for sub in fr["parts"]:
                        new_sub, sub_changed = _process_block(sub, allow_duplicate_note=False)
                        new_parts.append(new_sub)
                        parts_changed = parts_changed or sub_changed
                    if parts_changed:
                        new_block = dict(block)
                        new_fr = dict(fr)
                        new_fr["parts"] = new_parts
                        new_block[fr_key] = new_fr
                        return new_block, True
                    return block, False

        # Exact-duplicate inline PDF deduplication across turns (first copy stays untouched).
        pdf_b64 = _extract_block_pdf(block, prov)
        if pdf_b64 is not None:
            raw_pdf = _decode_b64_image(pdf_b64)
            if raw_pdf is None:
                return block, False
            images_seen += 1
            pdf_tok = _estimate_pdf_tokens(raw_pdf, prov)
            baseline_tokens += pdf_tok
            pdf_key = _pdf_dedup_key(block, raw_pdf, prov)
            if allow_duplicate_note and pdf_key in seen_pdf_hashes:
                exact_duplicates_removed += 1
                return _make_duplicate_pdf_block(block, prov), True
            seen_pdf_hashes.add(pdf_key)
            optimized_tokens += pdf_tok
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
        orig_tok = estimate_image_tokens(dims[0], dims[1], prov, detail=detail, model=model)
        baseline_tokens += orig_tok

        digest = _image_dedup_key(raw, detail)
        if allow_duplicate_note and digest in seen_hashes:
            exact_duplicates_removed += 1
            return _make_duplicate_block(block, prov), True

        seen_hashes.add(digest)

        target = image_target(prov, model, detail=detail, max_edge=max_edge)
        if not _fits(dims[0], dims[1], target):
            resized = _downscale_image(raw, mime_type, target)
            if resized is not None:
                new_raw, new_mime, new_w, new_h = resized
                native = image_target(prov, model, detail=detail) == target
                rejected = _provider_rejects(len(b64_data), dims, prov)
                if native and not rejected and len(new_raw) >= len(raw):
                    # The provider downscales to the same size itself; a re-encode that
                    # is no smaller (e.g. an already heavily compressed JPEG) only costs bytes.
                    optimized_tokens += orig_tok
                    return block, False
                new_b64 = base64.b64encode(new_raw).decode("ascii")
                new_tok = estimate_image_tokens(new_w, new_h, prov, detail=detail, model=model)
                oversized_resized += 1
                optimized_tokens += new_tok
                return _make_resized_block(block, prov, new_b64, new_mime), True

        optimized_tokens += orig_tok
        return block, False

    def _process_turn(turn: Any) -> tuple[Any, bool]:
        nonlocal images_seen, baseline_tokens, optimized_tokens
        if not isinstance(turn, dict):
            return turn, False

        # Non-user/tool turns (assistant/model/system) are scanned read-only.
        if not _is_optimizable_turn(turn, prov):
            for block in _iter_turn_blocks_readonly(turn, prov):
                pdf_b64 = _extract_block_pdf(block, prov)
                if pdf_b64 is not None:
                    raw_pdf = _decode_b64_image(pdf_b64)
                    if raw_pdf is not None:
                        images_seen += 1
                        seen_pdf_hashes.add(_pdf_dedup_key(block, raw_pdf, prov))
                        pdf_tok = _estimate_pdf_tokens(raw_pdf, prov)
                        baseline_tokens += pdf_tok
                        optimized_tokens += pdf_tok
                    continue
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
                seen_hashes.add(_image_dedup_key(raw, detail))
                tok = estimate_image_tokens(dims[0], dims[1], prov, detail=detail, model=model)
                baseline_tokens += tok
                optimized_tokens += tok
            return turn, False

        # Codex CLI / OpenAI Responses: function_call_output (list output)
        if prov == "responses" and turn.get("type") == "function_call_output":
            output = turn.get("output")
            if isinstance(output, list):
                new_output: list[Any] = []
                changed = False
                for sub in output:
                    new_sub, sub_changed = _process_block(sub)
                    new_output.append(new_sub)
                    changed = changed or sub_changed
                if changed:
                    new_turn = dict(turn)
                    new_turn["output"] = new_output
                    return new_turn, True
            return turn, False

        # Codex / OpenAI Responses CUA: computer_call_output MUST keep original dimensions
        # so returned desktop click coordinates remain valid in the client's coordinate space.
        if prov == "responses" and turn.get("type") == "computer_call_output":
            output = turn.get("output")
            if isinstance(output, dict) and output.get("type") == "computer_screenshot":
                extracted = _extract_block_image(output, prov)
                if extracted is not None:
                    _, b64_data, detail = extracted
                    raw = _decode_b64_image(b64_data)
                    if raw is not None:
                        dims = _image_dimensions(raw)
                        if dims is not None:
                            images_seen += 1
                            seen_hashes.add(_image_dedup_key(raw, detail))
                            tok = estimate_image_tokens(dims[0], dims[1], prov, detail=detail, model=model)
                            baseline_tokens += tok
                            optimized_tokens += tok
            return turn, False

        content_key = "parts" if prov == "gemini" else "content"
        blocks = turn.get(content_key)
        if not isinstance(blocks, list):
            return turn, False

        new_blocks: list[Any] = []
        turn_changed = False
        for block in blocks:
            new_block, changed = _process_block(block)
            new_blocks.append(new_block)
            turn_changed = turn_changed or changed

        if not turn_changed:
            return turn, False

        new_turn = dict(turn)
        new_turn[content_key] = new_blocks
        return new_turn, True

    new_turns: list[Any] = []
    any_changed = False
    for turn in turns:
        new_turn, changed = _process_turn(turn)
        new_turns.append(new_turn)
        any_changed = any_changed or changed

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

    if not any_changed:
        return data, report

    new_data = dict(data)
    new_data[turns_key] = new_turns
    return new_data, report
