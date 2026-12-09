# headroom-media

Standalone, lightweight open-source Headroom plugin providing a **strictly prefix-cache-preserving** media optimization layer, basic uniform video inspection, and content-free beacon telemetry.

## Guarantees

1. **Prefix-Cache Preservation**: Never mutates any turn before the final user turn (`turns[0..target-1]` and all `cache_control` markers remain 100% byte-identical — safe even in Headroom `cache_mode`).
2. **Exact-Duplicate Removal**: Computes SHA-256 of inline images in the immutable prefix read-only. If an image in the final user turn matches an earlier image (in the prefix or earlier in the same turn), it is replaced with `[Duplicate image omitted; identical to earlier image]` (0 image tokens).
3. **Oversized Image Guard**: Downscales inline images in the final user turn that exceed provider ceilings (`1568px` Anthropic, `2048px` OpenAI / Responses, `1536px` Gemini) using `LANCZOS` (never upscales).
4. **Content-Free Audit & Beacon**: Passive generation auditing (`/v1/images/*`, `/v1/videos/*`) detects local retry clusters via 64-bit SimHash over a 120-second sliding window — raw prompt text is never stored. Respects `HEADROOM_BEACON=off`, `HEADROOM_TELEMETRY=off`, `DO_NOT_TRACK=1`, and offline mode.
5. **Fail-Open OSS Extension**: Registered via the `headroom.proxy_extension` entry point (`media = "headroom_media.extension:install"`).

## Installation

```bash
pip install headroom-media
# With video inspection (PyAV) and FastAPI proxy middleware:
pip install "headroom-media[video,proxy]"
```

## Enabling in Headroom Proxy

```bash
HEADROOM_PROXY_EXTENSIONS=media headroom proxy
```

### Diagnostic Endpoints

- `GET /headroom/media/v1/health`
- `GET /headroom/media/v1/audit`
- `GET /headroom/media/v1/beacon-preview`

### Response Headers (Vision Requests)

- `X-Headroom-Media-Tokens-Saved`
- `X-Headroom-Media-Prefix-Cache-Preserved: true`

## CLI Usage

```bash
headroom-media probe demo.mp4
headroom-media frames demo.mp4 --max-frames 6 --out-dir ./frames
headroom-media beacon-preview
```
