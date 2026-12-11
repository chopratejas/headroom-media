# headroom-media

**Prefix-cache-friendly OSS media optimizer for [Headroom](https://github.com/headroomlabs-ai/headroom).**

`headroom-media` is a small, auditable Apache-2.0 proxy extension (`headroom.proxy_extension`) for **Claude Code, Codex CLI, Gemini CLI, OpenCode, Cursor, and Cline**. It drops exact-duplicate images and PDFs across turns and shrinks oversized images to the size the model would process anyway, using a deterministic left-to-right transform so the prompt prefix cache keeps hitting.

## What it does

1. **Exact-duplicate omission.** An image (SHA-256 of its bytes) or PDF that already appeared earlier in the request is replaced by a short text note. The first copy is kept. This is where billed-token savings come from.
2. **Resize to the model's native ceiling (default).** Providers downscale large images server-side. `headroom-media` does that downscale before upload, using the provider's documented rule, so the model sees the same pixel grid it would have seen and returned click coordinates mean the same thing. This saves upload bytes and latency and rescues images the API would reject (for example base64 images over 10 MB), but it does **not** reduce billed tokens on its own.
3. **Optional lossy cap.** `HEADROOM_MEDIA_MAX_EDGE=<px>` (or `optimize_request_images(..., max_edge=...)`) resizes below the native ceiling. That cuts tokens, but the model sees fewer pixels; see the grounding results below before enabling it for UI screenshots.
4. **Multi-harness support:** Anthropic `/v1/messages` (incl. nested `tool_result` images), OpenAI Responses (`/v1/responses`, Codex `function_call_output`; `computer_call_output` screenshots are never resized), OpenAI Chat (`user` + `tool` roles), Gemini `:generateContent` / `:streamGenerateContent` (incl. `functionResponse.parts`). Honors `X-Headroom-Bypass` / `X-Headroom-Skip` / `X-Headroom-Mode: passthrough` and fails open.
5. **Video CLI (`headroom-media[video]`):** `headroom-media probe <video>` (1-FPS token estimate) and `headroom-media frames <video>`.

### Resize targets (defaults)

These are the provider's own documented processing limits, not limits we chose (checked 2026-12-10):

| Provider / model | Default target | Source |
|---|---|---|
| Claude 4.7 and later (incl. Sonnet 5 / 5.5, Opus 5 / 5.5, Haiku 5.5, Fable, Mythos) | 2576 px long edge **and** 4784 visual tokens (28x28 px each) | [Claude vision](https://platform.claude.com/docs/en/build-with-claude/vision) |
| Earlier Claude models (Sonnet 4.6, Haiku 4.5, Opus 4.6, ...) | 1568 px **and** 1568 visual tokens | same |
| Unknown Claude model id | treated as 2576 / 4784 (never below either tier) | |
| OpenAI gpt-5.6 / gpt-5.5, `detail: high` | fit 2048 px and 2500 patches (32x32 px) | [OpenAI images & vision](https://developers.openai.com/api/docs/guides/images-vision) |
| OpenAI gpt-5.6, `detail: auto` (the default) / `original` | original size (resized only above 30,000 patches, which the API rejects) | same |
| OpenAI gpt-5.5 `auto`/`original`, gpt-5.4, gpt-5.2 | per-model edge and patch budgets from the same page | same |
| Other OpenAI models (tile-based) | 2048 px | same |
| Gemini | **1536 px chosen target** (Gemini documents no maximum dimension; this is a payload choice whose accuracy impact we have not measured) | [Gemini image understanding](https://ai.google.dev/gemini-api/docs/image-understanding) |

`PROVIDER_MAX_EDGE` is a deprecated alias of `DEFAULT_TARGET_EDGE` (the fallback targets for unknown models); use `image_target(provider, model, detail=...)` for the per-model target.

### Prefix cache: what is and is not guaranteed

The transform is stateless and left-to-right: earlier turns are rewritten the same way on every request, so for a growing transcript `optimize(T_k)[:k] == optimize(T_{k-1})` byte for byte. This holds **for a fixed `headroom-media` transform version, configuration (`HEADROOM_MEDIA_MAX_EDGE`), model id and Pillow encoder**. Changing any of these changes the bytes sent upstream, so each live conversation pays one cache miss after the change. The current transform version is reported in the `x-headroom-media-transform-version` response header and on `/headroom/media/v1/health`; the test suite checks that the same input and configuration give byte-identical output across processes.

## Benchmarks

Live runs against `claude-sonnet-5-5` (list prices $2 / 1M input, $2.50 cache write, $0.10 cache read, $10 output). Every number below is copied from the JSON files in [`bench/results/`](bench/results) by [`bench/summarize.py`](bench/summarize.py); reproduce with:

```bash
python bench/prepare_data.py --screenspot-n 100      # seeded, app-stratified ScreenSpot-Pro sample
ANTHROPIC_API_KEY=... python bench/public_benchmark.py --workloads a,b,c --budget-usd 8
python bench/summarize.py
```

**Headline.** By default `headroom-media` does not change what Claude sees, so it does not change billed tokens for single images. Its savings come from dropping repeated images in multi-turn sessions: **-17.0% billed cost vs raw** on the Mind2Web sessions below. Lowering the resize target to 1568px (`HEADROOM_MEDIA_MAX_EDGE=1568`, the previous default) saves more (-29.3% vs raw on Mind2Web, -58.2% input tokens on ScreenSpot-Pro) but costs grounding accuracy on small UI targets (84% vs 88% raw).

#### ScreenSpot-Pro grounding

`claude-sonnet-5-5`, n=100, run 2026-12-11, transform v2

| Arm | Click inside target bbox (95% CI) | Paired vs raw (raw-only / arm-only hits, McNemar p) | Billed input tokens vs raw (paired) | Upload bytes vs raw | Failed requests |
|---|---:|---:|---:|---:|---:|
| Raw (no plugin) | 88/100 = 88.0% (80.2-93.0) | - | - | - | 3 |
| `headroom-media` default (native ceiling) | 90/100 = 90.0% (82.6-94.5) | 1 / 1, p=1.0 | +0.0% | -36.7% | 0 |
| `HEADROOM_MEDIA_MAX_EDGE=1568` (opt-in, lossy) | 84/100 = 84.0% (75.6-89.9) | 8 / 2, p=0.1094 | -58.2% | -66.5% | 0 |

#### DocVQA

`claude-sonnet-5-5`, n=12, run 2026-12-11, transform v2

| Arm | Exact match (95% CI) | Paired vs raw (raw-only / arm-only hits, McNemar p) | Billed input tokens vs raw (paired) | Upload bytes vs raw | Failed requests |
|---|---:|---:|---:|---:|---:|
| Raw (no plugin) | 12/12 = 100.0% (75.7-100.0) | - | - | - | 0 |
| `headroom-media` default (native ceiling) | 12/12 = 100.0% (75.7-100.0) | 0 / 0, p=1.0 | +0.0% | +0.0% | 0 |
| `HEADROOM_MEDIA_MAX_EDGE=1568` (opt-in, lossy) | 12/12 = 100.0% (75.7-100.0) | 0 / 0, p=1.0 | -50.0% | -33.9% | 0 |

#### Multimodal-Mind2Web multi-turn sessions

`claude-sonnet-5-5`, 3 sessions x 5 turns, run 2026-12-11, transform v2

| Arm | Billed USD | vs raw | Cache write | Cache read | Warm-turn cache read % | Upload | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw (no plugin) | $0.1150 | - | 39,362 | 93,200 | 78.5% | 16.13 MB | 80.0% |
| History-mutating compression (reference) | $0.1584 | +37.8% | 59,872 | 31,548 | 40.7% | 6.15 MB | 80.0% |
| `headroom-media` default (native ceiling) | $0.0955 | -17.0% | 31,523 | 88,178 | 83.4% | 8.85 MB | 73.3% |
| `HEADROOM_MEDIA_MAX_EDGE=1568` (opt-in, lossy) | $0.0813 | -29.3% | 27,072 | 75,600 | 83.9% | 6.23 MB | 73.3% |

Notes on these numbers:
- **ScreenSpot-Pro grounding** is scored, not just counted: the model returns a pixel click point in the image it processed (Claude's documented resize rule), we map it back to the original resolution and count a hit only if it falls inside the ground-truth box. A failed request counts as a miss. The 3 raw failures are base64 images over Claude's 10 MB limit (`image exceeds 10 MB maximum`); the default arm resized them under the limit and answered.
- 56 of the 100 screenshots already fit the 2576px / 4784-token ceiling, so the default arm sent them unchanged; on those, raw and default both hit 51/56. On the 44 it resized, raw hit 37 and default 39.
- The 1568px cap lost 8 targets raw found and found 2 raw missed (p=0.11, so not significant at n=100). The direction matches what downscaling should do to tiny UI targets, so the cap is opt-in.
- **DocVQA**: 12 scans, too few to detect an accuracy change; all arms answered 12/12. The default arm sent every image unchanged: re-encoding these compressed JPEGs would have been larger than the original, and Claude downscales them to the same size itself.
- **Mind2Web**: 15 turns per arm, so accuracy differences of one turn are noise. The default arm's extra miss is an empty reply on a session's first turn whose image was byte-identical to the raw arm's. The history-mutating arm rewrites earlier screenshots every turn, which breaks the prompt cache and costs +37.8% vs raw; it is shown only for reference, and savings are quoted against raw.
- Billed-token savings per single image are 0% by design for Claude: Claude caps an image at its tier ceiling anyway. OpenAI and Gemini were not re-run for this release.

**Superseded results.** [`bench/results/public-media-benchmark.json`](bench/results/public-media-benchmark.json) is an earlier run (transform v1, fixed 1568px target, normalized 0-1000 click coordinates, $3 / $15 pricing that is wrong for `claude-sonnet-5-5`). Its numbers are stale and are not quoted here.

## Optional: generation retry audit

Separate from image optimization, the plugin passively watches image/video **generation** routes (`/v1/images/*`, `/v1/videos/*`) and counts likely retries (near-identical prompts within 120 s, compared by a 64-bit SimHash; prompts and image bytes are never stored). It never changes generation requests. Results appear on `/headroom/media/v1/audit` and in the content-free beacon (`HEADROOM_BEACON=off`, `HEADROOM_TELEMETRY=off`, `DO_NOT_TRACK=1` or `HEADROOM_OFFLINE=1` turn the beacon off).

Turn the audit off entirely with `HEADROOM_MEDIA_GEN_AUDIT=off`. The `estimated_monthly_reducible_waste_usd` field is a rough projection from fixed per-retry prices, not a measurement.

## Quickstart

```bash
pip install headroom-media
# Optional video CLI support:
pip install "headroom-media[video]"

# Enable in Headroom proxy (v0.46.0+):
HEADROOM_PROXY_EXTENSIONS=media headroom proxy

# Optional, lossy: cap the resize long edge below the model's native ceiling
HEADROOM_MEDIA_MAX_EDGE=1568 HEADROOM_PROXY_EXTENSIONS=media headroom proxy
```

## License

Apache-2.0
