# headroom-media

**Prefix-cache-preserving OSS media optimizer for [Headroom](https://github.com/headroomlabs-ai/headroom).**

`headroom-media` is a lightweight, auditable Apache-2.0 proxy extension (`headroom.proxy_extension`) that replaces history-mutating image compression with a strictly **prefix-monotonic** optimizer across **Claude Code, Codex CLI, Gemini CLI, OpenCode, Cursor, and Cline**.

## What It Does
1. **Prefix-Cache-Safe Image Optimization (`cache_mode` safe):**
   - Drops **exact-duplicate screenshots** (SHA-256) across turns (`0` image tokens).
   - Downscales **oversized images** (LANCZOS, never upscaling) to provider ceilings (`1568px` Anthropic, `2048px` OpenAI / Responses, `1536px` Gemini).
   - **Strict prefix-monotonicity:** Because the transform is stateless and left-to-right deterministic, replaying raw client transcripts preserves Anthropic's 90% prompt prefix cache bit-for-bit across every turn.
2. **Multi-Harness Support:**
   - **Claude Code / Anthropic** (`/v1/messages`, nested `tool_result` images)
   - **Codex CLI / OpenAI Responses** (`/v1/responses`, `/backend-api/codex/responses`, `function_call_output`, `computer_call_output`)
   - **OpenCode / Cursor / Cline** (`/v1/chat/completions`, `user` + `tool` role images)
   - **Gemini CLI** (`:generateContent`, `:streamGenerateContent`, `inline_data` / `inlineData` + `functionResponse.parts`)
   - Honors `X-Headroom-Bypass` / `X-Headroom-Skip` headers and fails open safely.
3. **Content-Free Media Audit & Beacon Telemetry:**
   - Local `/headroom/media/v1/audit` & `/headroom/media/v1/beacon-preview` endpoints.
   - 64-bit SimHash retry-cluster detection on `/v1/images/*` and `/v1/videos/*` (passive audit only; raw prompts and image bytes are never stored).
   - Honors `HEADROOM_BEACON=off`, `HEADROOM_TELEMETRY=off`, `DO_NOT_TRACK=1`, and `HEADROOM_OFFLINE=1`.
4. **Lightweight Video CLI (`headroom-media[video]`):**
   - `headroom-media probe <video>` (estimates 1-FPS token cost per provider) and `headroom-media frames <video>` (uniform frame sampling).

## Verified Public Benchmarks (Zero Mocks, Live Provider Billing)

Reproducible from a fresh checkout via [`bench/prepare_data.py`](bench/prepare_data.py) + [`bench/public_benchmark.py`](bench/public_benchmark.py) (`python bench/prepare_data.py && python bench/public_benchmark.py`), with raw results in [`bench/results/public-media-benchmark.json`](bench/results/public-media-benchmark.json).

### 1. Multi-Turn Agent Sessions (`osunlp/Multimodal-Mind2Web`, `claude-sonnet-5-5`, 15 turns)
| Arm | Billed USD | Cache Write | Cache Read | Warm Cache Hit % | Payload | Avg Latency | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Raw (no Headroom)** | $0.1872 | 39,362 | 93,200 | 78.5% | 16.13 MB | 1,828 ms | 80.0% |
| **Legacy History-Mutating** | $0.2461 (+31.5%) | 59,872 | 31,548 | 40.7% | 6.15 MB | 1,597 ms | 80.0% |
| **`headroom-media` (OSS)** | **$0.1326 (-29.1% vs Raw / -46.1% vs Legacy)** | **27,057** | **75,540** | **83.9%** | **6.23 MB** | **1,358 ms** | **80.0%** |

### 2. High-Res Public Documents & 4K/5K IDE Screenshots
| Benchmark | Provider / Model | Billed Tokens Saved | Payload Saved | Avg Latency Saved | Accuracy (Raw → `headroom-media`) |
|---|---|---:|---:|---:|---|
| **DocVQA >2048px** (`nielsr/docvqa_1200_examples`) | Anthropic `claude-sonnet-5-5` | **50.0%** | 33.9% | **40.7%** | **100.0% → 100.0%** exact |
| **DocVQA >2048px** | OpenAI `gpt-5.6-sol` | 0.0%* | 2.0% | **25.9%** | **91.7% → 91.7%** exact |
| **ScreenSpot-Pro 4K/5K** (`likaixin/ScreenSpot-Pro`) | Anthropic `claude-sonnet-5-5` | **58.6%** | **68.2%** | **54.7%** | 72.7% → 54.5% strict (rescued 10.5 MB 5K PNG error) |
| **ScreenSpot-Pro 4K/5K** | OpenAI `gpt-5.6-sol` | 0.0%* | **50.1%** | **53.3%** | **25.0% → 25.0%** strict (75.0% → 75.0% relaxed) |

*\*OpenAI already downscales single `>2048px` images server-side before tokenizing; single-turn OpenAI gains are upload payload and latency, while billed token savings come from multi-turn duplicate omission.*

## Quickstart

```bash
pip install headroom-media
# Optional video CLI support:
pip install "headroom-media[video]"

# Enable in Headroom proxy (v0.46.0+):
HEADROOM_PROXY_EXTENSIONS=media headroom proxy
```

## License

Apache-2.0
