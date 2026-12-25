# qwen38-27b-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom C++20 and Apple Metal 4.1 inference engine and native HTTP server for **[`ddalcu/Qwen3.8-27B-MLX-Serve-8bit`](https://huggingface.co/ddalcu/Qwen3.8-27B-MLX-Serve-8bit)**, built and optimized specifically for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**.

Qwen3.8-27B is a dense 27-billion-parameter hybrid linear-attention and full-attention vision-language model (~29 GB in Apple's 8-bit **MLX** quantized format) with a native **262,144-token (256K)** context window. This engine pairs the untouched 8-bit target model with **tri-mode 100% lossless speculative decoding**—combining **[`nvidia/Qwen3.8-27B-SoloSpec`](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec)** (**SoloSpec**, a lightweight self-drafting adapter), **[`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)** (**DFlash2**, a companion draft model), and zero-cost prompt-lookup drafting—plus **full native 256K elastic context** and **Qwen3.8-VL 3D M-RoPE multi-image vision**. It delivers **2.7x faster** single-user generation than current `mlx-serve` (**5.1x** vs stock `mlx`), **418 tokens/s** code refactoring (**2.2x** vs `mlx-serve`), and **16 simultaneous users** at over **514 tokens/s** (**1.8x–2.0x** vs `mlx-serve`).

## Performance at a Glance

![qwen38-27b-metal Performance Comparison](docs/performance.svg)

All measurements were verified on a single Apple M5 Ultra Mac Studio (512 GB unified memory, 80-core GPU) with **0.00 MB disk swap** and zero GPU errors. Stock baselines below are from current `mlx-serve` (8-bit), with earlier non-speculative `mlx` numbers noted where applicable:

| Benchmark | Stock Baseline (`mlx-serve` / `mlx`) | `qwen38-27b-metal` | Improvement |
| --- | ---: | ---: | --- |
| **Single-User Speed (deterministic)** | 25.6 tokens/s (`mlx`, no spec) | **130.2 tokens/s** median (**145.7** peak) | **5.1x faster** vs `mlx` (**2.6x** vs `mlx-serve` T=0.6) |
| **Single-User Speed (creative, temp 0.6)** | 50.5 tokens/s (`mlx-serve`) | **133.9 tokens/s** median (**188.6** peak) | **2.7x faster** (**3.7x** peak) |
| **Thinking Mode (step-by-step reasoning)** | 71.2 tokens/s (`mlx-serve`) | **159.9 tokens/s** | **2.2x faster** (100% lossless reasoning) |
| **Code & File Editing (refactoring)** | 189.6 decode / 129.3 e2e (`mlx-serve`) | **418.3 tokens/s** decode (**334.3** end-to-end) | **2.2x faster** decode (**2.6x** end-to-end) |
| **4 Simultaneous Users** | 174.6 e2e / 209.7 combined (`mlx-serve`) | **227.7** end-to-end / **382.9 tokens/s** combined | **1.3x** e2e / **1.8x** combined |
| **8 Simultaneous Users** | 179.5 e2e / 199.1 combined (`mlx-serve`) | **330.6** end-to-end / **445.8 tokens/s** combined | **1.8x** e2e / **2.2x** combined |
| **16 Simultaneous Users** | 283.0 e2e / 333.9 combined (`mlx-serve`) | **514.5** end-to-end / **668.5 tokens/s** combined | **1.8x** e2e / **2.0x** combined |
| **4K Prompt Reading (cold / warm prefix)** | 2,393.3 tok/s / 65.7 ms exact (404 ms tail) *(2,086.2 `mlx`)* | **2,463.3 tokens/s** / **55.7 ms** warm | **+3%** vs `mlx-serve` (**+18%** vs `mlx`), **7.3x** tail-edit |
| **16K Prompt Reading (cold / warm prefix)** | 2,008.7 tok/s / 133.9 ms exact (182.8 ms tail) | **2,394.6 tokens/s** / **78.0 ms** warm | **+19% faster** cold (**1.7x–2.3x** warm), 3/3 needle pass |
| **256K Native Context (245.9K Needle)** | 262,144 max context | **837.1 tokens/s** prefill (245,877 tok, exact pass) | Full 262,144 native context, **0.00 MB** swap |

### Verified 256K & Vision Upgrade Parity

Back-to-back A/B verification confirmed **zero short-context regression** when upgrading from 32K text-only to full **262,144** elastic context + multi-image vision:

- **Short-Context A/B Parity:** **100.2%** bit-exact single-user decode (`c1`), **98.9%–99.9%** concurrent decode (`c4`–`c16`), and **100.1%** cold 4K/16K prefill—with identical **32.5 GiB** cold RSS and **0.00 MB** swap delta.
- **256K Needle-in-a-Haystack:** Exact needle retrieval at **245,877 prompt tokens** (`837.1 tokens/s` prefill, 58 SSE keepalives, `32.7 GiB` host RSS + ~15 GiB GPU attention KV, **0.00 MB** swap), plus explicit `HTTP 400` validation for prompts `>= 262,144` tokens.
- **Qwen3.8-VL Multi-Image Vision:** Single-image OpenAI `image_url`, Anthropic `/v1/messages` images, and **10-image batches** (24,096 tokens, `49.7 tokens/s` decode) all verified. Text-only requests bypass the sidecar completely (**0 ms** boot overhead, **0 GiB** cold RSS); once activated for vision, total process RSS stays around **36.5 GiB**.
- **Reasoning & Tool Calling:** Verified `reasoning_effort` (`low`, `medium`, `xhigh`) and `enable_thinking: false` alongside structured OpenAI `tool_calls` and Anthropic `/v1/messages`.

## Quality & Accuracy (gBench)

Evaluated live over HTTP on the local `gBench` suite (Dec 2026):

- **Tier 1 Golden Set:** **PASS 14/14** (100%)
- **Tier 2 Evals (`--eval-limit 10`, 8/8 text suites):** **69.3%** raw overall | **69.3%** nuanced adjusted (+0.0)
- **Standout Suites:** `gsm8k` **100.0%**, `seal_tools` **97.1%**, `amc_aime` **80.0%** (`medxpertqa`, `mmlu_redux`, `multilingual_mmlu` 70.0% each)
- **API & Tool Calling:** Verified structured OpenAI `tool_calls` (streaming & non-streaming) and `role: "tool"` / chat-template round-trip handling.

## What This Engine Accomplishes

- **5x faster dense 27B generation with zero quality loss:** Lifts single-user output from 25.6 tokens/s to **130.2 tokens/s** (deterministic), **133.9 tokens/s** (creative sampling, peak **188.6 tokens/s**), and **159.9 tokens/s** in thinking mode while verifying every token against the untouched 8-bit model.
- **Full native 262,144-token context in a flat ~32.5 GiB cold footprint:** Because 48 of Qwen3.8-27B's 64 layers use O(1) recurrent linear attention and only 16 layers grow linearly (`64 KiB/token`), an elastic 524,288-token GPU attention pool serves up to 16×32K or 2×262K conversations with zero upfront memory tax and zero disk swap.
- **Multi-image Qwen3.8-VL vision without slowing down text decode:** A lazy persistent MLX sidecar (`mm_sidecar/`) encodes OpenAI and Anthropic image inputs on demand, feeding embeddings and 3D interleaved M-RoPE positions directly into the Metal prefill kernel while leaving the Metal decode loop untouched.
- **16 simultaneous users with OpenAI & Anthropic APIs:** Delivers **514.5 tokens/s** end-to-end (**668.5 tokens/s** combined decode) across 16 concurrent users with full `/v1/chat/completions`, `/v1/completions`, and `/v1/messages` streaming support.

## How We Achieved These Improvements

- **Hardware 8-Bit Integer Matrix Prefill & Uniform Verification Kernels:** Custom **Metal 4.1** shaders harness the M5 Ultra's native 8-bit integer matrix units to accelerate prompt reading past stock MLX, while double-buffered multi-partition verification kernels deliver consistent, bit-exact latency across batches of 8 to 64 tokens (1,018 tokens/s verification ceiling at batch size 64).
- **Tri-Mode Speculative Router (`Prompt Lookup + DFlash2 + SoloSpec`):** Combines three complementary drafters behind one lossless verifier—using DFlash2's adaptive 4-branch tree for general chat, SoloSpec's compressed 4-bit self-drafter during long reasoning chains, and longest-suffix prompt-lookup matching (up to 63 verified tokens per pass) on code edits.
- **Elastic 256K Attention Pool & Native 3D Interleaved M-RoPE:** Head-major elastic KV allocation grows slot memory lazily on demand (with GPU-blit compaction when needed) up to 262,144 tokens, paired with FP64-derived rotary frequencies and a dedicated 3D interleaved M-RoPE (`[11, 11, 10]`) prefill kernel with per-slot decode position offsets.
- **Lazy Persistent Vision Sidecar:** `include/mm_sidecar_client.hpp` auto-discovers the vendored `mm_sidecar/` encoder over a local Unix socket and spawns it only when a request actually contains images—preserving 0 ms boot overhead and 0 GiB extra RAM for text-only workloads.
- **Inline Turn-Boundary Prefix Caching:** Captures exact text conversation turn boundaries automatically and restores cached memory inline with the first compute pass, driving warm 4K time to first token to **55.7 ms** and 16K to **78.0 ms**.

## Development Methodology

This engine was built and tuned with an AI coding assistant guided by **agent skills**—reusable Markdown playbooks that walk an AI assistant through a disciplined engineering workflow:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Drives roofline-first hardware analysis, bit-exact parity checks against stock MLX, noise-controlled A/B experiments, and full live-server qualification across all regimes.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Applied when incremental optimizations plateau to challenge assumptions and create structural breakthroughs—including tri-mode `Prompt Lookup + DFlash2 + SoloSpec` escalation, hardware 8-bit integer matrix prefill, and longest-suffix code-edit verification.

## Getting Started

### Hardware & Software Requirements

- **Mac:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** with default macOS settings.
- **OS & Tools:** **macOS 26.2+ / 27+**, Xcode Command Line Tools (`clang++` with C++20 and Metal 4.1 support), [`uv`](https://docs.astral.sh/uv/), and the Hugging Face CLI (`hf`).

### 1. Download Model Weights

Download the 8-bit MLX target model (~29 GB) along with the SoloSpec (~402 MB) and DFlash2 (~2.4 GB) speculative drafters:

```bash
hf download ddalcu/Qwen3.8-27B-MLX-Serve-8bit \
  --local-dir "$HOME/models/ddalcu/Qwen3.8-27B-MLX-Serve-8bit"

hf download nvidia/Qwen3.8-27B-SoloSpec \
  --local-dir "$HOME/models/nvidia/Qwen3.8-27B-SoloSpec"

hf download incoai/Qwen3.8-27B-DFlash2 \
  --local-dir "$HOME/models/incoai/Qwen3.8-27B-DFlash2"
```

### 2. Build & Start the Server

```bash
# Compile Metal 4.1 shaders and the C++20 engine + HTTP server
make -j4 metallib && make -j4 all

# Set up the isolated Python environment for the tokenizer helper
uv sync

# Optional: set up the lazy MLX vision sidecar for image_url / Anthropic image inputs
(cd mm_sidecar && uv sync)

# Start the server in the background (defaults to 262,144 max context; waits for /health)
MODEL_DIR="$HOME/models/ddalcu/Qwen3.8-27B-MLX-Serve-8bit" \
DRAFT_DIR="$HOME/models/incoai/Qwen3.8-27B-DFlash2" \
./start.sh start

# Check status, health, or stop
./start.sh status
curl -s http://127.0.0.1:8111/health | python3 -m json.tool
./start.sh stop
```

### 3. Quick API Test

```bash
# OpenAI-compatible Chat Completions (supports text, tools, reasoning_effort, and image_url)
curl -s http://127.0.0.1:8111/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
    "temperature": 0.0,
    "max_tokens": 128
  }'

# Anthropic-compatible Messages API (supports text and base64 images)
curl -s http://127.0.0.1:8111/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-27b",
    "max_tokens": 128,
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

## Credits & Acknowledgements

- **SoloSpec & Self-Drafting Community:** Pavlo Molchanov (`@PavloMolchanov`) and NVIDIA Research for SoloSpec ([X post](https://x.com/PavloMolchanov/status/2132752850732421168), [`NVlabs/SoloSpec`](https://github.com/NVlabs/SoloSpec), [`nvidia/Qwen3.8-27B-SoloSpec`](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec), `arXiv:2612.23239`); and `@minimodels_ai` for the first Apple M5 Ultra Metal SoloSpec port and benchmarks ([X post](https://x.com/minimodels_ai/status/2132845041529848232), [follow-up](https://x.com/minimodels_ai/status/2132878041223204872)).
- **Apple Silicon Metal 4 & Benchmark Community:** `@bonellisystems` for Apple M5 Ultra hardware 8-bit matrix-acceleration inspiration and benchmarks ([207.6 tokens/s post](https://x.com/bonellisystems/status/2126701827710435576), [8-bit matrix post](https://x.com/bonellisystems/status/2132477881137893455), [`bonellisystems/splash-m5-ultra`](https://github.com/bonellisystems/splash-m5-ultra)); [`@Cut_Code`](https://x.com/Cut_Code/status/2126679348312686793) for M5 Ultra file-edit benchmarks motivating prompt-lookup drafting; and `bleugreen` & `jundot` for GPU batched top-K sampling and prompt-lookup ideas ([`jundot/omlx#6203`](https://github.com/jundot/omlx/pull/6203), [`jundot/omlx#5779`](https://github.com/jundot/omlx/pull/5779)).
- **Models, MLX & Foundational Research:** Daniel Dalcu (`@ddalcu`) for [`ddalcu/Qwen3.8-27B-MLX-Serve-8bit`](https://huggingface.co/ddalcu/Qwen3.8-27B-MLX-Serve-8bit); `incoai` for [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2); the Apple MLX Team ([`ml-explore/mlx`](https://github.com/ml-explore/mlx)) for the 8-bit integer matrix multiplication algorithm; and Tri Dao for FlashAttention-2 ([`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691)).
- **Optimization Methodology:** [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
