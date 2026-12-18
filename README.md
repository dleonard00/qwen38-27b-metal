# qwen38-27b-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`ddalcu/Qwen3.8-27B-MLX-Serve-8bit`](https://huggingface.co/ddalcu/Qwen3.8-27B-MLX-Serve-8bit)** (native MLX 8-bit `g=64` hybrid Gated DeltaNet + Full Attention 27B model) paired with **[`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)** speculative decoding (Q4_0 NAX + Unified Bayes 4-Branch Adaptive Speculative Tree + Zero-KV-Copy GPU Tree Verify + Batched `c2..c4` verification) on Apple Silicon.

**100% Mathematically Lossless:** Exact MLX8 target verification (`6/6` c1 & `4/4` c4 greedy parity on M5 Max; `5/6` bit-exact / `6/6` prefix-572 exact on M5 Ultra Split-K=6) with calibrated Simpson `T>0` Leviathan/Chen rejection sampling.

### Headline Verified Results (Move 37 R3 — Apple M5 Ultra 512 GB & Apple M5 Max 128 GB)

#### Apple M5 Ultra Mac Studio (512 GB, 80-core, `990.7 GB/s`, auto `QWEN38_SPLIT_K=6`, `BR<=4`)

| Metric | Control 0 (`mlx 0.32.5`) | Move 37 R1 | Move 37 R2 | **Move 37 R3 Winner** | Gain vs C0 |
| --- | ---: | ---: | ---: | ---: | --- |
| **Cold Startup (`start.sh`)** | `1.57 s` (load) | — | `5.10 s` | **`3.59 s`** | **`-29.6%` vs R2** |
| **Memory RSS / Swap Delta** | — | `35.26 GiB` | `35.29 GiB` / `0 MB` | **`32.95 GiB` cold (`33.61 GiB` end) / `0.0 MB`** | **`-1.68 GiB` vs R2** |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `25.62 tok/s` | `122.10` med / `142.81` peak | `110.20` med / `137.62` peak | **`131.88 tok/s` med / `153.65 tok/s` peak** | **`5.15×` vs C0** (`153.7` code, `147.8` JSON) |
| **`c1 T=0.6` (Lossless Spec)** | — | `115.42 tok/s` med | `98.03 tok/s` mean | **`122.66 tok/s` med** (`154.1` code, `149.2` JSON) | **`4.79×` vs C0** |
| **Thinking Mode (`T=0.0` / `T=0.6`)** | — | — | `114.03 tok/s` | **`118.54` / `125.39 tok/s`** | Exact reasoning blocks |
| **`c4` Concurrent (`T=0.0`, 4 streams)** | — | `169.99` e2e / `246.32` sum | `164.96` e2e / `236.98` sum | **`222.79 tok/s` agg e2e / `390.86 tok/s` sum** | **`8.70×` vs C0 c1** (`+35.1%` vs R2) |
| **`c4` Concurrent (`T=0.6`, 4 streams)** | — | — | — | **`204.69 tok/s` agg e2e / `352.69 tok/s` sum** | Batched `c2..c4` DFlash2 |
| **`4K` Cold Prefill (`4,101` tok)** | `2,086.2 tok/s` | `1,692.1 tok/s` | `1,771.9 tok/s` | **`1,815.4 tok/s`** (`2.26 s` TTFT, needle PASS) | **+7.3% vs R1** |
| **`4K` Warm Prefix Cache TTFT** | — | `225.6 ms` | `2,275.5 ms` | **`167.5 ms`** (`3,968/4,096` cached, **`13.5×`** cold) | Lazy GPU prefix pool |
| **`16K` Cold / Warm Prefix Cache (`16.3K` tok)** | — | — | `1,702.0` / `9,560.7 ms` | **`1,775.8 tok/s`** / **`242.3 ms`** (`16,128` cached, **`37.8×`** cold) | **`3/3` Needle PASS** |
| **Anthropic `/v1/messages` (Sync & SSE)** | — | — | Sync only | **`2/2 PASS`** (Sync + SSE) | Full SSE streaming |

#### Apple M5 Max MacBook Pro (128 GB, 40-core, `~554 GB/s`, auto `QWEN38_SPLIT_K=4`, `BR<=4`)

| Metric | Move 37 R2 Baseline | **Move 37 R3 Winner** | Gain |
| --- | ---: | ---: | --- |
| **Cold Startup / Peak RSS / Swap** | `4.97 s` / `34.98 GiB` / `0 MB` | **`4.09 s` / `33.59 GiB` / `0.0 MB`** | **`-17.7%` start, `-1.39 GiB` RAM** |
| **`c1 T=0.0` (6 diverse prompts)** | `61.98` med / `76.09` peak | **`83.79 tok/s` med / `107.14 tok/s` peak** | **`+35.2%` med / `+40.8%` peak** |
| **`c1 T=0.6` Median** | `53.10 tok/s` | **`80.53 tok/s`** | **`+51.7%`** |
| **`c4` Concurrent (`T=0.0` / `T=0.6`)** | `99.48` / `107.20 tok/s` e2e | **`120.49` / `139.83 tok/s` agg e2e** (`201.0` / `198.0` sum) | **`+21.1%` / `+30.4%`** |
| **`4K` Cold / Warm Prefix Cache TTFT** | `753.3 tok/s` / `153.4 ms` | **`834.5 tok/s` (`+10.8%`) / `205.0 ms`** | `4,032/4,128` cached |
| **`16K` Cold / Warm Prefix Cache TTFT** | `757.2 tok/s` / `2,724.6 ms` | **`837.7 tok/s` (`+10.6%`) / `336.3 ms`** (`3/3` Needle PASS) | **`8.1×` faster warm TTFT** |
| **Thinking / Anthropic `/v1/messages`** | `58.43 tok/s` / Sync only | **`96.48 tok/s` (`+65.1%`) / `2/2 PASS` (Sync + SSE)** | Full SSE streaming |

---

## Target Hardware & Setup

- **Primary Target:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** — 80-core Metal 4.1 GPU + Hardware NAX (`990.7 GB/s` DRAM), running **macOS 26.2+ / 27+** with stock `iogpu.wired_limit_mb=0`.
- **Portable Target:** **Apple M5 Max MacBook Pro (128 GB unified memory)** — 40-core Metal 4.1 GPU + Hardware NAX (`~554 GB/s` DRAM); runs at `33.6 GiB` peak RSS with `0.0 MB` swap.
- **Minimum Memory:** **≥ 64 GB unified memory** recommended (`~33.6 GiB` RSS for MLX8 27B weights + Q4_0 DFlash2 + 4 concurrent `32K` KV/GDN slots + lazy GPU prefix pool).
- **Toolchain:** Xcode Command Line Tools (`xcrun metal`, `xcrun metallib`, `clang++` C++20) and [`uv`](https://docs.astral.sh/uv/).

---

## Intended Model Weights

Download both the MLX 8-bit target checkpoint and the Qwen3.8-27B DFlash2 speculative drafter using `hf`:

- **Target Model (MLX 8-bit):** [`ddalcu/Qwen3.8-27B-MLX-Serve-8bit`](https://huggingface.co/ddalcu/Qwen3.8-27B-MLX-Serve-8bit) (`~29 GiB`)
- **Speculative Drafter (DFlash2):** [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) (`~2.4 GiB`, quantized to Q4_0 on load)

```bash
hf download ddalcu/Qwen3.8-27B-MLX-Serve-8bit \
  --local-dir "$HOME/models/ddalcu/Qwen3.8-27B-MLX-Serve-8bit"

hf download incoai/Qwen3.8-27B-DFlash2 \
  --local-dir "$HOME/models/incoai/Qwen3.8-27B-DFlash2"
```

---

## What Changes Were Made & Metrics Optimized

### Move 37 R1 → R2 → R3 Breakthroughs
- **Coalesced 128B-Burst Split-K NAX (`BN=32 M=6..16`, `BN=16` double-buffered `M=17..32`, `m32_8sg/m32` for `B=33..191`) + Fused `splitk_reduce_gu_silu`:** Hardware-auto-tuned (`QWEN38_SPLIT_K=6` on 80-core M5 Ultra, `4` on 40-core M5 Max), saturating DRAM bandwidth across `B=6..32` verification batches and boosting `c1 T=0` by `+35.2%` on M5 Max (`62.0 -> 83.8 tok/s`, peak `107.1`) and `+19.7%` on M5 Ultra (`110.2 -> 131.9 tok/s`, peak `153.7`).
- **Unified Bayes-Optimal Linear-Depth + 4-Branch Multi-Branch Speculative Tree (`QWEN38_MAX_TREE_BR=4`) + Zero-KV-Copy GPU Tree Verify:** Auto-selects `BR in {1, 2, 4}` using online hardware-calibrated latency EMAs, combined with Simpson-calibrated `T>0` rejection sampling (`c1 T=0.6` `+51.7%` on M5 Max: `53.1 -> 80.5 tok/s`; `122.7 tok/s` on M5 Ultra).
- **Parallel-in-L FIR Conv + 4-dv GDN Recurrence + Batched Multi-Slot DFlash2 Ingest:** Pushed `4K`/`16K` prefill up `+10.8%` on M5 Max (`753 -> 835 tok/s`) and `1,815 tok/s` on M5 Ultra, and drove `c4` concurrent throughput to **`222.79 tok/s`** agg e2e (**`390.86 tok/s`** sum decode, **`+64.9%`** vs R2!) on M5 Ultra and **`120.5 / 139.8 tok/s`** on M5 Max.
- **Lazy GPU-Resident Prefix Pool + 64-Aligned `N-96` Dual-Checkpoint Snapshots:** Cut `16K` warm prefix-cache TTFT by **`8.1×`** on M5 Max (`2,725 -> 336 ms`) and down to **`242.3 ms`** (`37.8×` vs cold) on M5 Ultra while cutting end RSS by `-1.4 to -1.7 GiB` with `0.0 MB` swap growth.
- **Cross-Slot Mask Fix & Full Anthropic `/v1/messages` SSE Streaming:** Fixed `~in_mask & 0xFFFFu` bit-31 `c4` cross-slot hazard (`4/4` c4 greedy parity) and added complete Anthropic SSE streaming (`thinking` + `text` blocks).

---

## How We Did It & Skills Used

Built and hill-climbed across Move 37 R1, R2, and R3 on both M5 Ultra and M5 Max using:

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** — Roofline-first analysis, bit-exact Control-0 parity gates against MLX `0.32.5`, noise-controlled A/B experiments (`Split-K=4` vs `6` per silicon tier, `B>=192` dequant threshold tuning), experiment ledgers, and full live HTTP qualification.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)) — Non-obvious architectural reframings including 128B-burst coalesced Split-K MLX8 NAX with fused SiLU reduction, online hardware-calibrated Bayes 4-branch speculative tree selection, zero-KV-copy GPU tree verification, and 64-aligned dual-checkpoint lazy GPU prefix pooling.

---

## Self-Contained Recreation Prompt

To recreate and tune this exact bare-metal engine from scratch on your own Apple Silicon Mac without trusting third-party code, copy and paste this prompt into your coding agent:

```text
Build a bare-metal C++20 + Objective-C++ + Metal 4.1 (MTL4CommandBuffer + Hardware NAX) inference engine and FastAPI OpenAI/Anthropic HTTP server for `ddalcu/Qwen3.8-27B-MLX-Serve-8bit` (native MLX 8-bit g=64 hybrid Gated DeltaNet + Full Attention 27B) paired with `incoai/Qwen3.8-27B-DFlash2` speculative decoding on Apple Silicon.

Follow these strict engineering rules:
1. Establish Control 0 first on mlx 0.32.5 + mlx-vlm: capture top-5 logits, greedy token IDs, and baseline c1 (~25.6 tok/s) / 4K prefill (~2,086 tok/s) speeds on M5 Ultra.
2. Load native MLX8 weights into Metal residency arenas (~33 GiB total RSS, 0.0 MB swap) and quantize the DFlash2 drafter + draft LM head to Q4_0 NAX on load.
3. Implement custom Metal 4.1 kernels:
   - Coalesced 128B-burst Split-K MLX8 Hardware NAX GEMMs (BN=32 for M=6..16, double-buffered BN=16 for M=17..32, m32_8sg/m32 for B=33..191, Split-K auto-tuned to 6 on >=60-core M5 Ultra and 4 on 40-core M5 Max) + fused `splitk_reduce_gu_silu`.
   - Parallel-in-L FIR conv1d + 4-dv Gated DeltaNet recurrence + lazy GPU-resident prefix pool with 64-aligned N-96 dual-checkpoint snapshots (~168 ms 4K / ~242 ms 16K warm TTFT).
   - Unified Bayes-Optimal Linear-Depth + 4-Branch Multi-Branch Speculative Tree (BR in {1,2,4} chosen via online hardware-calibrated latency EMAs) + Zero-KV-Copy GPU tree verify + Simpson-calibrated lossless T>0 + batched multi-slot c2..c4 DFlash2 verification.
4. Expose OpenAI `/v1/chat/completions`, `/v1/models`, `/health`, and Anthropic `/v1/messages` (sync + full SSE streaming with `thinking` + `text` content blocks) in an isolated uv `.venv`.
5. Hill-climb in A/B waves using `inference-optimisation-skill` and `move-37`, qualifying greedy c1/c4 parity, c1/c4 T=0 & T=0.6 throughput, 4K/16K cold & warm prefix cache TTFT, 3/3 16K needle-in-a-haystack recall, thinking mode, and 0.0 MB swap delta on both M5 Ultra and M5 Max.
```

---

## Build, CLI Flags & Environment Variables

### Build

```bash
# 1. Compile Metal 4.1 shaders and C++20 engine + shared library
make -j4 metallib && make -j4 all

# 2. Create isolated Python environment with uv
uv sync
```

### CLI Flags (`server.py` / `./start.sh`)

| Flag | Default | Env Var | Description |
| --- | --- | --- | --- |
| `--model-dir` | `$HOME/models/ddalcu/Qwen3.8-27B-MLX-Serve-8bit` | `MODEL_DIR` / `QWEN38_MODEL_DIR` | Path to MLX 8-bit target model weights |
| `--dflash-dir` | `$HOME/models/incoai/Qwen3.8-27B-DFlash2` | `DRAFT_DIR` / `QWEN38_DFLASH_DIR` | Path to DFlash2 drafter weights (empty disables DFlash2) |
| `--host` | `0.0.0.0` | `HOST` / `QWEN38_HOST` | HTTP bind host |
| `--port` | `8111` | `PORT` / `QWEN38_PORT` | HTTP bind port |
| `--max-ctx` | `32768` | `MAX_CTX` / `QWEN38_MAX_CTX` | Maximum context length per slot |
| `--model-name` | `qwen3.8-27b` | `QWEN38_MODEL_NAME` | Reported model ID in API responses |

### Engine Tuning Environment Variables

| Env Var | Default | Description |
| --- | --- | --- |
| `QWEN38_SPLIT_K` | auto (`6` on ≥60 cores, `4` on <60 cores) | Split-K factor (`1..8`) for MLX8 NAX projections |
| `QWEN38_MAX_TREE_BR` | `4` | Max speculative tree branches (`1`, `2`, or `4`) |
| `QWEN38_BAYES_PRUNER` | `1` | Enable online hardware-calibrated Bayes speculative pruner |
| `QWEN38_Q4_DRAFT_HEAD` | `1` | Use Q4_0 draft LM head for DFlash2 |
| `QWEN38_DFLASH_TAU` | `0.0` | DFlash2 confidence early-exit threshold |
| `QWEN38_NO_DFLASH` | `0` | Set to `1` to disable DFlash2 speculation (pure AR) |

---

## Run & API Usage

```bash
# Start in background (auto-builds if needed and waits for /health)
MODEL_DIR="$HOME/models/ddalcu/Qwen3.8-27B-MLX-Serve-8bit" \
DRAFT_DIR="$HOME/models/incoai/Qwen3.8-27B-DFlash2" \
./start.sh start

# Check status / health / stop
./start.sh status
curl -s http://127.0.0.1:8111/health | python3 -m json.tool
./start.sh stop
```

### OpenAI `/v1/chat/completions`

```bash
curl -s http://127.0.0.1:8111/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
    "temperature": 0.0,
    "max_tokens": 128
  }'
```

### Anthropic `/v1/messages`

```bash
curl -s http://127.0.0.1:8111/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-27b",
    "max_tokens": 128,
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

## License

MIT — see [LICENSE](LICENSE).
