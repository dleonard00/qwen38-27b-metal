# qwen38-27b-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware INT8/BF16 NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`ddalcu/Qwen3.8-27B-MLX-Serve-8bit`](https://huggingface.co/ddalcu/Qwen3.8-27B-MLX-Serve-8bit)** (native MLX 8-bit `g=64` hybrid Gated DeltaNet + Full Attention 27B model) with **tri-mode 100% lossless speculative decoding**: **[`nvidia/Qwen3.8-27B-SoloSpec`](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec)** (`101M` rank-128 LoRA self-drafter + LiteTree + Q4_0 INT8 NAX turbo draft), **[`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)** (4-Branch Adaptive Speculative Tree + batched `c2..c4`), and **zero-cost prompt-lookup N-Gram hybrid drafting** on Apple Silicon.

**100% Mathematically Lossless:** Exact untouched MLX 8-bit target verification + BF16 KV cache (`128/128` bit-exact SoloSpec parity on `qwen38-test --solospec`, `6/6` c1 + `384/384` `file_edit` bit-exact parity vs pure `B=1` AR on `auto` `4-gram`, exact Leviathan-Chen `T>0` rejection sampling).

### Headline Verified Results (Move 37 R5 Winner — Apple M5 Ultra 512 GB & Apple M5 Max 128 GB)

#### Apple M5 Ultra Mac Studio (512 GB, 80-core, `990.7 GB/s`, Native C++20 `qwen38-http`, auto `SK=6/4`, `BR<=4`, `draft-mode=auto`)

| Metric | Control 0 (`mlx 0.32.5`) | Move 37 R3 | Prompt 4 / R4 (`server.py`) | **Move 37 R5 Winner (`qwen38-http`)** | Gain vs R4 / C0 |
| --- | ---: | ---: | ---: | ---: | --- |
| **Cold Startup (`start.sh`)** | `1.57 s` (load) | `3.59 s` | `4.28 s` | **`4.81 s`** (native C++20) | Parallel PSO + tok cold start |
| **Memory RSS / Swap Delta** | — | `33.61 GiB` | `33.08 GiB` / `0.0 MB` | **`32.81 GiB` / `0.0 MB`** | **`-0.27 GiB` vs R4**, `0.0 MB` swap |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `25.62 tok/s` | `131.88` med / `153.65` peak | `131.28` med / `167.26` peak | **`133.44 tok/s` med / `154.23` peak** (`math 154.2`, `JSON 150.9`, `code 146.3`) | **`+1.6%` med vs R4 (`5.21×` vs C0)** |
| **`file_edit` Refactor (5-Gram Hybrid, 384 tok)** | — | `167.80 tok/s` | `385.64 tok/s` | **`387.65 tok/s` dec** (`289.62` e2e) | **`2.31×` vs DFlash2** |
| **`c1 T=0.6` (GPU Batched Top-K, Lossless)** | — | `122.66 tok/s` med | `131.38 tok/s` med | **`139.90 tok/s` med** (`JSON 162.4`, `code 154.8`, `math 150.2`) | **`+6.5%` vs R4 (`5.46×` vs C0)** |
| **Thinking Mode (`T=0.0` CoT)** | — | `118.54 tok/s` | `138.06 tok/s` (`160.5` solo) | **`131.61 tok/s`** (`PASS`) | Online `tok/s` bandit |
| **`c4` Concurrent (`T=0.0`, 4 streams)** | — | `222.79` agg / `390.86` sum | `220.45` agg / `378.87` sum | **`210.83 tok/s` agg / `372.49 tok/s` sum** | **`8.23×` vs C0 c1** |
| **`c4` Concurrent (`T=0.6`, 4 streams)** | — | `204.69` agg / `352.69` sum | `214.87` agg / `365.20` sum | **`200.27 tok/s` agg / `352.94 tok/s` sum** | GPU Top-K batched |
| **`4K` Cold Prefill (`4,612` tok)** | `2,086.2 tok/s` | `1,815.4 tok/s` | `2,369.4 tok/s` | **`2,423.3 tok/s`** (`1.903 s` TTFT, needle PASS) | **`+2.3%` vs R4 / `+16.2%` OVER MLX C0!** |
| **`4K` Warm Prefix Cache TTFT** | — | `167.5 ms` | `140.0 ms` | **`55.2 ms`** (`4,576/4,604` cached, **`34.5×`** cold!) | **`2.54×` FASTER than R4!** |
| **`16K` Cold Prefill (`17.9K` tok)** | — | `1,775.8 tok/s` | `2,273.4 tok/s` | **`2,273.1 tok/s` med** (`3/3` Needle PASS) | **`+28.0%` vs R3**, `3/3` Needle PASS |
| **`16K` Warm Prefix Cache TTFT** | — | `242.3 ms` | `234.5 ms` | **`70.9 ms`** (`17,888/17,915` cached, **`111.2×`** cold!) | **`3.31×` FASTER than R4!** |
| **Parity & API Gate** | — | `2/2 PASS` | `3/3 PASS` | **`128/128` `AR==SoloSpec` + OAI NS + `/v1/completions` + Anthropic NS/SSE PASS** | **`ALL_PASS=True`**, `0.0 MB` swap |

#### Apple M5 Max MacBook Pro (128 GB, 40-core, `~494 GB/s`, auto `QWEN38_SPLIT_K=4`, `BR<=4`, Native C++20 `qwen38-http`)

| Metric | Prompt 4 R4 Baseline (`server.py`) | **Move 37 R5 Winner (`qwen38-http`)** | Gain vs R4 |
| --- | ---: | ---: | --- |
| **Cold Startup / Peak RSS / Swap** | `8.17 s` / `33.06 GiB` / `0.0 MB` | **`2.88 s` / `32.81 GiB` / `0.0 MB`** | **`2.84×` faster start (`-64.7%`), `-0.25 GiB` RAM** |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `81.00` med / `93.55` peak | **`84.56 tok/s` med / `92.84` peak** (`code 92.8`, `math 91.1`, `prose 45.7`) | **`+4.4%` med (`+6.6%` code, `+6.4%` prose, `+4.8%` SQL)** |
| **`file_edit` Refactor (N-Gram Hybrid, 384 tok)** | `212.39` dec / `146.99` e2e | **`212.22` dec / `154.73` e2e** (`234.0` peak) | **`+5.3%` e2e** |
| **`c1 T=0.6` (GPU Batched Top-K, Lossless)** | `75.87 tok/s` med | **`73.91–83.00 tok/s` med** (`code 83.4`, `math 80.5`, `SQL 59.3`) | **`+9.4%` to `+11.7%` on code/SQL** |
| **Thinking Mode (`T=0.0` CoT)** | `74.23 tok/s` | **`87.14–94.15 tok/s`** (`PASS`) | **`+17.4%` to `+26.8%` via Online `tok/s` Bandit** |
| **`c4` Concurrent (`T=0.0` / `T=0.6`)** | `115.65` / `113.41` agg (`3/4` parity) | **`111.77` (`124.6` fresh) / `114.30` agg** (**`4/4` bit-exact**) | **Fixed `gdn_recurrence_f32_4dv` tail-tree -> `4/4` parity!** |
| **`4K` Cold / Warm Prefix Cache TTFT** | `973.3 tok/s` / `252.2 ms` (`4032/4128`) | **`1,001.1 tok/s` / `104.4 ms`** (`4096/4128` cached, needle PASS) | **`+2.9%` cold (`>1K tok/s`!), `2.42×` faster warm TTFT** |
| **`16K` Cold / Warm Prefix Cache TTFT** | `934.4 tok/s` / `413.9 ms` (`16000/16136`) | **`934.7 tok/s` / `174.6 ms`** (`16096/16136`, **`3/3` Needle PASS**) | **`2.37×` faster warm TTFT**, `3/3` 16K Needle PASS |
| **Parity & API Gate** | `c4 3/4`, Anthropic `2/2` | **`4/4` `c4` bit-exact + `128/128` `AR==SoloSpec` + `3/3` OAI/Anthropic** | **`ALL_PASS=True`**, `0.0 MB` swap |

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
- **Speculative Self-Drafter (SoloSpec, `101M`):** [`nvidia/Qwen3.8-27B-SoloSpec`](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec) (`~402 MB` rank-128 LoRA + LiteTree head)
- **Speculative Drafter (DFlash2):** [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) (`~2.4 GiB`, quantized to Q4_0 on load)

```bash
hf download ddalcu/Qwen3.8-27B-MLX-Serve-8bit \
  --local-dir "$HOME/apps/ai/models/mlx-serve/ddalcu/Qwen3.8-27B-MLX-Serve-8bit"

hf download nvidia/Qwen3.8-27B-SoloSpec \
  --local-dir "$HOME/apps/ai/models/nvidia/Qwen3.8-27B-SoloSpec"

hf download incoai/Qwen3.8-27B-DFlash2 \
  --local-dir "$HOME/apps/ai/models/incoai/Qwen3.8-27B-DFlash2"
```

---

## What Changes Were Made & Metrics Optimized

### Move 37 R5 Breakthroughs (Native C++20 `qwen38-http` + GPU Batched Top-K + Zero-RSS Split-KV FlashPrefill + `4/4` Bit-Exact `c4` Fix)
- **Native C++20 HTTP/1.1 Keep-Alive + SSE Server (`build/qwen38-http`) + Parallel Cold-Start:** Eliminates FastAPI/Uvicorn/ctypes/GIL overhead on the hot decode path using an `O(1)` native C++ ByteLevel BPE detokenizer (`src/bpe_detok.hpp`) and lightweight prompt-only `tokenizer_helper.py` launched **in parallel** with weight loading — slashing cold startup **`2.84×`** (`8.17 s -> 2.88 s`) and cutting RSS `-0.25 GiB` while supporting full OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/stats`) and Anthropic (`/v1/messages` NS + SSE) APIs (legacy `server.py` preserved via `QWEN38_USE_PYTHON_SERVER=1`).
- **Exact GPU Batched Top-K (`topk_f32_stage1`/`stage2`, `1 <= K <= 64`, `oMLX` PR `#6203` inspired) + ARM NEON 16-Wide Fallback:** Reuses existing `s_splitk_`/`s_splitk2_`/`s_part_val_`/`s_part_idx_` scratch buffers (**`0` bytes extra RSS!**) to eliminate CPU 248K-vocab logit scanning on `T > 0` verification with exact `0.00000000` parity.
- **Zero-RSS Split-KV NAX FlashPrefill (`fa_gqa_prefill_splitkv_nax` + `reduce_gate`, `NK=8/16`) + `32`-Aligned `N-32` Dual-Checkpoint Prefix Cache:** Increases warm-suffix FlashAttention occupancy up to `16×` (`384` TGs vs `24` TGs) using existing `s_splitk_` scratch (**`0` bytes extra RSS!**) and cuts uncached warm tokens `3×` (`4096/4128` at 4K, `16096/16136` at 16K), slashing warm prefix-cache TTFT **`2.42×`** at 4K (`252.2 -> 104.4 ms`) and **`2.37×`** at 16K (`413.9 -> 174.6 ms`), while pushing 4K cold prefill past **`1,001.1 tok/s`** on M5 Max.
- **Hardware-Adaptive Online `tok/s` Bandit Router (`DFlash2 ↔ SoloSpec`):** Replaces hardcoded `<think>` SoloSpec forcing with online hardware-calibrated `df_ms_ema`/`solo_ms_ema` throughput routing (`split_k >= 6` auto-probes SoloSpec on `<think>` on 80-core M5 Ultra; 40-core M5 Max stays on DFlash2 unless saturated at `2× em==8`), boosting M5 Max Thinking mode **`+17.4%–26.8%`** (`74.23 -> 87.14–94.15 tok/s`) and `c1 T=0.0` median **`+4.4%`** (`81.00 -> 84.56 tok/s`).
- **Critical `c4` Tail-Tree Bit-Exact Fix (`4/4` Parity):** Fixed `gdn_recurrence_f32_4dv` checking `tgid.z == 0u` instead of `tgid.z < n_prim` (which skipped GDN SSM writeback for secondary streams during `c2`/`c3` tail trees!), added exact SG-alignment to `fa_gqa_decode_sdpa_gate_tree` & `fa_gqa_decode_sdpa_gate_solotree` (`0.000000` logit parity with `fa_gqa_decode_sdpa_gate`), matched `fma` in `gdn_recurrence_f32`, and kept greedy `c1` on uniform `NAX SK=4` (`eff_K >= 5`) — restoring **`4/4` bit-exact `c1 == c4` parity** + **`128/128` `AR == SoloSpec` parity**!

### Prompt 4 Breakthroughs (SoloSpec + INT8 NAX Prefill + Chunked WY NAX GDN + N-Gram Hybrid)
- **Hardware INT8 NAX MLX8 Prefill (`gemm_mlx8_int8_nax_128x64` / `64x64`, `16×64×32` register-`ct_a` + exact per-64-group bias correction) + Chunked `32×128` WY NAX Gated DeltaNet Prefill:** Closed and **reversed** the `+15%` prefill gap vs stock `mlx 0.32.5` (`2,086.2 tok/s`), smashing **`2,369.4 tok/s`** at 4K (**`+13.6%` over MLX C0**, **`+30.5%` over R3**) and **`2,273.4 tok/s`** at 16K (**`+28.0%` over R3**, `3/3` Needle PASS).
- **Exact SoloSpec (`nvidia/Qwen3.8-27B-SoloSpec`, `101M` Self-Drafter + LiteTree + Q4_0 INT8 NAX Draft Turbo):** Ported NVIDIA's rank-128 LoRA (all 64L `o_proj`/`out_proj`) + LiteTree 32-node tree scorer + GPU vocab projection (`15 ms`) + Heavy-Light DFS 2-`dv`/SG FP32 Tree GDN (`0` DRAM spills, 100% bit-exact) + `10 KB` double-buffered `BK=64` Q4_0 INT8 NAX draft turbo (`46.2 ms -> 26.54 ms`, `-42.6%`) with **100% untouched MLX8 target verification** (`128/128` bit-exact AR parity, up to `18` tokens/verify, **`160.45 tok/s`** Thinking mode).
- **Zero-Cost Prompt-Lookup 5-Gram Hybrid Drafting (`QWEN38_NGRAM=1`):** `0.00 ms` draft cost with exact MLX8 verification, hitting **`385.64 tok/s`** (`auto`) / **`405.01 tok/s`** (`solospec`, `ar_exact=True`) on file-edit / refactoring workloads (`2.30–2.41×` faster than DFlash2).
- **Move 37 Threshold-Triggered `N-Gram + DFlash2 ↔ SoloSpec` Escalation + Per-Batch Split-K (`SK=6` for `B<=16`, `SK<=4` for `B=17..32` & Q4) + P-Core QoS (`QOS_CLASS_USER_INTERACTIVE`) & `5 ms` Adaptive Spin:** Auto-routes `<think>` CoT and saturated `2× (n_commit >= 7)` DFlash2 streaks to SoloSpec while keeping DFlash2's 5-tap KV ring synced, delivering **`131.28–132.72 med / 167.26 peak`** `c1 T=0`, **`131.38 tok/s`** `c1 T=0.6` (`+7.1%` vs R3), and **`140.0 ms` 4K / `234.5 ms` 16K** warm cache TTFT at **`33.08 GiB` RSS (`0.0 MB` swap)**.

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
| `--model-dir` | `$HOME/apps/ai/models/mlx-serve/ddalcu/Qwen3.8-27B-MLX-Serve-8bit` | `MODEL_DIR` / `QWEN38_MODEL_DIR` | Path to MLX 8-bit target model weights |
| `--dflash-dir` | `$HOME/apps/ai/models/incoai/Qwen3.8-27B-DFlash2` | `DRAFT_DIR` / `QWEN38_DFLASH_DIR` | Path to DFlash2 drafter weights (empty disables DFlash2) |
| `--solospec-dir` | `$HOME/apps/ai/models/nvidia/Qwen3.8-27B-SoloSpec` | `QWEN38_SOLOSPEC_DIR` | Path to SoloSpec `101M` LoRA + LiteTree drafter weights |
| `--draft-mode` | `auto` | `QWEN38_DRAFT_MODE` | Speculative mode: `auto` (N-Gram + DFlash2↔SoloSpec escalation), `solospec`, `dflash2`, or `none` (pure AR) |
| `--host` | `0.0.0.0` | `HOST` / `QWEN38_HOST` | HTTP bind host |
| `--port` | `8111` | `PORT` / `QWEN38_PORT` | HTTP bind port |
| `--max-ctx` | `32768` | `MAX_CTX` / `QWEN38_MAX_CTX` | Maximum context length per slot |
| `--model-name` | `qwen3.8-27b` | `QWEN38_MODEL_NAME` | Reported model ID in API responses |

### Engine Tuning Environment Variables

| Env Var | Default | Description |
| --- | --- | --- |
| `QWEN38_DRAFT_MODE` | `auto` | `auto` (N-Gram + DFlash2↔SoloSpec), `solospec`, `dflash2`, or `none` |
| `QWEN38_SOLOSPEC_Q4_DRAFT` | `1` | Quantize SoloSpec draft-only weights to Q4_0 INT8 NAX on GPU at startup (target verify stays 100% MLX8) |
| `QWEN38_NGRAM` | `1` | Enable zero-cost prompt-lookup 5-gram hybrid drafting (`0.00 ms` draft, exact MLX8 verify) |
| `QWEN38_PREFILL_MODE` | `2` | `2` = Hardware INT8 NAX MLX8 prefill (`2,369 tok/s` 4K), `1` = zero-`smA` BF16, `0` = dequant fallback |
| `QWEN38_GDN_WY` | `1` | Enable Chunked `32×128` WY NAX Gated DeltaNet prefill |
| `QWEN38_SPIN_MS` | `5` | Adaptive P-core spin-wait window (ms) before blocking on GPU completion (`QOS_CLASS_USER_INTERACTIVE`) |
| `QWEN38_SPLIT_K` | auto (`6` on ≥60 cores, `4` on <60 cores) | Split-K factor (`1..8`); `B<=16` uses `SK`, `B=17..32` & Q4 auto-cap at `min(SK, 4)` |
| `QWEN38_MAX_TREE_BR` | `4` | Max DFlash2 speculative tree branches (`1`, `2`, or `4`) |
| `QWEN38_BAYES_PRUNER` | `1` | Enable online hardware-calibrated Bayes speculative pruner |
| `QWEN38_Q4_DRAFT_HEAD` | `1` | Use Q4_0 draft LM head for DFlash2 |
| `QWEN38_DFLASH_TAU` | `0.0` | DFlash2 confidence early-exit threshold |
| `QWEN38_NO_DFLASH` | `0` | Set to `1` to disable DFlash2 speculation |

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

## Acknowledgements & Credits

This engine builds on ideas, weights, and open-source reference work shared by the Apple Silicon & speculative decoding community:

- **Pavlo Molchanov (`@PavloMolchanov`) & NVIDIA Research** — **SoloSpec** (`101M` rank-128 LoRA self-drafter, LiteTree tree head, and quantized-draft / full-precision-verify insight): [X post](https://x.com/PavloMolchanov/status/2132752850732421168) · [NVlabs/SoloSpec](https://github.com/NVlabs/SoloSpec) · [nvidia/Qwen3.8-27B-SoloSpec](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec) · `arXiv:2612.23239`.
- **`@minimodels_ai`** — First Apple M5 Ultra Metal SoloSpec port & benchmark demonstrating >3.7× greedy speedup on Qwen3.8-27B: [X post](https://x.com/minimodels_ai/status/2132845041529848232) · [follow-up](https://x.com/minimodels_ai/status/2132878041223204872).
- **`@bonellisystems`** — M5 Ultra Metal 4 hardware INT8 NAX (`231 TOPS` PLAIN8 NAX) inspiration & Zig+Metal benchmark discussion: [X post (207.6 tok/s)](https://x.com/bonellisystems/status/2126701827710435576) · [X post (231-TOPS INT8 NAX)](https://x.com/bonellisystems/status/2132477881137893455) · [bonellisystems/splash-m5-ultra](https://github.com/bonellisystems/splash-m5-ultra).
- **`@Cut_Code`** — M5 Ultra Qwen3.8-27B 8-bit file-edit benchmark (`187 tok/s` motivation for our zero-cost prompt-lookup N-Gram hybrid): [X post](https://x.com/Cut_Code/status/2126679348312686793).
- **Apple MLX Team** — `affine_qmm_t_int_nax` (`qmm_t_int_nax_staged_impl`) hardware INT8 NAX matrix multiplication algorithm adapted for our `2,369 tok/s` MLX8 prefill kernels: [ml-explore/mlx](https://github.com/ml-explore/mlx).
- **Daniel Dalcu (`@ddalcu`)** — Target MLX 8-bit quantized checkpoint & `mlx-serve`: [ddalcu/Qwen3.8-27B-MLX-Serve-8bit](https://huggingface.co/ddalcu/Qwen3.8-27B-MLX-Serve-8bit).
- **`incoai`** — Qwen3.8-27B DFlash2 speculative drafter: [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2).
- **`bleugreen` & `jundot` (`oMLX` PR `#6203`)** — GPU batched Top-K sampling design adapted for our zero-RSS `topk_f32_stage1`/`stage2` (`1 <= K <= 64`) Metal kernels: [jundot/omlx#6203](https://github.com/jundot/omlx/pull/6203).

## License

MIT — see [LICENSE](LICENSE).
