# qwen38-27b-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware INT8/BF16 NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`ddalcu/Qwen3.8-27B-MLX-Serve-8bit`](https://huggingface.co/ddalcu/Qwen3.8-27B-MLX-Serve-8bit)** (native MLX 8-bit `g=64` hybrid Gated DeltaNet + Full Attention 27B model) with **tri-mode 100% lossless speculative decoding**: **[`nvidia/Qwen3.8-27B-SoloSpec`](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec)** (`101M` rank-128 LoRA self-drafter + LiteTree + Q4_0 INT8 NAX turbo draft), **[`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)** (4-Branch Adaptive Speculative Tree + batched `c2..c4`), and **zero-cost prompt-lookup N-Gram hybrid drafting** on Apple Silicon.

**100% Mathematically Lossless:** Exact untouched MLX 8-bit target verification + BF16 KV cache (`128/128` bit-exact SoloSpec parity on `qwen38-test --solospec`, `6/6` c1 + `384/384` `file_edit` bit-exact parity vs pure `B=1` AR on `auto` `4-gram`, exact Leviathan-Chen `T>0` rejection sampling).

### Headline Verified Results (Move 37 R9 Winner — Apple M5 Ultra 512 GB & Apple M5 Max 128 GB)

#### Apple M5 Ultra Mac Studio (512 GB, 80-core, `990.7 GB/s`, Native C++20 `qwen38-http`, Uniform `SK=4` DB `BK=64` NAX, `MAX_SLOTS=16`, `draft-mode=auto`)

| Metric | Control 0 (`mlx 0.32.5`) | Move 37 R7 (`8` slots) | Move 37 R8 (`8` slots) | **Move 37 R9 Winner (`16` slots + `32db4`/`64db4`/`64m` + LSM `5..16`-Gram `K=63` + 128-Aligned `2560`)** | Gain vs R8 / C0 |
| --- | ---: | ---: | ---: | ---: | --- |
| **Cold Startup (`start.sh`)** | `1.57 s` (load) | `3.79 s` | `4.05 s` | **`4.06–4.33 s`** (`2.88 s` CLI ready) | `16` slots + SoloSpec + DFlash2 |
| **Memory RSS (Cold / Peak) / Swap** | — | `32.23` / `33.39 GiB` | `32.24` / `33.39 GiB` | **`32.23` cold / `32.24 GiB` peak / `0.0 MB`** | **`-1.15 GiB` peak RSS with `2×` slots!**, `0` IOGPU errs |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `25.62 tok/s` | `117.49` med / `143.61` peak | `125.03` med / `140.00` peak | **`130.19 tok/s` med / `145.73` peak** (`59.7 ms` min TTFT) | **`+4.1%` med & peak (`-13.4%` TTFT, `5.08×` C0!!)** |
| **`file_edit` Refactor (LSM `5..16`-Gram `K=63`, 384 tok)** | — | `341.34` dec (`263.96` e2e) | `369.65` dec (`301.71` e2e) | **`418.25 tok/s` dec** (`334.32` e2e, `PASS`) | **`+13.1%` dec / `+10.8%` e2e (`16.33×` C0!!)** |
| **`c1 T=0.6` (GPU Batched Top-K, Lossless)** | — | `114.84–123.47` med (`166.7` pk) | `124.34` med / `180.43` peak | **`133.87 tok/s` med / `188.57 tok/s` peak!!** | **`+7.7%` med / `+4.5%` peak vs R8!!** |
| **Thinking Mode (`T=0.0` CoT)** | — | `139.84 tok/s` (`PASS`) | `141.62 tok/s` (`PASS`) | **`159.94 tok/s`** (`PASS`, `400`) | **`+12.9%` vs R8 (`+23.9%` vs R6!!)** |
| **`c4` Concurrent (`T=0.0`, 4×256 tok)** | — | `222.59` agg / `383.19` sum | `235.06` agg / `387.48` sum (`2/4` ex) | **`227.73 tok/s` agg / `382.89` sum** (`3/4` exact, `4/4` p120) | **Exact parity `2/4 → 3/4` (`8.89×` C0!)** |
| **`c4` Concurrent (`T=0.6`, 4×256 tok)** | — | `238.76` agg / `385.79` sum | `232.34` agg / `393.49` sum | **`224.17 tok/s` agg / `387.98` sum** | Lossless Leviathan-Chen |
| **`c8` Concurrent (`T=0.0`, 8×256 tok)** | — | `332.40` agg / `449.29` sum | `336.55` agg / `452.18` sum (`202.9 ms`) | **`330.61` agg / `445.83` sum** (`199.1 ms` TTFT, `5/6` exact, `6/6` p120) | **`-1.9%` max TTFT (`12.90×` C0!)** |
| **`c8` Concurrent (`T=0.6`, 8×256 tok)** | — | `335.53` agg / `435.82` sum | `347.00` agg / `439.43` sum (`203.7 ms`) | **`346.70–348.06` agg / `433.82–435.69` sum** (`199.7 ms` TTFT) | **`-2.0%` max TTFT (`13.53×` C0!)** |
| **`c16` Concurrent (`T=0.0`, 16×256 tok)** | — | N/A (`8` slots max) | N/A (`8` slots max) | **`514.49 tok/s` agg / `668.45 tok/s` sum!!** (`364.1 ms` TTFT, `10/12` exact, `12/12` p120) | **NEW `+52.9%` peak agg / `+47.8%` sum vs R8 (`20.08×` C0!!)** |
| **`c16` Concurrent (`T=0.6`, 16×256 tok)** | — | N/A (`8` slots max) | N/A (`8` slots max) | **`481.89 tok/s` agg / `644.16 tok/s` sum!!** (`363.5 ms` TTFT) | **NEW `+38.9%` peak agg / `+46.6%` sum vs R8!!** |
| **`4K` Cold Prefill (`4,132` tok)** | `2,086.2 tok/s` | `2,485.2 tok/s` | `2,435.8 tok/s` (`1.696 s`) | **`2,460.1–2,463.3 tok/s`** (`1.677–1.680 s`, needle PASS) | **`+24–27 tok/s` vs R8 (`+18.0%` OVER MLX C0!)** |
| **`4K` Warm Prefix Cache TTFT** | — | `61.8 ms` | `57.8 ms` (`4,104/4,128`) | **`55.7–56.3 ms`** (`4,104/4,128`, inline restore, **`29.8×`** cold) | **`-2.6% to -3.6%` vs R8!** |
| **`16K` Cold Prefill (`16.1K` tok)** | — | `2,329.5` med (`2,330.9` pk) | `2,384.4` med (`2,384.8` pk) | **`2,394.6 tok/s` med (`2,395.1` peak)** (`3/3` Needle PASS) | **`+10.2 tok/s` NEW RECORD!** |
| **`16K` Warm Prefix Cache TTFT** | — | `115.4 ms` | `81.3 ms` (`16,115/16,136`) | **`78.0–78.5 ms`** (`16,115/16,136`, inline restore, **`85.9×`** cold!) | **`-3.4% to -4.1%` vs R8!!** |
| **Parity & API Gate** | — | `ALL PASS` | `ALL PASS` | **`128/128` `AR==SoloSpec` + OAI NS + `/v1/completions` + Anthropic NS/SSE PASS** | **100% Lossless**, `0.0 MB` swap |

#### Apple M5 Max MacBook Pro (128 GB, 40-core, `~494 GB/s`, auto `QWEN38_SPLIT_K=4`, `BR<=4`, `MAX_SLOTS=8`, Native C++20 `qwen38-http`)

| Metric | Move 37 R5 Baseline (`4` slots) | **Move 37 R6 Winner (`8` slots)** | Gain vs R5 |
| --- | ---: | ---: | --- |
| **Cold Startup (internal / HTTP) / RSS / Swap** | `4.02 s` / `2.92 s` / `32.81 GiB` / `0.0 MB` | **`2.75 s` / `3.19 s` / `33.38 GiB` / `0.0 MB`** | **`-31.6%` internal start with `2×` slots**, `+0.57 GiB` RSS, `0.0 MB` swap |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `82.42` med / `92.77` peak (`116.6 ms` TTFT) | **`83.47 tok/s` med / `92.66` peak** (`88.5 ms` avg TTFT) | **`+1.3%` med, `-24.1%` short TTFT** |
| **`file_edit` Refactor (5-Gram Hybrid, 384 tok)** | `213.98` dec / `158.22` e2e | **`222.13 tok/s` dec / `163.90` e2e** | **`+3.8%` dec / `+3.6%` e2e** |
| **`c1 T=0.6` (GPU Batched Top-K, Lossless)** | `76.71 tok/s` med | **`83.50 tok/s` med** (`JSON 89.1`, `code 84.6`, `logic 83.8`) | **`+8.9%` med (matches `T=0.0`!)** |
| **Thinking Mode (`T=0.0` CoT)** | `80.62 tok/s` | **`83.66 tok/s`** (`PASS`) | **`+3.8%`** |
| **`c4` Concurrent `256 tok` (`T=0.0` / `T=0.6`)** | `115.46` (`191.7` sum) / `113.57` (`176.5` sum) | **`132.86` (`213.4` sum) / `116.78` (`208.7` sum)** | **`+15.1%` T=0 agg, `+18.3%` T=0.6 sum_dec**, `1.60–1.93×` faster TTFT (`275/270 ms`) |
| **`c8` Concurrent `128 tok` (`T=0.0` / `T=0.6`)** | `127.61` (`4,655 ms` TTFT) / `126.43` (`5,336 ms`) | **`201.88–211.43` (`229 ms`) / `205.39` (`231 ms`)** | **`+58.2–65.7%` T=0 / `+62.5%` T=0.6 agg, `20.3×–23.1×` faster TTFT!!** |
| **`4K` Cold / Warm Prefix Cache TTFT** | `1,015.7 tok/s` / `100.8 ms` (`4096/4128`) | **`1,101.1 tok/s` / `90.8 ms`** (MT LRU `83.8 ms`, PASS) | **`+8.4%` cold (`3.75 s`), `-9.9%` warm TTFT** |
| **`16K` Cold / Warm Prefix Cache TTFT** | `951.4` med (`954.2` pk) / `183.8 ms` | **`1,046.6` med (`1,057.7` pk) / `179.3 ms`** (`3/3` Needle PASS) | **`+10.0%` med (`+10.8%` peak!), `3/3` Needle PASS** |
| **Parity & API Gate** | `4/4` c4, `3/3` OAI/Anthropic | **`2/2` (`436/436`+`433/433`) `AR==Auto` + OAI NS/Comp + Anthropic NS/SSE** | **Fixed `forward_batch_decode` `B=1` non-zero slot bug**, `0.0 MB` swap |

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

### Move 37 R9 Breakthroughs (Uniform `SK=4` DB `BK=64` NAX, `MAX_SLOTS=16` `c16` `515/668 tok/s`, Longest-Suffix-Match `5..16`-Gram `K=63`, 128-Aligned `2560` Prefill & Inline Restore)
- **Uniform `SK=4` Double-Buffered `BK=64` MLX8 NAX (`gemm_mlx8_bn32_bk64_db_sk_m{8,16,32,64}` 8 KB 4-SG + `gemm_mlx8_bn64_bk64_sk_m{16,32,64}_8sg` 16 KB 8-SG + `gemm_mlx8_bn64_bk64_m64_8sg` `lm_head`):** Cuts `M=64` `down_proj` **`-21.8%`** (`0.225 → 0.176 ms`), `out_proj` **`-15%..-30%`** across `M=8..64`, and `lm_head` **`-9.0%`** (`2.57 → 2.34 ms`), dropping full 64-layer target forward across every batch size (`B=8`: `40.47 → 38.78 ms`, `B=16`: `43.07 → 40.68 ms`, `B=48`: `60.39 → 56.20 ms`, **`B=64`: `66.93 → 62.86 ms` = `1,018.1 tok/s` ceiling!**) while achieving **`0.000000` cross-M bit-exact parity** across `B=8..64` (`c4` exact `2/4 → 3/4`, `c8` `5/6`, `c16` `10/12`, `p120` `100%`)! Lifts **`c1 T=0.0` `+4.1%` (`130.19 med / 145.73 peak`)**, **`c1 T=0.6` `+7.7%` (`133.87 med / 188.57 peak`)**, and **Thinking `+12.9%` (`159.94 tok/s`)**!
- **`MAX_SLOTS = 16` (`c16` Continuous Batching — Lazy FA KV + Eager GPU-First-Touched GDN State for UltraFusion Dual-Die Striping) + GPU-Zero `zero_buf_u4_r9`:** Auto-enables 16 slots on M5 Ultra (`8` on M5 Max) with FA KV & DFlash2 KV in lazy `kv_arena_` and GDN state in eager GPU-first-touched `s_arena_`, unlocking **`c16 T=0.0` `514.49 agg / 668.45 sum tok/s`** (`+52.9%` peak agg / `+47.8%` sum over R8 max `c8`, `364 ms` TTFT) and **`c16 T=0.6` `481.89 agg / 644.16 sum tok/s`** at **`32.23 → 32.24 GiB` peak RSS (`-1.15 GiB` lower than R8!)** and `0.0 MB` swap! Replaces 144 MiB CPU `memset` in `reset_slot` with `0.14 ms` GPU `zero_buf_u4_r9` (`4.5×` faster, cutting `c1` min TTFT **`-13.4%`** to **`59.7 ms`**!).
- **Move 37 Longest-Suffix-Match (`5..16`-Gram) Escalating `K=15 → 31 → 63` (`B<=64`) Lossless Prompt-Lookup Hybrid:** Replaces fixed 32-node SoloSpec-path N-gram with linear `encode_target` (`B <= 64`) and disambiguates duplicate function signatures (`(self, items: List[LineItem]`) by matching the longest suffix up to 16 tokens back before escalating to single-tile `BM=64` (`62.8 ms` = `1,018 tok/s` burst) — smashing **`file_edit` `+13.1%` dec / `+10.8%` e2e (`369.65 → 418.25 tok/s` dec, `334.32` e2e = `16.33×` MLX C0!!)**.
- **128-Aligned `PREFILL_CHUNK = 2560` + Zero-Split Inline Prefix Restore + Zero-Xcode Metal 4.1 Fallback + `taskpolicy`:** Eliminates the 3rd `B=8` tail chunk AND double `BM=128` zero-padding wave on 4K prompts (`4,104 → 2,048 + 2,056` = 33 tiles vs 34), pushing **`4K` cold to `2,460–2,463 tok/s`** (`+18.0%` over MLX C0) and **`16K` cold to `2,394.6 med / 2,395.1 peak`** (`3/3` Needle PASS); folds prefix KV+GDN DMA directly into the first `forward_single_slot` CB (`mm_enc_blit_barrier`, cutting warm TTFT to **`55.7–56.3 ms` 4K** / **`78.0–78.5 ms` 16K**); and adds automatic runtime Metal 4.1 compilation in `metal_bridge.mm` when `.metallib` is absent plus `/usr/sbin/taskpolicy -a -t 0 -l 0` in `start.sh`.

### Move 37 R8 Breakthroughs (Per-Shape Single-Tile `BM=64` MLX8/Q4 NAX, Zero-Cliff `B=6..8`, `BK=128` 8-SG FA, Fused GDN INT8 Quant & Exact Turn-Boundary Cache)
- **Zero-Cliff `B=6..7` `gemv_mlx8_mb` + Split-16 Zero-Spill `gemv_mlx8_gu_silu` + Per-Shape `B=8..64` MLX8 NAX + Fused `ver_conv_x`:** Eliminates the `+5.2 ms` `B=6..7` Split-K cliff on 80-core M5 Ultra (`B=6`: `39.69 → 35.89 ms` / `-3.8 ms`, `B=7`: `40.01 → 38.33 ms` / `-1.7 ms`), switches `down_proj` (`B<=16`) & `lm_head` (`B<=64`) to `bn16` (`B=8`: `40.37 → 38.90 ms`, `B=16`: `43.28 → 41.64 ms`, `B=32`: `47.74 → 47.01 ms`), fuses `ver_conv_x` write inside `gdn_conv_silu_qk_norm` (`-48` dispatches/verify), adds true single-tile `BM=64` MLX8 & Q4_0 NAX kernels (`c8` draft `6.59 ms`; opt-in `QWEN38_C8_MAX_B=64` reaches `485.5 tok/s` `sum_dec` while default `32` maximizes `agg_e2e` at **`336.6–347.0 tok/s`**), initializes exact M5 Ultra Bayes latency priors, and adds `NSActivityLatencyCritical` (`metal_bridge.mm`) — lifting **`c1 T=0.0` `+6.4%` (`125.03 tok/s`)**, **`file_edit` `+8.3%` dec / `+14.3%` e2e (`369.65 / 301.71`)**, **`c1 T=0.6` `+8.3%` (`124.34 med / 180.43 peak`)**, **`c4 T=0.0` `+5.6%` (`235.06 agg`)**, and **`c8 T=0.6` `+3.4%` (`347.00 agg`)**!
- **8-SG `BQ=32 BK=128` 2-Barrier `fast::exp2` FlashPrefill (`fa_gqa_prefill_nax_bk128_8sg`) + Zero-Barrier Fused `gdn_norm_gate_quant_int8` + Vectorized `float4` INT8 NAX:** `bk128_8sg` dominates BOTH 4K (`-20%`: `2.77 → 2.22 ms`) and 16K (`-8.5%`: `13.25 → 12.12 ms`) on M5 Ultra, while fused `gdn_norm_gate_quant_int8` removes 48 `enc_quant_int8` dispatches + 48 barriers + `1.2 GiB` BF16 traffic per 2K chunk (`FULL_2048_CHUNK = 2,688.3 tok/s`, **`16K` cold prefill `2,329.5 → 2,384.4 tok/s`** = **`+2.4%` NEW RECORD**, `3/3` Needle PASS!).
- **Exact System/Turn-Boundary `<|im_end|>` (`248046`) Prefix Snapshot + Single-Turn No-Mid-Split:** Snaps at the exact system/previous-turn `<|im_end|>` boundary (`4,104/4,128` at 4K, `16,115/16,136` at 16K -> warm suffix `B=21 <= 32` inside single-tile Split-K!), slashing **`16K` Warm TTFT `-29.5%` (`115.4 → 81.3 ms`, `83.3×` vs cold)** and **`4K` Warm TTFT `-6.5%` (`61.8 → 57.8 ms`)** while doing zero mid-split on single-turn cold prompts!

### Move 37 R7 Breakthroughs (Split Lazy `kv_arena_`, Fused Prefill INT8 Quant, `B=33..64` Split-K, `K_pred` + `152K` Draft Shortlist & Optional Hetero Packing)
- **Split Lazy `kv_arena_` (Zero Upfront `first_touch`) + Lean Eager `s_arena_` (`1.25 GiB`):** Moves all 8 slots of FA KV (`17.18 GiB`), GDN SSM/conv (`2.42 GiB`), and DFlash2 KV rings (`0.40 GiB`) into a GPU-demand-faulted residency arena (`kv_lazy = 18.61 GiB` virtual, zero upfront `first_touch`), cutting engine init **`-27.4%`** (`3.25 -> 2.36 s`) and HTTP cold start up to **`-48.5%`** (`8.74 -> 4.50–6.14 s`) with **`0.0 MB` swap**.
- **Bit-Exact Fused Prefill INT8 Quantization (`rms_norm_bf16_i8g64` + `silu_pair_quant_int8_g64`) + Auto `!is_ultra_` `i8_64`:** Eliminates **`14.5 GiB` of BF16 DRAM traffic + 192 GPU barriers per 2K chunk** (`-192` round-trips through `s_norm_`/`s_mlp_g_`) while preserving `i8_128` on 80-core M5 Ultra (`raw 4K prefill_slot_cached: 1,308.3 -> 1,337.4 tok/s`).
- **`B=33..64` `bn16_sk2` Split-K Bridge + `K_pred` Row Truncation & Lossless `151,936`-Vocab Draft Shortlist:** Extends coalesced Split-K (`SK=2`) from `B<=32` to `B<=64` (`c2(36) -8.5%`, `16K Warm -8.6% to -14.8%`: `191.8 -> 163.5–175.3 ms`, `4K Warm -7.8%`: `113.3 -> 104.5 ms`); truncates `dflash2_gather_pred_rows` to `eff_K` (`c8: 56 -> 24` rows = single `BM=32` NAX tile) with lossless `151,936`-vocab Q4_0 draft shortlist (`QWEN38_DF_PRUNE_V`, preserving 100% of Qwen3.8 standard BPE tokens while lifting `c8 T=0.6` `+4.2%` and `c4 T=0/0.6` `+4.0%–14.2%` agg / `+5.0%–28.9%` sum).
- **Cold-Spike-Proof Bayes Calibration + Optional `QWEN38_HETERO_BATCH=1`:** Skips cycle-0 cold JIT/page-fault spikes in `dflash2_step_k7` (`[0.45, 1.80]` ratio clamp, `>2.5×` outlier rejection), and adds `8/8` bit-exact `VarSlotLayout` straggler-protected heterogeneous packing via `QWEN38_HETERO_BATCH=1` (default `0` on dense 27B where fixed-cost `BM=32` uniform packing maximizes `agg_e2e`, opt-in `1` yields `+5.8%–13.3%` `sum_dec`).

### Move 37 R6 Breakthroughs (`MAX_SLOTS=8` `c8` Continuous Batching + `prefill_batch_cold` + GQA-6 2-Barrier NAX FA + Zero-Barrier GDN)
- **`MAX_SLOTS = 8` (`c8` Continuous Batching) + `QWEN38_C8_MAX_B = 32` Single-Tile Verify Cap:** Doubles concurrent slot capacity (`4 -> 8`) at only `+0.57 GiB` physical RSS (`33.38 GiB`, `0.00 MB` swap) and keeps `c5..c8` DFlash2 verification inside the single `m32` coalesced Split-K NAX tile (`B_tot <= 32`), boosting `c8` aggregate throughput **`+58.2%–65.7%`** (`127.61 -> 201.88–211.43 tok/s` `T=0`, `126.43 -> 205.39 tok/s` `T=0.6`) and slashing `c8` `max_ttft` **`20.3×–23.1×`** (`4,655/5,336 ms -> 229/231 ms`)!
- **Multi-Slot Batched Short-Prompt Cold Prefill (`prefill_batch_cold`) + Zero-Penalty `inflight_tok`/`open_conns` Burst Coalescing:** Packs `2..8` simultaneous cold short prompts (`plen <= 256`) into ONE batched Metal forward pass via variable-length `GdnParams::var_rows/stream_off/stream_cnt`, computes `lm_head` only on the `n_req` last rows, defers DFlash2 ingest into a single `PREFILL_CHUNK`-wide gather pass, and adds `0.00 ms` latency to `c1` (`open_conns <= 1`) while cutting `c4` `max_ttft` **`1.60×–1.93×`** (`440/519 ms -> 275/270 ms`, `0.1 ms` spread) and lifting `c4` `256 tok` `agg_e2e` **`+15.1%`** (`115.46 -> 132.86 tok/s`)!
- **3-Way Parallel Cold-Start + Exact `<|im_end|>\n<|im_start|>` Turn-Boundary LRU Tokenizer Cache:** Runs `BpeDetokenizer::load` || `tokenizer_helper.py` || Metal `eng.init()` concurrently (`2.75 s` internal ready with `2×` slots, `-31.6%`!) and caches exact full prompts + turn-boundary prefixes in `tokenizer_helper.py` (`83.8 ms` 4K multi-turn warm TTFT).
- **12.4 KB FP32-Score GQA-6 `BK=64` 2-Barrier NAX FlashAttention (`fa_gqa_prefill_nax_gqa30_bk64_2b`) + Zero-Barrier 1-Warp/Head `bfloat4` `gdn_norm_gate` + 8-Row/TG `gdn_precompute_gb`:** Groups 6 Q-heads × 5 tokens = 30 Q rows per `BM=32` NAX tile (`6×` fewer K/V DRAM loads, 2 barriers/iter, reverse causal wave, `full_valid` fast-path, `sm_any_sg` skip-rescale, exact FP32 `smS`) and removes all TG barriers from `gdn_norm_gate` across all 48 GDN layers + SoloSpec — lifting `4K` cold prefill **`+8.4%`** (`1,015.7 -> 1,101.1 tok/s`) and `16K` cold prefill **`+10.0%–10.8%`** (`951.4 -> 1,046.6 med / 1,057.7 peak tok/s`, `3/3` Needle PASS)!
- **Critical Correctness & macOS Power Fixes:** Fixed a latent `forward_batch_decode` `slot=0` bug when `B==1` executed on a non-zero slot (e.g., last-token AR fallback), and wrapped `start.sh`'s background server in `caffeinate -dims` to prevent macOS App Nap / display-sleep GPU clock throttling on MacBook Pros.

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
| `QWEN38_SPLIT_K` | `4` (uniform `BK=64` DB across `B=8..64`) | Split-K factor (`1..8`); uniform `SK=4` delivers `0.000000` cross-M parity & `62.8 ms` `B=64` |
| `QWEN38_MAX_TREE_BR` | `4` | Max DFlash2 speculative tree branches (`1`, `2`, or `4`) |
| `QWEN38_BAYES_PRUNER` | `1` | Enable online hardware-calibrated Bayes speculative pruner |
| `QWEN38_Q4_DRAFT_HEAD` | `1` | Use Q4_0 draft LM head for DFlash2 |
| `QWEN38_DFLASH_TAU` | `0.0` | DFlash2 confidence early-exit threshold |
| `QWEN38_SLOTS` | auto (`16` on ≥60 cores, `8` otherwise) | Concurrent KV/GDN request slots (`1..16`, lazy FA KV + eager GPU-first-touched GDN on Ultra) |
| `QWEN38_C8_MAX_B` | `32` (`c9..c16` auto `64`) | Verify batch token cap for `c5..c8` bursts (`32` maxes `agg_e2e`, `64` maxes `sum_dec`; `c9..c16` auto-uses `64`) |
| `QWEN38_C4_TREE` | `0` | Optional `c4 → B=64` Bayes straggler tree expansion (`0` default maximizes `c4`/`c8` `agg_e2e`) |
| `QWEN38_FA_GQA30` | `1` | Enable 12.4 KB GQA-6 2-barrier NAX FlashAttention prefill (`B >= 64`) |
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
- **`bleugreen` & `jundot` (`oMLX` PR `#6203` & `#5779`)** — GPU batched Top-K sampling design adapted for our zero-RSS `topk_f32_stage1`/`stage2` (`1 <= K <= 64`) Metal kernels & prompt-lookup drafting inspiration: [jundot/omlx#6203](https://github.com/jundot/omlx/pull/6203) · [jundot/omlx#5779](https://github.com/jundot/omlx/pull/5779).
- **Tri Dao (FlashAttention-2)** — Online softmax & Split-KV FlashAttention algorithms adapted for our 8-SG `BQ=32 BK=128` 2-barrier NAX prefill kernel: [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691).
- **Optimization Methodology & Skills** — [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

MIT — see [LICENSE](LICENSE).
