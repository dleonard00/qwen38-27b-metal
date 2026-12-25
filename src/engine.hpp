#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "arena.hpp"
#include "metal_bridge.h"
#include "weights.hpp"

namespace qwen38 {

using ergo::MetalArena;
using ergo::Slice;

struct EmbedParams { uint32_t B, H; };
struct RmsNormParams { uint32_t B, D; float eps; };
struct PairElemParams { uint32_t n; };
struct Bf16GemvParams { uint32_t B, N, K, flags; };
struct Bf16NaxParams { int32_t M, N, K; uint32_t flags; };
struct Q8GemvParams { uint32_t M, N, K, flags; };
struct Mlx8Params { uint32_t M, N, K, flags; };
struct SplitKParams { uint32_t M, N, K, flags, split_k; };
struct HsumParams { uint32_t B, K, K32; };
struct DequantMlx8Params { uint32_t N, K; };
struct ArgmaxParams { uint32_t B, V, chunks; };
struct GdnParams {
    uint32_t B, toks_per_slot, slot, row_off, in_buf_mask, out_buf_mask, max_slots;
    uint32_t conv_dim, stride_all, conv_stride, ssm_stride;
    float eps;
    uint32_t var_rows = 0u;
    uint32_t stream_off[16] = {};
    uint32_t stream_cnt[16] = {};
};
struct GdnWyParams { uint32_t B, num_chunks, in_stride, cur_slot, ssm_stride; };
struct QuantInt8Params { uint32_t M, K, kg, M_pad; };
struct RmsQuantInt8Params { uint32_t M, D, kg, M_pad; float eps; };
struct FaPrepParams {
    uint32_t B, q_heads, kv_heads, head_dim, qkv_dim, kv_pool_tokens, q_head_major, _pad0;
    float rope_theta, eps;
    uint32_t slot_kv_base[16];
    int32_t  slot_rope_delta[16];
};
static_assert(sizeof(FaPrepParams) == 168, "FaPrepParams layout must match Metal shader");
struct FaAttnParams {
    uint32_t B, start_pos, slot, q_heads, kv_heads, kv_pool_tokens, kv_base;
    float scale;
    uint32_t split_nk;
    uint32_t slot_kv_base[16];
};
static_assert(sizeof(FaAttnParams) == 100, "FaAttnParams layout must match Metal shader");
struct TopkDynParams { uint32_t B, V, chunks, K; };
struct DFlashConcatParams { uint32_t B, H; };
struct DraftConvParams { uint32_t B, H, group_size, num_groups, block_size, side, has_norm; float eps; };
struct DFlash2HeadParams { uint32_t B, n_heads, start_pos, write_kv, ring_cap; float eps, rope_theta; };
struct DFlash2ScatterParams { uint32_t B, n_heads, ring_cap, kv_stride; float eps, rope_theta; };
struct DFlash2AttnParams { uint32_t q_len, ctx_end, window, ring_cap; float scale; };
struct DFlash2BatchAttnParams { uint32_t B_streams, block_size, window, ring_cap, kv_stride; float scale; };
struct GatherPredParams { uint32_t B_streams, H, K_pred; };
struct QuantQ4Params { uint32_t N, K, total_g32; };
struct SoloVocabParams { uint32_t M, H, R, row_off; };
struct SoloFaParams {
    uint32_t B, slot, start_pos, q_heads, kv_heads, qkv_dim, kv_pool_tokens, kv_base;
    float rope_theta, eps, scale;
    int32_t rope_delta;
    uint32_t depths[32];
    uint32_t anc_mask[32];
};
static_assert(sizeof(SoloFaParams) == 304, "SoloFaParams layout must match Metal shader");
struct SoloCommitParams {
    uint32_t slot, in_buf, num_slots, start_pos, n_commit, kv_pool_tokens, kv_base, conv_dim, conv_stride, ssm_stride;
    uint8_t  nodes[32];
};
static_assert(sizeof(SoloCommitParams) == 72, "SoloCommitParams layout must match Metal shader");
struct SoloGdnParams {
    uint32_t B, slot, in_buf, num_slots, conv_dim, stride_all, conv_stride, ssm_stride, num_ops;
    float eps;
    int8_t  anc3[32][3];
    uint8_t ops[128];
    uint8_t args[128];
};
struct SoloTopkParams { uint32_t B, V, chunks, mask_id; };
struct LiteTreeScoreParams { int32_t root_tok; };

struct DFlashStats {
    uint64_t cycles = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    uint64_t emitted = 0;
};

// Move 37 R3: GPU-Resident Prefix Pool Slot (mm_enc_copy_buf 1-3 ms blit vs 500+ ms CPU memcpy!)
struct PrefixSlot {
    std::vector<int32_t> tokens;
    uint32_t len = 0;
    uint32_t df_len = 0;
    uint64_t lru_seq = 0;
    bool allocated = false;
    Slice fa_k[Qwen38Config::NUM_FA_LAYERS];
    Slice fa_v[Qwen38Config::NUM_FA_LAYERS];
    Slice gdn_conv[Qwen38Config::NUM_GDN_LAYERS];
    Slice gdn_ssm[Qwen38Config::NUM_GDN_LAYERS];
    Slice df_k[Qwen38Config::DF_LAYERS];
    Slice df_v[Qwen38Config::DF_LAYERS];
};

class Qwen38Engine {
public:
    static constexpr uint32_t MAX_SLOTS        = 16;
    static constexpr uint32_t MAX_SUB_SLOTS    = 32;
    static constexpr uint32_t MAX_PREFIX_SLOTS = 2;
    static constexpr uint32_t PREFILL_CHUNK    = 2560;
    static constexpr uint32_t MAX_VERIFY_B     = 64;
    static constexpr uint32_t DF_RING          = 2048;

    struct VarSlotLayout {
        uint32_t n_streams = 0;
        uint32_t off[MAX_SLOTS] = {};
        uint32_t cnt[MAX_SLOTS] = {};
    };

    Qwen38Engine() = default;
    ~Qwen38Engine() { shutdown(); }

    void shutdown() {
        if (!ctx_) return;
        mm_residency_release(ctx_);
        if (at_) { mm_argtable_destroy(at_); at_ = nullptr; }
        auto dp = [&](MMPipeline*& p) { if (p) { mm_pipeline_destroy(p); p = nullptr; } };
        dp(p_first_touch_); dp(p_embed_); dp(p_rms_norm_); dp(p_rms_norm_hsum_); dp(p_silu_pair_); dp(p_silu_pair_hsum_);
        dp(p_bf16_mb_); dp(p_bf16_nax_); dp(p_bf16_nax_64x128_); dp(p_bf16_nax_m32_); dp(p_bf16_nax_m16_);
        dp(p_q8_mb_); dp(p_q8_gu_mb_);
        dp(p_q4_mb_); dp(p_q4_gu_mb_); dp(p_q4_nax_m8_); dp(p_q4_nax_m16_); dp(p_q4_nax_m32_);
        dp(p_mlx8_mb_); dp(p_mlx8_mb_2r_); dp(p_mlx8_gu_mb_); dp(p_mlx8_nax_m16_); dp(p_mlx8_nax_m32_);
        dp(p_mlx8_nax_m32_n128_); dp(p_mlx8_nax_prefill_); dp(p_deq_mlx8_); dp(p_x_hsum_);
        dp(p_mlx8_bn32_m8_); dp(p_mlx8_bn32_m16_); dp(p_mlx8_bn32_m32_);
        dp(p_mlx8_bn16_m8_); dp(p_mlx8_bn16_m16_); dp(p_mlx8_bn16_m32_);
        dp(p_mlx8_bn32_sk_m8_); dp(p_mlx8_bn32_sk_m16_); dp(p_mlx8_bn32_sk_m32_);
        dp(p_mlx8_bn16_sk_m8_); dp(p_mlx8_bn16_sk_m16_); dp(p_mlx8_bn16_sk_m32_);
        dp(p_splitk_red_); dp(p_splitk_gu_silu_);
        dp(p_argmax1_); dp(p_argmax2_); dp(p_topk16_1_); dp(p_topk16_2_);
        dp(p_gdn_conv_); dp(p_gdn_conv_pf_); dp(p_gdn_gb_); dp(p_gdn_rec_); dp(p_gdn_rec_pf_); dp(p_gdn_rec_4dv_);
        dp(p_gdn_norm_gate_); dp(p_gdn_save_x_); dp(p_gdn_conv_commit_);
        dp(p_fa_prep_); dp(p_fa_prep_mrope_); dp(p_fa_dec_); dp(p_fa_prefill_); dp(p_fa_prep_tree_); dp(p_fa_dec_tree_);
        dp(p_df_concat5_); dp(p_df_concat5_gather_); dp(p_df_conv_prep_); dp(p_df_conv_fin_);
        dp(p_df_qk_prep_); dp(p_df_v_ring_); dp(p_df_k_scatter_); dp(p_df_v_scatter_);
        dp(p_df_sdpa_); dp(p_df_qk_batch_); dp(p_df_sdpa_batch_); dp(p_df_gather_pred_);
        dp(p_q4_bn32_m8_); dp(p_q4_bn32_m16_); dp(p_q4_bn32_m32_);
        dp(p_q4_bn32_sk_m8_); dp(p_q4_bn32_sk_m16_); dp(p_q4_bn32_sk_m32_);
        dp(p_df_qkv_prep_); dp(p_df_qkv_batch_); dp(p_df_sdpa_blk_); dp(p_df_sdpa_batch_blk_);
        dp(p_gdn_wy_prep_); dp(p_gdn_wy_scan_); dp(p_mlx8_64x64_db_); dp(p_mlx8_128x64_sb_);
        dp(p_quant_i8_); dp(p_mlx8_i8_64_); dp(p_mlx8_i8_128_);
        dp(p_quant_q4_); dp(p_bf16_m32_solo_); dp(p_solo_rms1e5_); dp(p_solo_vocab_post_);
        dp(p_fa_prep_solo_); dp(p_fa_dec_solo_); dp(p_fa_commit_path_);
        dp(p_gdn_conv_solo_); dp(p_gdn_rec_solo_); dp(p_gdn_conv_commit_path_); dp(p_gdn_ssm_commit_path_);
        dp(p_solo_topk1_); dp(p_solo_topk2_); dp(p_lt_ln_mw_); dp(p_lt_scores_);
        dp(p_quant_i8_g32_); dp(p_q4_i8_m32_); dp(p_q4_i8_sk_m32_);
        dp(p_lora_a_sk_); dp(p_gdn_rec_solodraft_4dv_); dp(p_rms_norm_i8g32_);
        dp(p_q4_i8_bk128_m32_); dp(p_q4_i8_bk128_sk_m32_); dp(p_mlx8_bn64_sk_m32_);
        dp(p_q4_i8_bk64_db_m32_); dp(p_q4_i8_bk64_db_sk_m32_);
        dp(p_topk_s1_); dp(p_topk_s2_); dp(p_fa_prefill_sk_); dp(p_fa_prefill_sk_red_); dp(p_fa_prefill_gqa30_);
        dp(p_df_sdpa_r4_); dp(p_df_sdpa_batch_r4_);
        dp(p_silu_quant_i8_); dp(p_rms_quant_i8_);
        p_arena_.reset();
        dp(p_gdn_norm_gate_i8_); dp(p_fa_prefill_bk128_);
        dp(p_mlx8_bn32_bk64_db_sk_m8_); dp(p_mlx8_bn32_bk64_db_sk_m16_); dp(p_mlx8_bn32_bk64_db_sk_m32_); dp(p_mlx8_bn32_bk64_db_sk_m64_);
        dp(p_mlx8_bn64_bk64_sk_m16_8sg_); dp(p_mlx8_bn64_bk64_sk_m32_8sg_); dp(p_mlx8_bn64_bk64_sk_m64_8sg_); dp(p_mlx8_bn64_bk64_m64_8sg_);
        dp(p_zero_buf_u4_r9_);
        solo_arena_.reset();
        w_arena_.reset();
        kv_arena_.reset();
        s_arena_.reset();
        mm_destroy(ctx_);
        ctx_ = nullptr;
    }

    bool init(const std::string& model_dir, const std::string& metallib_path,
              const std::string& dflash_dir = "", uint32_t max_ctx = 262144, uint32_t num_slots = MAX_SLOTS,
              const std::string& solospec_dir = "") {
        mm_set_qos_interactive();
        auto t0 = std::chrono::steady_clock::now();
        max_ctx_ = std::max<uint32_t>(max_ctx, 256u);
        num_slots_ = std::max<uint32_t>(1u, std::min(num_slots, MAX_SLOTS));
        kv_sub_ctx_ = (max_ctx_ >= 32768u) ? 32768u : ((max_ctx_ + 255u) & ~255u);
        max_subs_per_slot_ = (max_ctx_ + kv_sub_ctx_ - 1u) / kv_sub_ctx_;
        kv_num_sub_ = std::min<uint32_t>(MAX_SUB_SLOTS, std::max(num_slots_, max_subs_per_slot_));
        if (max_subs_per_slot_ > kv_num_sub_) {
            kv_sub_ctx_ = ((max_ctx_ + kv_num_sub_ - 1u) / kv_num_sub_ + 255u) & ~255u;
            max_subs_per_slot_ = (max_ctx_ + kv_sub_ctx_ - 1u) / kv_sub_ctx_;
        }
        kv_pool_tokens_ = kv_num_sub_ * kv_sub_ctx_;
        prefix_max_ctx_ = std::min(max_ctx_, 32768u);
        for (uint32_t i = 0; i < MAX_SUB_SLOTS; ++i) kv_sub_owner_[i] = -1;
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            slot_kv_sub_start_[s] = 0u;
            slot_kv_sub_cnt_[s] = 0u;
            slot_kv_base_[s] = 0u;
            slot_kv_cap_[s] = 0u;
            slot_rope_delta_[s] = 0;
            slot_is_multimodal_[s] = false;
        }

        ctx_ = mm_init(metallib_path.c_str());
        if (!ctx_) return false;

        MMDeviceInfo di{};
        mm_get_device_info(ctx_, &di);
        is_ultra_ = (std::strstr(di.device_name, "Ultra") != nullptr);
        fprintf(stderr, "[qwen38] Device: %s (%.1f GiB RAM, Metal4=%u, ultra=%d)\n",
                di.device_name, (double)di.memory_size / (1024.0 * 1024.0 * 1024.0), di.supports_metal4, (int)is_ultra_);

        auto load_p = [&](const char* name) -> MMPipeline* {
            MMPipeline* p = mm_pipeline_create(ctx_, name);
            if (!p) fprintf(stderr, "[qwen38] FAILED pipeline: %s\n", name);
            return p;
        };

        p_first_touch_      = load_p("first_touch_stripe");
        p_embed_            = load_p("embed_gather_bf16");
        p_rms_norm_         = load_p("rms_norm_bf16");
        p_rms_norm_hsum_    = load_p("rms_norm_bf16_hsum");
        p_silu_pair_        = load_p("silu_pair_bf16");
        p_silu_pair_hsum_   = load_p("silu_pair_bf16_hsum");
        p_bf16_mb_          = load_p("gemv_bf16_mb");
        p_bf16_nax_         = load_p("gemm_bf16_nax");
        p_bf16_nax_64x128_  = load_p("gemm_bf16_nax_64x128");
        p_bf16_nax_m32_     = load_p("gemm_bf16_nax_m32");
        p_bf16_nax_m16_     = load_p("gemm_bf16_nax_m16");
        p_q8_mb_            = load_p("gemv_q8_mb");
        p_q8_gu_mb_         = load_p("gemv_q8_gate_up_silu_mb");
        p_q4_mb_            = load_p("gemv_q4_mb");
        p_q4_gu_mb_         = load_p("gemv_q4_gate_up_silu_mb");
        p_q4_nax_m8_        = load_p("gemm_q4_nax_m8");
        p_q4_nax_m16_       = load_p("gemm_q4_nax_m16");
        p_q4_nax_m32_       = load_p("gemm_q4_nax_m32");
        p_mlx8_mb_          = load_p("gemv_mlx8_mb");
        p_mlx8_mb_2r_       = load_p("gemm_mlx8_nax_m8");
        p_mlx8_gu_mb_       = load_p("gemv_mlx8_gate_up_silu_mb");
        p_mlx8_nax_m16_     = load_p("gemm_mlx8_nax_m16");
        p_mlx8_nax_m32_     = load_p("gemm_mlx8_nax_m32");
        p_mlx8_nax_m32_n128_= load_p("gemm_mlx8_nax_m32_8sg");
        p_mlx8_nax_prefill_ = load_p("gemm_mlx8_nax_prefill");
        p_mlx8_bn32_m8_     = load_p("gemm_mlx8_bn32_bk128_m8");
        p_mlx8_bn32_m16_    = load_p("gemm_mlx8_bn32_bk128_m16");
        p_mlx8_bn32_m32_    = load_p("gemm_mlx8_bn32_bk128_m32");
        p_mlx8_bn32_m64_    = load_p("gemm_mlx8_bn32_bk128_m64");
        p_mlx8_bn16_m8_     = load_p("gemm_mlx8_bn16_bk128_m8");
        p_mlx8_bn16_m16_    = load_p("gemm_mlx8_bn16_bk128_m16");
        p_mlx8_bn16_m32_    = load_p("gemm_mlx8_bn16_bk128_m32");
        p_mlx8_bn16_m64_    = load_p("gemm_mlx8_bn16_bk128_m64");
        p_mlx8_bn32_sk_m8_  = load_p("gemm_mlx8_bn32_bk128_sk_m8");
        p_mlx8_bn32_sk_m16_ = load_p("gemm_mlx8_bn32_bk128_sk_m16");
        p_mlx8_bn32_sk_m32_ = load_p("gemm_mlx8_bn32_bk128_sk_m32");
        p_mlx8_bn32_sk_m64_ = load_p("gemm_mlx8_bn32_bk128_sk_m64");
        p_mlx8_bn16_sk_m8_  = load_p("gemm_mlx8_bn16_bk128_sk_m8");
        p_mlx8_bn16_sk_m16_ = load_p("gemm_mlx8_bn16_bk128_sk_m16");
        p_mlx8_bn16_sk_m32_ = load_p("gemm_mlx8_bn16_bk128_sk_m32");
        p_mlx8_bn16_sk_m64_ = load_p("gemm_mlx8_bn16_bk128_sk_m64");
        p_splitk_red_       = load_p("splitk_reduce_out");
        p_splitk_gu_silu_   = load_p("splitk_reduce_gu_silu");
        p_deq_mlx8_         = load_p("dequant_mlx8_to_bf16");
        p_x_hsum_           = load_p("compute_x_hsum");
        p_argmax1_          = load_p("argmax_f32_stage1");
        p_argmax2_          = load_p("argmax_f32_stage2");
        p_topk16_1_         = load_p("topk16_f32_stage1");
        p_topk16_2_         = load_p("topk16_f32_stage2");
        p_gdn_conv_         = load_p("gdn_conv_silu_qk_norm");
        p_gdn_conv_pf_      = load_p("gdn_conv_silu_qk_norm_prefill");
        p_gdn_gb_           = load_p("gdn_precompute_gb");
        p_gdn_rec_          = load_p("gdn_recurrence_f32");
        p_gdn_rec_pf_       = load_p("gdn_recurrence_f32_prefill");
        p_gdn_rec_4dv_      = load_p("gdn_recurrence_f32_4dv");
        p_gdn_norm_gate_    = load_p("gdn_norm_gate");
        p_gdn_save_x_       = load_p("gdn_save_conv_x");
        p_gdn_conv_commit_  = load_p("gdn_conv_commit_prefix");
        p_fa_prep_          = load_p("fa_qkv_norm_rope_kv_write");
        p_fa_prep_mrope_    = load_p("fa_qkv_norm_rope_kv_write_mrope");
        p_fa_dec_           = load_p("fa_gqa_decode_sdpa_gate");
        p_fa_prefill_       = load_p("fa_gqa_prefill_nax_gate");
        p_fa_prep_tree_     = load_p("fa_qkv_norm_rope_kv_write_tree");
        p_fa_dec_tree_      = load_p("fa_gqa_decode_sdpa_gate_tree");
        p_df_concat5_       = load_p("dflash_concat5_bf16");
        p_df_concat5_gather_= load_p("dflash_concat5_gather_bf16");
        p_df_conv_prep_     = load_p("dflash2_conv_prepare");
        p_df_conv_fin_      = load_p("dflash2_conv_finish_add_norm");
        p_df_qk_prep_       = load_p("dflash2_qk_norm_rope");
        p_df_v_ring_        = load_p("dflash2_v_write_ring");
        p_df_k_scatter_     = load_p("dflash2_k_norm_rope_scatter");
        p_df_v_scatter_     = load_p("dflash2_v_write_ring_scatter");
        p_df_sdpa_          = load_p("dflash2_noncausal_sdpa");
        p_df_qk_batch_      = load_p("dflash2_qk_norm_rope_batch");
        p_df_sdpa_batch_    = load_p("dflash2_noncausal_sdpa_batch");
        p_df_gather_pred_   = load_p("dflash2_gather_pred_rows");
        p_q4_bn32_m8_       = load_p("gemm_q4_bn32_bk128_m8");
        p_q4_bn32_m16_      = load_p("gemm_q4_bn32_bk128_m16");
        p_q4_bn32_m32_      = load_p("gemm_q4_bn32_bk128_m32");
        p_q4_bn32_m64_      = load_p("gemm_q4_bn32_bk128_m64");
        p_q4_bn32_sk_m8_    = load_p("gemm_q4_bn32_bk128_sk_m8");
        p_q4_bn32_sk_m16_   = load_p("gemm_q4_bn32_bk128_sk_m16");
        p_q4_bn32_sk_m32_   = load_p("gemm_q4_bn32_bk128_sk_m32");
        p_q4_bn32_sk_m64_   = load_p("gemm_q4_bn32_bk128_sk_m64");
        p_df_qkv_prep_      = load_p("dflash2_qkv_norm_rope");
        p_df_qkv_batch_     = load_p("dflash2_qkv_norm_rope_batch");
        p_df_sdpa_blk_      = load_p("dflash2_noncausal_sdpa_blk");
        p_df_sdpa_batch_blk_= load_p("dflash2_noncausal_sdpa_batch_blk");
        p_gdn_wy_prep_      = load_p("gdn_wy_prep_32");
        p_gdn_wy_scan_      = load_p("gdn_wy_scan_32");
        p_mlx8_64x64_db_    = load_p("gemm_mlx8_nax_64x64_db");
        p_mlx8_128x64_sb_   = load_p("gemm_mlx8_nax_128x64_sb");
        p_quant_i8_         = load_p("quantize_bf16_to_int8_g64");
        p_mlx8_i8_64_       = load_p("gemm_mlx8_int8_nax_64x64");
        p_mlx8_i8_128_      = load_p("gemm_mlx8_int8_nax_128x64");
        p_quant_q4_         = load_p("quantize_mlx8_to_q4");
        p_bf16_m32_solo_    = load_p("gemm_bf16_nax_m32_solo");
        p_solo_rms1e5_      = load_p("solospec_rmsnorm_1e5");
        p_solo_vocab_post_  = load_p("solospec_vocab_post");
        p_fa_prep_solo_     = load_p("fa_qkv_norm_rope_solotree");
        p_fa_dec_solo_      = load_p("fa_gqa_decode_sdpa_gate_solotree");
        p_fa_commit_path_   = load_p("fa_commit_path");
        p_gdn_conv_solo_    = load_p("gdn_conv_silu_qk_norm_solotree");
        p_gdn_rec_solo_     = load_p("gdn_recurrence_f32_solotree");
        p_gdn_conv_commit_path_ = load_p("gdn_conv_commit_path");
        p_gdn_ssm_commit_path_  = load_p("gdn_ssm_commit_path");
        p_solo_topk1_       = load_p("solospec_topk20_stage1");
        p_solo_topk2_       = load_p("solospec_topk20_stage2");
        p_lt_ln_mw_         = load_p("litetree_ln_mw");
        p_lt_scores_        = load_p("litetree_head_scores");
        p_quant_i8_g32_     = load_p("quantize_bf16_to_int8_g32");
        p_q4_i8_m32_        = load_p("gemm_q4_int8_nax_m32");
        p_q4_i8_sk_m32_     = load_p("gemm_q4_int8_nax_sk_m32");
        p_lora_a_sk_        = load_p("gemm_bf16_lora_a_sk");
        p_gdn_rec_solodraft_4dv_ = load_p("gdn_recurrence_f32_solodraft_4dv");
        p_rms_norm_i8g32_   = load_p("rms_norm_bf16_i8g32");
        p_q4_i8_bk128_m32_  = load_p("gemm_q4_int8_bk128_m32");
        p_q4_i8_bk128_sk_m32_ = load_p("gemm_q4_int8_bk128_sk_m32");
        p_mlx8_bn64_sk_m32_ = load_p("gemm_mlx8_bn64_bk64_sk_m32");
        p_q4_i8_bk64_db_m32_ = load_p("gemm_q4_int8_bk64_db_m32");
        p_q4_i8_bk64_db_sk_m32_ = load_p("gemm_q4_int8_bk64_db_sk_m32");
        p_topk_s1_          = load_p("topk_f32_stage1");
        p_topk_s2_          = load_p("topk_f32_stage2");
        p_fa_prefill_sk_    = load_p("fa_gqa_prefill_splitkv_nax");
        p_fa_prefill_sk_red_= load_p("fa_gqa_prefill_splitkv_reduce_gate");
        p_fa_prefill_gqa30_    = load_p("fa_gqa_prefill_nax_gqa30_bk64_2b");
        p_df_sdpa_r4_       = load_p("dflash2_noncausal_sdpa_r4");
        p_df_sdpa_batch_r4_ = load_p("dflash2_noncausal_sdpa_batch_r4");
        p_silu_quant_i8_    = load_p("silu_pair_quant_int8_g64");
        p_rms_quant_i8_     = load_p("rms_norm_bf16_i8g64");
        p_gdn_norm_gate_i8_ = load_p("gdn_norm_gate_quant_int8");
        p_fa_prefill_bk128_ = load_p("fa_gqa_prefill_nax_bk128_8sg");
        p_mlx8_bn32_bk64_db_sk_m8_   = load_p("gemm_mlx8_bn32_bk64_db_sk_m8");
        p_mlx8_bn32_bk64_db_sk_m16_  = load_p("gemm_mlx8_bn32_bk64_db_sk_m16");
        p_mlx8_bn32_bk64_db_sk_m32_  = load_p("gemm_mlx8_bn32_bk64_db_sk_m32");
        p_mlx8_bn32_bk64_db_sk_m64_  = load_p("gemm_mlx8_bn32_bk64_db_sk_m64");
        p_mlx8_bn64_bk64_sk_m16_8sg_ = load_p("gemm_mlx8_bn64_bk64_sk_m16_8sg");
        p_mlx8_bn64_bk64_sk_m32_8sg_ = load_p("gemm_mlx8_bn64_bk64_sk_m32_8sg");
        p_mlx8_bn64_bk64_sk_m64_8sg_ = load_p("gemm_mlx8_bn64_bk64_sk_m64_8sg");
        p_mlx8_bn64_bk64_m64_8sg_    = load_p("gemm_mlx8_bn64_bk64_m64_8sg");
        p_zero_buf_u4_r9_            = load_p("zero_buf_u4_r9");

        if (!p_first_touch_ || !p_mlx8_mb_ || !p_mlx8_bn32_m8_ || !p_mlx8_bn16_m8_ || !p_mlx8_bn32_sk_m8_ || !p_mlx8_bn32_m64_ || !p_mlx8_bn16_m64_ || !p_mlx8_bn32_sk_m64_ || !p_mlx8_bn16_sk_m64_ || !p_q4_bn32_m64_ || !p_q4_bn32_sk_m64_ || !p_gdn_conv_pf_ || !p_gdn_rec_4dv_ || !p_gdn_wy_prep_ || !p_gdn_wy_scan_ || !p_mlx8_i8_128_ || !p_fa_prep_ || !p_fa_prep_mrope_ || !p_fa_prefill_ || !p_fa_prefill_bk128_ || !p_gdn_norm_gate_i8_ || !p_df_sdpa_batch_ || !p_lt_scores_ || !p_gdn_rec_solo_ || !p_q4_i8_sk_m32_ || !p_lora_a_sk_ || !p_rms_norm_i8g32_ || !p_q4_i8_bk128_sk_m32_ || !p_mlx8_bn64_sk_m32_ || !p_q4_i8_bk64_db_sk_m32_ || !p_topk_s1_ || !p_topk_s2_ || !p_fa_prefill_sk_ || !p_fa_prefill_sk_red_ || !p_fa_prefill_gqa30_ || !p_df_sdpa_r4_ || !p_df_sdpa_batch_r4_ || !p_silu_quant_i8_ || !p_rms_quant_i8_) return false;
        at_ = mm_argtable_create(ctx_, 31);

        w_arena_ = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, 30ull << 30, false, false);
        if (!weights_.load(model_dir, dflash_dir, *w_arena_, p_first_touch_)) return false;

        build_layer_maps();

        // Elastic Lazy kv_arena_ (FA KV GPU-demand faulted, 0 upfront first_touch -> flat cold RSS!)
        // Layout: [4, kv_pool_tokens_, 256] BF16 per K/V layer -> 16x32K = 524,288 pool tokens = 32 GiB virtual (0 GiB cold RSS!)
        // Supports 16x32K / 8x64K / 4x128K / 2x262K elastic contiguous spans with ZERO decode or NAX FA2 overhead!
        size_t fa_pool_bytes = (size_t)Qwen38Config::NUM_FA_LAYERS * 2ull *
                               (size_t)Qwen38Config::FA_KV_HEADS * (size_t)kv_pool_tokens_ *
                               (size_t)Qwen38Config::FA_HEAD_DIM * 2ull;
        size_t df_pool_bytes = weights_.dflash.loaded
                                   ? ((size_t)Qwen38Config::DF_LAYERS * 2ull * (size_t)num_slots_ *
                                      (size_t)DF_RING * Qwen38Config::DF_KV_HEADS * Qwen38Config::DF_HEAD_DIM * 2ull)
                                   : 0ull;
        size_t kv_hint = fa_pool_bytes + df_pool_bytes + (is_ultra_ ? 0ull : ((size_t)num_slots_ * (320ull << 20)));
        kv_arena_ = std::make_unique<MetalArena>(ctx_, 1024ull << 20, kv_hint, false, false);
        size_t s_hint = is_ultra_ ? ((size_t)num_slots_ * (320ull << 20) + (1600ull << 20)) : (1600ull << 20);
        s_arena_ = std::make_unique<MetalArena>(ctx_, 512ull << 20, s_hint, false, false);
        alloc_runtime_buffers();
        s_arena_->commit_and_first_touch(p_first_touch_);

        std::string solo_dir = solospec_dir;
        if (solo_dir.empty()) {
            if (const char* es = std::getenv("QWEN38_SOLOSPEC_DIR")) solo_dir = es;
        }
        if (const char* eq = std::getenv("QWEN38_SOLOSPEC_Q4_DRAFT")) solo_q4_draft_ = (std::atoi(eq) != 0);
        if (const char* dm = std::getenv("QWEN38_DRAFT_MODE")) {
            std::string m(dm);
            if (m == "solospec") draft_mode_ = 2;
            else if (m == "dflash2") draft_mode_ = 1;
            else if (m == "none") draft_mode_ = 0;
            else draft_mode_ = 3; // auto
        }
        if (!solo_dir.empty()) {
            size_t solo_hint = solo_q4_draft_ ? (16ull << 30) : (1ull << 30);
            solo_arena_ = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, solo_hint, false, false);
            if (weights_.load_solospec(solo_dir, solo_q4_draft_, *solo_arena_, p_first_touch_)) {
                init_solospec_gpu();
            } else {
                solo_arena_.reset();
            }
        }

        // True Lazy GPU-resident prefix pool (allocates Metal slabs per slot only on first prefix save -> 0 wired bytes until needed!)
        p_arena_ = std::make_unique<MetalArena>(ctx_, 256ull << 20, 0, false, false);
        for (uint32_t pi = 0; pi < MAX_PREFIX_SLOTS; ++pi) {
            prefix_pool_[pi].len = 0; prefix_pool_[pi].df_len = 0; prefix_pool_[pi].lru_seq = 0;
            prefix_pool_[pi].allocated = false;
            prefix_pool_[pi].tokens.clear();
        }

        if (is_ultra_) {
            // Move 37 R9: Uniform SK=4 DB BK=64 MLX8 NAX (32db4+64db4) + MAX_SLOTS=16!
            // Keep c4_tree_enabled_=false default (B=32 45ms beats B=64 62.8ms on prose stragglers; opt-in QWEN38_C4_TREE=1)
            mb_max_b_ = 7u;
            c8_max_b_ = 32u; // c5..c8 default 32 for max agg_e2e; c9..c16 auto-uses 64! (override via QWEN38_C8_MAX_B)
            c4_tree_enabled_ = false;
            const float u_ema[9] = {0.0f, 33.8f, 32.8f, 32.6f, 33.7f, 34.4f, 35.8f, 38.3f, 38.8f};
            for (int i = 0; i < 9; ++i) t_verify_ema_[i] = u_ema[i];
            t_ver_2_ema_ = 40.7f; t_ver_4_ema_ = 45.0f; t_prop_ema_ = 3.5f;
            t_ver_b16_ema_ = 40.7f; t_ver_b32_ema_ = 45.0f; t_ver_b64_ema_ = 62.8f; t_df_b_ema_ = 4.7f;
        }
        if (const char* c4t = std::getenv("QWEN38_C4_TREE")) c4_tree_enabled_ = (std::atoi(c4t) != 0);
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            slot_acc_num_[s] = 3.0f; slot_conf_den_[s] = 3.1f; slot_cal_[s] = 0.97f;
        }
        if (const char* et = std::getenv("QWEN38_DFLASH_TAU")) dflash_tau_ = std::strtof(et, nullptr);
        if (const char* ed = std::getenv("QWEN38_NO_DFLASH")) if (std::atoi(ed) != 0) dflash_enabled_ = false;
        if (const char* eq = std::getenv("QWEN38_Q4_DRAFT_HEAD")) use_q4_draft_head_ = (std::atoi(eq) != 0);
        if (const char* eb = std::getenv("QWEN38_BAYES_PRUNER")) use_bayes_pruner_ = (std::atoi(eb) != 0);
        if (const char* eb = std::getenv("QWEN38_MAX_TREE_BR")) {
            int v = std::atoi(eb);
            max_tree_br_ = (v >= 4) ? 4u : ((v >= 2) ? 2u : 1u);
        }
        if (const char* sk = std::getenv("QWEN38_SPLIT_K")) {
            int v = std::atoi(sk);
            split_k_ = (uint32_t)std::max(1, std::min(8, v));
        }
        if (const char* wy = std::getenv("QWEN38_GDN_WY")) use_gdn_wy_ = (std::atoi(wy) != 0);
        if (const char* pm = std::getenv("QWEN38_PREFILL_MODE")) prefill_mode_ = std::atoi(pm);
        if (const char* st = std::getenv("QWEN38_SOLO_TRACE")) solo_trace_ = (std::atoi(st) != 0);
        if (const char* ng = std::getenv("QWEN38_NGRAM")) ngram_enabled_ = (std::atoi(ng) != 0);
        if (const char* c8 = std::getenv("QWEN38_C8_MAX_B")) {
            int v = std::atoi(c8);
            c8_max_b_ = (uint32_t)std::max(16, std::min((int)MAX_VERIFY_B, v));
        }
        if (const char* gq = std::getenv("QWEN38_FA_GQA30")) fa_pf_mode_ = std::atoi(gq);
        if (const char* hb = std::getenv("QWEN38_HETERO_BATCH")) hetero_batch_ = std::atoi(hb);
        if (const char* pv = std::getenv("QWEN38_DF_PRUNE_V")) df_prune_v_ = std::clamp<uint32_t>((uint32_t)std::atoi(pv), 32768u, Qwen38Config::VOCAB_SIZE);
        if (const char* mb = std::getenv("QWEN38_MB_MAX_B")) mb_max_b_ = (uint32_t)std::clamp(std::atoi(mb), 4, 8);

        auto t1 = std::chrono::steady_clock::now();
        fprintf(stderr, "[qwen38] Ready in %.2fs (weights=%.2f GiB, solo=%.2f GiB, scratch=%.2f GiB, kv_lazy=%.2f GiB [%ux%u=%u tok elastic], solospec=%s, dflash2=%s, tree_br=%u, max_ctx=%u, slots=%u, vl_mrope=ON)\n",
                std::chrono::duration<double>(t1 - t0).count(),
                (double)w_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                solo_arena_ ? ((double)solo_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0)) : 0.0,
                (double)s_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)kv_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                kv_num_sub_, kv_sub_ctx_, kv_pool_tokens_,
                solospec_enabled() ? (weights_.solo.q4_draft ? "ON(Q4)" : "ON(MLX8)") : "OFF",
                dflash_enabled() ? "ON" : "OFF", max_tree_br_, max_ctx_, num_slots_);
        return true;
    }

    uint32_t max_ctx() const { return max_ctx_; }
    uint32_t kv_pool_tokens() const { return kv_pool_tokens_; }
    uint32_t kv_sub_ctx() const { return kv_sub_ctx_; }
    uint32_t slot_kv_cap(int slot) const { return slot_kv_cap_[slot]; }
    int32_t  slot_rope_delta(int slot) const { return slot_rope_delta_[slot]; }
    bool     slot_is_multimodal(int slot) const { return slot_is_multimodal_[slot]; }
    uint32_t seq_len(int slot) const { return slot_seq_len_[slot]; }
    uint32_t df_len(int slot) const { return slot_df_len_[slot]; }
    bool ngram_enabled() const { return ngram_enabled_; }
    uint32_t split_k() const { return split_k_; }
    int draft_mode() const { return draft_mode_; }
    bool solospec_enabled() const { return (draft_mode_ == 2 || draft_mode_ == 3) && weights_.solo.loaded; }
    bool dflash_enabled() const { return (draft_mode_ == 1 || draft_mode_ == 3) && dflash_enabled_ && weights_.dflash.loaded; }
    const DFlashStats& dflash_stats() const { return df_stats_; }
    const float* last_logits(uint32_t row = 0) const {
        return static_cast<const float*>(s_logits_.cpu_ptr) + (uint64_t)row * Qwen38Config::VOCAB_SIZE;
    }

    // Elastic contiguous sub-slot allocator for head-major [4, kv_pool_tokens_, 256] FA KV pool!
    uint32_t sub_slots_needed(uint32_t tokens) const {
        if (tokens == 0u) return 1u;
        uint32_t clamped = std::min(tokens, max_ctx_);
        return std::clamp<uint32_t>((clamped + kv_sub_ctx_ - 1u) / kv_sub_ctx_, 1u, max_subs_per_slot_);
    }

    int32_t find_free_sub_run(uint32_t need) const {
        if (need == 0u || need > kv_num_sub_) return -1;
        if (need == 1u) {
            for (uint32_t i = 0; i < kv_num_sub_; ++i) {
                if (kv_sub_owner_[i] < 0) return (int32_t)i;
            }
            return -1;
        }
        // Multi-sub-slot requests allocate from high end downward (preferring aligned runs) so short 1-sub
        // requests pack cleanly at [0, 1, 2, ...] without fragmenting the upper 262K region!
        for (int pass = 0; pass < 2; ++pass) {
            for (int32_t st = (int32_t)(kv_num_sub_ - need); st >= 0; --st) {
                if (pass == 0 && ((uint32_t)st % need) != 0u) continue;
                bool ok = true;
                for (uint32_t j = 0; j < need; ++j) {
                    if (kv_sub_owner_[(uint32_t)st + j] >= 0) { ok = false; break; }
                }
                if (ok) return st;
            }
        }
        return -1;
    }

    bool can_alloc_slot_kv(uint32_t min_tokens) const {
        return find_free_sub_run(sub_slots_needed(min_tokens)) >= 0;
    }

    void release_slot_kv(int slot) {
        if (slot < 0 || slot >= (int)MAX_SLOTS) return;
        for (uint32_t i = 0; i < kv_num_sub_; ++i) {
            if (kv_sub_owner_[i] == slot) kv_sub_owner_[i] = -1;
        }
        slot_kv_sub_start_[slot] = 0u;
        slot_kv_sub_cnt_[slot] = 0u;
        slot_kv_base_[slot] = 0u;
        slot_kv_cap_[slot] = 0u;
        slot_rope_delta_[slot] = 0;
        slot_is_multimodal_[slot] = false;
    }

    bool alloc_slot_kv(int slot, uint32_t min_tokens) {
        if (slot < 0 || slot >= (int)MAX_SLOTS) return false;
        release_slot_kv(slot);
        uint32_t need = sub_slots_needed(min_tokens);
        int32_t st = find_free_sub_run(need);
        if (st < 0) return false;
        for (uint32_t j = 0; j < need; ++j) kv_sub_owner_[(uint32_t)st + j] = slot;
        slot_kv_sub_start_[slot] = (uint32_t)st;
        slot_kv_sub_cnt_[slot]   = need;
        slot_kv_base_[slot]      = (uint32_t)st * kv_sub_ctx_;
        slot_kv_cap_[slot]       = std::min(max_ctx_, need * kv_sub_ctx_);
        return true;
    }

    // Dynamically grow a decoding slot's contiguous FA KV span (0-copy right-extend or GPU-blit relocate!)
    bool ensure_slot_kv_room(int slot, uint32_t target_tokens) {
        if (slot < 0 || slot >= (int)MAX_SLOTS) return false;
        if (target_tokens > max_ctx_) return false;
        if (slot_kv_sub_cnt_[slot] == 0u) return alloc_slot_kv(slot, target_tokens);
        if (target_tokens <= slot_kv_cap_[slot]) return true;

        uint32_t old_st  = slot_kv_sub_start_[slot];
        uint32_t old_cnt = slot_kv_sub_cnt_[slot];
        uint32_t min_need = sub_slots_needed(target_tokens);
        uint32_t pref_need = std::min(max_subs_per_slot_, std::max(min_need, old_cnt * 2u));

        for (uint32_t want : {pref_need, min_need}) {
            if (want <= old_cnt) continue;
            // Fast path 1: 0-copy in-place right-extension!
            if (old_st + want <= kv_num_sub_) {
                bool right_free = true;
                for (uint32_t j = old_cnt; j < want; ++j) {
                    if (kv_sub_owner_[old_st + j] >= 0) { right_free = false; break; }
                }
                if (right_free) {
                    for (uint32_t j = old_cnt; j < want; ++j) kv_sub_owner_[old_st + j] = slot;
                    slot_kv_sub_cnt_[slot] = want;
                    slot_kv_cap_[slot] = std::min(max_ctx_, want * kv_sub_ctx_);
                    return true;
                }
            }
            // Fast path 2: Disjoint GPU-blit relocation (or disjoint left-extend when extra >= old_cnt!)
            int32_t dst_st = find_free_sub_run(want);
            bool left_ext = false;
            if (dst_st < 0) {
                uint32_t extra = want - old_cnt;
                if (extra >= old_cnt && old_st >= extra) {
                    bool lf = true;
                    for (uint32_t j = 0; j < extra; ++j) {
                        if (kv_sub_owner_[old_st - extra + j] >= 0) { lf = false; break; }
                    }
                    if (lf) { dst_st = (int32_t)(old_st - extra); left_ext = true; }
                }
            }
            if (dst_st >= 0) {
                flush_slot_pending(slot);
                uint32_t cur_len = slot_seq_len_[slot];
                uint32_t new_base = (uint32_t)dst_st * kv_sub_ctx_;
                if (cur_len > 0u) {
                    size_t copy_bytes = (size_t)cur_len * Qwen38Config::FA_HEAD_DIM * 2ull;
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    for (uint32_t v = 0; v < Qwen38Config::NUM_FA_LAYERS; ++v) {
                        for (uint32_t h = 0; h < Qwen38Config::FA_KV_HEADS; ++h) {
                            size_t src_off = ((size_t)h * kv_pool_tokens_ + slot_kv_base_[slot]) * Qwen38Config::FA_HEAD_DIM * 2ull;
                            size_t dst_off = ((size_t)h * kv_pool_tokens_ + new_base) * Qwen38Config::FA_HEAD_DIM * 2ull;
                            mm_enc_copy_buf(ctx_, fa_k_cache_[v].buf, fa_k_cache_[v].offset + src_off,
                                            fa_k_cache_[v].buf, fa_k_cache_[v].offset + dst_off, copy_bytes);
                            mm_enc_copy_buf(ctx_, fa_v_cache_[v].buf, fa_v_cache_[v].offset + src_off,
                                            fa_v_cache_[v].buf, fa_v_cache_[v].offset + dst_off, copy_bytes);
                        }
                    }
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);
                }
                if (!left_ext) {
                    for (uint32_t j = 0; j < old_cnt; ++j) kv_sub_owner_[old_st + j] = -1;
                }
                for (uint32_t j = 0; j < want; ++j) kv_sub_owner_[(uint32_t)dst_st + j] = slot;
                slot_kv_sub_start_[slot] = (uint32_t)dst_st;
                slot_kv_sub_cnt_[slot]   = want;
                slot_kv_base_[slot]      = new_base;
                slot_kv_cap_[slot]       = std::min(max_ctx_, want * kv_sub_ctx_);
                return true;
            }
        }
        return false;
    }

    void reset_slot_meta(int slot) {
        slot_seq_len_[slot] = 0;
        slot_df_len_[slot] = 0;
        slot_rope_delta_[slot] = 0;
        slot_is_multimodal_[slot] = false;
        pending_df_cnt_[slot] = 0;
        pending_gdn_commit_[slot] = 0;
        pending_gdn_row_off_[slot] = 0;
        pending_tree_kv_cnt_[slot] = 0;
        pending_solo_cnt_[slot] = 0;
        pending_solo_df_cnt_[slot] = 0;
        ngram_cooldown_[slot] = 0;
        ngram_streak_[slot] = 0;
        gdn_cur_buf_[slot] = 0;
        slot_acc_num_[slot] = 3.0f;
        slot_conf_den_[slot] = 3.1f;
        slot_cal_[slot] = 0.97f;
        slot_tokens_[slot].clear();
    }

    void reset_slot(int slot) {
        if (slot_kv_sub_cnt_[slot] == 0u) alloc_slot_kv(slot, kv_sub_ctx_);
        reset_slot_meta(slot);
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_zero_gdn_slot(slot);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    // Exact stochastic sampling + Leviathan/Chen helpers
    static inline uint64_t xorshift64(uint64_t& state) {
        uint64_t x = state ? state : 0x9E3779B97F4A7C15ull;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        return state = x;
    }
    static inline float rand_u01(uint64_t& state) {
        return (float)((xorshift64(state) >> 11) * (1.0 / 9007199254740992.0));
    }
    struct FilteredDist { std::vector<std::pair<int32_t, float>> items; };
    static FilteredDist build_filtered_dist(const float* logits, uint32_t V, float temp, int32_t top_k, float top_p) {
        FilteredDist d;
        float max_l = -INFINITY;
        uint32_t i = 0;
#if defined(__aarch64__)
        float32x4_t vm0 = vdupq_n_f32(-INFINITY), vm1 = vm0, vm2 = vm0, vm3 = vm0;
        for (; i + 16u <= V; i += 16u) {
            vm0 = vmaxq_f32(vm0, vld1q_f32(logits + i));
            vm1 = vmaxq_f32(vm1, vld1q_f32(logits + i + 4u));
            vm2 = vmaxq_f32(vm2, vld1q_f32(logits + i + 8u));
            vm3 = vmaxq_f32(vm3, vld1q_f32(logits + i + 12u));
        }
        max_l = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3)));
#endif
        for (; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];
        float eff_t = std::max(temp, 1e-5f);
        float inv_t = 1.0f / eff_t;
        float thresh = max_l - 18.0f * eff_t;
        d.items.reserve(256);
        i = 0;
#if defined(__aarch64__)
        float32x4_t vt = vdupq_n_f32(thresh);
        for (; i + 16u <= V; i += 16u) {
            uint32x4_t m0 = vcgeq_f32(vld1q_f32(logits + i), vt);
            uint32x4_t m1 = vcgeq_f32(vld1q_f32(logits + i + 4u), vt);
            uint32x4_t m2 = vcgeq_f32(vld1q_f32(logits + i + 8u), vt);
            uint32x4_t m3 = vcgeq_f32(vld1q_f32(logits + i + 12u), vt);
            if (vmaxvq_u32(vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3)))) {
                for (uint32_t j = 0; j < 16u; ++j) {
                    float v = logits[i + j];
                    if (v >= thresh) d.items.emplace_back((int32_t)(i + j), std::exp((v - max_l) * inv_t));
                }
            }
        }
#endif
        for (; i < V; ++i) {
            if (logits[i] >= thresh) d.items.emplace_back((int32_t)i, std::exp((logits[i] - max_l) * inv_t));
        }
        std::sort(d.items.begin(), d.items.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        if (top_k > 0 && (size_t)top_k < d.items.size()) d.items.resize((size_t)top_k);
        if (top_p > 0.0f && top_p < 1.0f && d.items.size() > 1) {
            double norm = 0.0; for (const auto& kv : d.items) norm += kv.second;
            double cum = 0.0; size_t keep = 1;
            for (size_t j = 0; j < d.items.size(); ++j) {
                cum += d.items[j].second / norm; keep = j + 1;
                if (cum >= (double)top_p) break;
            }
            d.items.resize(keep);
        }
        double z = 0.0; for (const auto& kv : d.items) z += kv.second;
        float inv_z = (z > 0.0) ? (float)(1.0 / z) : 1.0f;
        for (auto& kv : d.items) kv.second *= inv_z;
        return d;
    }
    static FilteredDist build_filtered_dist_from_topk(const float* vals, const int32_t* ids, uint32_t K, float temp, float top_p) {
        FilteredDist d;
        if (K == 0u) return d;
        float mx = vals[0];
        float eff_t = std::max(temp, 1e-5f);
        float inv_t = 1.0f / eff_t;
        float thresh = mx - 18.0f * eff_t;
        d.items.reserve(K);
        double norm = 0.0;
        for (uint32_t j = 0u; j < K; ++j) {
            float v = vals[j];
            if (v < thresh && j > 0u) break;
            float e = std::exp((v - mx) * inv_t);
            d.items.emplace_back(ids[j], e);
            norm += e;
        }
        if (top_p > 0.0f && top_p < 1.0f && d.items.size() > 1) {
            double cum = 0.0; size_t keep = 1;
            for (size_t j = 0; j < d.items.size(); ++j) {
                cum += d.items[j].second / norm; keep = j + 1;
                if (cum >= (double)top_p) break;
            }
            d.items.resize(keep);
        }
        double z = 0.0; for (const auto& kv : d.items) z += kv.second;
        float inv_z = (z > 0.0) ? (float)(1.0 / z) : 1.0f;
        for (auto& kv : d.items) kv.second *= inv_z;
        return d;
    }
    FilteredDist build_row_dist(uint32_t row, float temp, int32_t top_k, float top_p) const {
        if (last_topk_k_ > 0u && top_k >= 1 && (uint32_t)top_k <= last_topk_k_) {
            const float* tv = static_cast<const float*>(s_part_val_.cpu_ptr) + (uint64_t)row * last_topk_k_;
            const int32_t* ti = static_cast<const int32_t*>(s_part_idx_.cpu_ptr) + (uint64_t)row * last_topk_k_;
            return build_filtered_dist_from_topk(tv, ti, (uint32_t)top_k, temp, top_p);
        }
        return build_filtered_dist(last_logits(row), Qwen38Config::VOCAB_SIZE, temp, top_k, top_p);
    }
    static float dist_prob(const FilteredDist& d, int32_t tok) {
        for (const auto& kv : d.items) if (kv.first == tok) return kv.second;
        return 0.0f;
    }
    static FilteredDist residual_dist(const FilteredDist& p, const FilteredDist& q) {
        FilteredDist r;
        r.items.reserve(p.items.size());
        double z = 0.0;
        for (const auto& kv : p.items) {
            float diff = kv.second - dist_prob(q, kv.first);
            if (diff > 0.0f) { r.items.emplace_back(kv.first, diff); z += diff; }
        }
        if (z <= 1e-12 || r.items.empty()) return p;
        float inv_z = (float)(1.0 / z);
        for (auto& kv : r.items) kv.second *= inv_z;
        return r;
    }
    static int32_t sample_dist(const FilteredDist& d, uint64_t& rng) {
        if (d.items.empty()) return 0;
        float u = rand_u01(rng), c = 0.0f;
        for (const auto& kv : d.items) { c += kv.second; if (u <= c) return kv.first; }
        return d.items.back().first;
    }
    static int32_t sample_residual(const FilteredDist& p, const FilteredDist& q, uint64_t& rng) {
        std::vector<std::pair<int32_t, float>> res;
        res.reserve(p.items.size());
        double z = 0.0;
        for (const auto& kv : p.items) {
            float diff = kv.second - dist_prob(q, kv.first);
            if (diff > 0.0f) { res.emplace_back(kv.first, diff); z += diff; }
        }
        if (z <= 0.0) return sample_dist(p, rng);
        float u = rand_u01(rng) * (float)z, c = 0.0f;
        for (const auto& kv : res) { c += kv.second; if (u <= c) return kv.first; }
        return res.back().first;
    }

    int32_t forward_single_slot(
        int slot, const int32_t* tokens, uint32_t B, uint32_t start_pos,
        bool compute_all_logits, bool capture_dflash_h, bool verify_mode = false, uint32_t topk_req = 0u,
        const PrefixSlot* inline_snap = nullptr, bool inline_zero_gdn = false,
        bool skip_embed = false, bool use_mrope = false
    ) {
        if (slot_kv_cap_[slot] < start_pos + B) {
            if (!ensure_slot_kv_room(slot, std::min(max_ctx_, std::max(start_pos + B, kv_sub_ctx_)))) {
                fprintf(stderr, "[qwen38] FATAL: failed to allocate FA KV room for slot %d (%u tokens)\n",
                        slot, start_pos + B);
                return 248044;
            }
        }
        if (!skip_embed && tokens) {
            std::memcpy(s_tok_ids_.cpu_ptr, tokens, B * sizeof(int32_t));
        }
        int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        for (uint32_t i = 0; i < B; ++i) { sl[i] = slot; ps[i] = start_pos + i; }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (inline_snap) {
            encode_restore_prefix_snapshot(slot, *inline_snap);
            mm_enc_blit_barrier(ctx_);
        } else if (inline_zero_gdn) {
            encode_zero_gdn_slot(slot);
            mm_enc_barrier(ctx_);
        }
        encode_target(B, B, slot, start_pos, compute_all_logits, capture_dflash_h, verify_mode, false, 1u, topk_req,
                      nullptr, skip_embed, use_mrope);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        return static_cast<const int32_t*>(s_out_tok_.cpu_ptr)[compute_all_logits ? (B - 1u) : 0u];
    }

    void forward_batch_decode(const int32_t* slot_ids, const int32_t* tok_ids, uint32_t B, int32_t* out_argmax) {
        flush_all_pending();
        std::memcpy(s_tok_ids_.cpu_ptr, tok_ids, B * sizeof(int32_t));
        int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        for (uint32_t i = 0; i < B; ++i) { sl[i] = slot_ids[i]; ps[i] = slot_seq_len_[slot_ids[i]]; }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_target(B, 1u, (B == 1u) ? slot_ids[0] : 0, 0, true, false, false);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        const int32_t* res = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
        for (uint32_t i = 0; i < B; ++i) {
            out_argmax[i] = res[i];
            slot_seq_len_[slot_ids[i]] += 1u;
        }
    }

    int32_t prefill_slot_cached(
        int slot, const std::vector<int32_t>& prompt, bool init_dflash,
        float temp, int32_t top_k, float top_p, uint64_t& rng,
        uint32_t* cached_out = nullptr, double* prefill_ms_out = nullptr,
        uint32_t init_need_tokens = 0u, const std::atomic<bool>* cancel_flag = nullptr
    ) {
        auto t0 = std::chrono::steady_clock::now();
        flush_all_pending();
        uint32_t N = (uint32_t)prompt.size();
        uint32_t need_toks = (init_need_tokens > 0u)
                                 ? std::min(max_ctx_, std::max(init_need_tokens, N + 1u))
                                 : std::min(max_ctx_, N + 4096u);
        if (slot_kv_cap_[slot] < need_toks) {
            if (!alloc_slot_kv(slot, need_toks)) {
                fprintf(stderr, "[qwen38] ERROR: elastic KV pool exhausted for slot %d (need=%u)\n", slot, need_toks);
                if (cached_out) *cached_out = 0;
                if (prefill_ms_out) *prefill_ms_out = 0.0;
                return 248044;
            }
        }
        reset_slot_meta(slot);
        uint32_t matched = 0;

        const PrefixSlot* best_snap = nullptr;
        for (uint32_t pi = 0; pi < MAX_PREFIX_SLOTS; ++pi) {
            const auto& snap = prefix_pool_[pi];
            if (snap.len > 0 && snap.len < N && snap.len <= slot_kv_cap_[slot] && snap.len > matched) {
                if (std::memcmp(snap.tokens.data(), prompt.data(), snap.len * sizeof(int32_t)) == 0) {
                    matched = snap.len;
                    best_snap = &snap;
                }
            }
        }
        const PrefixSlot* pending_inline_snap = nullptr;
        bool pending_zero_gdn = true;
        if (best_snap && matched > 0) {
            // Move 37 R9 Zero-Split Inline Prefix Restore: fold KV+GDN DMA directly into first forward_single_slot CB!
            pending_inline_snap = best_snap;
            pending_zero_gdn = false;
            gdn_cur_buf_[slot] = 0;
            slot_seq_len_[slot] = matched;
            slot_df_len_[slot] = best_snap->df_len > 0 ? matched : 0;
            slot_tokens_[slot].assign(prompt.begin(), prompt.begin() + matched);
        }

        uint32_t pos = matched;
        constexpr uint32_t DF_PF_WIN = 512u;
        uint32_t df_need_from = (N > DF_PF_WIN) ? (N - DF_PF_WIN) : 0u;
        bool want_df = init_dflash && dflash_enabled();
        if (want_df && slot_df_len_[slot] < df_need_from) slot_df_len_[slot] = df_need_from;

        // Move 37 R8+R9: Exact System/Previous-Turn <|im_end|> (248046) Prefix Snapshot + Balanced Chunking <= PREFILL_CHUNK (2560)!
        // Capped at prefix_max_ctx_ (32768) so 250K prompts never allocate 16 GiB in p_arena_!
        uint32_t snap_pos = 0u;
        if (N >= 256u) {
            uint32_t seen_im_end = 0u;
            for (uint32_t i = N; i >= 128u; --i) {
                if (prompt[i - 1u] == 248046) {
                    ++seen_im_end;
                    if (seen_im_end == 2u) {
                        if (i <= prefix_max_ctx_) snap_pos = i;
                        break;
                    }
                }
            }
        }
        const uint32_t pf_topk = (temp > 0.0f && top_k >= 1 && top_k <= 64) ? (uint32_t)top_k : 0u;
        int32_t first_argmax = 0;
        while (pos < N) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                if (cached_out) *cached_out = matched;
                if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return 248044;
            }
            bool has_snap_ahead = (snap_pos >= 128u && snap_pos > pos && snap_pos <= prefix_max_ctx_);
            uint32_t seg_end = has_snap_ahead ? snap_pos : N;
            uint32_t rem = seg_end - pos;
            uint32_t n_chunks = (rem + PREFILL_CHUNK - 1u) / PREFILL_CHUNK;
            uint32_t chunk = rem;
            if (n_chunks > 1u) {
                // Move 37 R9: 128-aligned balanced chunking prevents double BM=128 zero-padding waves (e.g. 4104 -> 2048+2056 = 33 tiles vs 2052+2052 = 34 tiles!)
                uint32_t avg = (rem + n_chunks - 1u) / n_chunks;
                uint32_t aligned = (avg / 128u) * 128u;
                if (aligned < 128u) aligned = 128u;
                if (aligned * (n_chunks - 1u) + PREFILL_CHUNK >= rem) chunk = aligned;
                else chunk = std::min(PREFILL_CHUNK, (avg + 127u) & ~127u);
            }
            bool save_near_end = has_snap_ahead && (pos + chunk == snap_pos);
            bool cap_df = want_df && (pos + chunk > df_need_from);
            uint32_t tk_req = (pos + chunk == N) ? pf_topk : 0u;
            first_argmax = forward_single_slot(slot, prompt.data() + pos, chunk, pos, false, cap_df, false, tk_req,
                                               pending_inline_snap, pending_zero_gdn);
            pending_inline_snap = nullptr;
            pending_zero_gdn = false;
            if (cap_df) {
                uint32_t keep_off = (pos < df_need_from) ? (df_need_from - pos) : 0u;
                uint32_t keep_cnt = chunk - keep_off;
                if (pos + chunk == N && !save_near_end) {
                    // Defer final-chunk DFlash2 ingest until first decode step (emit token #1 immediately!)
                    pending_df_row_off_[slot] = keep_off;
                    pending_df_pos_[slot] = pos + keep_off;
                    pending_df_cnt_[slot] = keep_cnt;
                } else {
                    dflash_ingest_captured(slot, keep_off, keep_cnt, pos + keep_off);
                }
                slot_df_len_[slot] = pos + chunk;
            }
            pos += chunk;
            slot_seq_len_[slot] = pos;
            if (save_near_end && pos < N && pos > matched && pos <= prefix_max_ctx_) {
                slot_tokens_[slot].assign(prompt.begin(), prompt.begin() + pos);
                save_prefix_snapshot(slot);
            }
        }
        slot_tokens_[slot] = prompt;
        pending_snap_slot_[slot] = (N >= 128u && N <= prefix_max_ctx_);

        int32_t tok = first_argmax;
        if (temp > 0.0f) {
            auto dist = build_row_dist(0u, temp, top_k, top_p);
            tok = sample_dist(dist, rng);
        }
        auto t1 = std::chrono::steady_clock::now();
        if (cached_out) *cached_out = matched;
        if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return tok;
    }

    // Qwen3.8-VL Multimodal Prefill: CPU BF16 embed scatter + exact 3D Interleaved M-RoPE ([11,11,10])!
    // Bypasses text-only prefix KV cache completely and sets slot_rope_delta_[slot] = mrope_delta so
    // all subsequent decode steps (AR, DFlash2, SoloSpec, N-Gram) run 100% exact with 0% overhead!
    int32_t prefill_slot_multimodal(
        int slot,
        const std::vector<int32_t>& prompt,
        const std::vector<int32_t>& mm_positions,
        const std::vector<uint16_t>& mm_embeds_bf16,
        const std::vector<int32_t>& position_ids_3d,
        int32_t mrope_delta,
        bool init_dflash,
        float temp, int32_t top_k, float top_p, uint64_t& rng,
        uint32_t init_need_tokens = 0u,
        const std::atomic<bool>* cancel_flag = nullptr,
        double* prefill_ms_out = nullptr
    ) {
        auto t0 = std::chrono::steady_clock::now();
        flush_all_pending();
        uint32_t N = (uint32_t)prompt.size();
        uint32_t need_toks = (init_need_tokens > 0u)
                                 ? std::min(max_ctx_, std::max(init_need_tokens, N + 1u))
                                 : std::min(max_ctx_, N + 4096u);
        if (slot_kv_cap_[slot] < need_toks) {
            if (!alloc_slot_kv(slot, need_toks)) {
                fprintf(stderr, "[qwen38] ERROR: elastic KV pool exhausted for multimodal slot %d (need=%u)\n", slot, need_toks);
                if (prefill_ms_out) *prefill_ms_out = 0.0;
                return 248044;
            }
        }
        reset_slot_meta(slot);
        const bool has_pos_3d = (position_ids_3d.size() == 3u * (size_t)N);
        slot_is_multimodal_[slot] = true;
        slot_rope_delta_[slot] = has_pos_3d ? mrope_delta : 0;
        pending_snap_slot_[slot] = false;

        // Build sorted (seq_pos, mm_idx) list for O(1)-per-token scatter during chunked prefill
        constexpr uint32_t H = Qwen38Config::H;
        constexpr uint32_t V = Qwen38Config::VOCAB_SIZE;
        std::vector<std::pair<uint32_t, uint32_t>> mm_order;
        const size_t n_mm = mm_positions.size();
        if (n_mm > 0 && mm_embeds_bf16.size() >= n_mm * (size_t)H) {
            mm_order.reserve(n_mm);
            bool sorted = true;
            int32_t prev_p = -1;
            for (size_t i = 0; i < n_mm; ++i) {
                int32_t p = mm_positions[i];
                if (p >= 0 && (uint32_t)p < N) {
                    if (p < prev_p) sorted = false;
                    prev_p = p;
                    mm_order.emplace_back((uint32_t)p, (uint32_t)i);
                }
            }
            if (!sorted) {
                std::sort(mm_order.begin(), mm_order.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
            }
        }

        const uint16_t* emb_table = static_cast<const uint16_t*>(weights_.embed_tokens.cpu_ptr);
        uint16_t* h_dst = static_cast<uint16_t*>(s_hidden_.cpu_ptr);
        int32_t* p3d_dst = static_cast<int32_t*>(s_pos_3d_.cpu_ptr);
        const size_t row_bytes = (size_t)H * sizeof(uint16_t);

        constexpr uint32_t DF_PF_WIN = 512u;
        uint32_t df_need_from = (N > DF_PF_WIN) ? (N - DF_PF_WIN) : 0u;
        bool want_df = init_dflash && dflash_enabled();
        if (want_df && slot_df_len_[slot] < df_need_from) slot_df_len_[slot] = df_need_from;

        const uint32_t pf_topk = (temp > 0.0f && top_k >= 1 && top_k <= 64) ? (uint32_t)top_k : 0u;
        uint32_t pos = 0u;
        size_t mm_cur = 0u;
        bool pending_zero_gdn = true;
        int32_t first_argmax = 0;

        while (pos < N) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return 248044;
            }
            uint32_t rem = N - pos;
            uint32_t n_chunks = (rem + PREFILL_CHUNK - 1u) / PREFILL_CHUNK;
            uint32_t chunk = rem;
            if (n_chunks > 1u) {
                uint32_t avg = (rem + n_chunks - 1u) / n_chunks;
                uint32_t aligned = (avg / 128u) * 128u;
                if (aligned < 128u) aligned = 128u;
                if (aligned * (n_chunks - 1u) + PREFILL_CHUNK >= rem) chunk = aligned;
                else chunk = std::min(PREFILL_CHUNK, (avg + 127u) & ~127u);
            }

            // 1. CPU embed gather + exact multimodal BF16 scatter directly into s_hidden_ (GPU is idle!)
            while (mm_cur < mm_order.size() && mm_order[mm_cur].first < pos) ++mm_cur;
            for (uint32_t k = 0; k < chunk; ++k) {
                uint32_t gpos = pos + k;
                uint16_t* dst_row = h_dst + (size_t)k * H;
                if (mm_cur < mm_order.size() && mm_order[mm_cur].first == gpos) {
                    uint32_t midx = mm_order[mm_cur].second;
                    std::memcpy(dst_row, mm_embeds_bf16.data() + (size_t)midx * H, row_bytes);
                    ++mm_cur;
                } else {
                    uint32_t tid = (uint32_t)prompt[gpos];
                    if (tid >= V) tid = 0u;
                    std::memcpy(dst_row, emb_table + (size_t)tid * H, row_bytes);
                }
            }

            // 2. Pack [chunk, 3] (T, H, W) 3D M-RoPE positions for this chunk
            if (has_pos_3d) {
                const int32_t* t_row = position_ids_3d.data();
                const int32_t* h_row = position_ids_3d.data() + N;
                const int32_t* w_row = position_ids_3d.data() + 2u * (size_t)N;
                for (uint32_t k = 0; k < chunk; ++k) {
                    uint32_t gpos = pos + k;
                    p3d_dst[k * 3u + 0u] = t_row[gpos];
                    p3d_dst[k * 3u + 1u] = h_row[gpos];
                    p3d_dst[k * 3u + 2u] = w_row[gpos];
                }
            }

            bool cap_df = want_df && (pos + chunk > df_need_from);
            uint32_t tk_req = (pos + chunk == N) ? pf_topk : 0u;
            first_argmax = forward_single_slot(
                slot, nullptr, chunk, pos, false, cap_df, false, tk_req,
                nullptr, pending_zero_gdn, /*skip_embed=*/true, /*use_mrope=*/has_pos_3d
            );
            pending_zero_gdn = false;

            if (cap_df) {
                uint32_t keep_off = (pos < df_need_from) ? (df_need_from - pos) : 0u;
                uint32_t keep_cnt = chunk - keep_off;
                if (pos + chunk == N) {
                    pending_df_row_off_[slot] = keep_off;
                    pending_df_pos_[slot] = pos + keep_off;
                    pending_df_cnt_[slot] = keep_cnt;
                } else {
                    dflash_ingest_captured(slot, keep_off, keep_cnt, pos + keep_off);
                }
                slot_df_len_[slot] = pos + chunk;
            }
            pos += chunk;
            slot_seq_len_[slot] = pos;
        }
        slot_tokens_[slot] = prompt;
        pending_snap_slot_[slot] = false; // Never cache multimodal prompts in text-only prefix pool!

        int32_t tok = first_argmax;
        if (temp > 0.0f) {
            auto dist = build_row_dist(0u, temp, top_k, top_p);
            tok = sample_dist(dist, rng);
        }
        auto t1 = std::chrono::steady_clock::now();
        if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return tok;
    }

    void commit_pending_prefix_snapshot(int slot) {
        if (slot < 0 || slot >= (int)num_slots_ || !pending_snap_slot_[slot]) return;
        pending_snap_slot_[slot] = false;
        flush_slot_pending(slot);
        save_prefix_snapshot(slot);
    }

    bool has_prefix_hit(const std::vector<int32_t>& prompt) const {
        uint32_t N = (uint32_t)prompt.size();
        for (uint32_t pi = 0; pi < MAX_PREFIX_SLOTS; ++pi) {
            const auto& snap = prefix_pool_[pi];
            if (snap.len > 0 && snap.len < N &&
                std::memcmp(snap.tokens.data(), prompt.data(), snap.len * sizeof(int32_t)) == 0) {
                return true;
            }
        }
        return false;
    }

    // Move 37 R6: Multi-Slot Batched Short-Prompt Cold Prefill (2..8 simultaneous slots in ONE GPU pass!)
    void prefill_batch_cold(
        const int32_t* slots,
        const std::vector<const std::vector<int32_t>*>& prompts,
        bool init_dflash,
        const float* temps, const int32_t* top_ks, const float* top_ps, uint64_t* rngs,
        int32_t* out_first_toks
    ) {
        uint32_t n_req = (uint32_t)prompts.size();
        if (n_req == 0u) return;
        flush_all_pending();

        VarSlotLayout lay;
        lay.n_streams = n_req;
        uint32_t B_tot = 0u;
        int32_t*  tok_p = static_cast<int32_t*>(s_tok_ids_.cpu_ptr);
        int32_t*  sl_p  = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps_p  = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);

        uint32_t bat_topk = 0u;
        bool all_gpu_tk = true;
        for (uint32_t i = 0; i < n_req; ++i) {
            int slot = slots[i];
            if (slot_kv_sub_cnt_[slot] == 0u) alloc_slot_kv(slot, kv_sub_ctx_);
            reset_slot_meta(slot);
            const auto& pr = *prompts[i];
            uint32_t plen = (uint32_t)pr.size();
            lay.off[i] = B_tot;
            lay.cnt[i] = plen;
            std::memcpy(tok_p + B_tot, pr.data(), plen * sizeof(int32_t));
            for (uint32_t k = 0; k < plen; ++k) {
                sl_p[B_tot + k] = slot;
                ps_p[B_tot + k] = k;
            }
            B_tot += plen;
            if (temps[i] > 0.0f) {
                if (top_ks[i] >= 1 && top_ks[i] <= 64) bat_topk = std::max(bat_topk, (uint32_t)top_ks[i]);
                else all_gpu_tk = false;
            }
        }
        if (!all_gpu_tk) bat_topk = 0u;
        bool want_df = init_dflash && dflash_enabled();

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (uint32_t i = 0; i < n_req; ++i) encode_zero_gdn_slot(slots[i]);
        mm_enc_barrier(ctx_);
        encode_target_batched_prefill(B_tot, lay, want_df, bat_topk);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        const int32_t* argmax_p = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
        for (uint32_t i = 0; i < n_req; ++i) {
            int slot = slots[i];
            const auto& pr = *prompts[i];
            uint32_t plen = lay.cnt[i];
            slot_seq_len_[slot] = plen;
            slot_tokens_[slot] = pr;
            pending_snap_slot_[slot] = (plen >= 128u);
            if (want_df) {
                pending_df_row_off_[slot] = lay.off[i];
                pending_df_pos_[slot] = 0u;
                pending_df_cnt_[slot] = plen;
                slot_df_len_[slot] = plen;
            }
            int32_t tok = argmax_p[i];
            if (temps[i] > 0.0f) {
                auto dist = build_row_dist(i, temps[i], top_ks[i], top_ps[i]);
                tok = sample_dist(dist, rngs[i]);
            }
            out_first_toks[i] = tok;
        }
    }

    // Prompt 4 Wave 2: Exact SoloSpec (101M Rank-128 LoRA + LiteTree + Q4_0 Turbo Draft + Untouched MLX8 Tree Verify!)
    static void solospec_build_tree(
        const float* scores, const int32_t* ids, int32_t root_tok,
        int32_t out_tokens[32], int32_t out_parents[32], uint32_t out_depths[32]
    ) {
        constexpr int ROWS = 31, K = 20, NSLOT = 21, BUDGET = 32;
        int32_t srank[ROWS][NSLOT][K];
        float   sscore[ROWS][NSLOT][K];
        for (int j = 0; j < ROWS; ++j) {
            for (int s = 0; s < NSLOT; ++s) {
                int ord[K];
                const float* row = scores + (j * NSLOT + s) * K;
                for (int c = 0; c < K; ++c) ord[c] = c;
                std::sort(ord, ord + K, [&](int a, int b) {
                    if (row[a] != row[b]) return row[a] > row[b];
                    return a < b;
                });
                for (int p = 0; p < K; ++p) {
                    srank[j][s][p]  = ord[p];
                    sscore[j][s][p] = row[ord[p]];
                }
            }
        }
        out_tokens[0]  = root_tok;
        out_parents[0] = -1;
        out_depths[0]  = 0u;
        double sc[BUDGET], cum[BUDGET];
        int row[BUDGET], slot[BUDGET], ptr[BUDGET], rk[BUDGET];
        for (int e = 0; e < BUDGET; ++e) {
            sc[e] = -INFINITY; cum[e] = 0.0; row[e] = 0; slot[e] = 0; ptr[e] = 0; rk[e] = 0;
        }
        sc[0]   = (double)sscore[0][NSLOT - 1][0];
        slot[0] = NSLOT - 1;
        rk[0]   = srank[0][NSLOT - 1][0];

        for (int node = 1; node < BUDGET; ++node) {
            double mx = -INFINITY;
            for (int e = 0; e < node; ++e) if (sc[e] > mx) mx = sc[e];
            int best_off = BUDGET * K + K;
            int w = 0;
            for (int e = 0; e < node; ++e) {
                if (sc[e] == mx) {
                    int off = e * K + rk[e];
                    if (off < best_off) { best_off = off; w = e; }
                }
            }
            int rank = rk[w];
            int r_w  = row[w], s_w = slot[w], p_w = ptr[w];
            double c_w = cum[w];
            int depth = r_w + 1;
            out_tokens[node]  = ids[r_w * K + rank];
            out_parents[node] = w;
            out_depths[node]  = (uint32_t)depth;

            int nxt = p_w + 1;
            if (nxt < K) {
                sc[w]  = c_w + (double)sscore[r_w][s_w][nxt];
                rk[w]  = srank[r_w][s_w][nxt];
                ptr[w] = nxt;
            } else {
                sc[w]  = -INFINITY;
                ptr[w] = nxt;
            }
            cum[node]  = mx;
            row[node]  = depth;
            slot[node] = rank;
            ptr[node]  = 0;
            if (depth < ROWS) {
                sc[node] = mx + (double)sscore[depth][rank][0];
                rk[node] = srank[depth][rank][0];
            } else {
                sc[node] = -INFINITY;
                rk[node] = 0;
            }
        }
    }

    static void build_hl_dfs_ops(const int32_t parents[32], SoloGdnParams& gp) {
        std::vector<int> children[32];
        int sub_sz[32];
        for (int i = 0; i < 32; ++i) sub_sz[i] = 1;
        for (int i = 1; i < 32; ++i) children[parents[i]].push_back(i);
        for (int i = 31; i >= 1; --i) sub_sz[parents[i]] += sub_sz[i];
        for (int i = 0; i < 32; ++i) {
            if (children[i].size() > 1) {
                std::sort(children[i].begin(), children[i].end(), [&](int a, int b) {
                    return sub_sz[a] < sub_sz[b]; // light children first, heaviest LAST -> max stack depth <= 5!
                });
            }
        }
        gp.num_ops = 0;
        uint32_t sp = 0;
        auto dfs = [&](auto&& self, int u) -> void {
            gp.ops[gp.num_ops] = 0u; gp.args[gp.num_ops] = (uint8_t)u; ++gp.num_ops; // STEP(u)
            const auto& ch = children[u];
            if (ch.empty()) return;
            if (ch.size() == 1) { self(self, ch[0]); return; }
            uint32_t my_slot = sp++;
            gp.ops[gp.num_ops] = 1u; gp.args[gp.num_ops] = (uint8_t)my_slot; ++gp.num_ops; // PUSH(my_slot)
            for (size_t i = 0; i + 1 < ch.size(); ++i) {
                if (i > 0) { gp.ops[gp.num_ops] = 2u; gp.args[gp.num_ops] = (uint8_t)my_slot; ++gp.num_ops; } // LOAD
                self(self, ch[i]);
            }
            gp.ops[gp.num_ops] = 2u; gp.args[gp.num_ops] = (uint8_t)my_slot; ++gp.num_ops; // LOAD before heaviest
            --sp; // pop BEFORE recursing into heaviest child!
            self(self, ch.back());
        };
        dfs(dfs, 0);
    }

    int32_t solospec_step_slot(
        int slot, int32_t root_tok, float temp, int32_t top_k, float top_p,
        uint64_t& rng, std::vector<int32_t>& emitted_out
    ) {
        constexpr uint32_t B = Qwen38Config::SOLO_BLOCK; // 32
        constexpr uint32_t H = Qwen38Config::H;
        constexpr uint32_t V = Qwen38Config::VOCAB_SIZE;
        uint32_t start = slot_seq_len_[slot];
        auto t_start = std::chrono::steady_clock::now();

        // CB 1: Deferred commit + SoloSpec Draft Pass (B=32, LoRA ON, Q4_0 turbo or MLX8) + LiteTree Scoring!
        int32_t* tids = static_cast<int32_t*>(s_tok_ids_.cpu_ptr);
        tids[0] = root_tok;
        for (uint32_t i = 1; i < B; ++i) tids[i] = (int32_t)Qwen38Config::SOLO_MASK_TOKEN;

        SoloFaParams sfa_d{};
        sfa_d.B = B; sfa_d.slot = (uint32_t)slot; sfa_d.start_pos = start;
        sfa_d.q_heads = Qwen38Config::FA_Q_HEADS; sfa_d.kv_heads = Qwen38Config::FA_KV_HEADS;
        sfa_d.qkv_dim = Qwen38Config::FA_QKV_DIM; sfa_d.kv_pool_tokens = kv_pool_tokens_; sfa_d.kv_base = slot_kv_base_[slot];
        sfa_d.rope_theta = Qwen38Config::ROPE_THETA; sfa_d.eps = Qwen38Config::RMS_EPS; sfa_d.scale = 0.0625f;
        sfa_d.rope_delta = slot_rope_delta_[slot];
        for (uint32_t i = 0; i < B; ++i) { sfa_d.depths[i] = i; sfa_d.anc_mask[i] = 0xFFFFFFFFu; }

        SoloGdnParams sgdn_d{};
        sgdn_d.B = B; sgdn_d.slot = (uint32_t)slot; sgdn_d.in_buf = (uint32_t)gdn_cur_buf_[slot];
        sgdn_d.num_slots = num_slots_; sgdn_d.conv_dim = Qwen38Config::GDN_CONV_DIM;
        sgdn_d.stride_all = Qwen38Config::GDN_IN_ALL_DIM; sgdn_d.conv_stride = gdn_conv_stride_;
        sgdn_d.ssm_stride = gdn_ssm_stride_; sgdn_d.eps = Qwen38Config::RMS_EPS;
        sgdn_d.num_ops = B;
        for (uint32_t i = 0; i < B; ++i) {
            sgdn_d.anc3[i][0] = (int8_t)((int)i - 3);
            sgdn_d.anc3[i][1] = (int8_t)((int)i - 2);
            sgdn_d.anc3[i][2] = (int8_t)((int)i - 1);
            sgdn_d.ops[i] = 0u; sgdn_d.args[i] = (uint8_t)i;
        }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_flush_all_pending();
        {
            EmbedParams ep{B, H};
            mm_enc_set_pipeline(ctx_, p_embed_);
            mm_argtable_set_addr(at_, 0, s_tok_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 1, weights_.embed_tokens.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &ep, sizeof(ep)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        for (int l = 0; l < (int)Qwen38Config::NUM_LAYERS; ++l) {
            encode_solo_layer(l, /*is_draft=*/true, sfa_d, sgdn_d);
        }
        enc_rms_norm(s_hidden_.gpu_addr, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, B, H);
        mm_enc_barrier(ctx_);

        // Draft LM head on rows 1..31 (31 rows!)
        uint64_t norm_rows1 = s_norm_.gpu_addr + (size_t)H * 2;
        if (weights_.solo.q4_draft) {
            enc_quant_int8_g32(norm_rows1, 31u, H);
            mm_enc_barrier(ctx_);
            enc_q4_int8_linear_prequant(weights_.solo.lm_head_q4, 0, s_logits_.gpu_addr, 31u, 0u, false);
        } else {
            enc_mlx8_linear(norm_rows1, weights_.lm_head, 0, s_logits_.gpu_addr, 31u, 0u);
        }
        // In parallel: RMSNorm(eps=1e-5) on hidden[1..31] for LiteTree!
        {
            SoloVocabParams vp{31u, H, 512u, 0u};
            mm_enc_set_pipeline(ctx_, p_solo_rms1e5_);
            mm_argtable_set_addr(at_, 0, norm_rows1);
            mm_argtable_set_addr(at_, 1, s_lt_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &vp, sizeof(vp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 31u, 1, 1, 256, 1, 1);
        }
        mm_enc_barrier(ctx_);

        // Top-20 exact log_softmax (stage 1) + LiteTree Wh projection [31, 512] in parallel!
        uint32_t chunks = (V + 1023u) / 1024u;
        SoloTopkParams tkp{31u, V, chunks, Qwen38Config::SOLO_MASK_TOKEN};
        uint64_t tkpa = mm_push_constants(ctx_, &tkp, sizeof(tkp));
        {
            mm_enc_set_pipeline(ctx_, p_solo_topk1_);
            mm_argtable_set_addr(at_, 0, s_logits_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_solo_topk_pv_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_solo_topk_pi_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_solo_topk_pmax_.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_solo_topk_psum_.gpu_addr);
            mm_argtable_set_addr(at_, 5, tkpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, chunks, 31u, 1, 256, 1, 1);
        }
        {
            Mlx8Params mp{31u, 512u, H, 0u}; // F32 output -> s_lt_raw_
            mm_enc_set_pipeline(ctx_, p_bf16_m32_solo_);
            mm_argtable_set_addr(at_, 0, s_lt_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 1, weights_.solo.lt_Wh.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_lt_raw_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_lt_raw_.gpu_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &mp, sizeof(mp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (512u + 63u) >> 6, 1u, 1, 128, 1, 1);
        }
        mm_enc_barrier(ctx_);

        // Top-20 stage 2 + LiteTree LayerNorm + mix in parallel!
        {
            mm_enc_set_pipeline(ctx_, p_solo_topk2_);
            mm_argtable_set_addr(at_, 0, s_solo_topk_pv_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_solo_topk_pi_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_solo_topk_pmax_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_solo_topk_psum_.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_solo_lp_.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_solo_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_solo_none0_.gpu_addr);
            mm_argtable_set_addr(at_, 7, tkpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 31u, 1, 1, 256, 1, 1);
        }
        {
            mm_enc_set_pipeline(ctx_, p_lt_ln_mw_);
            mm_argtable_set_addr(at_, 0, s_lt_raw_.gpu_addr);
            mm_argtable_set_addr(at_, 1, weights_.solo.lt_mix.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_lt_hp_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_lt_mhm_.gpu_addr);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 31u, 1, 1, 256, 1, 1);
        }
        mm_enc_barrier(ctx_);

        // LiteTree Head Scores [31, 21, 20]
        {
            const auto& S = weights_.solo;
            LiteTreeScoreParams lsp{root_tok};
            mm_enc_set_pipeline(ctx_, p_lt_scores_);
            mm_argtable_set_addr(at_,  0, s_solo_ids_.gpu_addr);
            mm_argtable_set_addr(at_,  1, s_solo_lp_.gpu_addr);
            mm_argtable_set_addr(at_,  2, s_solo_none0_.gpu_addr);
            mm_argtable_set_addr(at_,  3, S.lt_W1_rowT.gpu_addr);
            mm_argtable_set_addr(at_,  4, S.lt_b1.gpu_addr);
            mm_argtable_set_addr(at_,  5, s_lt_mhm_.gpu_addr);
            mm_argtable_set_addr(at_,  6, s_lt_hp_.gpu_addr);
            mm_argtable_set_addr(at_,  7, S.lt_g.gpu_addr);
            mm_argtable_set_addr(at_,  8, S.lt_gh.gpu_addr);
            mm_argtable_set_addr(at_,  9, S.lt_W1_slotT.gpu_addr);
            mm_argtable_set_addr(at_, 10, S.lt_w_plp.gpu_addr);
            mm_argtable_set_addr(at_, 11, S.lt_W1_pinT.gpu_addr);
            mm_argtable_set_addr(at_, 12, S.lt_W2T.gpu_addr);
            mm_argtable_set_addr(at_, 13, S.lt_b2.gpu_addr);
            mm_argtable_set_addr(at_, 14, S.lt_q_nxt.gpu_addr);
            mm_argtable_set_addr(at_, 15, S.lt_q_prv.gpu_addr);
            mm_argtable_set_addr(at_, 16, S.lt_log_a.gpu_addr);
            mm_argtable_set_addr(at_, 17, S.lt_T.gpu_addr);
            mm_argtable_set_addr(at_, 18, S.lt_unary.gpu_addr);
            mm_argtable_set_addr(at_, 19, S.lt_eq.gpu_addr);
            mm_argtable_set_addr(at_, 20, S.lt_parent.gpu_addr);
            mm_argtable_set_addr(at_, 21, S.lt_child.gpu_addr);
            mm_argtable_set_addr(at_, 22, S.lt_bn.gpu_addr);
            mm_argtable_set_addr(at_, 23, s_lt_scores_.gpu_addr);
            mm_argtable_set_addr(at_, 24, mm_push_constants(ctx_, &lsp, sizeof(lsp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 31u, 21u, 1, 128, 1, 1);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        auto t_after_draft = std::chrono::steady_clock::now();

        // CPU (0.03 ms): Exact best-first 32-node tree + ancestry masks + Heavy-Light DFS bytecode!
        int32_t  tree_tokens[32], tree_parents[32];
        uint32_t tree_depths[32];
        solospec_build_tree(static_cast<const float*>(s_lt_scores_.cpu_ptr),
                            static_cast<const int32_t*>(s_solo_ids_.cpu_ptr),
                            root_tok, tree_tokens, tree_parents, tree_depths);

        SoloFaParams sfa_v = sfa_d;
        sfa_v.depths[0] = 0u; sfa_v.anc_mask[0] = 1u;
        for (uint32_t i = 1; i < B; ++i) {
            sfa_v.depths[i]   = tree_depths[i];
            sfa_v.anc_mask[i] = sfa_v.anc_mask[tree_parents[i]] | (1u << i);
        }

        SoloGdnParams sgdn_v = sgdn_d;
        for (uint32_t i = 0; i < B; ++i) {
            int p1 = tree_parents[i];
            int p2 = (p1 >= 0) ? tree_parents[p1] : -1;
            int p3 = (p2 >= 0) ? tree_parents[p2] : -1;
            if (p1 < 0)      { sgdn_v.anc3[i][0] = -3; sgdn_v.anc3[i][1] = -2; sgdn_v.anc3[i][2] = -1; }
            else if (p2 < 0) { sgdn_v.anc3[i][0] = -2; sgdn_v.anc3[i][1] = -1; sgdn_v.anc3[i][2] = (int8_t)p1; }
            else if (p3 < 0) { sgdn_v.anc3[i][0] = -1; sgdn_v.anc3[i][1] = (int8_t)p2; sgdn_v.anc3[i][2] = (int8_t)p1; }
            else             { sgdn_v.anc3[i][0] = (int8_t)p3; sgdn_v.anc3[i][1] = (int8_t)p2; sgdn_v.anc3[i][2] = (int8_t)p1; }
        }
        build_hl_dfs_ops(tree_parents, sgdn_v);

        // CB 2: 100% Untouched MLX8 Target Tree Verify Pass (LoRA OFF)!
        std::memcpy(s_tok_ids_.cpu_ptr, tree_tokens, B * sizeof(int32_t));
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        {
            EmbedParams ep{B, H};
            mm_enc_set_pipeline(ctx_, p_embed_);
            mm_argtable_set_addr(at_, 0, s_tok_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 1, weights_.embed_tokens.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &ep, sizeof(ep)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        for (int l = 0; l < (int)Qwen38Config::NUM_LAYERS; ++l) {
            encode_solo_layer(l, /*is_draft=*/false, sfa_v, sgdn_v);
        }
        enc_rms_norm(s_hidden_.gpu_addr, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, B, H);
        mm_enc_barrier(ctx_);
        enc_mlx8_linear(s_norm_.gpu_addr, weights_.lm_head, 0, s_logits_.gpu_addr, B, 0u);
        mm_enc_barrier(ctx_);
        if (temp <= 0.0f) { last_topk_k_ = 0u; enc_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, s_out_margin_.gpu_addr, B); }
        else if (top_k >= 1 && top_k <= 64) { enc_topk_dyn(s_logits_.gpu_addr, B, (uint32_t)top_k); }
        else { last_topk_k_ = 0u; }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        auto t_after_ver = std::chrono::steady_clock::now();

        // Exact Tree Walk: Greedy (T=0, 100% bit-exact to AR!) or Sample-and-Match (T>0, 100% exact target distribution!)
        uint8_t acc_nodes[32];
        uint32_t n_commit = 0u;
        int cur = 0;
        acc_nodes[n_commit++] = 0u;
        int32_t bonus = 0;
        const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);

        while (true) {
            int32_t pred = 0;
            if (temp <= 0.0f) {
                pred = targ[cur];
            } else {
                auto p_dist = build_row_dist((uint32_t)cur, temp, top_k, top_p);
                pred = sample_dist(p_dist, rng);
            }
            int next_node = -1;
            for (int c = cur + 1; c < (int)B; ++c) {
                if (tree_parents[c] == cur && tree_tokens[c] == pred) { next_node = c; break; }
            }
            if (next_node >= 0) {
                emitted_out.push_back(pred);
                acc_nodes[n_commit++] = (uint8_t)next_node;
                cur = next_node;
            } else {
                bonus = pred;
                emitted_out.push_back(bonus);
                break;
            }
        }

        // Defer exact path commit to next step (0 wasted latency before emitting tokens!)
        pending_solo_cnt_[slot] = n_commit;
        pending_solo_pos_[slot] = start;
        std::memcpy(pending_solo_nodes_[slot], acc_nodes, n_commit);
        slot_seq_len_[slot] = start + n_commit;
        if (weights_.dflash.loaded) {
            pending_solo_df_cnt_[slot] = n_commit;
            slot_df_len_[slot] = start + n_commit;
        }
        slot_tokens_[slot].push_back(root_tok);
        for (uint32_t i = 0; i + 1u < n_commit; ++i) slot_tokens_[slot].push_back(emitted_out[i]);

        df_stats_.cycles += 1;
        df_stats_.proposed += 31;
        df_stats_.accepted += (n_commit - 1u);
        df_stats_.emitted += n_commit;
        if (solo_trace_) {
            double dm = std::chrono::duration<double, std::milli>(t_after_draft - t_start).count();
            double vm = std::chrono::duration<double, std::milli>(t_after_ver - t_after_draft).count();
            fprintf(stderr, "[solospec] pos=%u draft=%.2fms ver=%.2fms n_commit=%u (acc=%u) max_depth=%u\n",
                    start, dm, vm, n_commit, n_commit - 1u, tree_depths[31]);
        }
        return bonus;
    }

    // Move 37 R9: Longest-Suffix-Match (5..16-gram) Escalating K=15 -> 31 -> 63 (B<=64) Lossless Prompt-Lookup Hybrid!
    // Disambiguates repeated function signatures (e.g. `(self, items: List[LineItem]`) by picking the longest matching suffix
    // up to 16 tokens back, then escalates K=15 -> 31 -> 63 on single-tile BM=64 (62.8ms = 1,018 tok/s burst!)
    bool ngram_try_step_slot(
        int slot, int32_t root_tok, float temp, int32_t top_k, float top_p,
        uint64_t& rng, std::vector<int32_t>& emitted_out, int32_t& bonus_out
    ) {
        if (!ngram_enabled_) return false;
        if (slot_is_multimodal_[slot] && root_tok == 248056) return false;
        if (ngram_cooldown_[slot] > 0) { --ngram_cooldown_[slot]; ngram_streak_[slot] = 0u; return false; }
        const auto& hist = slot_tokens_[slot];
        const size_t L = hist.size();
        if (L < 16) { ngram_streak_[slot] = 0u; return false; }
        const int32_t k0 = hist[L - 4], k1 = hist[L - 3], k2 = hist[L - 2], k3 = hist[L - 1], k4 = root_tok;
        const size_t scan_lo = (L > 16384) ? (L - 16384) : 0;
        size_t match_end = 0;
        uint32_t best_len = 0u;
        for (size_t i = L - 5; i > scan_lo; --i) {
            size_t idx = i - 1;
            if (hist[idx + 4] == k4 && hist[idx + 3] == k3 && hist[idx + 2] == k2 && hist[idx + 1] == k1 && hist[idx] == k0) {
                size_t avail = L - (idx + 5);
                if (avail >= 8) {
                    uint32_t mlen = 5u;
                    while (mlen < 16u && idx >= (size_t)(mlen - 4u) && L >= (size_t)mlen &&
                           hist[idx - (mlen - 4u)] == hist[L - mlen]) {
                        ++mlen;
                    }
                    if (mlen > best_len) {
                        best_len = mlen;
                        match_end = idx + 5;
                        if (best_len >= 16u) break;
                    }
                }
            }
        }
        if (best_len == 0u) { ngram_streak_[slot] = 0u; return false; }

        uint32_t start = slot_seq_len_[slot];
        uint32_t slot_cap = slot_kv_cap_[slot];
        if (start + 10u >= slot_cap) { ngram_streak_[slot] = 0u; return false; }
        uint32_t cap_k = (ngram_streak_[slot] >= 2u && is_ultra_) ? 63u
                       : ((ngram_streak_[slot] >= 1u) ? 31u : 15u);
        uint32_t max_ctx_k = (slot_cap > start + 1u) ? (slot_cap - start - 1u) : 0u;
        uint32_t K_ng = (uint32_t)std::min<size_t>({L - match_end, (size_t)cap_k, (size_t)max_ctx_k});
        if (K_ng < 7u) { ngram_streak_[slot] = 0u; return false; }
        uint32_t B = K_ng + 1u;

        int32_t chain_toks[MAX_VERIFY_B];
        chain_toks[0] = root_tok;
        for (uint32_t i = 0; i < K_ng; ++i) chain_toks[1u + i] = hist[match_end + i];

        std::memcpy(s_tok_ids_.cpu_ptr, chain_toks, B * sizeof(int32_t));
        int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        for (uint32_t i = 0; i < B; ++i) { sl[i] = slot; ps[i] = start + i; }

        uint32_t ng_topk = (temp > 0.0f && top_k >= 1 && top_k <= 64) ? (uint32_t)top_k : 0u;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_flush_all_pending();
        encode_target(B, B, slot, start, true, weights_.dflash.loaded, true, false, 1u, ng_topk);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        // Exact 100% lossless linear chain verification (T=0 greedy or T>0 exact sample-and-match!)
        uint32_t acc = 0u;
        const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
        int32_t bonus = 0;
        for (uint32_t i = 0; i <= K_ng; ++i) {
            int32_t pred = 0;
            if (temp <= 0.0f) {
                pred = targ[i];
            } else {
                auto p_dist = build_row_dist(i, temp, top_k, top_p);
                pred = sample_dist(p_dist, rng);
            }
            if (i < K_ng && chain_toks[i + 1u] == pred) {
                emitted_out.push_back(pred);
                ++acc;
            } else {
                bonus = pred;
                emitted_out.push_back(bonus);
                break;
            }
        }
        uint32_t n_commit = acc + 1u;
        if (acc >= 20u) { ngram_streak_[slot] = 2u; }
        else if (acc >= 8u) { ngram_streak_[slot] = 1u; }
        else { ngram_streak_[slot] = 0u; if (n_commit < 5u) ngram_cooldown_[slot] = 2u; }

        if (n_commit == B) {
            gdn_cur_buf_[slot] ^= 1;
            pending_gdn_commit_[slot] = 0u;
        } else {
            pending_gdn_commit_[slot] = n_commit;
            pending_gdn_row_off_[slot] = 0u;
        }
        slot_seq_len_[slot] = start + n_commit;
        if (weights_.dflash.loaded) {
            pending_df_row_off_[slot] = 0u;
            pending_df_pos_[slot] = start;
            pending_df_cnt_[slot] = n_commit;
            slot_df_len_[slot] = start + n_commit;
        }
        slot_tokens_[slot].push_back(root_tok);
        for (uint32_t i = 0; i + 1u < n_commit; ++i) slot_tokens_[slot].push_back(emitted_out[i]);

        df_stats_.cycles += 1;
        df_stats_.proposed += K_ng;
        df_stats_.accepted += acc;
        df_stats_.emitted += n_commit;
        bonus_out = bonus;
        return true;
    }

    void profile_solospec() {
        if (!weights_.solo.loaded) return;
        constexpr uint32_t B = 32u, H = Qwen38Config::H, I = Qwen38Config::INTER;
        auto run_ms = [&](auto fn, int iters = 5) {
            mm_cmd_begin(ctx_); mm_enc_begin(ctx_); fn(); mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_); fn(); mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            }
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
        };
        const auto& L0 = weights_.layers[0];
        const auto& Q0 = weights_.solo.q4_layers[0];
        const auto& L3 = weights_.layers[3];
        const auto& Q3 = weights_.solo.q4_layers[3];
        double q4_in   = weights_.solo.q4_draft ? run_ms([&]() { enc_q4_int8_linear(s_norm_.gpu_addr, Q0.in_proj_all, 0, s_proj_.gpu_addr, B, 1u); }) : 0;
        double q4_out  = weights_.solo.q4_draft ? run_ms([&]() { enc_q4_int8_linear(s_attn_out_.gpu_addr, Q0.out_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u); }) : 0;
        double q4_qkv  = weights_.solo.q4_draft ? run_ms([&]() { enc_q4_int8_linear(s_norm_.gpu_addr, Q3.qkv_proj, 0, s_proj_.gpu_addr, B, 1u); }) : 0;
        double q4_gu   = weights_.solo.q4_draft ? run_ms([&]() { enc_q4_int8_gu_silu(s_norm_.gpu_addr, Q0.gate_proj, Q0.up_proj, s_mlp_g_.gpu_addr, B); }) : 0;
        double q4_dn   = weights_.solo.q4_draft ? run_ms([&]() { enc_q4_int8_linear(s_mlp_g_.gpu_addr, Q0.down_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u); }) : 0;
        double q4_lm   = weights_.solo.q4_draft ? run_ms([&]() {
            enc_quant_int8_g32(s_norm_.gpu_addr, 31u, H); mm_enc_barrier(ctx_);
            enc_q4_int8_linear_prequant(weights_.solo.lm_head_q4, 0, s_logits_.gpu_addr, 31u, 0u, false);
        }) : 0;
        double q4_gu_nosk = weights_.solo.q4_draft ? run_ms([&]() {
            Q8GemvParams p{B, Q0.gate_proj.N, Q0.gate_proj.K, 1u};
            mm_enc_set_pipeline(ctx_, p_q4_bn32_m32_);
            mm_argtable_set_addr(at_,0,s_norm_.gpu_addr); mm_argtable_set_addr(at_,1,Q0.gate_proj.w.gpu_addr);
            mm_argtable_set_addr(at_,2,Q0.gate_proj.s.gpu_addr); mm_argtable_set_addr(at_,3,s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_,4,s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_,5,mm_push_constants(ctx_,&p,sizeof(p)));
            mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,(Q0.gate_proj.N+31u)>>5,1,1,128,1,1);
        }) : 0;
        double q4_g_nax64 = weights_.solo.q4_draft ? run_ms([&]() {
            Q8GemvParams p{B, Q0.gate_proj.N, Q0.gate_proj.K, 1u};
            mm_enc_set_pipeline(ctx_, p_q4_nax_m32_);
            mm_argtable_set_addr(at_,0,s_norm_.gpu_addr); mm_argtable_set_addr(at_,1,Q0.gate_proj.w.gpu_addr);
            mm_argtable_set_addr(at_,2,Q0.gate_proj.s.gpu_addr); mm_argtable_set_addr(at_,3,s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_,4,s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_,5,mm_push_constants(ctx_,&p,sizeof(p)));
            mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,(Q0.gate_proj.N+63u)>>6,1,1,128,1,1);
        }) : 0;
        double lora_ab = run_ms([&]() { enc_solo_lora_add(0, s_attn_out_.gpu_addr, s_hidden_.gpu_addr, B, 6144u); });
        SoloGdnParams sg{}; sg.B=32; sg.num_slots=num_slots_; sg.conv_dim=10240; sg.stride_all=16480;
        sg.conv_stride=gdn_conv_stride_; sg.ssm_stride=gdn_ssm_stride_; sg.eps=1e-6f; sg.num_ops=32;
        for (int i=0;i<32;++i){ sg.ops[i]=0; sg.args[i]=i; }
        double gdn_rec = run_ms([&]() {
            mm_enc_set_pipeline(ctx_, p_gdn_rec_solo_);
            mm_argtable_set_addr(at_,0,s_gdn_q_.gpu_addr); mm_argtable_set_addr(at_,1,s_gdn_k_.gpu_addr);
            mm_argtable_set_addr(at_,2,s_gdn_v_.gpu_addr); mm_argtable_set_addr(at_,3,s_gdn_gb_.gpu_addr);
            mm_argtable_set_addr(at_,4,gdn_ssm_[0].gpu_addr); mm_argtable_set_addr(at_,5,s_gdn_y_.gpu_addr);
            mm_argtable_set_addr(at_,6,mm_push_constants(ctx_,&sg,sizeof(sg)));
            mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,48,16,1,128,1,1);
        });
        double m8_gu = run_ms([&]() {
            enc_mlx8_splitk_part(s_norm_.gpu_addr, L0.gate_proj, s_splitk_.gpu_addr, B, 1u, split_k_);
            enc_mlx8_splitk_part(s_norm_.gpu_addr, L0.up_proj,   s_splitk2_.gpu_addr, B, 1u, split_k_);
        });
        double m8_dn = run_ms([&]() { enc_mlx8_linear(s_mlp_g_.gpu_addr, L0.down_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u); });
        double m8_bn64_gu2 = run_ms([&]() {
            SplitKParams sp{B, I, H, 1u, 2u}; uint64_t spa = mm_push_constants(ctx_,&sp,sizeof(sp));
            mm_enc_set_pipeline(ctx_, p_mlx8_bn64_sk_m32_);
            mm_argtable_set_addr(at_,0,s_norm_.gpu_addr); mm_argtable_set_addr(at_,1,L0.gate_proj.w.gpu_addr);
            mm_argtable_set_addr(at_,2,L0.gate_proj.s.gpu_addr); mm_argtable_set_addr(at_,3,L0.gate_proj.b.gpu_addr);
            mm_argtable_set_addr(at_,4,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,5,spa);
            mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,(I+63u)>>6,1,2,128,1,1);
            mm_argtable_set_addr(at_,1,L0.up_proj.w.gpu_addr); mm_argtable_set_addr(at_,2,L0.up_proj.s.gpu_addr);
            mm_argtable_set_addr(at_,3,L0.up_proj.b.gpu_addr); mm_argtable_set_addr(at_,4,s_splitk2_.gpu_addr);
            mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,(I+63u)>>6,1,2,128,1,1);
        });
        double m8_bn64_dn4 = run_ms([&]() {
            SplitKParams sp{B, H, I, 3u, 4u}; uint64_t spa = mm_push_constants(ctx_,&sp,sizeof(sp));
            mm_enc_set_pipeline(ctx_, p_mlx8_bn64_sk_m32_);
            mm_argtable_set_addr(at_,0,s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_,1,L0.down_proj.w.gpu_addr);
            mm_argtable_set_addr(at_,2,L0.down_proj.s.gpu_addr); mm_argtable_set_addr(at_,3,L0.down_proj.b.gpu_addr);
            mm_argtable_set_addr(at_,4,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,5,spa);
            mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,(H+63u)>>6,1,4,128,1,1);
        });
        printf("=== SOLOSPEC B=32 PROFILE (SK=%u) ===\n", split_k_);
        printf("  Q4_0(BK128): in=%.3f(x48=%.1f) out=%.3f(x64=%.1f) qkv=%.3f(x16=%.1f) gu=%.3f(x64=%.1f) dn=%.3f(x64=%.1f) lm=%.2f\n",
               q4_in, q4_in*48, q4_out, q4_out*64, q4_qkv, q4_qkv*16, q4_gu, q4_gu*64, q4_dn, q4_dn*64, q4_lm);
        printf("  MLX8 M=32: bn16_sk4 gu=%.3f dn=%.3f | bn64_db gu_sk2=%.3f dn_sk4=%.3f | LoRA=%.3f | gdn_rec=%.3f\n",
               m8_gu, m8_dn, m8_bn64_gu2, m8_bn64_dn4, lora_ab, gdn_rec);
    }

    // Move 37 R3 Wave 2: Unified Bayes-Optimal Linear-Depth + Multi-Branch CandidateSelector Tree (BR in {1,2,4})!
    // Zero extra GPU draft pass + zero-KV-copy GPU tree verify -> 100% mathematically lossless for T=0 & T>0!
    int32_t dflash2_step_slot(
        int slot, int32_t anchor_tok, float temp, int32_t top_k, float top_p,
        uint64_t& rng, std::vector<int32_t>& emitted_out
    ) {
        constexpr uint32_t BS = Qwen38Config::DF_BLOCK;     // 8
        constexpr uint32_t K  = BS - 1u;                    // 7
        constexpr uint32_t TOPK = Qwen38Config::DF_SEL_TOPK;// 16
        constexpr uint32_t RANK = Qwen38Config::DF_SEL_RANK;// 256
        uint32_t start = slot_seq_len_[slot];

        auto tp0 = std::chrono::steady_clock::now();
        dflash2_draft_block(slot, anchor_tok, start);
        double prop_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        if (prop_ms > 0.2 && prop_ms < 200.0) t_prop_ema_ = 0.85f * t_prop_ema_ + 0.15f * (float)prop_ms;

        const float* tk_vals    = static_cast<const float*>(s_df_topk_val_.cpu_ptr);
        const int32_t* tk_ids   = static_cast<const int32_t*>(s_df_topk_id_.cpu_ptr);
        const uint16_t* g_all   = static_cast<const uint16_t*>(s_df_sel_h_.cpu_ptr);
        const uint16_t* pred_cb = static_cast<const uint16_t*>(weights_.dflash.sel_pred_cb.cpu_ptr);
        const uint16_t* succ_cb = static_cast<const uint16_t*>(weights_.dflash.sel_succ_cb.cpu_ptr);

        auto score_slot = [&](uint32_t sk, int32_t pv, std::pair<double, int32_t> out_sorted[TOPK]) {
            float q_vec[RANK];
            const uint16_t* p_row = pred_cb + (size_t)pv * RANK;
            const uint16_t* g_row = g_all + (size_t)sk * RANK;
            for (uint32_t r = 0; r < RANK; ++r) q_vec[r] = bf16_to_f32(p_row[r]) * bf16_to_f32(g_row[r]);
            for (uint32_t c = 0; c < TOPK; ++c) {
                int32_t cid = tk_ids[sk * TOPK + c];
                const uint16_t* s_row = succ_cb + (size_t)cid * RANK;
                float dv = 0.0f;
                for (uint32_t r = 0; r < RANK; ++r) dv += q_vec[r] * bf16_to_f32(s_row[r]);
                out_sorted[c] = {(double)tk_vals[sk * TOPK + c] + (double)dv, cid};
            }
            std::sort(out_sorted, out_sorted + TOPK, [](const auto& a, const auto& b) { return a.first > b.first; });
        };

        int32_t branches[4][BS];
        FilteredDist q_dists[4][K];
        float slot_confs[K] = {};
        double p_raw[K] = {};
        int32_t alt_ids[K][2];
        double  alt_probs[K][2];

        branches[0][0] = anchor_tok;
        int32_t prev_tok = anchor_tok;
        for (uint32_t sk = 0; sk < K; ++sk) {
            std::pair<double, int32_t> sc[TOPK];
            score_slot(sk, prev_tok, sc);
            double best_sc = sc[0].first;
            if (temp <= 0.0f) {
                double sum_e = 0.0;
                for (uint32_t c = 0; c < TOPK; ++c) sum_e += std::exp(sc[c].first - best_sc);
                double inv_e = (sum_e > 0.0) ? (1.0 / sum_e) : 1.0;
                branches[0][1u + sk] = sc[0].second;
                p_raw[sk] = inv_e;
                slot_confs[sk] = (float)inv_e;
                alt_ids[sk][0] = sc[1].second; alt_probs[sk][0] = std::exp(sc[1].first - best_sc) * inv_e;
                alt_ids[sk][1] = sc[2].second; alt_probs[sk][1] = std::exp(sc[2].first - best_sc) * inv_e;
                prev_tok = sc[0].second;
            } else {
                double inv_t = 1.0 / std::max((double)temp, 1e-4);
                double sum_p = 0.0;
                q_dists[0][sk].items.resize(TOPK);
                for (uint32_t c = 0; c < TOPK; ++c) {
                    double pr = std::exp((sc[c].first - best_sc) * inv_t);
                    q_dists[0][sk].items[c] = {sc[c].second, (float)pr};
                    sum_p += pr;
                }
                float inv_s = (float)(1.0 / sum_p);
                for (auto& kv : q_dists[0][sk].items) kv.second *= inv_s;
                float u = rand_u01(rng), acc_p = 0.0f;
                uint32_t pick = TOPK - 1u;
                for (uint32_t c = 0; c < TOPK; ++c) {
                    acc_p += q_dists[0][sk].items[c].second;
                    if (u < acc_p) { pick = c; break; }
                }
                int32_t chosen = q_dists[0][sk].items[pick].first;
                branches[0][1u + sk] = chosen;
                p_raw[sk] = (double)q_dists[0][sk].items[pick].second;
                // Simpson collision index sum(q_c^2) for T>0 (accurate Leviathan-Chen acceptance estimate!)
                double simpson = 0.0;
                for (const auto& kv : q_dists[0][sk].items) simpson += (double)kv.second * (double)kv.second;
                slot_confs[sk] = (float)std::clamp(0.45 + 0.55 * simpson, 0.45, 0.99);
                int ai = 0;
                for (uint32_t c = 0; c < TOPK && ai < 2; ++c) {
                    if (q_dists[0][sk].items[c].first != chosen) {
                        alt_ids[sk][ai] = q_dists[0][sk].items[c].first;
                        alt_probs[sk][ai] = (double)q_dists[0][sk].items[c].second;
                        ++ai;
                    }
                }
                while (ai < 2) { alt_ids[sk][ai] = chosen; alt_probs[sk][ai] = 0.0; ++ai; }
                prev_tok = chosen;
            }
        }

        // Move 37 R4 Wave 2: Recursive Greedy Multi-Level Caterpillar Bayes Tree (BR in {1,2,4})
        // + Exact Multi-Candidate Sequential Leviathan-Chen T>0 Verifier + Deferred GPU DMA win_br KV Commit!
        struct ForkCand { double ev; uint32_t parent_br; uint32_t sk; int32_t tok; double p_hit; };
        std::vector<ForkCand> cands;
        cands.reserve(40);
        float cal = slot_cal_[slot];
        double best_rate = 1.0 / ((double)t_verify_ema_[1] + (double)t_prop_ema_);
        uint32_t eff_K = 0u;
        uint32_t n_br = 1u;
        double surv = 1.0, E1 = 1.0;
        double br_surv[4][K];

        for (uint32_t j = 1u; j <= K; ++j) {
            uint32_t sk = j - 1u;
            br_surv[0][sk] = surv;
            double pj = std::clamp((double)slot_confs[sk] * (double)cal, 0.02, 0.99);
            if (sk < K - 1u && max_tree_br_ >= 2u) {
                double p_rej = 1.0 - pj;
                double denom = std::max(1e-3, 1.0 - p_raw[sk]);
                double tail_ev = 1.0 + 0.35 * (double)(K - 1u - sk);
                for (int r = 0; r < 2; ++r) {
                    if (alt_ids[sk][r] != branches[0][1u + sk] && alt_probs[sk][r] > 1e-4) {
                        double p_hit = surv * p_rej * std::min(1.0, alt_probs[sk][r] / denom);
                        cands.push_back({p_hit * tail_ev, 0u, sk, alt_ids[sk][r], p_hit});
                    }
                }
            }
            surv *= pj;
            E1 += surv;
            double rate = E1 / ((double)t_verify_ema_[j + 1u] + (double)t_prop_ema_);
            if (!use_bayes_pruner_ || rate > best_rate) {
                best_rate = rate;
                eff_K = j;
            }
        }
        if (!use_bayes_pruner_) eff_K = K;
        if (temp <= 0.0f && eff_K < 5u) eff_K = 5u;

        uint32_t br_split_sk[4] = {K, K, K, K};
        FilteredDist br_split_q[4];
        uint64_t br_rng = rng ^ 0xA5A5A5A55A5A5A5Aull;

        auto build_branch = [&](uint32_t bi, const ForkCand& fc) {
            uint32_t pbr = fc.parent_br;
            uint32_t sp_sk = fc.sk;
            br_split_sk[bi] = sp_sk;
            branches[bi][0] = anchor_tok;
            for (uint32_t sk = 0; sk < sp_sk; ++sk) {
                branches[bi][1u + sk] = branches[pbr][1u + sk];
                if (temp > 0.0f) q_dists[bi][sk] = q_dists[pbr][sk];
                br_surv[bi][sk] = br_surv[pbr][sk];
            }
            int32_t sp_tok = fc.tok;
            branches[bi][1u + sp_sk] = sp_tok;
            double cur_surv = fc.p_hit;
            int32_t pv = sp_tok;
            for (uint32_t sk = sp_sk + 1u; sk < K; ++sk) {
                br_surv[bi][sk] = cur_surv;
                std::pair<double, int32_t> sc[TOPK];
                score_slot(sk, pv, sc);
                double best_sc = sc[0].first;
                double conf_sk = 0.5, raw_p = 0.5;
                int32_t a0 = sc[1].second; double ap0 = 0.0;
                if (temp <= 0.0f) {
                    double sum_e = 0.0;
                    for (uint32_t c = 0; c < TOPK; ++c) sum_e += std::exp(sc[c].first - best_sc);
                    double inv_e = (sum_e > 0.0) ? (1.0 / sum_e) : 1.0;
                    branches[bi][1u + sk] = sc[0].second;
                    raw_p = inv_e; conf_sk = inv_e;
                    a0 = sc[1].second; ap0 = std::exp(sc[1].first - best_sc) * inv_e;
                    pv = sc[0].second;
                } else {
                    double inv_t = 1.0 / std::max((double)temp, 1e-4);
                    double sum_p = 0.0;
                    q_dists[bi][sk].items.resize(TOPK);
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        double pr = std::exp((sc[c].first - best_sc) * inv_t);
                        q_dists[bi][sk].items[c] = {sc[c].second, (float)pr};
                        sum_p += pr;
                    }
                    float inv_s = (float)(1.0 / sum_p);
                    for (auto& kv : q_dists[bi][sk].items) kv.second *= inv_s;
                    float u = rand_u01(br_rng), acc_p = 0.0f;
                    uint32_t pick = TOPK - 1u;
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        acc_p += q_dists[bi][sk].items[c].second;
                        if (u < acc_p) { pick = c; break; }
                    }
                    int32_t ch = q_dists[bi][sk].items[pick].first;
                    branches[bi][1u + sk] = ch;
                    raw_p = (double)q_dists[bi][sk].items[pick].second;
                    double simpson = 0.0;
                    for (const auto& kv : q_dists[bi][sk].items) simpson += (double)kv.second * (double)kv.second;
                    conf_sk = std::clamp(0.45 + 0.55 * simpson, 0.45, 0.99);
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        if (q_dists[bi][sk].items[c].first != ch) { a0 = q_dists[bi][sk].items[c].first; ap0 = q_dists[bi][sk].items[c].second; break; }
                    }
                    pv = ch;
                }
                double pj = std::clamp(conf_sk * (double)cal, 0.02, 0.99);
                if (sk < K - 1u && bi < 3u && ap0 > 1e-4) {
                    double p_rej = 1.0 - pj;
                    double denom = std::max(1e-3, 1.0 - raw_p);
                    double tail_ev = 1.0 + 0.35 * (double)(K - 1u - sk);
                    double p_hit = cur_surv * p_rej * std::min(1.0, ap0 / denom);
                    cands.push_back({p_hit * tail_ev, bi, sk, a0, p_hit});
                }
                cur_surv *= pj;
            }
        };

        auto pop_best_cand = [&]() -> ForkCand {
            size_t best_i = 0;
            for (size_t i = 1; i < cands.size(); ++i) if (cands[i].ev > cands[best_i].ev) best_i = i;
            ForkCand res = cands[best_i];
            cands.erase(cands.begin() + (ptrdiff_t)best_i);
            return res;
        };

        if (max_tree_br_ >= 2u && !cands.empty()) {
            ForkCand f1 = pop_best_cand();
            double E2 = E1 + f1.ev;
            double r2 = E2 / ((double)t_ver_2_ema_ + (double)t_prop_ema_);
            if (r2 > best_rate * 1.01) {
                n_br = 2u; eff_K = K;
                build_branch(1u, f1);
                if (max_tree_br_ >= 4u && cands.size() >= 2) {
                    ForkCand f2 = pop_best_cand();
                    double e3_est = f2.ev;
                    double e4_est = 0.0;
                    for (const auto& fc : cands) if (fc.ev > e4_est) e4_est = fc.ev;
                    double E4 = E2 + e3_est + e4_est;
                    double r4 = E4 / ((double)t_ver_4_ema_ + (double)t_prop_ema_);
                    if (r4 > r2 * 1.015 && r4 > best_rate * 1.02) {
                        n_br = 4u;
                        build_branch(2u, f2);
                        ForkCand f3 = pop_best_cand();
                        build_branch(3u, f3);
                    }
                }
            }
        }

        uint32_t eff_B = eff_K + 1u;
        uint32_t df_topk = (temp > 0.0f && top_k >= 1 && top_k <= 64) ? (uint32_t)top_k : 0u;
        auto tv0 = std::chrono::steady_clock::now();
        if (n_br == 1u) {
            forward_single_slot(slot, branches[0], eff_B, start, true, true, true, df_topk);
        } else {
            uint32_t B_tot = n_br * BS;
            int32_t* tk = static_cast<int32_t*>(s_tok_ids_.cpu_ptr);
            int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
            uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
            for (uint32_t bi = 0; bi < n_br; ++bi) {
                for (uint32_t k = 0; k < BS; ++k) {
                    tk[bi * BS + k] = branches[bi][k];
                    sl[bi * BS + k] = slot;
                    ps[bi * BS + k] = start + k;
                }
            }
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            encode_target(B_tot, BS, slot, start, true, true, true, true, 1u, df_topk);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
        }
        double ver_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        if (ver_ms > 2.0 && ver_ms < 500.0) {
            if (n_br == 1u && eff_B >= 1u && eff_B <= 8u) {
                if (verify_scale_inited_ == 0u) {
                    verify_scale_inited_ = 1u;
                } else if (verify_scale_inited_ == 1u) {
                    float scale = std::clamp((float)ver_ms / t_verify_ema_[eff_B], 0.30f, 1.80f);
                    for (int b = 1; b <= 8; ++b) t_verify_ema_[b] *= scale;
                    t_ver_2_ema_ *= scale;
                    t_ver_4_ema_ *= scale;
                    verify_scale_inited_ = 2u;
                } else if (ver_ms < t_verify_ema_[eff_B] * 2.5f) {
                    t_verify_ema_[eff_B] = 0.85f * t_verify_ema_[eff_B] + 0.15f * (float)ver_ms;
                }
            } else if (n_br == 2u) {
                t_ver_2_ema_ = (ver_2_samples_++ == 0) ? (float)ver_ms : (0.85f * t_ver_2_ema_ + 0.15f * (float)ver_ms);
            } else if (n_br == 4u) {
                t_ver_4_ema_ = (ver_4_samples_++ == 0) ? (float)ver_ms : (0.85f * t_ver_4_ema_ + 0.15f * (float)ver_ms);
            }
        }

        // Exact General Multi-Level Tree Verification (100% lossless T=0 greedy & Exact Multi-Candidate Sequential Leviathan-Chen T>0!)
        uint32_t win_br = 0u;
        uint32_t acc = 0u;
        uint32_t b0_acc = 0u;
        bool b0_done = false;
        int32_t bonus = 0;
        bool alive[4] = {true, n_br > 1u, n_br > 2u, n_br > 3u};

        if (temp <= 0.0f) {
            const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
            bool stopped = false;
            for (uint32_t i = 0; i < eff_K; ++i) {
                uint32_t rep = win_br;
                int32_t t_tok = targ[rep * BS + i];
                if (!b0_done) {
                    if (alive[0] && branches[0][1u + i] == t_tok) ++b0_acc;
                    else b0_done = true;
                }
                bool any_match = false;
                uint32_t next_win = 0u;
                for (uint32_t bi = 0; bi < n_br; ++bi) {
                    if (alive[bi] && branches[bi][1u + i] == t_tok) {
                        if (!any_match) { next_win = bi; any_match = true; }
                    } else {
                        alive[bi] = false;
                    }
                }
                if (any_match) {
                    emitted_out.push_back(t_tok);
                    win_br = next_win;
                    ++acc;
                } else {
                    bonus = t_tok;
                    emitted_out.push_back(bonus);
                    stopped = true;
                    break;
                }
            }
            if (!stopped) {
                bonus = targ[win_br * BS + eff_K];
                emitted_out.push_back(bonus);
            }
        } else {
            bool stopped = false;
            for (uint32_t i = 0; i < eff_K; ++i) {
                uint32_t rep = win_br;
                auto p_dist = build_row_dist(rep * BS + i, temp, top_k, top_p);
                int32_t dtok = branches[rep][1u + i];
                float pv = dist_prob(p_dist, dtok);
                float qv = dist_prob(q_dists[rep][i], dtok);
                float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                int32_t chosen_tok = -1;
                if (rand_u01(rng) <= ratio) {
                    chosen_tok = dtok;
                } else {
                    bonus = sample_residual(p_dist, q_dists[rep][i], rng);
                    if (!b0_done) b0_done = true;
                    // Check if ANY alive caterpillar branch matches exact residual bonus!
                    bool hit_alt = false;
                    uint32_t next_win = 0u;
                    for (uint32_t bi = 0; bi < n_br; ++bi) {
                        if (alive[bi] && branches[bi][1u + i] == bonus) {
                            if (!hit_alt) { next_win = bi; hit_alt = true; }
                        } else {
                            alive[bi] = false;
                        }
                    }
                    emitted_out.push_back(bonus);
                    if (hit_alt) {
                        win_br = next_win;
                        ++acc;
                        continue;
                    } else {
                        stopped = true;
                        break;
                    }
                }
                if (!b0_done) {
                    if (alive[0] && chosen_tok == branches[0][1u + i]) ++b0_acc;
                    else b0_done = true;
                }
                emitted_out.push_back(chosen_tok);
                uint32_t next_win = 0u; bool found = false;
                for (uint32_t bi = 0; bi < n_br; ++bi) {
                    if (alive[bi] && branches[bi][1u + i] == chosen_tok) {
                        if (!found) { next_win = bi; found = true; }
                    } else {
                        alive[bi] = false;
                    }
                }
                win_br = next_win;
                ++acc;
            }
            if (!stopped) {
                auto p_last = build_row_dist(win_br * BS + eff_K, temp, top_k, top_p);
                bonus = sample_dist(p_last, rng);
                emitted_out.push_back(bonus);
            }
        }

        // Exact State Commit via deferred GPU DMA blit (zero CPU memcpy!)
        uint32_t n_commit = acc + 1u;
        if (win_br > 0u) {
            pending_tree_kv_src_[slot] = win_br - 1u;
            pending_tree_kv_pos_[slot] = start;
            pending_tree_kv_cnt_[slot] = n_commit;
            pending_gdn_commit_[slot] = n_commit;
            pending_gdn_row_off_[slot] = win_br * BS;
        } else if (n_commit == eff_B) {
            gdn_cur_buf_[slot] ^= 1;
            pending_gdn_commit_[slot] = 0;
        } else {
            pending_gdn_commit_[slot] = n_commit;
            pending_gdn_row_off_[slot] = 0u;
        }
        slot_seq_len_[slot] = start + n_commit;
        slot_tokens_[slot].push_back(anchor_tok);
        for (uint32_t i = 0; i + 1u < n_commit; ++i) slot_tokens_[slot].push_back(emitted_out[i]);
        pending_df_row_off_[slot] = win_br * BS;
        pending_df_pos_[slot] = start;
        pending_df_cnt_[slot] = n_commit;
        slot_df_len_[slot] = start + n_commit;

        if (eff_K > 0u) {
            // Unbiased Martingale / Wald's-identity calibration from Branch 0 observation!
            uint32_t checked = std::min(eff_K, b0_acc + 1u);
            float sum_c = 0.0f;
            for (uint32_t i = 0; i < checked; ++i) sum_c += std::max(slot_confs[i], 0.05f);
            slot_acc_num_[slot] = 0.85f * slot_acc_num_[slot] + (float)b0_acc;
            slot_conf_den_[slot] = 0.85f * slot_conf_den_[slot] + sum_c;
            slot_cal_[slot] = std::clamp(slot_acc_num_[slot] / std::max(slot_conf_den_[slot], 0.5f), 0.45f, 1.15f);
        }

        df_stats_.cycles += 1;
        df_stats_.proposed += eff_K;
        df_stats_.accepted += acc;
        df_stats_.emitted += n_commit;
        return bonus;
    }

    // Move 37 R4 Wave 2: Batched c2..c4 Lossless DFlash2 Block-8 + Multi-Stream c2/c3 Adaptive Tail Tree!
    void dflash2_batch_step_k7(
        const int32_t* slots, const int32_t* anchor_toks,
        const float* temps, const int32_t* top_ks, const float* top_ps,
        uint64_t* rngs, uint32_t B_streams,
        int32_t* emitted_flat, int32_t* emitted_counts
    ) {
        constexpr uint32_t BS   = Qwen38Config::DF_BLOCK;
        constexpr uint32_t K    = BS - 1u;
        constexpr uint32_t TOPK = Qwen38Config::DF_SEL_TOPK;
        constexpr uint32_t RANK = Qwen38Config::DF_SEL_RANK;
        const bool use_hetero = (hetero_batch_ != 0 && B_streams > 4u);
        const uint32_t eff_cap = (B_streams > 8u) ? std::max<uint32_t>(c8_max_b_, MAX_VERIFY_B) : c8_max_b_;
        const uint32_t eff_bs = use_hetero ? BS : ((B_streams > 4u) ? std::max<uint32_t>(2u, std::min<uint32_t>(BS, eff_cap / B_streams)) : BS);
        const uint32_t eff_K  = std::min<uint32_t>(eff_bs - 1u, 64u / std::max<uint32_t>(1u, B_streams));

        uint32_t starts[MAX_SLOTS];
        for (uint32_t s = 0; s < B_streams; ++s) starts[s] = slot_seq_len_[slots[s]];

        auto t_df0 = std::chrono::steady_clock::now();
        dflash2_draft_batch(slots, anchor_toks, starts, B_streams, eff_K);
        double df_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_df0).count();
        if (df_ms > 0.5 && df_ms < 60.0) t_df_b_ema_ = 0.85f * t_df_b_ema_ + 0.15f * (float)df_ms;

        const float* tk_vals    = static_cast<const float*>(s_df_topk_val_.cpu_ptr);
        const int32_t* tk_ids   = static_cast<const int32_t*>(s_df_topk_id_.cpu_ptr);
        const uint16_t* g_all   = static_cast<const uint16_t*>(s_df_sel_h_.cpu_ptr);
        const uint16_t* pred_cb = static_cast<const uint16_t*>(weights_.dflash.sel_pred_cb.cpu_ptr);
        const uint16_t* succ_cb = static_cast<const uint16_t*>(weights_.dflash.sel_succ_cb.cpu_ptr);

        auto score_slot_row = [&](uint32_t row, int32_t pv, std::pair<double, int32_t> out_sorted[TOPK]) {
            float q_vec[RANK];
            const uint16_t* p_row = pred_cb + (size_t)pv * RANK;
            const uint16_t* g_row = g_all + (size_t)row * RANK;
            for (uint32_t r = 0; r < RANK; ++r) q_vec[r] = bf16_to_f32(p_row[r]) * bf16_to_f32(g_row[r]);
            for (uint32_t c = 0; c < TOPK; ++c) {
                int32_t cid = tk_ids[row * TOPK + c];
                const uint16_t* s_row = succ_cb + (size_t)cid * RANK;
                float dv = 0.0f;
                for (uint32_t r = 0; r < RANK; ++r) dv += q_vec[r] * bf16_to_f32(s_row[r]);
                out_sorted[c] = {(double)tk_vals[row * TOPK + c] + (double)dv, cid};
            }
            std::sort(out_sorted, out_sorted + TOPK, [](const auto& a, const auto& b) { return a.first > b.first; });
        };

        int32_t cand_toks[MAX_SLOTS][BS];
        double  p_hat_b[MAX_SLOTS][K];
        float   raw_conf_b[MAX_SLOTS][K];
        int32_t block_toks[MAX_VERIFY_B];
        std::vector<std::vector<FilteredDist>> q_dists(MAX_SLOTS, std::vector<FilteredDist>(K));
        struct StreamFork { double ev; uint32_t sk; int32_t tok; };
        StreamFork best_fork[MAX_SLOTS];

        for (uint32_t s = 0; s < B_streams; ++s) {
            cand_toks[s][0] = anchor_toks[s];
            int32_t prev_tok = anchor_toks[s];
            float temp = temps[s];
            double surv = 1.0;
            best_fork[s] = {0.0, eff_K, 0};
            for (uint32_t sk = 0; sk < eff_K; ++sk) {
                uint32_t row = s * eff_K + sk;
                std::pair<double, int32_t> sc[TOPK];
                score_slot_row(row, prev_tok, sc);
                double best_sc = sc[0].first;
                double pj = 0.5, raw_p = 0.5, ap0 = 0.0;
                int32_t a0 = sc[1].second;
                if (temp <= 0.0f) {
                    double sum_e = 0.0;
                    for (uint32_t c = 0; c < TOPK; ++c) sum_e += std::exp(sc[c].first - best_sc);
                    double inv_e = (sum_e > 0.0) ? (1.0 / sum_e) : 1.0;
                    cand_toks[s][1u + sk] = sc[0].second;
                    raw_p = inv_e; pj = std::clamp(inv_e * (double)slot_cal_[slots[s]], 0.02, 0.99);
                    raw_conf_b[s][sk] = (float)inv_e;
                    a0 = sc[1].second; ap0 = std::exp(sc[1].first - best_sc) * inv_e;
                    prev_tok = sc[0].second;
                } else {
                    double inv_t = 1.0 / std::max((double)temp, 1e-4);
                    double sum_p = 0.0;
                    q_dists[s][sk].items.resize(TOPK);
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        double pr = std::exp((sc[c].first - best_sc) * inv_t);
                        q_dists[s][sk].items[c] = {sc[c].second, (float)pr};
                        sum_p += pr;
                    }
                    float inv_s = (float)(1.0 / sum_p);
                    for (auto& kv : q_dists[s][sk].items) kv.second *= inv_s;
                    float u = rand_u01(rngs[s]), acc_p = 0.0f;
                    uint32_t pick = TOPK - 1u;
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        acc_p += q_dists[s][sk].items[c].second;
                        if (u < acc_p) { pick = c; break; }
                    }
                    int32_t ch = q_dists[s][sk].items[pick].first;
                    cand_toks[s][1u + sk] = ch;
                    raw_p = (double)q_dists[s][sk].items[pick].second;
                    double simpson = 0.0;
                    for (const auto& kv : q_dists[s][sk].items) simpson += (double)kv.second * (double)kv.second;
                    double base_c = 0.45 + 0.55 * simpson;
                    raw_conf_b[s][sk] = (float)base_c;
                    pj = std::clamp(base_c * (double)slot_cal_[slots[s]], 0.02, 0.99);
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        if (q_dists[s][sk].items[c].first != ch) { a0 = q_dists[s][sk].items[c].first; ap0 = q_dists[s][sk].items[c].second; break; }
                    }
                    prev_tok = ch;
                }
                p_hat_b[s][sk] = pj;
                if (sk < eff_K - 1u && ap0 > 1e-4) {
                    double p_hit = surv * (1.0 - pj) * std::min(1.0, ap0 / std::max(1e-3, 1.0 - raw_p));
                    double ev = p_hit * (1.0 + 0.35 * (double)(eff_K - 1u - sk));
                    if (ev > best_fork[s].ev) best_fork[s] = {ev, sk, a0};
                }
                surv *= pj;
            }
        }

        int32_t alt_blk_of[MAX_SLOTS];
        uint32_t alt_split_sk[MAX_SLOTS];
        for (uint32_t i = 0; i < MAX_SLOTS; ++i) { alt_blk_of[i] = -1; alt_split_sk[i] = eff_K; }
        FilteredDist alt_split_q[MAX_SLOTS];
        uint32_t total_blks = B_streams;
        if (max_tree_br_ >= 2u && eff_bs == BS && B_streams >= 2u && B_streams < 8u) {
            uint32_t target_blks = (B_streams < 4u) ? 4u : 8u;
            uint32_t free_blks = target_blks - B_streams;
            uint32_t order[MAX_SLOTS];
            for (uint32_t i = 0; i < MAX_SLOTS; ++i) order[i] = i;
            std::sort(order, order + B_streams, [&](uint32_t a, uint32_t b) { return best_fork[a].ev > best_fork[b].ev; });

            bool allow_expand = false;
            double ev_min = 0.08;
            if (B_streams < 4u) {
                allow_expand = true;
                ev_min = (B_streams == 3u) ? 0.08 : 0.25;
            } else if (B_streams >= 5u && c8_max_b_ >= 64u) {
                // c5..c7 tail expansion inside already-paid single-tile BM=64 (~0 ms extra!)
                allow_expand = true;
                ev_min = 0.06;
            } else if (B_streams == 4u && is_ultra_ && c4_tree_enabled_) {
                // Move 37 R9: Bayes-Optimal c4->B=64 Straggler Tree Expansion (gated on live 59ms t_ver_b64_ema_ vs 43.5ms t_ver_b32_ema_!)
                double e_prim = 0.0;
                for (uint32_t s = 0; s < B_streams; ++s) {
                    double sv = 1.0;
                    e_prim += 1.0;
                    for (uint32_t sk = 0; sk < K; ++sk) { sv *= p_hat_b[s][sk]; e_prim += sv; }
                }
                double ev_add = 0.0;
                for (uint32_t oi = 0; oi < B_streams && oi < free_blks; ++oi) {
                    uint32_t s = order[oi];
                    if (best_fork[s].sk < K - 1u && best_fork[s].ev >= 0.08) ev_add += best_fork[s].ev;
                }
                double r4 = e_prim / ((double)t_df_b_ema_ + (double)t_ver_b32_ema_);
                double r8 = (e_prim + ev_add) / ((double)t_df_b_ema_ + (double)t_ver_b64_ema_);
                if (r8 > r4 * 1.02) { allow_expand = true; ev_min = 0.08; }
            }

            if (allow_expand) {
                for (uint32_t oi = 0; oi < B_streams && total_blks < target_blks && free_blks > 0u; ++oi) {
                    uint32_t s = order[oi];
                    if (best_fork[s].ev < ev_min || best_fork[s].sk >= K - 1u) continue;
                    uint32_t ab = total_blks++;
                    --free_blks;
                    alt_blk_of[s] = (int32_t)ab;
                    uint32_t sp_sk = best_fork[s].sk;
                    alt_split_sk[s] = sp_sk;
                    float temp = temps[s];
                    uint64_t arng = rngs[s] ^ (0x517CC1B727220A95ull + ab);
                    block_toks[ab * BS] = anchor_toks[s];
                    for (uint32_t sk = 0; sk < sp_sk; ++sk) {
                        block_toks[ab * BS + 1u + sk] = cand_toks[s][1u + sk];
                        if (temp > 0.0f) q_dists[ab][sk] = q_dists[s][sk];
                    }
                    int32_t sp_tok = best_fork[s].tok;
                    block_toks[ab * BS + 1u + sp_sk] = sp_tok;
                    int32_t pv = sp_tok;
                    for (uint32_t sk = sp_sk + 1u; sk < K; ++sk) {
                        std::pair<double, int32_t> sc[TOPK];
                        score_slot_row(s * K + sk, pv, sc);
                        if (temp <= 0.0f) {
                            block_toks[ab * BS + 1u + sk] = sc[0].second;
                            pv = sc[0].second;
                        } else {
                            double inv_t = 1.0 / std::max((double)temp, 1e-4);
                            double best_sc = sc[0].first, sum_p = 0.0;
                            q_dists[ab][sk].items.resize(TOPK);
                            for (uint32_t c = 0; c < TOPK; ++c) {
                                double pr = std::exp((sc[c].first - best_sc) * inv_t);
                                q_dists[ab][sk].items[c] = {sc[c].second, (float)pr};
                                sum_p += pr;
                            }
                            float inv_s = (float)(1.0 / sum_p);
                            for (auto& kv : q_dists[ab][sk].items) kv.second *= inv_s;
                            float u = rand_u01(arng), acc_p = 0.0f;
                            uint32_t pick = TOPK - 1u;
                            for (uint32_t c = 0; c < TOPK; ++c) { acc_p += q_dists[ab][sk].items[c].second; if (u < acc_p) { pick = c; break; } }
                            block_toks[ab * BS + 1u + sk] = q_dists[ab][sk].items[pick].first;
                            pv = block_toks[ab * BS + 1u + sk];
                        }
                    }
                }
            }
        }

        uint32_t bs_s[MAX_SLOTS];
        uint32_t off_s[MAX_SLOTS];
        uint32_t B_tot = 0u;
        bool use_tree = (total_blks > B_streams);
        bool is_hetero_pack = false;
        VarSlotLayout hlay{};

        if (use_hetero && !use_tree) {
            // Move 37 R7: Heterogeneous Per-Stream Marginal-Gain Bayes Packing inside NAX Tile Budget (B_tot in {16, c8_max_b_=32})!
            // Dense MLX8 verify is flat inside a BM=16 (62ms) or BM=32 (76ms) NAX tile -> fill all rows with the globally highest
            // marginal accept probabilities prod_{j<=k} p_hat[s][j] across streams (100% mathematically lossless!).
            // Straggler-Protected Heterogeneous Packing inside single-tile B_tot = c8_max_b_ (32):
            // Guarantee min_bs = 3 (or 2 if B_streams > 10) so hard streams NEVER starve and drag out tail wall_s,
            // then allocate remaining (32 - B_streams*min_bs) slots by marginal accept gain!
            uint32_t cap32 = std::min<uint32_t>(std::max<uint32_t>(B_streams * 2u, c8_max_b_), B_streams * BS);
            uint32_t min_bs = (B_streams * 3u <= cap32) ? 3u : 2u;
            struct MargCand { double score; uint8_t stream; };
            MargCand cands[MAX_SLOTS * K];
            uint32_t n_cand = 0u;
            for (uint32_t s = 0; s < B_streams; ++s) {
                bs_s[s] = min_bs;
                double prod = 1.0;
                double w_bal = (hetero_batch_ == 2) ? (1.0 / std::max(0.45, (double)slot_cal_[slots[s]])) : 1.0;
                for (uint32_t sk = 0; sk < K; ++sk) {
                    prod *= p_hat_b[s][sk];
                    if (sk + 1u >= min_bs) {
                        cands[n_cand++] = {prod * w_bal, (uint8_t)s};
                    }
                }
            }
            std::sort(cands, cands + n_cand, [](const MargCand& a, const MargCand& b) { return a.score > b.score; });
            uint32_t extra = std::min<uint32_t>(n_cand, cap32 - B_streams * min_bs);
            for (uint32_t m = 0; m < extra; ++m) bs_s[cands[m].stream] += 1u;
            hlay.n_streams = B_streams;
            for (uint32_t s = 0; s < B_streams; ++s) {
                off_s[s] = B_tot;
                hlay.off[s] = B_tot;
                hlay.cnt[s] = bs_s[s];
                for (uint32_t k = 0; k < bs_s[s]; ++k) block_toks[B_tot + k] = cand_toks[s][k];
                B_tot += bs_s[s];
            }
            for (uint32_t s = 1; s < B_streams; ++s) if (bs_s[s] != bs_s[0]) { is_hetero_pack = true; break; }
        } else {
            for (uint32_t s = 0; s < B_streams; ++s) {
                bs_s[s] = eff_bs;
                off_s[s] = s * eff_bs;
                for (uint32_t k = 0; k < eff_bs; ++k) block_toks[s * eff_bs + k] = cand_toks[s][k];
            }
            B_tot = total_blks * eff_bs;
        }

        std::memcpy(s_tok_ids_.cpu_ptr, block_toks, B_tot * sizeof(int32_t));
        int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        for (uint32_t s = 0; s < B_streams; ++s) {
            for (uint32_t k = 0; k < bs_s[s]; ++k) {
                sl[off_s[s] + k] = slots[s];
                ps[off_s[s] + k] = starts[s] + k;
            }
            if (alt_blk_of[s] >= 0) {
                uint32_t ab = (uint32_t)alt_blk_of[s];
                for (uint32_t k = 0; k < eff_bs; ++k) {
                    sl[ab * eff_bs + k] = slots[s];
                    ps[ab * eff_bs + k] = starts[s] + k;
                }
            }
        }

        uint32_t bat_topk = 0u;
        bool all_gpu_tk = true;
        for (uint32_t s = 0; s < B_streams; ++s) {
            if (temps[s] > 0.0f) {
                if (top_ks[s] >= 1 && top_ks[s] <= 64) bat_topk = std::max(bat_topk, (uint32_t)top_ks[s]);
                else all_gpu_tk = false;
            }
        }
        if (!all_gpu_tk) bat_topk = 0u;
        auto tv_b0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (is_hetero_pack) {
            encode_target(B_tot, 1u, 0, 0, true, true, true, false, B_streams, bat_topk, &hlay);
        } else {
            encode_target(B_tot, bs_s[0], 0, 0, true, true, true, use_tree, B_streams, bat_topk, nullptr);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        double vb_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv_b0).count();
        if (vb_ms > 5.0 && vb_ms < 250.0) {
            if (B_tot <= 16u) {
                if (ver_b16_cal_ == 0u) ver_b16_cal_ = 1u;
                else if (ver_b16_cal_ == 1u) { t_ver_b16_ema_ = (float)vb_ms; ver_b16_cal_ = 2u; }
                else if (vb_ms < t_ver_b16_ema_ * 2.5f) t_ver_b16_ema_ = 0.85f * t_ver_b16_ema_ + 0.15f * (float)vb_ms;
            } else if (B_tot <= 32u) {
                if (ver_b32_cal_ == 0u) ver_b32_cal_ = 1u;
                else if (ver_b32_cal_ == 1u) {
                    float r = std::clamp((float)vb_ms / t_ver_b32_ema_, 0.45f, 1.80f);
                    t_ver_b32_ema_ = (float)vb_ms;
                    if (ver_b16_cal_ < 2u) t_ver_b16_ema_ *= r;
                    ver_b32_cal_ = 2u;
                } else if (vb_ms < t_ver_b32_ema_ * 2.5f) {
                    t_ver_b32_ema_ = 0.85f * t_ver_b32_ema_ + 0.15f * (float)vb_ms;
                }
            } else if (B_tot <= 64u) {
                float c_obs = std::clamp((float)vb_ms, 0.70f * t_ver_b64_ema_, 1.30f * t_ver_b64_ema_);
                t_ver_b64_ema_ = 0.85f * t_ver_b64_ema_ + 0.15f * c_obs;
            }
        }

        const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
        for (uint32_t s = 0; s < B_streams; ++s) {
            int slot = slots[s];
            uint32_t bsi = bs_s[s];
            uint32_t Ki  = bsi - 1u;
            uint32_t base = off_s[s];
            int32_t* out_s = emitted_flat + s * BS;
            uint32_t acc = 0;
            uint32_t win_blk = s;
            bool won_alt = false;
            int32_t ab = alt_blk_of[s];

            if (temps[s] <= 0.0f) {
                while (acc < Ki && block_toks[base + 1u + acc] == targ[base + acc]) {
                    out_s[acc] = block_toks[base + 1u + acc];
                    ++acc;
                }
                int32_t bonus = targ[base + acc];
                out_s[acc] = bonus;
                if (ab >= 0 && acc == alt_split_sk[s] && block_toks[(uint32_t)ab * eff_bs + 1u + acc] == bonus) {
                    won_alt = true;
                    win_blk = (uint32_t)ab;
                    uint32_t abase = win_blk * eff_bs;
                    ++acc;
                    while (acc < eff_K && block_toks[abase + 1u + acc] == targ[abase + acc]) {
                        out_s[acc] = block_toks[abase + 1u + acc];
                        ++acc;
                    }
                    out_s[acc] = targ[abase + acc];
                }
            } else {
                bool stopped = false;
                for (uint32_t i = 0; i < Ki; ++i) {
                    uint32_t cur_base = won_alt ? (win_blk * eff_bs) : base;
                    auto p_rem = build_row_dist(cur_base + i, temps[s], top_ks[s], top_ps[s]);
                    int32_t d0 = block_toks[cur_base + 1u + i];
                    float pv0 = dist_prob(p_rem, d0), qv0 = dist_prob(q_dists[win_blk][i], d0);
                    if (rand_u01(rngs[s]) <= ((qv0 > 0.0f) ? std::min(1.0f, pv0 / qv0) : 0.0f)) {
                        out_s[acc++] = d0;
                    } else {
                        int32_t bon = sample_residual(p_rem, q_dists[win_blk][i], rngs[s]);
                        out_s[acc] = bon;
                        if (!won_alt && ab >= 0 && i == alt_split_sk[s] && block_toks[(uint32_t)ab * eff_bs + 1u + i] == bon) {
                            ++acc;
                            won_alt = true;
                            win_blk = (uint32_t)ab;
                            continue;
                        }
                        stopped = true;
                        break;
                    }
                }
                if (!stopped) {
                    uint32_t cur_base = won_alt ? (win_blk * eff_bs) : base;
                    auto p_last = build_row_dist(cur_base + Ki, temps[s], top_ks[s], top_ps[s]);
                    out_s[acc] = sample_dist(p_last, rngs[s]);
                }
            }

            if (Ki > 0u && !won_alt) {
                uint32_t checked = std::min(Ki, acc + 1u);
                float sum_c = 0.0f;
                for (uint32_t i = 0; i < checked; ++i) sum_c += std::max(raw_conf_b[s][i], 0.05f);
                slot_acc_num_[slot] = 0.85f * slot_acc_num_[slot] + (float)acc;
                slot_conf_den_[slot] = 0.85f * slot_conf_den_[slot] + sum_c;
                slot_cal_[slot] = std::clamp(slot_acc_num_[slot] / std::max(slot_conf_den_[slot], 0.5f), 0.45f, 1.15f);
            }

            uint32_t n_commit = acc + 1u;
            emitted_counts[s] = (int32_t)n_commit;
            uint32_t win_base = won_alt ? (win_blk * eff_bs) : base;
            if (won_alt) {
                pending_tree_kv_src_[slot] = win_blk - B_streams;
                pending_tree_kv_pos_[slot] = starts[s];
                pending_tree_kv_cnt_[slot] = n_commit;
                pending_gdn_commit_[slot] = n_commit;
                pending_gdn_row_off_[slot] = win_base;
            } else if (n_commit == bsi) {
                gdn_cur_buf_[slot] ^= 1;
                pending_gdn_commit_[slot] = 0;
            } else {
                pending_gdn_commit_[slot] = n_commit;
                pending_gdn_row_off_[slot] = base;
            }
            slot_seq_len_[slot] = starts[s] + n_commit;
            slot_tokens_[slot].push_back(anchor_toks[s]);
            for (uint32_t i = 0; i + 1u < n_commit; ++i) slot_tokens_[slot].push_back(out_s[i]);
            pending_df_row_off_[slot] = win_base;
            pending_df_pos_[slot] = starts[s];
            pending_df_cnt_[slot] = n_commit;
            slot_df_len_[slot] = starts[s] + n_commit;

            df_stats_.cycles += 1;
            df_stats_.proposed += Ki;
            df_stats_.accepted += acc;
            df_stats_.emitted += n_commit;
        }
    }

    void run_debug_trace(const std::vector<int32_t>& prompt) {
        reset_slot(0);
        uint32_t B = (uint32_t)prompt.size();
        int32_t tok = forward_single_slot(0, prompt.data(), B, 0, false, false, false);
        const float* lg = last_logits(0);
        std::vector<std::pair<float, int32_t>> top;
        top.reserve(Qwen38Config::VOCAB_SIZE);
        for (uint32_t i = 0; i < Qwen38Config::VOCAB_SIZE; ++i) top.emplace_back(lg[i], (int32_t)i);
        std::partial_sort(top.begin(), top.begin() + 5, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        printf("DEBUG TRACE top1=%d | top5: ", tok);
        for (int i = 0; i < 5; ++i) printf("%d(%.4f) ", top[i].second, top[i].first);
        printf("\n");
    }

    void profile_breakdown(int slot, int32_t anchor_tok) {
        uint32_t start = slot_seq_len_[slot];
        int32_t toks64[64];
        for (int i = 0; i < 64; ++i) toks64[i] = anchor_tok + i;
        if (dflash_enabled()) dflash2_draft_block(slot, anchor_tok, start);
        forward_single_slot(slot, toks64, 8u, start, true, true, true);

        auto bench_ms = [&](auto fn, int iters) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) fn();
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
        };
        printf("=== QWEN3.8-27B-8BIT PROFILE BREAKDOWN ===\n");
        if (dflash_enabled()) {
            double df_ms = bench_ms([&]() { dflash2_draft_block(slot, anchor_tok, start); }, 5);
            printf("dflash2_draft_block (5L Q8_0 + MLX8 lm_head, B=8): %.2f ms\n", df_ms);
            int32_t s4[4] = {0, 0, 0, 0}, a4[4] = {anchor_tok, anchor_tok, anchor_tok, anchor_tok};
            uint32_t p4[4] = {start, start, start, start};
            double df4_ms = bench_ms([&]() { dflash2_draft_batch(s4, a4, p4, 4u); }, 3);
            printf("dflash2_draft_batch (c4, B_tot=32): %.2f ms\n", df4_ms);
            int32_t s8[8] = {0,0,0,0,0,0,0,0}, a8[8] = {anchor_tok,anchor_tok,anchor_tok,anchor_tok,anchor_tok,anchor_tok,anchor_tok,anchor_tok};
            uint32_t p8[8] = {start,start,start,start,start,start,start,start};
            dflash2_draft_batch(s8, a8, p8, 8u, 7u);
            double df8_ms = bench_ms([&]() { dflash2_draft_batch(s8, a8, p8, 8u, 7u); }, 3);
            printf("dflash2_draft_batch (c8, B_tot=64, K=7): %.2f ms\n", df8_ms);
        }
        for (uint32_t B : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u, 32u, 48u, 64u}) {
            double ms = bench_ms([&]() { forward_single_slot(slot, toks64, B, start, (B <= 8u), false, (B <= 8u)); }, 3);
            printf("target forward 64L MLX8 B=%2u: %.2f ms (%.2f tok/s if 100%%)\n", B, ms, B * 1000.0 / ms);
        }
        // Prefill B=2048 per-op check
        const auto& L0 = weights_.layers[0];
        const auto& L3 = weights_.layers[3];
        auto run_gpu = [&](auto fn) {
            mm_cmd_begin(ctx_); mm_enc_begin(ctx_); fn(); mm_enc_end(ctx_);
            MMCommitTiming tm{}; mm_cmd_submit_and_wait(ctx_, &tm);
            return (tm.gpu_end_ns - tm.gpu_start_ns) / 1e6;
        };
        constexpr uint32_t PB = 2048u;
        double p_in = run_gpu([&]() { enc_mlx8_linear(s_norm_.gpu_addr, L0.gdn.in_proj_all, 0, s_proj_.gpu_addr, PB, 1u); });
        double p_out = run_gpu([&]() { enc_mlx8_linear(s_attn_out_.gpu_addr, L0.gdn.out_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, PB, 3u); });
        GdnParams gp{PB, PB, 0u, 0u, 0u, 0u, num_slots_, Qwen38Config::GDN_CONV_DIM, Qwen38Config::GDN_IN_ALL_DIM, gdn_conv_stride_, gdn_ssm_stride_, Qwen38Config::RMS_EPS};
        double p_gdn_conv = run_gpu([&]() {
            uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));
            mm_enc_set_pipeline(ctx_, p_gdn_conv_pf_);
            mm_argtable_set_addr(at_,0,s_proj_.gpu_addr); mm_argtable_set_addr(at_,1,gdn_conv_[0].gpu_addr);
            mm_argtable_set_addr(at_,2,s_gdn_conv_tmp_.gpu_addr); mm_argtable_set_addr(at_,3,L0.gdn.conv_w.gpu_addr);
            mm_argtable_set_addr(at_,4,s_gdn_q_.gpu_addr); mm_argtable_set_addr(at_,5,s_gdn_k_.gpu_addr);
            mm_argtable_set_addr(at_,6,s_gdn_v_.gpu_addr); mm_argtable_set_addr(at_,7,gpa);
            mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,80u,(PB+31u)>>5,1,128,1,1);
        });
        double p_gdn_rec = run_gpu([&]() {
            uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));
            mm_enc_set_pipeline(ctx_, p_gdn_rec_4dv_);
            mm_argtable_set_addr(at_,0,s_gdn_q_.gpu_addr); mm_argtable_set_addr(at_,1,s_gdn_k_.gpu_addr);
            mm_argtable_set_addr(at_,2,s_gdn_v_.gpu_addr); mm_argtable_set_addr(at_,3,s_gdn_gb_.gpu_addr);
            mm_argtable_set_addr(at_,4,gdn_ssm_[0].gpu_addr); mm_argtable_set_addr(at_,5,gdn_ssm_[0].gpu_addr);
            mm_argtable_set_addr(at_,6,s_slot_ids_.gpu_addr); mm_argtable_set_addr(at_,7,s_gdn_y_.gpu_addr);
            mm_argtable_set_addr(at_,8,gpa); mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,48u,8u,1,128,1,1);
        });
        double p_fa_qkv = run_gpu([&]() { enc_mlx8_linear(s_norm_.gpu_addr, L3.fa.qkv_proj, 0, s_proj_.gpu_addr, PB, 1u); });
        double p_fa_sdpa = run_gpu([&]() {
            FaAttnParams ap{};
            ap.B = PB; ap.start_pos = 0u; ap.slot = 0u;
            ap.q_heads = Qwen38Config::FA_Q_HEADS; ap.kv_heads = Qwen38Config::FA_KV_HEADS;
            ap.kv_pool_tokens = kv_pool_tokens_; ap.kv_base = slot_kv_base_[0]; ap.scale = 0.0625f;
            mm_enc_set_pipeline(ctx_, p_fa_prefill_);
            mm_argtable_set_addr(at_,0,s_fa_q_.gpu_addr); mm_argtable_set_addr(at_,1,s_fa_gate_.gpu_addr);
            mm_argtable_set_addr(at_,2,fa_k_cache_[0].gpu_addr); mm_argtable_set_addr(at_,3,fa_v_cache_[0].gpu_addr);
            mm_argtable_set_addr(at_,4,s_attn_out_.gpu_addr); mm_argtable_set_addr(at_,5,mm_push_constants(ctx_,&ap,sizeof(ap)));
            mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,24u,PB>>5,1,128,1,1);
        });
        double p_mg = run_gpu([&]() { enc_mlx8_linear(s_norm_.gpu_addr, L0.gate_proj, 0, s_mlp_g_.gpu_addr, PB, 1u); });
        double p_md = run_gpu([&]() { enc_mlx8_linear(s_mlp_g_.gpu_addr, L0.down_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, PB, 3u); });
        double p_df_ing = dflash_enabled() ? run_gpu([&]() { encode_dflash_ingest(0, 0u, PB, 0u); }) : 0.0;
        printf("PREFILL B=2048 BREAKDOWN:\n");
        printf("  GDN(x48): in=%.2f(%.0f) conv=%.2f(%.0f) rec=%.2f(%.0f) out=%.2f(%.0f)\n",
               p_in, p_in*48, p_gdn_conv, p_gdn_conv*48, p_gdn_rec, p_gdn_rec*48, p_out, p_out*48);
        printf("  FA (x16): qkv=%.2f(%.0f) sdpa=%.2f(%.0f) | MLP(x64): gu=%.2f(%.0f) dn=%.2f(%.0f) | df_ing=%.0f\n",
               p_fa_qkv, p_fa_qkv*16, p_fa_sdpa, p_fa_sdpa*16, p_mg*2, p_mg*128, p_md, p_md*64, p_df_ing);
        double tot_est = (p_in+p_gdn_conv+p_gdn_rec+p_out)*48 + (p_fa_qkv+p_fa_sdpa+p_out)*16 + (p_mg*2+p_md)*64 + p_df_ing;
        printf("  ESTIMATED 2048-tok chunk = %.0f ms (%.1f tok/s)\n", tot_est, 2048000.0 / tot_est);
        double p_mg_dir = run_gpu([&]() {
            Mlx8Params mp{PB, Qwen38Config::INTER, Qwen38Config::H, 1u};
            mm_enc_set_pipeline(ctx_, p_mlx8_nax_prefill_);
            mm_argtable_set_addr(at_,0,s_norm_.gpu_addr); mm_argtable_set_addr(at_,1,L0.gate_proj.w.gpu_addr);
            mm_argtable_set_addr(at_,2,L0.gate_proj.s.gpu_addr); mm_argtable_set_addr(at_,3,L0.gate_proj.b.gpu_addr);
            mm_argtable_set_addr(at_,4,s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_,5,s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_,6,mm_push_constants(ctx_,&mp,sizeof(mp)));
            mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (mp.N+127u)>>7, (PB+127u)>>7, 1, 256, 1, 1);
        });
        double b32_64 = run_gpu([&]() {
            Mlx8Params mp{32u, Qwen38Config::INTER, Qwen38Config::H, 1u};
            mm_enc_set_pipeline(ctx_, p_mlx8_nax_m32_);
            mm_argtable_set_addr(at_,0,s_norm_.gpu_addr); mm_argtable_set_addr(at_,1,L0.gate_proj.w.gpu_addr);
            mm_argtable_set_addr(at_,2,L0.gate_proj.s.gpu_addr); mm_argtable_set_addr(at_,3,L0.gate_proj.b.gpu_addr);
            mm_argtable_set_addr(at_,4,s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_,5,s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_,6,mm_push_constants(ctx_,&mp,sizeof(mp)));
            mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (mp.N+63u)>>6, 1, 1, 128, 1, 1);
        });
        double b32_128 = run_gpu([&]() {
            Mlx8Params mp{32u, Qwen38Config::INTER, Qwen38Config::H, 1u};
            mm_enc_set_pipeline(ctx_, p_mlx8_nax_m32_n128_);
            mm_argtable_set_addr(at_,0,s_norm_.gpu_addr); mm_argtable_set_addr(at_,1,L0.gate_proj.w.gpu_addr);
            mm_argtable_set_addr(at_,2,L0.gate_proj.s.gpu_addr); mm_argtable_set_addr(at_,3,L0.gate_proj.b.gpu_addr);
            mm_argtable_set_addr(at_,4,s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_,5,s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_,6,mm_push_constants(ctx_,&mp,sizeof(mp)));
            mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (mp.N+63u)>>6, 1, 1, 256, 1, 1);
        });
        double d8_in = run_gpu([&]() { enc_mlx8_linear(s_norm_.gpu_addr, L0.gdn.in_proj_all, 0, s_proj_.gpu_addr, 8u, 1u); });
        double d8_gu = run_gpu([&]() {
            enc_x_hsum(s_norm_.gpu_addr, 8u, Qwen38Config::H); mm_enc_barrier(ctx_);
            Mlx8Params mp{8u, Qwen38Config::INTER, Qwen38Config::H, 1u};
            mm_enc_set_pipeline(ctx_, p_mlx8_gu_mb_);
            mm_argtable_set_addr(at_,0,s_norm_.gpu_addr); mm_argtable_set_addr(at_,1,s_x_hsum_.gpu_addr);
            mm_argtable_set_addr(at_,2,L0.gate_proj.w.gpu_addr); mm_argtable_set_addr(at_,3,L0.gate_proj.s.gpu_addr); mm_argtable_set_addr(at_,4,L0.gate_proj.b.gpu_addr);
            mm_argtable_set_addr(at_,5,L0.up_proj.w.gpu_addr); mm_argtable_set_addr(at_,6,L0.up_proj.s.gpu_addr); mm_argtable_set_addr(at_,7,L0.up_proj.b.gpu_addr);
            mm_argtable_set_addr(at_,8,s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_,9,mm_push_constants(ctx_,&mp,sizeof(mp)));
            mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (mp.N+3u)>>2, 1, 1, 128, 1, 1);
        });
        double d8_sep = run_gpu([&]() {
            enc_x_hsum(s_norm_.gpu_addr, 8u, Qwen38Config::H); mm_enc_barrier(ctx_);
            enc_mlx8_linear_nohsum(s_norm_.gpu_addr, L0.gate_proj, 0, s_mlp_g_.gpu_addr, 8u, 1u);
            enc_mlx8_linear_nohsum(s_norm_.gpu_addr, L0.up_proj,   0, s_mlp_u_.gpu_addr, 8u, 1u);
        });
        double d8_dn = run_gpu([&]() { enc_mlx8_linear(s_mlp_g_.gpu_addr, L0.down_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, 8u, 3u); });
        double d8_dn_nax = run_gpu([&]() {
            Mlx8Params mp{8u, Qwen38Config::H, Qwen38Config::INTER, 3u};
            mm_enc_set_pipeline(ctx_, p_mlx8_mb_2r_);
            mm_argtable_set_addr(at_,0,s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_,1,L0.down_proj.w.gpu_addr);
            mm_argtable_set_addr(at_,2,L0.down_proj.s.gpu_addr); mm_argtable_set_addr(at_,3,L0.down_proj.b.gpu_addr);
            mm_argtable_set_addr(at_,4,s_hidden_.gpu_addr); mm_argtable_set_addr(at_,5,s_hidden_.gpu_addr);
            mm_argtable_set_addr(at_,6,mm_push_constants(ctx_,&mp,sizeof(mp)));
            mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (mp.N+63u)>>6, 1, 1, 128, 1, 1);
        });
        double d8_g_nax = run_gpu([&]() {
            Mlx8Params mp{8u, Qwen38Config::INTER, Qwen38Config::H, 1u};
            mm_enc_set_pipeline(ctx_, p_mlx8_mb_2r_);
            mm_argtable_set_addr(at_,0,s_norm_.gpu_addr); mm_argtable_set_addr(at_,1,L0.gate_proj.w.gpu_addr);
            mm_argtable_set_addr(at_,2,L0.gate_proj.s.gpu_addr); mm_argtable_set_addr(at_,3,L0.gate_proj.b.gpu_addr);
            mm_argtable_set_addr(at_,4,s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_,5,s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_,6,mm_push_constants(ctx_,&mp,sizeof(mp)));
            mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (mp.N+63u)>>6, 1, 1, 128, 1, 1);
        });
        printf("DECODE B=8: in=%.3f gu_sep=%.3f(nax_g=%.3f) down=%.3f(nax_dn=%.3f)\n",
               d8_in, d8_sep, d8_g_nax, d8_dn, d8_dn_nax);
        printf("B=32 gate_proj: m32_n64=%.3f ms vs m32_n128=%.3f ms\n", b32_64, b32_128);
        printf("PREFILL B=2048: gdn_in=%.2f(x48=%.0f) mlp_g_deq=%.2f(x128=%.0f) mlp_g_direct=%.2f(x128=%.0f) mlp_d=%.2f(x64=%.0f)\n",
               p_in, p_in*48, p_mg, p_mg*128, p_mg_dir, p_mg_dir*128, p_md, p_md*64);

        // Prompt #4 Wave 1 Shootout: WY NAX GDN + Zero-smA BF16 vs 230-TOPS INT8 MLX8 Prefill NAX + Parity!
        printf("=== PROMPT 4 WAVE 1 PREFILL SHOOTOUT (PB=%u) ===\n", PB);
        {
            auto bf2f = [](uint16_t u) { uint32_t x = (uint32_t)u << 16; float f; std::memcpy(&f, &x, 4); return f; };
            // 1. WY NAX GDN vs 4dv GDN parity & timing (on PB=2048, after computing exact gb!)
            run_gpu([&]() {
                uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));
                mm_enc_set_pipeline(ctx_, p_gdn_gb_);
                mm_argtable_set_addr(at_,0,s_proj_.gpu_addr); mm_argtable_set_addr(at_,1,L0.gdn.A_log.gpu_addr);
                mm_argtable_set_addr(at_,2,L0.gdn.dt_bias.gpu_addr); mm_argtable_set_addr(at_,3,s_gdn_gb_.gpu_addr);
                mm_argtable_set_addr(at_,4,gpa); mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,(PB>=64u)?((PB+7u)>>3):PB,1,1,64,1,1);
            });
            std::memset(gdn_ssm_[0].cpu_ptr, 0, (size_t)gdn_ssm_stride_ * 4);
            double t_rec_4dv = run_gpu([&]() {
                uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));
                mm_enc_set_pipeline(ctx_, p_gdn_rec_4dv_);
                mm_argtable_set_addr(at_,0,s_gdn_q_.gpu_addr); mm_argtable_set_addr(at_,1,s_gdn_k_.gpu_addr);
                mm_argtable_set_addr(at_,2,s_gdn_v_.gpu_addr); mm_argtable_set_addr(at_,3,s_gdn_gb_.gpu_addr);
                mm_argtable_set_addr(at_,4,gdn_ssm_[0].gpu_addr); mm_argtable_set_addr(at_,5,gdn_ssm_[0].gpu_addr);
                mm_argtable_set_addr(at_,6,s_slot_ids_.gpu_addr); mm_argtable_set_addr(at_,7,s_gdn_y_.gpu_addr);
                mm_argtable_set_addr(at_,8,gpa); mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,48u,8u,1,128,1,1);
            });
            std::vector<uint16_t> y_ref(PB * 6144u);
            std::memcpy(y_ref.data(), s_gdn_y_.cpu_ptr, y_ref.size() * 2);
            std::memset(gdn_ssm_[0].cpu_ptr, 0, (size_t)gdn_ssm_stride_ * 4);
            double t_rec_wy = run_gpu([&]() {
                enc_gdn_wy_prefill(0u, 0u, PB, s_gdn_q_.gpu_addr, s_gdn_k_.gpu_addr, s_gdn_v_.gpu_addr, L0.gdn);
            });
            float wy_md = 0.0f;
            const uint16_t* y_got = static_cast<const uint16_t*>(s_gdn_y_.cpu_ptr);
            for (size_t i = 0; i < y_ref.size(); ++i) wy_md = std::max(wy_md, std::fabs(bf2f(y_ref[i]) - bf2f(y_got[i])));
            printf("  GDN rec PB=2048: 4dv=%.3f ms (x48=%.1fms) vs WY_NAX=%.3f ms (x48=%.1fms) | max_abs_diff=%.6f\n",
                   t_rec_4dv, t_rec_4dv * 48.0, t_rec_wy, t_rec_wy * 48.0, wy_md);

            // 2. MLX8 Prefill GEMMs shootout on gate_proj [17408, 5120] & down_proj [5120, 17408]
            auto race_pf = [&](const char* nm, const Mlx8Linear& W, uint64_t xaddr, uint64_t yaddr) {
                auto run_avg = [&](auto fn) { fn(); double s = 0; for (int it = 0; it < 3; ++it) s += run_gpu(fn); return s / 3.0; };
                double t_deq = run_avg([&]() {
                    DequantMlx8Params dp{W.N, W.K}; uint32_t tg = W.N * (W.K >> 6);
                    mm_enc_set_pipeline(ctx_, p_deq_mlx8_);
                    mm_argtable_set_addr(at_,0,W.w.gpu_addr); mm_argtable_set_addr(at_,1,W.s.gpu_addr);
                    mm_argtable_set_addr(at_,2,W.b.gpu_addr); mm_argtable_set_addr(at_,3,s_w_deq_.gpu_addr);
                    mm_argtable_set_addr(at_,4,mm_push_constants(ctx_,&dp,sizeof(dp)));
                    mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,(tg+63u)>>6,1,1,256,1,1);
                    mm_enc_barrier(ctx_);
                    enc_bf16_linear(xaddr, s_w_deq_.gpu_addr, 0, yaddr, PB, W.N, W.K, 1u);
                });
                std::vector<uint16_t> ref_c((size_t)PB * W.N);
                std::memcpy(ref_c.data(), (yaddr == s_mlp_g_.gpu_addr) ? s_mlp_g_.cpu_ptr : s_hidden_.cpu_ptr, ref_c.size() * 2);
                auto get_diff = [&]() {
                    const uint16_t* got = static_cast<const uint16_t*>((yaddr == s_mlp_g_.gpu_addr) ? s_mlp_g_.cpu_ptr : s_hidden_.cpu_ptr);
                    float md = 0.0f; double mse = 0.0;
                    for (size_t i = 0; i < ref_c.size(); i += 17) {
                        float d = std::fabs(bf2f(ref_c[i]) - bf2f(got[i]));
                        md = std::max(md, d); mse += (double)d * d;
                    }
                    return std::pair<float,float>{md, (float)std::sqrt(mse / (ref_c.size() / 17.0))};
                };
                double t_64db = run_avg([&]() {
                    Mlx8Params mp{PB, W.N, W.K, 1u};
                    mm_enc_set_pipeline(ctx_, p_mlx8_64x64_db_);
                    mm_argtable_set_addr(at_,0,xaddr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                    mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                    mm_argtable_set_addr(at_,4,yaddr); mm_argtable_set_addr(at_,5,yaddr);
                    mm_argtable_set_addr(at_,6,mm_push_constants(ctx_,&mp,sizeof(mp)));
                    mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,(W.N+63u)>>6,(PB+63u)>>6,1,128,1,1);
                });
                auto d_64db = get_diff();
                double t_128sb = run_avg([&]() {
                    Mlx8Params mp{PB, W.N, W.K, 1u};
                    mm_enc_set_pipeline(ctx_, p_mlx8_128x64_sb_);
                    mm_argtable_set_addr(at_,0,xaddr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                    mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                    mm_argtable_set_addr(at_,4,yaddr); mm_argtable_set_addr(at_,5,yaddr);
                    mm_argtable_set_addr(at_,6,mm_push_constants(ctx_,&mp,sizeof(mp)));
                    mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,(W.N+63u)>>6,(PB+127u)>>7,1,128,1,1);
                });
                auto d_128sb = get_diff();
                double t_i8_64 = run_avg([&]() {
                    enc_quant_int8(xaddr, PB, W.K);
                    mm_enc_barrier(ctx_);
                    enc_mlx8_int8_linear_prequant(W, 0, yaddr, PB, 1u, false);
                });
                auto d_i8_64 = get_diff();
                double t_i8_128 = run_avg([&]() {
                    enc_quant_int8(xaddr, PB, W.K);
                    mm_enc_barrier(ctx_);
                    enc_mlx8_int8_linear_prequant(W, 0, yaddr, PB, 1u, true);
                });
                auto d_i8_128 = get_diff();
                double gflops = 2.0 * (double)PB * (double)W.N * (double)W.K / 1e9;
                printf("  %-10s PB=2048: deq=%.2fms(%.0fT) | 64db=%.2fms(%.0fT,md=%.4f) | 128sb=%.2fms(%.0fT,md=%.4f) | i8_64=%.2fms(%.0fT,md=%.4f,rms=%.5f) | i8_128=%.2fms(%.0fT,md=%.4f)\n",
                       nm, t_deq, gflops/t_deq, t_64db, gflops/t_64db, d_64db.first,
                       t_128sb, gflops/t_128sb, d_128sb.first,
                       t_i8_64, gflops/t_i8_64, d_i8_64.first, d_i8_64.second,
                       t_i8_128, gflops/t_i8_128, d_i8_128.first);
            };
            race_pf("gate_proj", L0.gate_proj, s_norm_.gpu_addr, s_mlp_g_.gpu_addr);
            race_pf("down_proj", L0.down_proj, s_mlp_g_.gpu_addr, s_hidden_.gpu_addr);
        }

        // Move 37 R3 MLX8 Kernel Shootout: gemv vs old_nax64 vs bn32_bk128 vs bn16_bk128 vs bn32_sk(2,4)!
        printf("=== MOVE 37 R3 MLX8 KERNEL SHOOTOUT (M=8, 16, 32) ===\n");
        auto race_shape = [&](const char* name, const Mlx8Linear& W, uint64_t xaddr, uint64_t yaddr, uint32_t M) {
            auto run_avg = [&](auto fn) {
                fn(); // warmup
                double s = 0; for (int it = 0; it < 5; ++it) s += run_gpu(fn);
                return s / 5.0;
            };
            MMPipeline* p_old  = (M <= 8u) ? p_mlx8_mb_2r_ : ((M <= 16u) ? p_mlx8_nax_m16_ : p_mlx8_nax_m32_);
            MMPipeline* p_bn32 = (M <= 8u) ? p_mlx8_bn32_m8_ : ((M <= 16u) ? p_mlx8_bn32_m16_ : p_mlx8_bn32_m32_);
            MMPipeline* p_bn16 = (M <= 8u) ? p_mlx8_bn16_m8_ : ((M <= 16u) ? p_mlx8_bn16_m16_ : p_mlx8_bn16_m32_);
            MMPipeline* p_sk   = (M <= 8u) ? p_mlx8_bn32_sk_m8_ : ((M <= 16u) ? p_mlx8_bn32_sk_m16_ : p_mlx8_bn32_sk_m32_);
            uint32_t mt = (M <= 8u) ? 1u : ((M <= 16u) ? ((M+15u)>>4) : ((M+31u)>>5));
            double t_old = run_avg([&]() {
                Mlx8Params mp{M, W.N, W.K, 1u};
                mm_enc_set_pipeline(ctx_, p_old);
                mm_argtable_set_addr(at_,0,xaddr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                mm_argtable_set_addr(at_,4,yaddr); mm_argtable_set_addr(at_,5,yaddr);
                mm_argtable_set_addr(at_,6,mm_push_constants(ctx_,&mp,sizeof(mp)));
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+63u)>>6, mt, 1, 128, 1, 1);
            });
            double t_32 = run_avg([&]() {
                Mlx8Params mp{M, W.N, W.K, 1u};
                mm_enc_set_pipeline(ctx_, p_bn32);
                mm_argtable_set_addr(at_,0,xaddr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                mm_argtable_set_addr(at_,4,yaddr); mm_argtable_set_addr(at_,5,yaddr);
                mm_argtable_set_addr(at_,6,mm_push_constants(ctx_,&mp,sizeof(mp)));
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+31u)>>5, mt, 1, 128, 1, 1);
            });
            double t_16 = run_avg([&]() {
                Mlx8Params mp{M, W.N, W.K, 1u};
                mm_enc_set_pipeline(ctx_, p_bn16);
                mm_argtable_set_addr(at_,0,xaddr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                mm_argtable_set_addr(at_,4,yaddr); mm_argtable_set_addr(at_,5,yaddr);
                mm_argtable_set_addr(at_,6,mm_push_constants(ctx_,&mp,sizeof(mp)));
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+15u)>>4, mt, 1, 128, 1, 1);
            });
            double t_sk2 = (W.N <= Qwen38Config::INTER) ? run_avg([&]() {
                SplitKParams sp{M, W.N, W.K, 1u, 2u};
                uint64_t spa = mm_push_constants(ctx_,&sp,sizeof(sp));
                mm_enc_set_pipeline(ctx_, p_sk);
                mm_argtable_set_addr(at_,0,xaddr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                mm_argtable_set_addr(at_,4,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,5,spa);
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+31u)>>5, mt, 2u, 128, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_splitk_red_);
                mm_argtable_set_addr(at_,0,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,1,yaddr);
                mm_argtable_set_addr(at_,2,yaddr); mm_argtable_set_addr(at_,3,spa);
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_threads(ctx_, (M*W.N)>>2, 1, 1, 256, 1, 1);
            }) : 0.0;
            double t_sk4 = (W.N <= Qwen38Config::INTER) ? run_avg([&]() {
                SplitKParams sp{M, W.N, W.K, 1u, 4u};
                uint64_t spa = mm_push_constants(ctx_,&sp,sizeof(sp));
                mm_enc_set_pipeline(ctx_, p_sk);
                mm_argtable_set_addr(at_,0,xaddr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                mm_argtable_set_addr(at_,4,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,5,spa);
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+31u)>>5, mt, 4u, 128, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_splitk_red_);
                mm_argtable_set_addr(at_,0,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,1,yaddr);
                mm_argtable_set_addr(at_,2,yaddr); mm_argtable_set_addr(at_,3,spa);
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_threads(ctx_, (M*W.N)>>2, 1, 1, 256, 1, 1);
            }) : 0.0;
            double t_16_sk2 = (W.N <= Qwen38Config::INTER) ? run_avg([&]() {
                SplitKParams sp{M, W.N, W.K, 1u, 2u};
                uint64_t spa = mm_push_constants(ctx_,&sp,sizeof(sp));
                MMPipeline* p16sk = (M <= 8u) ? p_mlx8_bn16_sk_m8_ : ((M <= 16u) ? p_mlx8_bn16_sk_m16_ : p_mlx8_bn16_sk_m32_);
                mm_enc_set_pipeline(ctx_, p16sk);
                mm_argtable_set_addr(at_,0,xaddr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                mm_argtable_set_addr(at_,4,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,5,spa);
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+15u)>>4, mt, 2u, 128, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_splitk_red_);
                mm_argtable_set_addr(at_,0,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,1,yaddr);
                mm_argtable_set_addr(at_,2,yaddr); mm_argtable_set_addr(at_,3,spa);
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_threads(ctx_, (M*W.N)>>2, 1, 1, 256, 1, 1);
            }) : 0.0;
            double t_16_sk4 = (W.N <= Qwen38Config::INTER) ? run_avg([&]() {
                SplitKParams sp{M, W.N, W.K, 1u, 4u};
                uint64_t spa = mm_push_constants(ctx_,&sp,sizeof(sp));
                MMPipeline* p16sk = (M <= 8u) ? p_mlx8_bn16_sk_m8_ : ((M <= 16u) ? p_mlx8_bn16_sk_m16_ : p_mlx8_bn16_sk_m32_);
                mm_enc_set_pipeline(ctx_, p16sk);
                mm_argtable_set_addr(at_,0,xaddr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                mm_argtable_set_addr(at_,4,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,5,spa);
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+15u)>>4, mt, 4u, 128, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_splitk_red_);
                mm_argtable_set_addr(at_,0,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,1,yaddr);
                mm_argtable_set_addr(at_,2,yaddr); mm_argtable_set_addr(at_,3,spa);
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_threads(ctx_, (M*W.N)>>2, 1, 1, 256, 1, 1);
            }) : 0.0;
            double bytes = (double)W.N * W.K * (1.0 + 4.0 / 64.0);
            double best = std::min({t_old, t_32, t_16, t_sk2 > 0 ? t_sk2 : 1e9, t_sk4 > 0 ? t_sk4 : 1e9,
                                    t_16_sk2 > 0 ? t_16_sk2 : 1e9, t_16_sk4 > 0 ? t_16_sk4 : 1e9});
            printf("  %-10s M=%2u: bn32=%.3f bn16=%.3f 32sk4=%.3f 16sk2=%.3f 16sk4=%.3f | best=%.0f GB/s\n",
                   name, M, t_32, t_16, t_sk4, t_16_sk2, t_16_sk4, bytes / (best * 1e6));
        };
        // Exact numerical parity check (M=28) for bn32, bn16, 32sk4, 16sk4 vs old64!
        {
            uint32_t M = 28u;
            const auto& W = L0.down_proj;
            auto run_and_copy = [&](auto fn) {
                run_gpu(fn);
                std::vector<uint16_t> out(M * W.N);
                std::memcpy(out.data(), s_hidden_.cpu_ptr, M * W.N * 2);
                return out;
            };
            auto bf2f = [](uint16_t u) { uint32_t x = (uint32_t)u << 16; float f; std::memcpy(&f, &x, 4); return f; };
            auto ref = run_and_copy([&]() {
                Mlx8Params mp{M, W.N, W.K, 1u};
                mm_enc_set_pipeline(ctx_, p_mlx8_nax_m32_);
                mm_argtable_set_addr(at_,0,s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                mm_argtable_set_addr(at_,4,s_hidden_.gpu_addr); mm_argtable_set_addr(at_,5,s_hidden_.gpu_addr);
                mm_argtable_set_addr(at_,6,mm_push_constants(ctx_,&mp,sizeof(mp)));
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+63u)>>6, 1, 1, 128, 1, 1);
            });
            auto check = [&](const char* nm, auto fn) {
                auto got = run_and_copy(fn);
                float md = 0.0f;
                for (size_t i = 0; i < ref.size(); ++i) md = std::max(md, std::fabs(bf2f(ref[i]) - bf2f(got[i])));
                printf("  PARITY down_proj M=28 %-8s vs old64: max_abs_diff=%.6f\n", nm, md);
            };
            check("bn32", [&]() {
                Mlx8Params mp{M, W.N, W.K, 1u};
                mm_enc_set_pipeline(ctx_, p_mlx8_bn32_m32_);
                mm_argtable_set_addr(at_,0,s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                mm_argtable_set_addr(at_,4,s_hidden_.gpu_addr); mm_argtable_set_addr(at_,5,s_hidden_.gpu_addr);
                mm_argtable_set_addr(at_,6,mm_push_constants(ctx_,&mp,sizeof(mp)));
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+31u)>>5, 1, 1, 128, 1, 1);
            });
            check("bn16", [&]() {
                Mlx8Params mp{M, W.N, W.K, 1u};
                mm_enc_set_pipeline(ctx_, p_mlx8_bn16_m32_);
                mm_argtable_set_addr(at_,0,s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                mm_argtable_set_addr(at_,4,s_hidden_.gpu_addr); mm_argtable_set_addr(at_,5,s_hidden_.gpu_addr);
                mm_argtable_set_addr(at_,6,mm_push_constants(ctx_,&mp,sizeof(mp)));
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+15u)>>4, 1, 1, 128, 1, 1);
            });
            check("32sk4", [&]() {
                SplitKParams sp{M, W.N, W.K, 1u, 4u}; uint64_t spa = mm_push_constants(ctx_,&sp,sizeof(sp));
                mm_enc_set_pipeline(ctx_, p_mlx8_bn32_sk_m32_);
                mm_argtable_set_addr(at_,0,s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                mm_argtable_set_addr(at_,4,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,5,spa);
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+31u)>>5, 1, 4u, 128, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_splitk_red_);
                mm_argtable_set_addr(at_,0,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,1,s_hidden_.gpu_addr);
                mm_argtable_set_addr(at_,2,s_hidden_.gpu_addr); mm_argtable_set_addr(at_,3,spa);
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_threads(ctx_, (M*W.N)>>2, 1, 1, 256, 1, 1);
            });
            check("16sk4", [&]() {
                SplitKParams sp{M, W.N, W.K, 1u, 4u}; uint64_t spa = mm_push_constants(ctx_,&sp,sizeof(sp));
                mm_enc_set_pipeline(ctx_, p_mlx8_bn16_sk_m32_);
                mm_argtable_set_addr(at_,0,s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                mm_argtable_set_addr(at_,4,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,5,spa);
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+15u)>>4, 1, 4u, 128, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_splitk_red_);
                mm_argtable_set_addr(at_,0,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,1,s_hidden_.gpu_addr);
                mm_argtable_set_addr(at_,2,s_hidden_.gpu_addr); mm_argtable_set_addr(at_,3,spa);
                mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_threads(ctx_, (M*W.N)>>2, 1, 1, 256, 1, 1);
            });
        }
        for (uint32_t M : {8u, 16u, 32u}) {
            race_shape("gate_proj", L0.gate_proj, s_norm_.gpu_addr, s_mlp_g_.gpu_addr, M);
            race_shape("down_proj", L0.down_proj, s_mlp_g_.gpu_addr, s_hidden_.gpu_addr, M);
            race_shape("in_proj",   L0.gdn.in_proj_all, s_norm_.gpu_addr, s_proj_.gpu_addr, M);
            race_shape("out_proj",  L0.gdn.out_proj, s_attn_out_.gpu_addr, s_hidden_.gpu_addr, M);
            race_shape("lm_head",   weights_.lm_head, s_norm_.gpu_addr, s_logits_.gpu_addr, M);
        }
        // Move 37 R8 Wave 1 Shootout: BM=64 MLX8, FA 4K/16K bk128_8sg vs gqa30, INT8 NAX sb vs db, Full 2048 chunk!
        printf("=== MOVE 37 R8 WAVE 1 SHOOTOUT ===\n");
        {
            auto run_avg = [&](auto fn) { fn(); double s = 0; for (int it = 0; it < 3; ++it) s += run_gpu(fn); return s / 3.0; };
            auto race64 = [&](const char* nm, const Mlx8Linear& W, uint64_t xaddr, uint64_t yaddr) {
                uint32_t M = 64u;
                double t_32m = run_avg([&]() {
                    Mlx8Params mp{M, W.N, W.K, 1u};
                    mm_enc_set_pipeline(ctx_, p_mlx8_bn32_m64_);
                    mm_argtable_set_addr(at_,0,xaddr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                    mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                    mm_argtable_set_addr(at_,4,yaddr); mm_argtable_set_addr(at_,5,yaddr);
                    mm_argtable_set_addr(at_,6,mm_push_constants(ctx_,&mp,sizeof(mp)));
                    mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+31u)>>5, 1, 1, 128, 1, 1);
                });
                double t_16m = run_avg([&]() {
                    Mlx8Params mp{M, W.N, W.K, 1u};
                    mm_enc_set_pipeline(ctx_, p_mlx8_bn16_m64_);
                    mm_argtable_set_addr(at_,0,xaddr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                    mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                    mm_argtable_set_addr(at_,4,yaddr); mm_argtable_set_addr(at_,5,yaddr);
                    mm_argtable_set_addr(at_,6,mm_push_constants(ctx_,&mp,sizeof(mp)));
                    mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+15u)>>4, 1, 1, 128, 1, 1);
                });
                auto run_sk = [&](MMPipeline* pipe, uint32_t bn, uint32_t sk) {
                    if (W.N > Qwen38Config::INTER) return 0.0;
                    return run_avg([&]() {
                        SplitKParams sp{M, W.N, W.K, 1u, sk}; uint64_t spa = mm_push_constants(ctx_,&sp,sizeof(sp));
                        mm_enc_set_pipeline(ctx_, pipe);
                        mm_argtable_set_addr(at_,0,xaddr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                        mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                        mm_argtable_set_addr(at_,4,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,5,spa);
                        mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+bn-1u)/bn, 1, sk, 128, 1, 1);
                        mm_enc_barrier(ctx_);
                        mm_enc_set_pipeline(ctx_, p_splitk_red_);
                        mm_argtable_set_addr(at_,0,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,1,yaddr);
                        mm_argtable_set_addr(at_,2,yaddr); mm_argtable_set_addr(at_,3,spa);
                        mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_threads(ctx_, (M*W.N)>>2, 1, 1, 256, 1, 1);
                    });
                };
                double t_32sk2 = run_sk(p_mlx8_bn32_sk_m64_, 32u, 2u);
                double t_32sk4 = run_sk(p_mlx8_bn32_sk_m64_, 32u, 4u);
                double t_16sk2 = run_sk(p_mlx8_bn16_sk_m64_, 16u, 2u);
                double t_16sk4 = run_sk(p_mlx8_bn16_sk_m64_, 16u, 4u);
                printf("  M=64 %-10s: 32m=%.3f 16m=%.3f 32sk2=%.3f 32sk4=%.3f 16sk2=%.3f 16sk4=%.3f\n",
                       nm, t_32m, t_16m, t_32sk2, t_32sk4, t_16sk2, t_16sk4);
            };
            race64("gate_proj", L0.gate_proj, s_norm_.gpu_addr, s_mlp_g_.gpu_addr);
            race64("down_proj", L0.down_proj, s_mlp_g_.gpu_addr, s_hidden_.gpu_addr);
            race64("in_proj",   L0.gdn.in_proj_all, s_norm_.gpu_addr, s_proj_.gpu_addr);
            race64("out_proj",  L0.gdn.out_proj, s_attn_out_.gpu_addr, s_hidden_.gpu_addr);
            race64("lm_head",   weights_.lm_head, s_norm_.gpu_addr, s_logits_.gpu_addr);

            // FA 4K & 16K: bk64 vs bk128_8sg vs gqa30_bk64_2b!
            auto bench_fa = [&](uint32_t sp_pos, const char* lbl) {
                FaAttnParams ap{};
                ap.B = PB; ap.start_pos = sp_pos; ap.slot = 0u;
                ap.q_heads = Qwen38Config::FA_Q_HEADS; ap.kv_heads = Qwen38Config::FA_KV_HEADS;
                ap.kv_pool_tokens = kv_pool_tokens_; ap.kv_base = slot_kv_base_[0]; ap.scale = 0.0625f; ap.split_nk = 0u;
                double t_bk64 = run_avg([&]() {
                    mm_enc_set_pipeline(ctx_, p_fa_prefill_);
                    mm_argtable_set_addr(at_,0,s_fa_q_.gpu_addr); mm_argtable_set_addr(at_,1,s_fa_gate_.gpu_addr);
                    mm_argtable_set_addr(at_,2,fa_k_cache_[0].gpu_addr); mm_argtable_set_addr(at_,3,fa_v_cache_[0].gpu_addr);
                    mm_argtable_set_addr(at_,4,s_attn_out_.gpu_addr); mm_argtable_set_addr(at_,5,mm_push_constants(ctx_,&ap,sizeof(ap)));
                    mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,24u,PB>>5,1,128,1,1);
                });
                double t_bk128 = run_avg([&]() {
                    mm_enc_set_pipeline(ctx_, p_fa_prefill_bk128_);
                    mm_argtable_set_addr(at_,0,s_fa_q_.gpu_addr); mm_argtable_set_addr(at_,1,s_fa_gate_.gpu_addr);
                    mm_argtable_set_addr(at_,2,fa_k_cache_[0].gpu_addr); mm_argtable_set_addr(at_,3,fa_v_cache_[0].gpu_addr);
                    mm_argtable_set_addr(at_,4,s_attn_out_.gpu_addr); mm_argtable_set_addr(at_,5,mm_push_constants(ctx_,&ap,sizeof(ap)));
                    mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,24u,PB>>5,1,256,1,1);
                });
                double t_gqa30 = run_avg([&]() {
                    mm_enc_set_pipeline(ctx_, p_fa_prefill_gqa30_);
                    mm_argtable_set_addr(at_,0,s_fa_q_.gpu_addr); mm_argtable_set_addr(at_,1,s_fa_gate_.gpu_addr);
                    mm_argtable_set_addr(at_,2,fa_k_cache_[0].gpu_addr); mm_argtable_set_addr(at_,3,fa_v_cache_[0].gpu_addr);
                    mm_argtable_set_addr(at_,4,s_attn_out_.gpu_addr); mm_argtable_set_addr(at_,5,mm_push_constants(ctx_,&ap,sizeof(ap)));
                    mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,4u,(PB+4u)/5u,1,128,1,1);
                });
                printf("  FA %-4s (B=2048): bk64=%.2f(x16=%.0f) bk128_8sg=%.2f(x16=%.0f) gqa30=%.2f(x16=%.0f)\n",
                       lbl, t_bk64, t_bk64*16, t_bk128, t_bk128*16, t_gqa30, t_gqa30*16);
            };
            bench_fa(2048u, "4K");
            bench_fa(14336u, "16K");

            // Full 2048-tok cold prefill chunk wall time!
            std::vector<int32_t> p2048(2048, 100);
            forward_single_slot(0, p2048.data(), 2048u, 0u, false, false, false);
            auto tc0 = std::chrono::steady_clock::now();
            forward_single_slot(0, p2048.data(), 2048u, 0u, false, false, false);
            double t_2k = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            printf("  FULL_2048_CHUNK = %.1f ms (%.1f tok/s)\n", t_2k, 2048000.0 / t_2k);

            // === MOVE 37 R9 WAVE 2 SHOOTOUT: 32db & 64db across M=8,16,32,64 & SK=4,6,8 + Cross-M Parity ===
            printf("=== MOVE 37 R9 WAVE 2 SHOOTOUT (M=8,16,32,64 SK=4,6,8) ===\n");
            auto run_sk_tg = [&](MMPipeline* pipe, const Mlx8Linear& W, uint64_t xaddr, uint64_t yaddr, uint32_t M, uint32_t bn, uint32_t sk, uint32_t tg_t) {
                if (!pipe || W.N > Qwen38Config::INTER) return 0.0;
                return run_avg([&]() {
                    SplitKParams sp{M, W.N, W.K, 1u, sk}; uint64_t spa = mm_push_constants(ctx_,&sp,sizeof(sp));
                    mm_enc_set_pipeline(ctx_, pipe);
                    mm_argtable_set_addr(at_,0,xaddr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                    mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                    mm_argtable_set_addr(at_,4,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,5,spa);
                    mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+bn-1u)/bn, 1, sk, tg_t, 1, 1);
                    mm_enc_barrier(ctx_);
                    mm_enc_set_pipeline(ctx_, p_splitk_red_);
                    mm_argtable_set_addr(at_,0,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,1,yaddr);
                    mm_argtable_set_addr(at_,2,yaddr); mm_argtable_set_addr(at_,3,spa);
                    mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_threads(ctx_, (M*W.N)>>2, 1, 1, 256, 1, 1);
                });
            };
            for (uint32_t M : {8u, 16u, 32u, 64u}) {
                MMPipeline* p16   = (M<=8)?p_mlx8_bn16_sk_m8_:((M<=16)?p_mlx8_bn16_sk_m16_:((M<=32)?p_mlx8_bn16_sk_m32_:p_mlx8_bn16_sk_m64_));
                MMPipeline* p32db = (M<=8)?p_mlx8_bn32_bk64_db_sk_m8_:((M<=16)?p_mlx8_bn32_bk64_db_sk_m16_:((M<=32)?p_mlx8_bn32_bk64_db_sk_m32_:p_mlx8_bn32_bk64_db_sk_m64_));
                MMPipeline* p64db = (M<=8)?nullptr:((M<=16)?p_mlx8_bn64_bk64_sk_m16_8sg_:((M<=32)?p_mlx8_bn64_bk64_sk_m32_8sg_:p_mlx8_bn64_bk64_sk_m64_8sg_));
                auto rrow = [&](const char* nm, const Mlx8Linear& W, uint64_t xa, uint64_t ya) {
                    double r8_4 = run_sk_tg(p16,   W, xa, ya, M, 16u, 4u, 128u);
                    double r8_6 = run_sk_tg(p16,   W, xa, ya, M, 16u, 6u, 128u);
                    double d3_4 = run_sk_tg(p32db, W, xa, ya, M, 32u, 4u, 128u);
                    double d3_6 = run_sk_tg(p32db, W, xa, ya, M, 32u, 6u, 128u);
                    double d6_4 = run_sk_tg(p64db, W, xa, ya, M, 64u, 4u, 256u);
                    double d6_6 = run_sk_tg(p64db, W, xa, ya, M, 64u, 6u, 256u);
                    double d6_8 = (M==64) ? run_sk_tg(p64db, W, xa, ya, M, 64u, 8u, 256u) : 0.0;
                    printf("  M=%2u %-10s: 16sk4=%.3f 16sk6=%.3f | 32db4=%.3f 32db6=%.3f | 64db4=%.3f 64db6=%.3f 64db8=%.3f\n",
                           M, nm, r8_4, r8_6, d3_4, d3_6, d6_4, d6_6, d6_8);
                };
                rrow("gate_proj", L0.gate_proj, s_norm_.gpu_addr, s_mlp_g_.gpu_addr);
                rrow("down_proj", L0.down_proj, s_mlp_g_.gpu_addr, s_hidden_.gpu_addr);
                rrow("in_proj",   L0.gdn.in_proj_all, s_norm_.gpu_addr, s_proj_.gpu_addr);
                rrow("out_proj",  L0.gdn.out_proj, s_attn_out_.gpu_addr, s_hidden_.gpu_addr);
            }
            // Bit-exact cross-M parity check: 32db(M=8,SK=4) vs 32db(M=32,SK=4) vs 64db(M=64,SK=4) on row 0..7!
            {
                const auto& W = L0.down_proj;
                auto bf2f = [](uint16_t u) { uint32_t x = (uint32_t)u << 16; float f; std::memcpy(&f, &x, 4); return f; };
                auto run_row8 = [&](MMPipeline* pipe, uint32_t M, uint32_t bn, uint32_t sk, uint32_t tg_t) {
                    run_gpu([&]() {
                        SplitKParams sp{M, W.N, W.K, 1u, sk}; uint64_t spa = mm_push_constants(ctx_,&sp,sizeof(sp));
                        mm_enc_set_pipeline(ctx_, pipe);
                        mm_argtable_set_addr(at_,0,s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_,1,W.w.gpu_addr);
                        mm_argtable_set_addr(at_,2,W.s.gpu_addr); mm_argtable_set_addr(at_,3,W.b.gpu_addr);
                        mm_argtable_set_addr(at_,4,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,5,spa);
                        mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_, (W.N+bn-1u)/bn, 1, sk, tg_t, 1, 1);
                        mm_enc_barrier(ctx_);
                        mm_enc_set_pipeline(ctx_, p_splitk_red_);
                        mm_argtable_set_addr(at_,0,s_splitk_.gpu_addr); mm_argtable_set_addr(at_,1,s_hidden_.gpu_addr);
                        mm_argtable_set_addr(at_,2,s_hidden_.gpu_addr); mm_argtable_set_addr(at_,3,spa);
                        mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_threads(ctx_, (M*W.N)>>2, 1, 1, 256, 1, 1);
                    });
                    std::vector<uint16_t> out(8u * W.N);
                    std::memcpy(out.data(), s_hidden_.cpu_ptr, out.size() * 2);
                    return out;
                };
                auto ref = run_row8(p_mlx8_bn32_bk64_db_sk_m8_, 8u, 32u, 4u, 128u);
                auto m32 = run_row8(p_mlx8_bn32_bk64_db_sk_m32_, 32u, 32u, 4u, 128u);
                auto m64 = run_row8(p_mlx8_bn64_bk64_sk_m64_8sg_, 64u, 64u, 4u, 256u);
                float d32 = 0.0f, d64 = 0.0f;
                for (size_t i = 0; i < ref.size(); ++i) {
                    d32 = std::max(d32, std::fabs(bf2f(ref[i]) - bf2f(m32[i])));
                    d64 = std::max(d64, std::fabs(bf2f(ref[i]) - bf2f(m64[i])));
                }
                printf("  CROSS-M PARITY down_proj (SK=4): 32db_M32_vs_M8=%.6f | 64db_M64_vs_M8=%.6f\n", d32, d64);
            }
        }
    }

private:
    void build_layer_maps() {
        uint32_t gi = 0, fi = 0;
        for (int l = 0; l < (int)Qwen38Config::NUM_LAYERS; ++l) {
            if (!Qwen38Config::is_full_attn(l)) gdn_id_[l] = gi++;
            else fa_id_[l] = fi++;
        }
    }

    void alloc_runtime_buffers() {
        constexpr uint32_t H = Qwen38Config::H;
        constexpr uint32_t I = Qwen38Config::INTER;
        constexpr uint32_t V = Qwen38Config::VOCAB_SIZE;
        constexpr uint32_t MAX_B = PREFILL_CHUNK;

        // Elastic head-major FA KV pool: [4, kv_pool_tokens_, 256] BF16 per K/V layer!
        size_t fa_layer_bytes = (size_t)Qwen38Config::FA_KV_HEADS * (size_t)kv_pool_tokens_ * (size_t)Qwen38Config::FA_HEAD_DIM * 2ull;
        for (uint32_t v = 0; v < Qwen38Config::NUM_FA_LAYERS; ++v) {
            fa_k_cache_[v] = kv_arena_->alloc(fa_layer_bytes);
            fa_v_cache_[v] = kv_arena_->alloc(fa_layer_bytes);
        }

        gdn_conv_stride_ = 3u * Qwen38Config::GDN_CONV_DIM;
        gdn_ssm_stride_  = Qwen38Config::GDN_V_HEADS * Qwen38Config::GDN_HEAD_DIM * Qwen38Config::GDN_HEAD_DIM;
        auto& gdn_arena = is_ultra_ ? *s_arena_ : *kv_arena_;
        for (uint32_t v = 0; v < Qwen38Config::NUM_GDN_LAYERS; ++v) {
            gdn_conv_[v]   = gdn_arena.alloc((size_t)(2u * num_slots_) * gdn_conv_stride_ * 2);
            gdn_ssm_[v]    = gdn_arena.alloc((size_t)(2u * num_slots_) * gdn_ssm_stride_ * 4);
            ver_conv_x_[v] = s_arena_->alloc((size_t)MAX_VERIFY_B * Qwen38Config::GDN_CONV_DIM * 2);
            ver_q_[v]      = s_arena_->alloc((size_t)MAX_VERIFY_B * Qwen38Config::GDN_Q_DIM * 2);
            ver_k_[v]      = s_arena_->alloc((size_t)MAX_VERIFY_B * Qwen38Config::GDN_K_DIM * 2);
            ver_v_[v]      = s_arena_->alloc((size_t)MAX_VERIFY_B * Qwen38Config::GDN_V_DIM * 2);
            ver_gb_[v]     = s_arena_->alloc((size_t)MAX_VERIFY_B * Qwen38Config::GDN_V_HEADS * 8);
        }

        // Scratch for on-the-fly MLX8->BF16 prefill dequant (2x 178 MB for parallel gate+up!) + X half-group sums + Split-K + conv tmp
        s_w_deq_        = s_arena_->alloc((size_t)I * H * 2);
        s_w_deq2_       = s_arena_->alloc((size_t)I * H * 2);
        s_x_hsum_       = s_arena_->alloc((size_t)MAX_VERIFY_B * (I >> 5) * sizeof(float));
        s_splitk_       = s_arena_->alloc((size_t)8u * MAX_VERIFY_B * I * sizeof(float));
        s_splitk2_      = s_arena_->alloc((size_t)8u * MAX_VERIFY_B * I * sizeof(float));
        s_gdn_conv_tmp_ = s_arena_->alloc((size_t)gdn_conv_stride_ * 2);
        for (uint32_t v = 0; v < Qwen38Config::NUM_FA_LAYERS; ++v) {
            s_tree_k_[v] = s_arena_->alloc((size_t)4u * Qwen38Config::FA_KV_HEADS * 8u * Qwen38Config::FA_HEAD_DIM * 2);
            s_tree_v_[v] = s_arena_->alloc((size_t)4u * Qwen38Config::FA_KV_HEADS * 8u * Qwen38Config::FA_HEAD_DIM * 2);
        }

        s_tok_ids_  = s_arena_->alloc(MAX_B * sizeof(int32_t));
        s_slot_ids_ = s_arena_->alloc(MAX_B * sizeof(int32_t));
        s_pos_ids_  = s_arena_->alloc(MAX_B * sizeof(uint32_t));
        s_pos_3d_   = s_arena_->alloc((size_t)MAX_B * 3u * sizeof(int32_t));
        s_hidden_   = s_arena_->alloc((size_t)MAX_B * H * 2);
        s_norm_     = s_arena_->alloc((size_t)MAX_B * H * 2);
        s_proj_     = s_arena_->alloc((size_t)MAX_B * Qwen38Config::GDN_IN_ALL_DIM * 2);
        s_gdn_q_    = s_arena_->alloc((size_t)MAX_B * Qwen38Config::GDN_Q_DIM * 2);
        s_gdn_k_    = s_arena_->alloc((size_t)MAX_B * Qwen38Config::GDN_K_DIM * 2);
        s_gdn_v_    = s_arena_->alloc((size_t)MAX_B * Qwen38Config::GDN_V_DIM * 2);
        s_gdn_gb_   = s_arena_->alloc((size_t)MAX_B * Qwen38Config::GDN_V_HEADS * 8);
        s_gdn_y_    = s_arena_->alloc((size_t)MAX_B * Qwen38Config::GDN_V_DIM * 2);
        s_attn_out_ = s_arena_->alloc((size_t)MAX_B * Qwen38Config::FA_O_IN_DIM * 2);
        s_fa_q_     = s_arena_->alloc((size_t)MAX_B * Qwen38Config::FA_O_IN_DIM * 2);
        s_fa_gate_  = s_arena_->alloc((size_t)MAX_B * Qwen38Config::FA_O_IN_DIM * 2);
        s_mlp_g_    = s_arena_->alloc((size_t)MAX_B * I * 2);
        s_mlp_u_    = s_arena_->alloc((size_t)MAX_B * I * 2);

        uint32_t chunks = (V + 1023u) / 1024u;
        s_logits_     = s_arena_->alloc((size_t)MAX_VERIFY_B * V * sizeof(float));
        s_part_val_   = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(float));
        s_part_val2_  = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(float));
        s_part_idx_   = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(int32_t));
        s_out_tok_    = s_arena_->alloc(MAX_VERIFY_B * sizeof(int32_t));
        s_out_margin_ = s_arena_->alloc(MAX_VERIFY_B * sizeof(float));

        if (weights_.dflash.loaded) {
            df_kv_stride_ = DF_RING * Qwen38Config::DF_KV_HEADS * Qwen38Config::DF_HEAD_DIM;
            for (uint32_t l = 0; l < Qwen38Config::DF_LAYERS; ++l) {
                df_k_ring_[l] = kv_arena_->alloc((size_t)num_slots_ * df_kv_stride_ * 2);
                df_v_ring_[l] = kv_arena_->alloc((size_t)num_slots_ * df_kv_stride_ * 2);
            }
            for (int k = 0; k < 5; ++k) s_df_cap_h_[k] = s_arena_->alloc((size_t)MAX_B * H * 2);
            s_df_concat_   = s_arena_->alloc((size_t)MAX_B * 5u * H * 2);
            s_df_ctx_proj_ = s_arena_->alloc((size_t)MAX_B * H * 2);
            s_df_ctx_norm_ = s_arena_->alloc((size_t)MAX_B * H * 2);
            s_df_ctx_kv_   = s_arena_->alloc((size_t)MAX_B * Qwen38Config::DF_KV_DIM * 2);

            constexpr uint32_t DF_MAX_B = MAX_SLOTS * Qwen38Config::DF_BLOCK; // 128
            constexpr uint32_t DF_MAX_K = 64u; // B_streams * eff_K <= 64 always (c8: 56, c16: 48)
            s_df_res_          = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
            s_df_norm_         = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
            s_df_cproj_        = s_arena_->alloc((size_t)DF_MAX_B * Qwen38Config::DF_CONV_PROJ * 2);
            s_df_cout_         = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
            s_df_branch_       = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
            s_df_qkv_          = s_arena_->alloc((size_t)DF_MAX_B * (Qwen38Config::DF_Q_DIM + 2u * Qwen38Config::DF_KV_DIM) * 2);
            s_df_q_            = s_arena_->alloc((size_t)DF_MAX_B * Qwen38Config::DF_Q_DIM * 2);
            s_df_q_rot_        = s_arena_->alloc((size_t)DF_MAX_B * Qwen38Config::DF_Q_DIM * 2);
            s_df_k_            = s_arena_->alloc((size_t)DF_MAX_B * Qwen38Config::DF_KV_DIM * 2);
            s_df_k_rot_        = s_arena_->alloc((size_t)DF_MAX_B * Qwen38Config::DF_KV_DIM * 2);
            s_df_v_            = s_arena_->alloc((size_t)DF_MAX_B * Qwen38Config::DF_KV_DIM * 2);
            s_df_aout_         = s_arena_->alloc((size_t)DF_MAX_B * Qwen38Config::DF_Q_DIM * 2);
            s_df_mlp_          = s_arena_->alloc((size_t)DF_MAX_B * Qwen38Config::DF_INTER * 2);
            s_df_pred_h_       = s_arena_->alloc((size_t)DF_MAX_K * H * 2);
            s_df_pos_ids_      = s_arena_->alloc((size_t)DF_MAX_B * sizeof(uint32_t));
            s_df_stream_slots_ = s_arena_->alloc((size_t)MAX_SLOTS * sizeof(int32_t));
            s_df_ctx_ends_     = s_arena_->alloc((size_t)MAX_SLOTS * sizeof(uint32_t));
            s_df_ing_rows_     = s_arena_->alloc((size_t)PREFILL_CHUNK * sizeof(uint32_t));
            s_df_ing_slots_    = s_arena_->alloc((size_t)PREFILL_CHUNK * sizeof(int32_t));
            s_df_ing_pos_      = s_arena_->alloc((size_t)PREFILL_CHUNK * sizeof(uint32_t));
            s_df_logits_       = s_arena_->alloc((size_t)DF_MAX_K * V * sizeof(float));
            s_df_topk_val_     = s_arena_->alloc((size_t)DF_MAX_K * Qwen38Config::DF_SEL_TOPK * sizeof(float));
            s_df_topk_id_      = s_arena_->alloc((size_t)DF_MAX_K * Qwen38Config::DF_SEL_TOPK * sizeof(int32_t));
            s_df_topk_pv_      = s_arena_->alloc((size_t)DF_MAX_K * chunks * 16u * sizeof(float));
            s_df_topk_pi_      = s_arena_->alloc((size_t)DF_MAX_K * chunks * 16u * sizeof(int32_t));
            s_df_sel_h_        = s_arena_->alloc((size_t)DF_MAX_K * Qwen38Config::DF_SEL_RANK * 2);
        }

        // SoloSpec tiny runtime scratch (~3.8 MiB total)
        for (uint32_t v = 0; v < Qwen38Config::NUM_FA_LAYERS; ++v) {
            s_solo_k_[v] = s_arena_->alloc((size_t)Qwen38Config::FA_KV_HEADS * 32u * Qwen38Config::FA_HEAD_DIM * 2);
            s_solo_v_[v] = s_arena_->alloc((size_t)Qwen38Config::FA_KV_HEADS * 32u * Qwen38Config::FA_HEAD_DIM * 2);
        }
        s_solo_lora_tmp_  = s_arena_->alloc((size_t)32u * Qwen38Config::SOLO_LORA_RANK * 2);
        s_solo_topk_pv_   = s_arena_->alloc((size_t)31u * chunks * 20u * sizeof(float));
        s_solo_topk_pi_   = s_arena_->alloc((size_t)31u * chunks * 20u * sizeof(int32_t));
        s_solo_topk_pmax_ = s_arena_->alloc((size_t)31u * chunks * sizeof(float));
        s_solo_topk_psum_ = s_arena_->alloc((size_t)31u * chunks * sizeof(float));
        s_solo_ids_       = s_arena_->alloc((size_t)31u * 20u * sizeof(int32_t));
        s_solo_lp_        = s_arena_->alloc((size_t)31u * 20u * sizeof(float));
        s_solo_none0_     = s_arena_->alloc((size_t)31u * sizeof(float));
        s_lt_norm_        = s_arena_->alloc((size_t)31u * H * 2);
        s_lt_raw_         = s_arena_->alloc((size_t)31u * 512u * sizeof(float));
        s_lt_hp_          = s_arena_->alloc((size_t)31u * 512u * sizeof(float));
        s_lt_mhm_         = s_arena_->alloc((size_t)31u * 544u * sizeof(float));
        s_lt_scores_      = s_arena_->alloc((size_t)31u * 21u * 20u * sizeof(float));
    }

    void init_solospec_gpu() {
        auto t0 = std::chrono::steady_clock::now();
        constexpr uint32_t H = Qwen38Config::H;
        constexpr uint32_t V = Qwen38Config::VOCAB_SIZE;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        // 1. GPU MLX8 -> Q4_0 draft-only weight quantization (~45ms for all 64L!)
        if (weights_.solo.q4_draft) {
            auto q4_mat = [&](const Mlx8Linear& src, const Q4Linear& dst) {
                uint32_t tg32 = src.N * (src.K >> 5);
                QuantQ4Params qp{src.N, src.K, tg32};
                mm_enc_set_pipeline(ctx_, p_quant_q4_);
                mm_argtable_set_addr(at_, 0, src.w.gpu_addr);
                mm_argtable_set_addr(at_, 1, src.s.gpu_addr);
                mm_argtable_set_addr(at_, 2, src.b.gpu_addr);
                mm_argtable_set_addr(at_, 3, dst.w.gpu_addr);
                mm_argtable_set_addr(at_, 4, dst.s.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &qp, sizeof(qp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_threads(ctx_, tg32, 1, 1, 256, 1, 1);
            };
            for (uint32_t l = 0; l < Qwen38Config::NUM_LAYERS; ++l) {
                const auto& L = weights_.layers[l];
                const auto& Q = weights_.solo.q4_layers[l];
                if (!L.is_full) {
                    q4_mat(L.gdn.in_proj_all, Q.in_proj_all);
                    q4_mat(L.gdn.out_proj, Q.out_proj);
                } else {
                    q4_mat(L.fa.qkv_proj, Q.qkv_proj);
                    q4_mat(L.fa.o_proj, Q.o_proj);
                }
                q4_mat(L.gate_proj, Q.gate_proj);
                q4_mat(L.up_proj, Q.up_proj);
                q4_mat(L.down_proj, Q.down_proj);
            }
            if (!weights_.dflash.loaded) {
                q4_mat(weights_.lm_head, weights_.solo.lm_head_q4);
            }
            mm_enc_barrier(ctx_);
        }

        // 2. GPU LiteTree Vocab Projection (_project_vocab: 248320 rows in 2048-row chunks -> ~15ms!)
        const auto& S = weights_.solo;
        for (uint32_t row0 = 0; row0 < V; row0 += 2048u) {
            uint32_t m = std::min(2048u, V - row0);
            SoloVocabParams vp{m, H, 512u, row0};
            uint64_t vpa = mm_push_constants(ctx_, &vp, sizeof(vp));
            mm_enc_set_pipeline(ctx_, p_solo_rms1e5_);
            mm_argtable_set_addr(at_, 0, weights_.embed_tokens.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 2, vpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, m, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            enc_bf16_linear(s_norm_.gpu_addr, S.lt_Wv.gpu_addr, 0, s_mlp_g_.gpu_addr, m, 512u, H, 0u);
            enc_bf16_linear(s_norm_.gpu_addr, S.lt_Wu.gpu_addr, 0, s_mlp_u_.gpu_addr, m, 512u, H, 0u);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_solo_vocab_post_);
            mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 1, S.lt_w.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_mlp_u_.gpu_addr);
            mm_argtable_set_addr(at_, 4, S.lt_unary.gpu_addr);
            mm_argtable_set_addr(at_, 5, S.lt_child.gpu_addr);
            mm_argtable_set_addr(at_, 6, S.lt_parent.gpu_addr);
            mm_argtable_set_addr(at_, 7, vpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, m, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[solospec] GPU init (Q4 draft=%d + LiteTree vocab tables) in %.1f ms\n",
                (int)weights_.solo.q4_draft, ms);
    }

    void enc_rms_norm_i8g32(uint64_t x, uint64_t w, uint32_t B, uint32_t D) {
        uint64_t base = s_w_deq2_.gpu_addr;
        uint64_t xq_addr = base, xs_addr = base + 1048576ull;
        RmsNormParams rp{B, D, Qwen38Config::RMS_EPS};
        mm_enc_set_pipeline(ctx_, p_rms_norm_i8g32_);
        mm_argtable_set_addr(at_, 0, x);
        mm_argtable_set_addr(at_, 1, w);
        mm_argtable_set_addr(at_, 2, xq_addr);
        mm_argtable_set_addr(at_, 3, xs_addr);
        mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &rp, sizeof(rp)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void enc_quant_int8_g32(uint64_t x, uint32_t M, uint32_t K) {
        uint32_t kg = K >> 5;
        uint64_t base = s_w_deq2_.gpu_addr;
        uint64_t xq_addr = base;
        uint64_t xs_addr = base + 1048576ull; // > 32 * 17408 = 557 KB
        QuantInt8Params qp{M, K, kg, 32u};
        mm_enc_set_pipeline(ctx_, p_quant_i8_g32_);
        mm_argtable_set_addr(at_, 0, x);
        mm_argtable_set_addr(at_, 1, xq_addr);
        mm_argtable_set_addr(at_, 2, xs_addr);
        mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &qp, sizeof(qp)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (kg + 31u) >> 5, 32u, 1, 128, 1, 1);
    }

    void enc_q4_int8_linear_prequant(const Q4Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags, bool use_sk) {
        uint64_t base = s_w_deq2_.gpu_addr;
        uint64_t xq_addr = base;
        uint64_t xs_addr = base + 1048576ull;
        if (use_sk && w.N <= Qwen38Config::INTER) {
            uint32_t SK = (w.N <= 6144u) ? 4u : 2u;
            SplitKParams sp{B, w.N, w.K, flags, SK};
            uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
            mm_enc_set_pipeline(ctx_, p_q4_i8_bk64_db_sk_m32_);
            mm_argtable_set_addr(at_, 0, xq_addr);
            mm_argtable_set_addr(at_, 1, xs_addr);
            mm_argtable_set_addr(at_, 2, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 3, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_splitk_.gpu_addr);
            mm_argtable_set_addr(at_, 5, spa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, 1u, SK, 64, 1, 1);
            mm_enc_barrier(ctx_);
            mm_enc_set_pipeline(ctx_, p_splitk_red_);
            mm_argtable_set_addr(at_, 0, s_splitk_.gpu_addr);
            mm_argtable_set_addr(at_, 1, aux ? aux : y);
            mm_argtable_set_addr(at_, 2, y);
            mm_argtable_set_addr(at_, 3, spa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, (B * w.N) >> 2, 1, 1, 256, 1, 1);
        } else {
            Q8GemvParams qp{B, w.N, w.K, flags};
            mm_enc_set_pipeline(ctx_, p_q4_i8_bk64_db_m32_);
            mm_argtable_set_addr(at_, 0, xq_addr);
            mm_argtable_set_addr(at_, 1, xs_addr);
            mm_argtable_set_addr(at_, 2, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 3, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 4, aux ? aux : y);
            mm_argtable_set_addr(at_, 5, y);
            mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &qp, sizeof(qp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, 1u, 1, 64, 1, 1);
        }
    }

    void enc_q4_int8_linear(uint64_t x, const Q4Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        enc_quant_int8_g32(x, B, w.K);
        mm_enc_barrier(ctx_);
        enc_q4_int8_linear_prequant(w, aux, y, B, flags, true);
    }

    void enc_q4_int8_gu_silu(uint64_t x, const Q4Linear& wg, const Q4Linear& wu, uint64_t y, uint32_t B, bool prequant = false) {
        if (!prequant) {
            enc_quant_int8_g32(x, B, wg.K);
            mm_enc_barrier(ctx_);
        }
        uint64_t base = s_w_deq2_.gpu_addr;
        uint64_t xq_addr = base, xs_addr = base + 1048576ull;
        const uint32_t SK = 2u;
        SplitKParams sp{B, wg.N, wg.K, 1u, SK};
        uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
        mm_enc_set_pipeline(ctx_, p_q4_i8_bk64_db_sk_m32_);
        mm_argtable_set_addr(at_, 0, xq_addr); mm_argtable_set_addr(at_, 1, xs_addr);
        mm_argtable_set_addr(at_, 2, wg.w.gpu_addr); mm_argtable_set_addr(at_, 3, wg.s.gpu_addr);
        mm_argtable_set_addr(at_, 4, s_splitk_.gpu_addr); mm_argtable_set_addr(at_, 5, spa);
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (wg.N + 63u) >> 6, 1u, SK, 64, 1, 1);
        mm_argtable_set_addr(at_, 2, wu.w.gpu_addr); mm_argtable_set_addr(at_, 3, wu.s.gpu_addr);
        mm_argtable_set_addr(at_, 4, s_splitk2_.gpu_addr);
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (wu.N + 63u) >> 6, 1u, SK, 64, 1, 1);
        mm_enc_barrier(ctx_);
        mm_enc_set_pipeline(ctx_, p_splitk_gu_silu_);
        mm_argtable_set_addr(at_, 0, s_splitk_.gpu_addr); mm_argtable_set_addr(at_, 1, s_splitk2_.gpu_addr);
        mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, spa);
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_threads(ctx_, (B * wg.N) >> 2, 1, 1, 256, 1, 1);
    }

    void enc_solo_lora_add(int l, uint64_t x, uint64_t h_inout, uint32_t B, uint32_t K_in) {
        constexpr uint32_t R = Qwen38Config::SOLO_LORA_RANK;
        constexpr uint32_t H = Qwen38Config::H;
        const uint32_t SK = 16u; // 4 * 16 = 64 TGs (vs 2 TGs before!)
        SplitKParams sp{B, R, K_in, 1u, SK};
        uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
        mm_enc_set_pipeline(ctx_, p_lora_a_sk_);
        mm_argtable_set_addr(at_, 0, x);
        mm_argtable_set_addr(at_, 1, weights_.solo.lora_A[l].gpu_addr);
        mm_argtable_set_addr(at_, 2, s_splitk2_.gpu_addr);
        mm_argtable_set_addr(at_, 3, spa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, R >> 5, 1u, SK, 128, 1, 1);
        mm_enc_barrier(ctx_);
        mm_enc_set_pipeline(ctx_, p_splitk_red_);
        mm_argtable_set_addr(at_, 0, s_splitk2_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_solo_lora_tmp_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_solo_lora_tmp_.gpu_addr);
        mm_argtable_set_addr(at_, 3, spa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_threads(ctx_, (B * R) >> 2, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
        Mlx8Params lb{B, H, R, 3u};
        mm_enc_set_pipeline(ctx_, p_bf16_m32_solo_);
        mm_argtable_set_addr(at_, 0, s_solo_lora_tmp_.gpu_addr);
        mm_argtable_set_addr(at_, 1, weights_.solo.lora_B[l].gpu_addr);
        mm_argtable_set_addr(at_, 2, h_inout);
        mm_argtable_set_addr(at_, 3, h_inout);
        mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &lb, sizeof(lb)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (H + 63u) >> 6, 1u, 1, 128, 1, 1);
    }

    void encode_solo_layer(int l, bool is_draft, const SoloFaParams& sfa, const SoloGdnParams& sgdn, bool linear_4dv = false) {
        constexpr uint32_t B = Qwen38Config::SOLO_BLOCK; // 32
        constexpr uint32_t H = Qwen38Config::H;
        constexpr uint32_t I = Qwen38Config::INTER;
        const auto& L = weights_.layers[l];
        const auto& Q = weights_.solo.q4_layers[l];
        const bool use_q4 = is_draft && weights_.solo.q4_draft;

        if (use_q4) enc_rms_norm_i8g32(s_hidden_.gpu_addr, L.attn_norm.gpu_addr, B, H);
        else        enc_rms_norm(s_hidden_.gpu_addr, L.attn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
        mm_enc_barrier(ctx_);

        if (!L.is_full) {
            uint32_t vid = gdn_id_[l];
            if (use_q4) enc_q4_int8_linear_prequant(Q.in_proj_all, 0, s_proj_.gpu_addr, B, 1u, true);
            else        enc_mlx8_linear(s_norm_.gpu_addr, L.gdn.in_proj_all, 0, s_proj_.gpu_addr, B, 1u);
            mm_enc_barrier(ctx_);

            uint64_t q_dst  = is_draft ? s_gdn_q_.gpu_addr  : ver_q_[vid].gpu_addr;
            uint64_t k_dst  = is_draft ? s_gdn_k_.gpu_addr  : ver_k_[vid].gpu_addr;
            uint64_t v_dst  = is_draft ? s_gdn_v_.gpu_addr  : ver_v_[vid].gpu_addr;
            uint64_t gb_dst = is_draft ? s_gdn_gb_.gpu_addr : ver_gb_[vid].gpu_addr;
            uint64_t sgpa   = mm_push_constants(ctx_, &sgdn, sizeof(sgdn));

            mm_enc_set_pipeline(ctx_, p_gdn_conv_solo_);
            mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
            mm_argtable_set_addr(at_, 1, gdn_conv_[vid].gpu_addr);
            mm_argtable_set_addr(at_, 2, L.gdn.conv_w.gpu_addr);
            mm_argtable_set_addr(at_, 3, q_dst);
            mm_argtable_set_addr(at_, 4, k_dst);
            mm_argtable_set_addr(at_, 5, v_dst);
            mm_argtable_set_addr(at_, 6, sgpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 80u, B, 1, 128, 1, 1);

            GdnParams gp{B, B, sgdn.slot, 0u, 0u, 0u, num_slots_,
                         Qwen38Config::GDN_CONV_DIM, Qwen38Config::GDN_IN_ALL_DIM, gdn_conv_stride_, gdn_ssm_stride_, Qwen38Config::RMS_EPS};
            uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));
            mm_enc_set_pipeline(ctx_, p_gdn_gb_);
            mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
            mm_argtable_set_addr(at_, 1, L.gdn.A_log.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.gdn.dt_bias.gpu_addr);
            mm_argtable_set_addr(at_, 3, gb_dst);
            mm_argtable_set_addr(at_, 4, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 64, 1, 1);

            if (!is_draft) {
                mm_enc_set_pipeline(ctx_, p_gdn_save_x_);
                mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
                mm_argtable_set_addr(at_, 1, ver_conv_x_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 2, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (Qwen38Config::GDN_CONV_DIM >> 2) / 256u, B, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx_);

            if (is_draft || linear_4dv) {
                mm_enc_set_pipeline(ctx_, p_gdn_rec_solodraft_4dv_);
                mm_argtable_set_addr(at_, 0, q_dst);
                mm_argtable_set_addr(at_, 1, k_dst);
                mm_argtable_set_addr(at_, 2, v_dst);
                mm_argtable_set_addr(at_, 3, gb_dst);
                mm_argtable_set_addr(at_, 4, gdn_ssm_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 5, s_gdn_y_.gpu_addr);
                mm_argtable_set_addr(at_, 6, sgpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 48u, 8u, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_gdn_rec_solo_);
                mm_argtable_set_addr(at_, 0, q_dst);
                mm_argtable_set_addr(at_, 1, k_dst);
                mm_argtable_set_addr(at_, 2, v_dst);
                mm_argtable_set_addr(at_, 3, gb_dst);
                mm_argtable_set_addr(at_, 4, gdn_ssm_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 5, s_gdn_y_.gpu_addr);
                mm_argtable_set_addr(at_, 6, sgpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 48u, 16u, 1, 128, 1, 1);
            }
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_gdn_norm_gate_);
            mm_argtable_set_addr(at_, 0, s_gdn_y_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_proj_.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.gdn.norm_w.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
            mm_argtable_set_addr(at_, 4, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 12u, B, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            if (use_q4) {
                // Overlap quant_i8 + lora_A_sk, then overlap Q4 out_proj_sk + lora_A_reduce -> saves 2 barriers/layer!
                enc_quant_int8_g32(s_attn_out_.gpu_addr, B, Qwen38Config::GDN_V_DIM);
                SplitKParams lsp{B, Qwen38Config::SOLO_LORA_RANK, Qwen38Config::GDN_V_DIM, 1u, 16u};
                uint64_t lspa = mm_push_constants(ctx_, &lsp, sizeof(lsp));
                mm_enc_set_pipeline(ctx_, p_lora_a_sk_);
                mm_argtable_set_addr(at_, 0, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 1, weights_.solo.lora_A[l].gpu_addr);
                mm_argtable_set_addr(at_, 2, s_splitk2_.gpu_addr);
                mm_argtable_set_addr(at_, 3, lspa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::SOLO_LORA_RANK >> 5, 1u, 16u, 128, 1, 1);
                mm_enc_barrier(ctx_);

                uint64_t xq_addr = s_w_deq2_.gpu_addr, xs_addr = xq_addr + 1048576ull;
                SplitKParams osp{B, Q.out_proj.N, Q.out_proj.K, 3u, 4u};
                uint64_t ospa = mm_push_constants(ctx_, &osp, sizeof(osp));
                mm_enc_set_pipeline(ctx_, p_q4_i8_bk64_db_sk_m32_);
                mm_argtable_set_addr(at_, 0, xq_addr); mm_argtable_set_addr(at_, 1, xs_addr);
                mm_argtable_set_addr(at_, 2, Q.out_proj.w.gpu_addr); mm_argtable_set_addr(at_, 3, Q.out_proj.s.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_splitk_.gpu_addr); mm_argtable_set_addr(at_, 5, ospa);
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (Q.out_proj.N + 63u) >> 6, 1u, 4u, 64, 1, 1);

                mm_enc_set_pipeline(ctx_, p_splitk_red_);
                mm_argtable_set_addr(at_, 0, s_splitk2_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_solo_lora_tmp_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_solo_lora_tmp_.gpu_addr);
                mm_argtable_set_addr(at_, 3, lspa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_threads(ctx_, (B * Qwen38Config::SOLO_LORA_RANK) >> 2, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);

                mm_enc_set_pipeline(ctx_, p_splitk_red_);
                mm_argtable_set_addr(at_, 0, s_splitk_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_hidden_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
                mm_argtable_set_addr(at_, 3, ospa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_threads(ctx_, (B * H) >> 2, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);

                Mlx8Params lb{B, H, Qwen38Config::SOLO_LORA_RANK, 3u};
                mm_enc_set_pipeline(ctx_, p_bf16_m32_solo_);
                mm_argtable_set_addr(at_, 0, s_solo_lora_tmp_.gpu_addr);
                mm_argtable_set_addr(at_, 1, weights_.solo.lora_B[l].gpu_addr);
                mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_hidden_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &lb, sizeof(lb)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (H + 63u) >> 6, 1u, 1, 128, 1, 1);
            } else {
                enc_mlx8_linear(s_attn_out_.gpu_addr, L.gdn.out_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u);
                if (is_draft) {
                    mm_enc_barrier(ctx_);
                    enc_solo_lora_add(l, s_attn_out_.gpu_addr, s_hidden_.gpu_addr, B, Qwen38Config::GDN_V_DIM);
                }
            }
            mm_enc_barrier(ctx_);
        } else {
            uint32_t vid = fa_id_[l];
            if (use_q4) enc_q4_int8_linear_prequant(Q.qkv_proj, 0, s_proj_.gpu_addr, B, 1u, true);
            else        enc_mlx8_linear(s_norm_.gpu_addr, L.fa.qkv_proj, 0, s_proj_.gpu_addr, B, 1u);
            mm_enc_barrier(ctx_);

            uint64_t sfpa = mm_push_constants(ctx_, &sfa, sizeof(sfa));
            mm_enc_set_pipeline(ctx_, p_fa_prep_solo_);
            mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
            mm_argtable_set_addr(at_, 1, L.fa.q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.fa.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_fa_q_.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_fa_gate_.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_solo_k_[vid].gpu_addr);
            mm_argtable_set_addr(at_, 6, s_solo_v_[vid].gpu_addr);
            mm_argtable_set_addr(at_, 7, sfpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen38Config::FA_Q_HEADS + Qwen38Config::FA_KV_HEADS, B, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_fa_dec_solo_);
            mm_argtable_set_addr(at_, 0, s_fa_q_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_fa_gate_.gpu_addr);
            mm_argtable_set_addr(at_, 2, fa_k_cache_[vid].gpu_addr);
            mm_argtable_set_addr(at_, 3, fa_v_cache_[vid].gpu_addr);
            mm_argtable_set_addr(at_, 4, s_solo_k_[vid].gpu_addr);
            mm_argtable_set_addr(at_, 5, s_solo_v_[vid].gpu_addr);
            mm_argtable_set_addr(at_, 6, s_attn_out_.gpu_addr);
            mm_argtable_set_addr(at_, 7, sfpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen38Config::FA_Q_HEADS, B, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            if (use_q4) {
                enc_quant_int8_g32(s_attn_out_.gpu_addr, B, Qwen38Config::FA_O_IN_DIM);
                SplitKParams lsp{B, Qwen38Config::SOLO_LORA_RANK, Qwen38Config::FA_O_IN_DIM, 1u, 16u};
                uint64_t lspa = mm_push_constants(ctx_, &lsp, sizeof(lsp));
                mm_enc_set_pipeline(ctx_, p_lora_a_sk_);
                mm_argtable_set_addr(at_, 0, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 1, weights_.solo.lora_A[l].gpu_addr);
                mm_argtable_set_addr(at_, 2, s_splitk2_.gpu_addr);
                mm_argtable_set_addr(at_, 3, lspa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::SOLO_LORA_RANK >> 5, 1u, 16u, 128, 1, 1);
                mm_enc_barrier(ctx_);

                uint64_t xq_addr = s_w_deq2_.gpu_addr, xs_addr = xq_addr + 1048576ull;
                SplitKParams osp{B, Q.o_proj.N, Q.o_proj.K, 3u, 4u};
                uint64_t ospa = mm_push_constants(ctx_, &osp, sizeof(osp));
                mm_enc_set_pipeline(ctx_, p_q4_i8_bk64_db_sk_m32_);
                mm_argtable_set_addr(at_, 0, xq_addr); mm_argtable_set_addr(at_, 1, xs_addr);
                mm_argtable_set_addr(at_, 2, Q.o_proj.w.gpu_addr); mm_argtable_set_addr(at_, 3, Q.o_proj.s.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_splitk_.gpu_addr); mm_argtable_set_addr(at_, 5, ospa);
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (Q.o_proj.N + 63u) >> 6, 1u, 4u, 64, 1, 1);

                mm_enc_set_pipeline(ctx_, p_splitk_red_);
                mm_argtable_set_addr(at_, 0, s_splitk2_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_solo_lora_tmp_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_solo_lora_tmp_.gpu_addr);
                mm_argtable_set_addr(at_, 3, lspa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_threads(ctx_, (B * Qwen38Config::SOLO_LORA_RANK) >> 2, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);

                mm_enc_set_pipeline(ctx_, p_splitk_red_);
                mm_argtable_set_addr(at_, 0, s_splitk_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_hidden_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
                mm_argtable_set_addr(at_, 3, ospa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_threads(ctx_, (B * H) >> 2, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);

                Mlx8Params lb{B, H, Qwen38Config::SOLO_LORA_RANK, 3u};
                mm_enc_set_pipeline(ctx_, p_bf16_m32_solo_);
                mm_argtable_set_addr(at_, 0, s_solo_lora_tmp_.gpu_addr);
                mm_argtable_set_addr(at_, 1, weights_.solo.lora_B[l].gpu_addr);
                mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_hidden_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &lb, sizeof(lb)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (H + 63u) >> 6, 1u, 1, 128, 1, 1);
            } else {
                enc_mlx8_linear(s_attn_out_.gpu_addr, L.fa.o_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u);
                if (is_draft) {
                    mm_enc_barrier(ctx_);
                    enc_solo_lora_add(l, s_attn_out_.gpu_addr, s_hidden_.gpu_addr, B, Qwen38Config::FA_O_IN_DIM);
                }
            }
            mm_enc_barrier(ctx_);
        }

        // MLP
        if (use_q4) {
            enc_rms_norm_i8g32(s_hidden_.gpu_addr, L.ffn_norm.gpu_addr, B, H);
            mm_enc_barrier(ctx_);
            enc_q4_int8_gu_silu(0, Q.gate_proj, Q.up_proj, s_mlp_g_.gpu_addr, B, /*prequant=*/true);
            mm_enc_barrier(ctx_);
            enc_q4_int8_linear(s_mlp_g_.gpu_addr, Q.down_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u);
        } else {
            enc_rms_norm(s_hidden_.gpu_addr, L.ffn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
            mm_enc_barrier(ctx_);
            const uint32_t SK = std::min(split_k_, 4u);
            enc_mlx8_splitk_part(s_norm_.gpu_addr, L.gate_proj, s_splitk_.gpu_addr,  B, 1u, SK);
            enc_mlx8_splitk_part(s_norm_.gpu_addr, L.up_proj,   s_splitk2_.gpu_addr, B, 1u, SK);
            mm_enc_barrier(ctx_);
            SplitKParams sp{B, I, H, 1u, SK};
            mm_enc_set_pipeline(ctx_, p_splitk_gu_silu_);
            mm_argtable_set_addr(at_, 0, s_splitk_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_splitk2_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &sp, sizeof(sp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, (B * I) >> 2, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            enc_mlx8_linear(s_mlp_g_.gpu_addr, L.down_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u);
        }
        mm_enc_barrier(ctx_);
        if (!is_draft && weights_.dflash.loaded) {
            for (int t = 0; t < 5; ++t) {
                if (Qwen38Config::DF_TAPS[t] == l) encode_capture_tap(B, t);
            }
        }
    }

    void encode_solo_commit(int slot) {
        uint32_t n_commit = pending_solo_cnt_[slot];
        if (n_commit == 0) return;
        SoloCommitParams cp{};
        cp.slot = (uint32_t)slot;
        cp.in_buf = (uint32_t)gdn_cur_buf_[slot];
        cp.num_slots = num_slots_;
        cp.start_pos = pending_solo_pos_[slot];
        cp.n_commit = n_commit;
        cp.kv_pool_tokens = kv_pool_tokens_;
        cp.kv_base = slot_kv_base_[slot];
        cp.conv_dim = Qwen38Config::GDN_CONV_DIM;
        cp.conv_stride = gdn_conv_stride_;
        cp.ssm_stride = gdn_ssm_stride_;
        std::memcpy(cp.nodes, pending_solo_nodes_[slot], n_commit);
        uint64_t cpa = mm_push_constants(ctx_, &cp, sizeof(cp));

        for (uint32_t v = 0; v < Qwen38Config::NUM_FA_LAYERS; ++v) {
            mm_enc_set_pipeline(ctx_, p_fa_commit_path_);
            mm_argtable_set_addr(at_, 0, s_solo_k_[v].gpu_addr);
            mm_argtable_set_addr(at_, 1, s_solo_v_[v].gpu_addr);
            mm_argtable_set_addr(at_, 2, fa_k_cache_[v].gpu_addr);
            mm_argtable_set_addr(at_, 3, fa_v_cache_[v].gpu_addr);
            mm_argtable_set_addr(at_, 4, cpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen38Config::FA_KV_HEADS, n_commit, 1, 64, 1, 1);
        }
        for (uint32_t v = 0; v < Qwen38Config::NUM_GDN_LAYERS; ++v) {
            mm_enc_set_pipeline(ctx_, p_gdn_conv_commit_path_);
            mm_argtable_set_addr(at_, 0, ver_conv_x_[v].gpu_addr);
            mm_argtable_set_addr(at_, 1, gdn_conv_[v].gpu_addr);
            mm_argtable_set_addr(at_, 2, cpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 80u, 1, 1, 128, 1, 1);

            mm_enc_set_pipeline(ctx_, p_gdn_ssm_commit_path_);
            mm_argtable_set_addr(at_, 0, ver_q_[v].gpu_addr);
            mm_argtable_set_addr(at_, 1, ver_k_[v].gpu_addr);
            mm_argtable_set_addr(at_, 2, ver_v_[v].gpu_addr);
            mm_argtable_set_addr(at_, 3, ver_gb_[v].gpu_addr);
            mm_argtable_set_addr(at_, 4, gdn_ssm_[v].gpu_addr);
            mm_argtable_set_addr(at_, 5, cpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 48u, 8u, 1, 128, 1, 1);
        }
        mm_enc_barrier(ctx_);
        pending_solo_cnt_[slot] = 0;
    }

    void ensure_prefix_slot_alloc(uint32_t pi) {
        auto& ps = prefix_pool_[pi];
        if (ps.allocated) return;
        size_t p_fa_bytes = (size_t)Qwen38Config::FA_KV_HEADS * (size_t)prefix_max_ctx_ * (size_t)Qwen38Config::FA_HEAD_DIM * 2ull;
        for (uint32_t v = 0; v < Qwen38Config::NUM_FA_LAYERS; ++v) {
            ps.fa_k[v] = p_arena_->alloc(p_fa_bytes);
            ps.fa_v[v] = p_arena_->alloc(p_fa_bytes);
        }
        for (uint32_t v = 0; v < Qwen38Config::NUM_GDN_LAYERS; ++v) {
            ps.gdn_conv[v] = p_arena_->alloc((size_t)gdn_conv_stride_ * 2);
            ps.gdn_ssm[v]  = p_arena_->alloc((size_t)gdn_ssm_stride_ * 4);
        }
        if (weights_.dflash.loaded) {
            for (uint32_t l = 0; l < Qwen38Config::DF_LAYERS; ++l) {
                ps.df_k[l] = p_arena_->alloc((size_t)df_kv_stride_ * 2);
                ps.df_v[l] = p_arena_->alloc((size_t)df_kv_stride_ * 2);
            }
        }
        mm_residency_commit(ctx_);
        ps.allocated = true;
    }

    void enc_rms_norm(uint64_t x, uint64_t w, uint64_t y, uint32_t B, uint32_t D) {
        RmsNormParams p{B, D, Qwen38Config::RMS_EPS};
        mm_enc_set_pipeline(ctx_, p_rms_norm_);
        mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
        mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void enc_topk_dyn(uint64_t logits, uint32_t B, uint32_t K) {
        uint32_t V = Qwen38Config::VOCAB_SIZE;
        uint32_t chunks = (V + 1023u) / 1024u;
        TopkDynParams tp{B, V, chunks, K};
        uint64_t pa = mm_push_constants(ctx_, &tp, sizeof(tp));
        mm_enc_set_pipeline(ctx_, p_topk_s1_);
        mm_argtable_set_addr(at_, 0, logits);
        mm_argtable_set_addr(at_, 1, s_splitk_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_splitk2_.gpu_addr);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
        mm_enc_set_pipeline(ctx_, p_topk_s2_);
        mm_argtable_set_addr(at_, 0, s_splitk_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_splitk2_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_val_.gpu_addr);
        mm_argtable_set_addr(at_, 3, s_part_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 4, s_out_tok_.gpu_addr);
        mm_argtable_set_addr(at_, 5, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        last_topk_k_ = K;
    }

    void enc_rms_norm_hsum(uint64_t x, uint64_t w, uint64_t y, uint32_t B, uint32_t D) {
        RmsNormParams p{B, D, Qwen38Config::RMS_EPS};
        mm_enc_set_pipeline(ctx_, p_rms_norm_hsum_);
        mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
        mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, s_x_hsum_.gpu_addr);
        mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void enc_bf16_linear(uint64_t x, uint64_t w, uint64_t aux, uint64_t y, uint32_t B, uint32_t N, uint32_t K, uint32_t flags) {
        if (B <= 8u) {
            Bf16GemvParams p{B, N, K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_mb_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 7u) >> 3, (B + 7u) >> 3, 1, 128, 1, 1);
        } else if (B <= 16u) {
            Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_nax_m16_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 63u) >> 6, (B + 15u) >> 4, 1, 128, 1, 1);
        } else if (B < 64u) {
            Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_nax_m32_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 63u) >> 6, (B + 31u) >> 5, 1, 128, 1, 1);
        } else if (B < 128u) {
            Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_nax_64x128_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 127u) >> 7, (B + 63u) >> 6, 1, 128, 1, 1);
        } else {
            Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_nax_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 127u) >> 7, (B + 127u) >> 7, 1, 256, 1, 1);
        }
    }

    void enc_x_hsum(uint64_t x, uint32_t B, uint32_t K) {
        uint32_t K32 = K >> 5;
        HsumParams hp{B, K, K32};
        mm_enc_set_pipeline(ctx_, p_x_hsum_);
        mm_argtable_set_addr(at_, 0, x);
        mm_argtable_set_addr(at_, 1, s_x_hsum_.gpu_addr);
        mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &hp, sizeof(hp)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (K32 + 7u) >> 3, B, 1, 256, 1, 1);
    }

    void enc_mlx8_linear_nohsum(uint64_t x, const Mlx8Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        Mlx8Params p{B, w.N, w.K, flags};
        mm_enc_set_pipeline(ctx_, p_mlx8_mb_);
        mm_argtable_set_addr(at_, 0, x);
        mm_argtable_set_addr(at_, 1, s_x_hsum_.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 3, w.s.gpu_addr);
        mm_argtable_set_addr(at_, 4, w.b.gpu_addr);
        mm_argtable_set_addr(at_, 5, aux ? aux : y);
        mm_argtable_set_addr(at_, 6, y);
        mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (w.N + 3u) >> 2, (B + 7u) >> 3, 1, 128, 1, 1);
    }

    void enc_mlx8_splitk_part(uint64_t x, const Mlx8Linear& w, uint64_t c_part, uint32_t B, uint32_t flags, uint32_t split_k) {
        SplitKParams sp{B, w.N, w.K, flags, split_k};
        // Move 37 R9 Uniform BK=64 Double-Buffered Split-K MLX8 NAX (0.000000 cross-M bit-exact parity across B=8..64!):
        //   B<=16: 4-SG 8KB DB BN=32 (32db4) on ALL shapes (-12.7%..-25.9% on down/out!)
        //   B=17..32: 8-SG 16KB DB BN=64 (64db4) on down_proj (-7.0%), 32db4 on all other shapes (-7.2%..-30.3%!)
        //   B=33..64: 8-SG 16KB DB BN=64 (64db4) on down_proj (-21.8%!) & gate/up (-2.9%), 32db4 on in/out (-4.6%..-14.9%!)
        bool is_down = (w.N <= 6144u && w.K >= 12288u);
        bool is_wide = (w.N >= 17408u);
        bool use_bn16 = (B > 16u && B <= 32u && is_wide); // parallel gate+up M=32: 16sk4 (1 barrier/128K, 0-ULP identical!)
        bool use_bn64 = (B > 32u) ? (is_down || is_wide)
                      : ((B > 16u) ? is_down : false);
        MMPipeline* p = (B <= 8u)  ? p_mlx8_bn32_bk64_db_sk_m8_
                      : ((B <= 16u) ? p_mlx8_bn32_bk64_db_sk_m16_
                      : ((B <= 32u) ? (use_bn64 ? p_mlx8_bn64_bk64_sk_m32_8sg_ : (use_bn16 ? p_mlx8_bn16_sk_m32_ : p_mlx8_bn32_bk64_db_sk_m32_))
                      : (use_bn64 ? p_mlx8_bn64_bk64_sk_m64_8sg_ : p_mlx8_bn32_bk64_db_sk_m64_)));
        mm_enc_set_pipeline(ctx_, p);
        mm_argtable_set_addr(at_, 0, x);
        mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, w.b.gpu_addr);
        mm_argtable_set_addr(at_, 4, c_part);
        mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &sp, sizeof(sp)));
        mm_enc_set_argtable(ctx_, at_);
        uint32_t gx = use_bn64 ? ((w.N + 63u) >> 6) : (use_bn16 ? ((w.N + 15u) >> 4) : ((w.N + 31u) >> 5));
        mm_enc_dispatch_tg(ctx_, gx, 1u, split_k, use_bn64 ? 256u : 128u, 1, 1);
    }

    void enc_mlx8_linear(uint64_t x, const Mlx8Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        if (B <= mb_max_b_) {
            enc_x_hsum(x, B, w.K);
            mm_enc_barrier(ctx_);
            enc_mlx8_linear_nohsum(x, w, aux, y, B, flags);
        } else if (B <= 64u && w.N <= Qwen38Config::INTER) {
            // Move 37 R9: Uniform Split-K (SK=4 across ALL B=8..64!) -> 0-ULP bit-exact c1==c4==c8==c16 & ~59ms B=64!
            const uint32_t SK = std::min(split_k_, 4u);
            enc_mlx8_splitk_part(x, w, s_splitk_.gpu_addr, B, flags, SK);
            mm_enc_barrier(ctx_);
            SplitKParams sp{B, w.N, w.K, flags, SK};
            mm_enc_set_pipeline(ctx_, p_splitk_red_);
            mm_argtable_set_addr(at_, 0, s_splitk_.gpu_addr);
            mm_argtable_set_addr(at_, 1, aux ? aux : y);
            mm_argtable_set_addr(at_, 2, y);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &sp, sizeof(sp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, (B * w.N) >> 2, 1, 1, 256, 1, 1);
        } else if (B <= 64u) {
            // lm_head (N=248320): bn16 for B<=32, 8-SG 16KB DB bn64_bk64_m64 for B=33..64 (-9.0%, 2.57->2.34 ms!)
            Mlx8Params p{B, w.N, w.K, flags};
            if (B > 32u) {
                mm_enc_set_pipeline(ctx_, p_mlx8_bn64_bk64_m64_8sg_);
                mm_argtable_set_addr(at_, 0, x);
                mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, w.b.gpu_addr);
                mm_argtable_set_addr(at_, 4, aux ? aux : y);
                mm_argtable_set_addr(at_, 5, y);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, 1u, 1, 256, 1, 1);
            } else {
                MMPipeline* pipe = (B <= 8u) ? p_mlx8_bn16_m8_
                                 : ((B <= 16u) ? p_mlx8_bn16_m16_ : p_mlx8_bn16_m32_);
                mm_enc_set_pipeline(ctx_, pipe);
                mm_argtable_set_addr(at_, 0, x);
                mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, w.b.gpu_addr);
                mm_argtable_set_addr(at_, 4, aux ? aux : y);
                mm_argtable_set_addr(at_, 5, y);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (w.N + 15u) >> 4, 1u, 1, 128, 1, 1);
            }
        } else if (B < 192u || w.N > Qwen38Config::INTER) {
            // Move 37 R4: 8KB Coalesced 128B-burst BN=32 BK=128 MLX8 NAX for B=33..191 warm suffixes (0 dequant scratch traffic!)
            Mlx8Params p{B, w.N, w.K, flags};
            mm_enc_set_pipeline(ctx_, p_mlx8_bn32_m32_);
            mm_argtable_set_addr(at_, 0, x);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, w.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, aux ? aux : y);
            mm_argtable_set_addr(at_, 5, y);
            mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 31u) >> 5, (B + 31u) >> 5, 1, 128, 1, 1);
        } else {
            if (prefill_mode_ == 2 && (B >= 128u) && (w.K & 63u) == 0u) {
                enc_quant_int8(x, B, w.K);
                mm_enc_barrier(ctx_);
                enc_mlx8_int8_linear_prequant(w, aux, y, B, flags, (B >= 128u));
            } else if (prefill_mode_ == 1 && (B >= 128u) && (w.K & 63u) == 0u) {
                Mlx8Params mp{B, w.N, w.K, flags};
                mm_enc_set_pipeline(ctx_, p_mlx8_128x64_sb_);
                mm_argtable_set_addr(at_, 0, x);
                mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, w.b.gpu_addr);
                mm_argtable_set_addr(at_, 4, aux ? aux : y);
                mm_argtable_set_addr(at_, 5, y);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &mp, sizeof(mp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + 127u) >> 7, 1, 128, 1, 1);
            } else {
                // Fallback: 128-bit uint4 dequant MLX8 -> BF16 scratch + 128x128xdyn NAX!
                DequantMlx8Params dp{w.N, w.K};
                uint32_t total_g = w.N * (w.K >> 6);
                mm_enc_set_pipeline(ctx_, p_deq_mlx8_);
                mm_argtable_set_addr(at_, 0, w.w.gpu_addr);
                mm_argtable_set_addr(at_, 1, w.s.gpu_addr);
                mm_argtable_set_addr(at_, 2, w.b.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_w_deq_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &dp, sizeof(dp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (total_g + 63u) >> 6, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
                enc_bf16_linear(x, s_w_deq_.gpu_addr, aux, y, B, w.N, w.K, flags);
            }
        }
    }

    void enc_quant_int8(uint64_t x, uint32_t M, uint32_t K) {
        uint32_t kg = K >> 6;
        uint32_t M_pad = (M + 127u) & ~127u;
        uint64_t base = s_w_deq2_.gpu_addr;
        uint64_t xq_addr   = base;
        uint64_t xs_addr   = base + 46137344ull; // 44 MiB (fits PREFILL_CHUNK=2560 x 17408!)
        uint64_t xhi_addr  = base + 50331648ull; // +4 MiB
        uint64_t xlo_addr  = base + 52428800ull; // +2 MiB (total 54 MiB <= 178 MiB s_w_deq2_!)
        QuantInt8Params qp{M, K, kg, M_pad};
        mm_enc_set_pipeline(ctx_, p_quant_i8_);
        mm_argtable_set_addr(at_, 0, x);
        mm_argtable_set_addr(at_, 1, xq_addr);
        mm_argtable_set_addr(at_, 2, xs_addr);
        mm_argtable_set_addr(at_, 3, xhi_addr);
        mm_argtable_set_addr(at_, 4, xlo_addr);
        mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &qp, sizeof(qp)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (kg + 15u) >> 4, M_pad, 1, 128, 1, 1);
    }

    void enc_rms_norm_quant_int8(uint64_t x, uint64_t w, uint32_t M, uint32_t D) {
        uint32_t kg = D >> 6;
        uint32_t M_pad = (M + 127u) & ~127u;
        uint64_t base = s_w_deq2_.gpu_addr;
        uint64_t xq_addr   = base;
        uint64_t xs_addr   = base + 46137344ull; // 44 MiB (fits PREFILL_CHUNK=2560 x 17408!)
        uint64_t xhi_addr  = base + 50331648ull; // +4 MiB
        uint64_t xlo_addr  = base + 52428800ull; // +2 MiB (total 54 MiB <= 178 MiB s_w_deq2_!)
        RmsQuantInt8Params qp{M, D, kg, M_pad, Qwen38Config::RMS_EPS};
        mm_enc_set_pipeline(ctx_, p_rms_quant_i8_);
        mm_argtable_set_addr(at_, 0, x);
        mm_argtable_set_addr(at_, 1, w);
        mm_argtable_set_addr(at_, 2, xq_addr);
        mm_argtable_set_addr(at_, 3, xs_addr);
        mm_argtable_set_addr(at_, 4, xhi_addr);
        mm_argtable_set_addr(at_, 5, xlo_addr);
        mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &qp, sizeof(qp)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, M_pad, 1, 1, 256, 1, 1);
    }

    void enc_silu_pair_quant_int8(uint64_t g, uint64_t u, uint32_t M, uint32_t K) {
        uint32_t kg = K >> 6;
        uint32_t M_pad = (M + 127u) & ~127u;
        uint64_t base = s_w_deq2_.gpu_addr;
        uint64_t xq_addr   = base;
        uint64_t xs_addr   = base + 46137344ull; // 44 MiB (fits PREFILL_CHUNK=2560 x 17408!)
        uint64_t xhi_addr  = base + 50331648ull; // +4 MiB
        uint64_t xlo_addr  = base + 52428800ull; // +2 MiB (total 54 MiB <= 178 MiB s_w_deq2_!)
        QuantInt8Params qp{M, K, kg, M_pad};
        mm_enc_set_pipeline(ctx_, p_silu_quant_i8_);
        mm_argtable_set_addr(at_, 0, g);
        mm_argtable_set_addr(at_, 1, u);
        mm_argtable_set_addr(at_, 2, xq_addr);
        mm_argtable_set_addr(at_, 3, xs_addr);
        mm_argtable_set_addr(at_, 4, xhi_addr);
        mm_argtable_set_addr(at_, 5, xlo_addr);
        mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &qp, sizeof(qp)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (kg + 15u) >> 4, M_pad, 1, 128, 1, 1);
    }

    void enc_mlx8_int8_linear_prequant(const Mlx8Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags, bool use_128) {
        uint64_t base = s_w_deq2_.gpu_addr;
        uint64_t xq_addr   = base;
        uint64_t xs_addr   = base + 46137344ull; // 44 MiB (fits PREFILL_CHUNK=2560 x 17408!)
        uint64_t xhi_addr  = base + 50331648ull; // +4 MiB
        uint64_t xlo_addr  = base + 52428800ull; // +2 MiB (total 54 MiB <= 178 MiB s_w_deq2_!)
        Mlx8Params mp{B, w.N, w.K, flags};
        mm_enc_set_pipeline(ctx_, use_128 ? p_mlx8_i8_128_ : p_mlx8_i8_64_);
        mm_argtable_set_addr(at_, 0, xq_addr);
        mm_argtable_set_addr(at_, 1, xs_addr);
        mm_argtable_set_addr(at_, 2, xhi_addr);
        mm_argtable_set_addr(at_, 3, xlo_addr);
        mm_argtable_set_addr(at_, 4, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 5, w.s.gpu_addr);
        mm_argtable_set_addr(at_, 6, w.b.gpu_addr);
        mm_argtable_set_addr(at_, 7, aux ? aux : y);
        mm_argtable_set_addr(at_, 8, y);
        mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &mp, sizeof(mp)));
        mm_enc_set_argtable(ctx_, at_);
        if (use_128) mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + 127u) >> 7, 1, 256, 1, 1);
        else         mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + 63u) >> 6, 1, 128, 1, 1);
    }

    void enc_gdn_wy_prefill(uint32_t vid, uint32_t cur_slot, uint32_t B,
                            uint64_t q_src, uint64_t k_src, uint64_t v_src, const GdnWeights& gdn) {
        uint32_t num_chunks = (B + 31u) >> 5;
        uint64_t base = s_w_deq_.gpu_addr; // Zero-RSS alias inside 178 MiB s_w_deq_ (needs 137 MiB for PREFILL_CHUNK<=2560!)
        uint64_t wy_W     = base;
        uint64_t wy_U     = base + 33554432ull;
        uint64_t wy_Q     = base + 67108864ull;
        uint64_t wy_K     = base + 100663296ull;
        uint64_t wy_intra = base + 134217728ull;
        uint64_t wy_cdec  = base + 142606336ull;
        GdnWyParams wp{B, num_chunks, Qwen38Config::GDN_IN_ALL_DIM, cur_slot, gdn_ssm_stride_};
        uint64_t wpa = mm_push_constants(ctx_, &wp, sizeof(wp));
        mm_enc_set_pipeline(ctx_, p_gdn_wy_prep_);
        mm_argtable_set_addr(at_, 0, q_src);
        mm_argtable_set_addr(at_, 1, k_src);
        mm_argtable_set_addr(at_, 2, v_src);
        mm_argtable_set_addr(at_, 3, s_proj_.gpu_addr);
        mm_argtable_set_addr(at_, 4, gdn.A_log.gpu_addr);
        mm_argtable_set_addr(at_, 5, gdn.dt_bias.gpu_addr);
        mm_argtable_set_addr(at_, 6, wy_W);
        mm_argtable_set_addr(at_, 7, wy_U);
        mm_argtable_set_addr(at_, 8, wy_Q);
        mm_argtable_set_addr(at_, 9, wy_K);
        mm_argtable_set_addr(at_, 10, wy_intra);
        mm_argtable_set_addr(at_, 11, wy_cdec);
        mm_argtable_set_addr(at_, 12, wpa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, num_chunks, 48u, 1, 128, 1, 1);
        mm_enc_barrier(ctx_);

        mm_enc_set_pipeline(ctx_, p_gdn_wy_scan_);
        mm_argtable_set_addr(at_, 0, wy_W);
        mm_argtable_set_addr(at_, 1, wy_U);
        mm_argtable_set_addr(at_, 2, wy_Q);
        mm_argtable_set_addr(at_, 3, wy_K);
        mm_argtable_set_addr(at_, 4, wy_intra);
        mm_argtable_set_addr(at_, 5, wy_cdec);
        mm_argtable_set_addr(at_, 6, gdn_ssm_[vid].gpu_addr);
        mm_argtable_set_addr(at_, 7, s_gdn_y_.gpu_addr);
        mm_argtable_set_addr(at_, 8, wpa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, 4u, 48u, 1, 128, 1, 1);
    }

    void enc_q4_splitk_part(uint64_t x, const Q4Linear& w, uint64_t c_part, uint32_t B, uint32_t flags, uint32_t split_k) {
        SplitKParams sp{B, w.N, w.K, flags, split_k};
        MMPipeline* p = (B <= 8u) ? p_q4_bn32_sk_m8_ : ((B <= 16u) ? p_q4_bn32_sk_m16_ : ((B <= 32u) ? p_q4_bn32_sk_m32_ : p_q4_bn32_sk_m64_));
        uint32_t mt = (B <= 64u) ? 1u : ((B + 63u) >> 6);
        mm_enc_set_pipeline(ctx_, p);
        mm_argtable_set_addr(at_, 0, x);
        mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, c_part);
        mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &sp, sizeof(sp)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (w.N + 31u) >> 5, mt, split_k, 128, 1, 1);
    }

    void enc_q4_linear(uint64_t x, const Q4Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        if (B <= 5u) {
            Q8GemvParams p{B, w.N, w.K, flags};
            mm_enc_set_pipeline(ctx_, p_q4_mb_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr); mm_argtable_set_addr(at_, 3, aux ? aux : y);
            mm_argtable_set_addr(at_, 4, y); mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 3u) >> 2, (B + 7u) >> 3, 1, 128, 1, 1);
        } else if (B <= 64u && w.N <= Qwen38Config::INTER && (w.K & 127u) == 0u) {
            // Move 37 R4 + R8: Single-tile BM=64 Coalesced BN=32 BK=128 Magic-FP16 Split-K Q4_0 NAX!
            const uint32_t SK = (B <= 32u) ? std::min(split_k_, 4u) : ((w.N <= 6144u) ? 4u : 2u);
            enc_q4_splitk_part(x, w, s_splitk_.gpu_addr, B, flags, SK);
            mm_enc_barrier(ctx_);
            SplitKParams sp{B, w.N, w.K, flags, SK};
            mm_enc_set_pipeline(ctx_, p_splitk_red_);
            mm_argtable_set_addr(at_, 0, s_splitk_.gpu_addr);
            mm_argtable_set_addr(at_, 1, aux ? aux : y);
            mm_argtable_set_addr(at_, 2, y);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &sp, sizeof(sp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, (B * w.N) >> 2, 1, 1, 256, 1, 1);
        } else if ((w.K & 127u) == 0u) {
            // 4-SG 8KB Coalesced BN=32 BK=128 Magic-FP16 Q4_0 NAX (lm_head_q4 & prefill B>64 ingest!)
            Q8GemvParams p{B, w.N, w.K, flags};
            MMPipeline* pipe = (B <= 8u) ? p_q4_bn32_m8_ : ((B <= 16u) ? p_q4_bn32_m16_ : ((B <= 32u) ? p_q4_bn32_m32_ : p_q4_bn32_m64_));
            uint32_t mt = (B <= 64u) ? 1u : ((B + 63u) >> 6);
            mm_enc_set_pipeline(ctx_, pipe);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr); mm_argtable_set_addr(at_, 3, aux ? aux : y);
            mm_argtable_set_addr(at_, 4, y); mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 31u) >> 5, mt, 1, 128, 1, 1);
        } else {
            Q8GemvParams p{B, w.N, w.K, flags};
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr); mm_argtable_set_addr(at_, 3, aux ? aux : y);
            mm_argtable_set_addr(at_, 4, y); mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_set_pipeline(ctx_, (B <= 8u) ? p_q4_nax_m8_ : ((B <= 16u) ? p_q4_nax_m16_ : p_q4_nax_m32_));
            uint32_t mt = (B <= 8u) ? 1u : ((B <= 16u) ? ((B + 15u) >> 4) : ((B + 31u) >> 5));
            mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, mt, 1, 128, 1, 1);
        }
    }

    void enc_q4_gu_silu(uint64_t x, const Q4Linear& wg, const Q4Linear& wu, uint64_t y, uint32_t B) {
        if (B <= 5u) {
            Q8GemvParams p{B, wg.N, wg.K, 1u};
            mm_enc_set_pipeline(ctx_, p_q4_gu_mb_);
            mm_argtable_set_addr(at_, 0, x);
            mm_argtable_set_addr(at_, 1, wg.w.gpu_addr); mm_argtable_set_addr(at_, 2, wg.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, wu.w.gpu_addr); mm_argtable_set_addr(at_, 4, wu.s.gpu_addr);
            mm_argtable_set_addr(at_, 5, y); mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (wg.N + 3u) >> 2, (B + 7u) >> 3, 1, 128, 1, 1);
        } else if (B <= 64u) {
            // Move 37 R4 + R8: Parallel Single-Tile Split-K Q4 Gate+Up -> Fused splitk_reduce_gu_silu!
            const uint32_t SK = (B <= 32u) ? std::min(split_k_, 4u) : 2u;
            enc_q4_splitk_part(x, wg, s_splitk_.gpu_addr,  B, 1u, SK);
            enc_q4_splitk_part(x, wu, s_splitk2_.gpu_addr, B, 1u, SK);
            mm_enc_barrier(ctx_);
            SplitKParams sp{B, wg.N, wg.K, 1u, SK};
            mm_enc_set_pipeline(ctx_, p_splitk_gu_silu_);
            mm_argtable_set_addr(at_, 0, s_splitk_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_splitk2_.gpu_addr);
            mm_argtable_set_addr(at_, 2, y);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &sp, sizeof(sp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, (B * wg.N) >> 2, 1, 1, 256, 1, 1);
        } else {
            enc_q4_linear(x, wg, 0, s_mlp_g_.gpu_addr, B, 1u);
            enc_q4_linear(x, wu, 0, s_mlp_u_.gpu_addr, B, 1u);
            mm_enc_barrier(ctx_);
            PairElemParams pp{B * wg.N};
            mm_enc_set_pipeline(ctx_, p_silu_pair_);
            mm_argtable_set_addr(at_, 0, s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_, 1, s_mlp_u_.gpu_addr);
            mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pp, sizeof(pp)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_threads(ctx_, (pp.n + 3u) >> 2, 1, 1, 256, 1, 1);
        }
    }

    void enc_argmax(uint64_t logits, uint64_t out_tok, uint64_t out_margin, uint32_t B) {
        uint32_t V = Qwen38Config::VOCAB_SIZE;
        uint32_t chunks = (V + 1023u) / 1024u;
        ArgmaxParams p{B, V, chunks};
        uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
        mm_enc_set_pipeline(ctx_, p_argmax1_);
        mm_argtable_set_addr(at_, 0, logits); mm_argtable_set_addr(at_, 1, s_part_val_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_idx_.gpu_addr); mm_argtable_set_addr(at_, 3, s_part_val2_.gpu_addr);
        mm_argtable_set_addr(at_, 4, pa);
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
        mm_enc_set_pipeline(ctx_, p_argmax2_);
        mm_argtable_set_addr(at_, 0, s_part_val_.gpu_addr); mm_argtable_set_addr(at_, 1, s_part_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_val2_.gpu_addr); mm_argtable_set_addr(at_, 3, out_tok);
        mm_argtable_set_addr(at_, 4, out_margin); mm_argtable_set_addr(at_, 5, pa);
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void encode_one_layer(int l, uint32_t B, uint32_t toks_per_slot, int slot,
                          uint32_t start_pos, bool verify_mode, bool tree_mode = false, uint32_t tree_n_prim = 1u,
                          const VarSlotLayout* var_lay = nullptr, bool use_mrope = false) {
        constexpr uint32_t H = Qwen38Config::H;
        constexpr uint32_t I = Qwen38Config::INTER;
        const auto& L = weights_.layers[l];
        bool single_slot = (!var_lay && toks_per_slot == B);

        const bool fused_i8_pf = (B >= 192u && prefill_mode_ == 2);
        if (fused_i8_pf)         enc_rms_norm_quant_int8(s_hidden_.gpu_addr, L.attn_norm.gpu_addr, B, H);
        else if (B <= mb_max_b_) enc_rms_norm_hsum(s_hidden_.gpu_addr, L.attn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
        else                     enc_rms_norm(s_hidden_.gpu_addr, L.attn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
        mm_enc_barrier(ctx_);

        if (!L.is_full) {
            uint32_t vid = gdn_id_[l];
            uint32_t in_mask = 0u;
            for (uint32_t s = 0; s < num_slots_; ++s) if (gdn_cur_buf_[s]) in_mask |= (1u << s);
            // CRITICAL: mask ~in_mask to 16 bits so bit 31 (tree_mode flag) is ONLY set when tree_mode == true!
            uint32_t out_mask = verify_mode ? ((~in_mask) & 0xFFFFu) : in_mask;
            if (tree_mode) out_mask |= 0x80000000u | ((tree_n_prim & 0xFu) << 24);
            uint32_t n_streams = var_lay ? var_lay->n_streams : (B / toks_per_slot);

            if (fused_i8_pf)         enc_mlx8_int8_linear_prequant(L.gdn.in_proj_all, 0, s_proj_.gpu_addr, B, 1u, is_ultra_);
            else if (B <= mb_max_b_) enc_mlx8_linear_nohsum(s_norm_.gpu_addr, L.gdn.in_proj_all, 0, s_proj_.gpu_addr, B, 1u);
            else                     enc_mlx8_linear(s_norm_.gpu_addr, L.gdn.in_proj_all, 0, s_proj_.gpu_addr, B, 1u);
            mm_enc_barrier(ctx_);

            GdnParams gp{B, toks_per_slot, (uint32_t)slot, 0u, in_mask, out_mask, num_slots_,
                         Qwen38Config::GDN_CONV_DIM, Qwen38Config::GDN_IN_ALL_DIM, gdn_conv_stride_, gdn_ssm_stride_, Qwen38Config::RMS_EPS};
            if (var_lay) {
                gp.var_rows = 1u;
                for (uint32_t si = 0; si < var_lay->n_streams; ++si) {
                    gp.stream_off[si] = var_lay->off[si];
                    gp.stream_cnt[si] = var_lay->cnt[si];
                }
            }
            uint64_t q_dst  = verify_mode ? ver_q_[vid].gpu_addr  : s_gdn_q_.gpu_addr;
            uint64_t k_dst  = verify_mode ? ver_k_[vid].gpu_addr  : s_gdn_k_.gpu_addr;
            uint64_t v_dst  = verify_mode ? ver_v_[vid].gpu_addr  : s_gdn_v_.gpu_addr;
            uint64_t gb_dst = verify_mode ? ver_gb_[vid].gpu_addr : s_gdn_gb_.gpu_addr;
            uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));

            bool use_conv_pf = (single_slot && !verify_mode && B >= 64u);
            if (use_conv_pf) {
                mm_enc_set_pipeline(ctx_, p_gdn_conv_pf_);
                mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
                mm_argtable_set_addr(at_, 1, gdn_conv_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 2, s_gdn_conv_tmp_.gpu_addr);
                mm_argtable_set_addr(at_, 3, L.gdn.conv_w.gpu_addr);
                mm_argtable_set_addr(at_, 4, q_dst);
                mm_argtable_set_addr(at_, 5, k_dst);
                mm_argtable_set_addr(at_, 6, v_dst);
                mm_argtable_set_addr(at_, 7, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 80u, (B + 31u) >> 5, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_gdn_conv_);
                mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
                mm_argtable_set_addr(at_, 1, gdn_conv_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 2, gdn_conv_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 3, L.gdn.conv_w.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 5, q_dst);
                mm_argtable_set_addr(at_, 6, k_dst);
                mm_argtable_set_addr(at_, 7, v_dst);
                mm_argtable_set_addr(at_, 8, gpa);
                mm_argtable_set_addr(at_, 9, ver_conv_x_[vid].gpu_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 80u, n_streams, 1, 128, 1, 1);
            }

            if (!(use_conv_pf && use_gdn_wy_)) {
                mm_enc_set_pipeline(ctx_, p_gdn_gb_);
                mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
                mm_argtable_set_addr(at_, 1, L.gdn.A_log.gpu_addr);
                mm_argtable_set_addr(at_, 2, L.gdn.dt_bias.gpu_addr);
                mm_argtable_set_addr(at_, 3, gb_dst);
                mm_argtable_set_addr(at_, 4, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (B >= 64u) ? ((B + 7u) >> 3) : B, 1, 1, 64, 1, 1);
            }
            mm_enc_barrier(ctx_);

            if (use_conv_pf) {
                uint32_t out_slot = (uint32_t)slot + (((out_mask >> slot) & 1u) ? num_slots_ : 0u);
                mm_enc_copy_buf(ctx_, s_gdn_conv_tmp_.buf, s_gdn_conv_tmp_.offset,
                                gdn_conv_[vid].buf, gdn_conv_[vid].offset + (size_t)out_slot * gdn_conv_stride_ * 2,
                                (size_t)gdn_conv_stride_ * 2);
            }

            if (use_conv_pf && use_gdn_wy_) {
                uint32_t cur_s = (uint32_t)slot + (((in_mask >> slot) & 1u) ? num_slots_ : 0u);
                enc_gdn_wy_prefill(vid, cur_s, B, q_dst, k_dst, v_dst, L.gdn);
            } else if (var_lay != nullptr || toks_per_slot >= 4u) {
                mm_enc_set_pipeline(ctx_, p_gdn_rec_4dv_);
                mm_argtable_set_addr(at_, 0, q_dst);
                mm_argtable_set_addr(at_, 1, k_dst);
                mm_argtable_set_addr(at_, 2, v_dst);
                mm_argtable_set_addr(at_, 3, gb_dst);
                mm_argtable_set_addr(at_, 4, gdn_ssm_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 5, gdn_ssm_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 6, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_gdn_y_.gpu_addr);
                mm_argtable_set_addr(at_, 8, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 48u, 8u, n_streams, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_gdn_rec_);
                mm_argtable_set_addr(at_, 0, q_dst);
                mm_argtable_set_addr(at_, 1, k_dst);
                mm_argtable_set_addr(at_, 2, v_dst);
                mm_argtable_set_addr(at_, 3, gb_dst);
                mm_argtable_set_addr(at_, 4, gdn_ssm_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 5, gdn_ssm_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 6, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_gdn_y_.gpu_addr);
                mm_argtable_set_addr(at_, 8, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 48u, 32u, n_streams, 128, 1, 1);
            }
            mm_enc_barrier(ctx_);

            if (fused_i8_pf) {
                uint32_t M_pad = (B + 127u) & ~127u;
                uint64_t base = s_w_deq2_.gpu_addr;
                mm_enc_set_pipeline(ctx_, p_gdn_norm_gate_i8_);
                mm_argtable_set_addr(at_, 0, s_gdn_y_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_proj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, L.gdn.norm_w.gpu_addr);
                mm_argtable_set_addr(at_, 3, base);
                mm_argtable_set_addr(at_, 4, base + 46137344ull);
                mm_argtable_set_addr(at_, 5, base + 50331648ull);
                mm_argtable_set_addr(at_, 6, base + 52428800ull);
                mm_argtable_set_addr(at_, 7, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 12u, M_pad, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
                enc_mlx8_int8_linear_prequant(L.gdn.out_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u, is_ultra_);
                mm_enc_barrier(ctx_);
            } else {
                mm_enc_set_pipeline(ctx_, p_gdn_norm_gate_);
                mm_argtable_set_addr(at_, 0, s_gdn_y_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_proj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, L.gdn.norm_w.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 4, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 12u, B, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);

                enc_mlx8_linear(s_attn_out_.gpu_addr, L.gdn.out_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u);
                mm_enc_barrier(ctx_);
            }
        } else {
            uint32_t vid = fa_id_[l];
            bool use_prefill_nax = (single_slot && B >= 16u);

            if (fused_i8_pf)         enc_mlx8_int8_linear_prequant(L.fa.qkv_proj, 0, s_proj_.gpu_addr, B, 1u, is_ultra_);
            else if (B <= mb_max_b_) enc_mlx8_linear_nohsum(s_norm_.gpu_addr, L.fa.qkv_proj, 0, s_proj_.gpu_addr, B, 1u);
            else                     enc_mlx8_linear(s_norm_.gpu_addr, L.fa.qkv_proj, 0, s_proj_.gpu_addr, B, 1u);
            mm_enc_barrier(ctx_);

            uint32_t split_nk = (use_prefill_nax && B <= 64u && (start_pos + B) >= 1024u)
                                ? ((B <= 32u && (start_pos + B) >= 4096u) ? 16u : 8u) : 0u;
            // Move 37 R8: 8-SG BK=128 2-barrier fast::exp2 NAX FA dominates BOTH 4K (-20%) & 16K (-8.5%) on M5 Ultra!
            bool use_bk128 = (use_prefill_nax && is_ultra_ && (fa_pf_mode_ != 2) && split_nk == 0u && B >= 64u && (start_pos + B) >= 256u);
            bool use_gqa_lay = (use_prefill_nax && !use_bk128 && (fa_pf_mode_ != 0) && split_nk == 0u && B >= 64u);
            FaPrepParams fp{};
            fp.B = B; fp.q_heads = Qwen38Config::FA_Q_HEADS; fp.kv_heads = Qwen38Config::FA_KV_HEADS;
            fp.head_dim = Qwen38Config::FA_HEAD_DIM; fp.qkv_dim = Qwen38Config::FA_QKV_DIM;
            fp.kv_pool_tokens = kv_pool_tokens_;
            fp.q_head_major = tree_mode ? tree_n_prim : (use_gqa_lay ? 2u : (use_prefill_nax ? 1u : 0u));
            fp.rope_theta = Qwen38Config::ROPE_THETA; fp.eps = Qwen38Config::RMS_EPS;
            std::memcpy(fp.slot_kv_base, slot_kv_base_, sizeof(fp.slot_kv_base));
            std::memcpy(fp.slot_rope_delta, slot_rope_delta_, sizeof(fp.slot_rope_delta));
            if (tree_mode) {
                mm_enc_set_pipeline(ctx_, p_fa_prep_tree_);
                mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
                mm_argtable_set_addr(at_, 1, L.fa.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, L.fa.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 7, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 8, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 9, s_tree_k_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 10, s_tree_v_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 11, mm_push_constants(ctx_, &fp, sizeof(fp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::FA_Q_HEADS + Qwen38Config::FA_KV_HEADS, B, 1, 256, 1, 1);
            } else if (use_mrope) {
                mm_enc_set_pipeline(ctx_, p_fa_prep_mrope_);
                mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
                mm_argtable_set_addr(at_, 1, L.fa.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, L.fa.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 7, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 8, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &fp, sizeof(fp)));
                mm_argtable_set_addr(at_, 10, s_pos_3d_.gpu_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::FA_Q_HEADS + Qwen38Config::FA_KV_HEADS, B, 1, 256, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_fa_prep_);
                mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
                mm_argtable_set_addr(at_, 1, L.fa.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, L.fa.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 7, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 8, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &fp, sizeof(fp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::FA_Q_HEADS + Qwen38Config::FA_KV_HEADS, B, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx_);

            FaAttnParams ap{};
            ap.B = B; ap.start_pos = start_pos;
            ap.slot = tree_mode ? tree_n_prim : (uint32_t)slot;
            ap.q_heads = Qwen38Config::FA_Q_HEADS; ap.kv_heads = Qwen38Config::FA_KV_HEADS;
            ap.kv_pool_tokens = kv_pool_tokens_;
            ap.kv_base = (slot >= 0 && slot < (int)MAX_SLOTS) ? slot_kv_base_[slot] : 0u;
            ap.scale = 1.0f / std::sqrt((float)Qwen38Config::FA_HEAD_DIM);
            ap.split_nk = split_nk;
            std::memcpy(ap.slot_kv_base, slot_kv_base_, sizeof(ap.slot_kv_base));
            if (tree_mode) {
                mm_enc_set_pipeline(ctx_, p_fa_dec_tree_);
                mm_argtable_set_addr(at_, 0, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 2, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 3, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 4, s_tree_k_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 5, s_tree_v_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 6, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 8, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::FA_Q_HEADS, B, 1, 256, 1, 1);
            } else if (use_prefill_nax && split_nk > 0u) {
                uint64_t apa = mm_push_constants(ctx_, &ap, sizeof(ap));
                mm_enc_set_pipeline(ctx_, p_fa_prefill_sk_);
                mm_argtable_set_addr(at_, 0, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 2, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_splitk_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_splitk2_.gpu_addr);
                mm_argtable_set_addr(at_, 5, apa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::FA_Q_HEADS, (B + 31u) >> 5, split_nk, 128, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_fa_prefill_sk_red_);
                mm_argtable_set_addr(at_, 0, s_splitk_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_splitk2_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 4, apa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::FA_Q_HEADS, B, 1, 128, 1, 1);
            } else if (use_bk128) {
                mm_enc_set_pipeline(ctx_, p_fa_prefill_bk128_);
                mm_argtable_set_addr(at_, 0, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 2, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 3, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::FA_Q_HEADS, (B + 31u) >> 5, 1, 256, 1, 1);
            } else if (use_gqa_lay) {
                mm_enc_set_pipeline(ctx_, p_fa_prefill_gqa30_);
                mm_argtable_set_addr(at_, 0, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 2, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 3, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::FA_KV_HEADS, (B + 4u) / 5u, 1, 128, 1, 1);
            } else if (use_prefill_nax) {
                mm_enc_set_pipeline(ctx_, p_fa_prefill_);
                mm_argtable_set_addr(at_, 0, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 2, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 3, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::FA_Q_HEADS, (B + 31u) >> 5, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_fa_dec_);
                mm_argtable_set_addr(at_, 0, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 2, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 3, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 4, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::FA_Q_HEADS, B, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx_);

            enc_mlx8_linear(s_attn_out_.gpu_addr, L.fa.o_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u);
            mm_enc_barrier(ctx_);
        }

        // Dense SwiGLU MLP + residual add
        if (fused_i8_pf)         enc_rms_norm_quant_int8(s_hidden_.gpu_addr, L.ffn_norm.gpu_addr, B, H);
        else if (B <= mb_max_b_) enc_rms_norm_hsum(s_hidden_.gpu_addr, L.ffn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
        else                     enc_rms_norm(s_hidden_.gpu_addr, L.ffn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
        mm_enc_barrier(ctx_);

        if (B <= 4u) {
            Mlx8Params p{B, I, H, 1u};
            mm_enc_set_pipeline(ctx_, p_mlx8_gu_mb_);
            mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_x_hsum_.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.gate_proj.w.gpu_addr);
            mm_argtable_set_addr(at_, 3, L.gate_proj.s.gpu_addr);
            mm_argtable_set_addr(at_, 4, L.gate_proj.b.gpu_addr);
            mm_argtable_set_addr(at_, 5, L.up_proj.w.gpu_addr);
            mm_argtable_set_addr(at_, 6, L.up_proj.s.gpu_addr);
            mm_argtable_set_addr(at_, 7, L.up_proj.b.gpu_addr);
            mm_argtable_set_addr(at_, 8, s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (I + 3u) >> 2, (B + 7u) >> 3, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
            enc_mlx8_linear(s_mlp_g_.gpu_addr, L.down_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u);
        } else if (B <= mb_max_b_) {
            enc_mlx8_linear_nohsum(s_norm_.gpu_addr, L.gate_proj, 0, s_mlp_g_.gpu_addr, B, 1u);
            enc_mlx8_linear_nohsum(s_norm_.gpu_addr, L.up_proj,   0, s_mlp_u_.gpu_addr, B, 1u);
            mm_enc_barrier(ctx_);
            HsumParams hp{B, I, I >> 5};
            mm_enc_set_pipeline(ctx_, p_silu_pair_hsum_);
            mm_argtable_set_addr(at_, 0, s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_mlp_u_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_x_hsum_.gpu_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &hp, sizeof(hp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, ((I >> 5) + 7u) >> 3, B, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            enc_mlx8_linear_nohsum(s_mlp_g_.gpu_addr, L.down_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u);
        } else if (B <= 64u) {
            // Move 37 R9: Uniform SK=4 Parallel Single-Tile Split-K Gate+Up -> Fused splitk_reduce_gu_silu!
            const uint32_t SK = std::min(split_k_, 4u);
            enc_mlx8_splitk_part(s_norm_.gpu_addr, L.gate_proj, s_splitk_.gpu_addr,  B, 1u, SK);
            enc_mlx8_splitk_part(s_norm_.gpu_addr, L.up_proj,   s_splitk2_.gpu_addr, B, 1u, SK);
            mm_enc_barrier(ctx_);
            SplitKParams sp{B, I, H, 1u, SK};
            mm_enc_set_pipeline(ctx_, p_splitk_gu_silu_);
            mm_argtable_set_addr(at_, 0, s_splitk_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_splitk2_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &sp, sizeof(sp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, (B * I) >> 2, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            enc_mlx8_linear(s_mlp_g_.gpu_addr, L.down_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u);
        } else if (B >= 192u && prefill_mode_ == 2) {
            // Move 37 R7: Fused rms_norm_bf16_i8g64 already quantized X; gate+up -> fused silu_pair_quant_int8_g64 -> down_proj!
            enc_mlx8_int8_linear_prequant(L.gate_proj, 0, s_mlp_g_.gpu_addr, B, 1u, is_ultra_);
            enc_mlx8_int8_linear_prequant(L.up_proj,   0, s_mlp_u_.gpu_addr, B, 1u, is_ultra_);
            mm_enc_barrier(ctx_);
            enc_silu_pair_quant_int8(s_mlp_g_.gpu_addr, s_mlp_u_.gpu_addr, B, I);
            mm_enc_barrier(ctx_);
            enc_mlx8_int8_linear_prequant(L.down_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u, true);
        } else if (B >= 192u && prefill_mode_ == 1) {
            enc_mlx8_linear(s_norm_.gpu_addr, L.gate_proj, 0, s_mlp_g_.gpu_addr, B, 1u);
            enc_mlx8_linear(s_norm_.gpu_addr, L.up_proj,   0, s_mlp_u_.gpu_addr, B, 1u);
            mm_enc_barrier(ctx_);
            PairElemParams pp{B * I};
            mm_enc_set_pipeline(ctx_, p_silu_pair_);
            mm_argtable_set_addr(at_, 0, s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_, 1, s_mlp_u_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pp, sizeof(pp)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_threads(ctx_, (pp.n + 3u) >> 2, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            enc_mlx8_linear(s_mlp_g_.gpu_addr, L.down_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u);
        } else if (B >= 192u) {
            // Parallel dual-buffer dequant + parallel 128x128xdyn NAX for gate & up!
            DequantMlx8Params dp{I, H};
            uint32_t total_g = I * (H >> 6);
            uint64_t dpa = mm_push_constants(ctx_, &dp, sizeof(dp));
            mm_enc_set_pipeline(ctx_, p_deq_mlx8_);
            mm_argtable_set_addr(at_, 0, L.gate_proj.w.gpu_addr); mm_argtable_set_addr(at_, 1, L.gate_proj.s.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.gate_proj.b.gpu_addr); mm_argtable_set_addr(at_, 3, s_w_deq_.gpu_addr);
            mm_argtable_set_addr(at_, 4, dpa);
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (total_g + 63u) >> 6, 1, 1, 256, 1, 1);
            mm_argtable_set_addr(at_, 0, L.up_proj.w.gpu_addr); mm_argtable_set_addr(at_, 1, L.up_proj.s.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.up_proj.b.gpu_addr); mm_argtable_set_addr(at_, 3, s_w_deq2_.gpu_addr);
            mm_argtable_set_addr(at_, 4, dpa);
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (total_g + 63u) >> 6, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            enc_bf16_linear(s_norm_.gpu_addr, s_w_deq_.gpu_addr,  0, s_mlp_g_.gpu_addr, B, I, H, 1u);
            enc_bf16_linear(s_norm_.gpu_addr, s_w_deq2_.gpu_addr, 0, s_mlp_u_.gpu_addr, B, I, H, 1u);
            mm_enc_barrier(ctx_);
            PairElemParams pp{B * I};
            mm_enc_set_pipeline(ctx_, p_silu_pair_);
            mm_argtable_set_addr(at_, 0, s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_, 1, s_mlp_u_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pp, sizeof(pp)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_threads(ctx_, (pp.n + 3u) >> 2, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            enc_mlx8_linear(s_mlp_g_.gpu_addr, L.down_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u);
        } else {
            enc_mlx8_linear(s_norm_.gpu_addr, L.gate_proj, 0, s_mlp_g_.gpu_addr, B, 1u);
            enc_mlx8_linear(s_norm_.gpu_addr, L.up_proj,   0, s_mlp_u_.gpu_addr, B, 1u);
            mm_enc_barrier(ctx_);
            PairElemParams pp{B * I};
            mm_enc_set_pipeline(ctx_, p_silu_pair_);
            mm_argtable_set_addr(at_, 0, s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_, 1, s_mlp_u_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_mlp_g_.gpu_addr); mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pp, sizeof(pp)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_threads(ctx_, (pp.n + 3u) >> 2, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            enc_mlx8_linear(s_mlp_g_.gpu_addr, L.down_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u);
        }
        mm_enc_barrier(ctx_);
    }

    void encode_capture_tap(uint32_t B, int tap_idx) {
        mm_enc_copy_buf(ctx_, s_hidden_.buf, s_hidden_.offset,
                        s_df_cap_h_[tap_idx].buf, s_df_cap_h_[tap_idx].offset,
                        (size_t)B * Qwen38Config::H * 2);
        mm_enc_barrier(ctx_);
    }

    void encode_target(uint32_t B, uint32_t toks_per_slot, int slot, uint32_t start_pos,
                       bool compute_all_logits, bool capture_dflash_h, bool verify_mode, bool tree_mode = false, uint32_t tree_n_prim = 1u, uint32_t topk_req = 0u,
                       const VarSlotLayout* var_lay = nullptr, bool skip_embed = false, bool use_mrope = false) {
        constexpr uint32_t H = Qwen38Config::H;
        if (!skip_embed) {
            EmbedParams ep{B, H};
            mm_enc_set_pipeline(ctx_, p_embed_);
            mm_argtable_set_addr(at_, 0, s_tok_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 1, weights_.embed_tokens.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &ep, sizeof(ep)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        for (int l = 0; l < (int)Qwen38Config::NUM_LAYERS; ++l) {
            encode_one_layer(l, B, toks_per_slot, slot, start_pos, verify_mode, tree_mode, tree_n_prim, var_lay, use_mrope);
            if (capture_dflash_h && weights_.dflash.loaded) {
                for (int t = 0; t < 5; ++t) {
                    if (Qwen38Config::DF_TAPS[t] == l) encode_capture_tap(B, t);
                }
            }
        }

        uint32_t lB = compute_all_logits ? B : 1u;
        uint64_t h_src = s_hidden_.gpu_addr + (compute_all_logits ? 0ull : ((uint64_t)(B - 1u) * H * 2));
        if (lB <= 5u) {
            enc_rms_norm_hsum(h_src, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, lB, H);
            mm_enc_barrier(ctx_);
            enc_mlx8_linear_nohsum(s_norm_.gpu_addr, weights_.lm_head, 0, s_logits_.gpu_addr, lB, 0u);
        } else {
            enc_rms_norm(h_src, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, lB, H);
            mm_enc_barrier(ctx_);
            enc_mlx8_linear(s_norm_.gpu_addr, weights_.lm_head, 0, s_logits_.gpu_addr, lB, 0u);
        }
        mm_enc_barrier(ctx_);
        if (topk_req >= 1u && topk_req <= 64u) {
            enc_topk_dyn(s_logits_.gpu_addr, lB, topk_req);
        } else {
            last_topk_k_ = 0u;
            enc_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, s_out_margin_.gpu_addr, lB);
        }
    }

    void encode_target_batched_prefill(uint32_t B_tot, const VarSlotLayout& var_lay,
                                       bool capture_dflash_h, uint32_t topk_req = 0u) {
        constexpr uint32_t H = Qwen38Config::H;
        {
            EmbedParams ep{B_tot, H};
            mm_enc_set_pipeline(ctx_, p_embed_);
            mm_argtable_set_addr(at_, 0, s_tok_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 1, weights_.embed_tokens.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &ep, sizeof(ep)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        for (int l = 0; l < (int)Qwen38Config::NUM_LAYERS; ++l) {
            encode_one_layer(l, B_tot, 1u, 0, 0u, false, false, 1u, &var_lay);
            if (capture_dflash_h && weights_.dflash.loaded) {
                for (int t = 0; t < 5; ++t) {
                    if (Qwen38Config::DF_TAPS[t] == l) encode_capture_tap(B_tot, t);
                }
            }
        }
        uint32_t lB = var_lay.n_streams;
        for (uint32_t i = 0; i < lB; ++i) {
            uint32_t last_r = var_lay.off[i] + var_lay.cnt[i] - 1u;
            mm_enc_copy_buf(ctx_, s_hidden_.buf, s_hidden_.offset + (size_t)last_r * H * 2,
                            s_mlp_g_.buf, s_mlp_g_.offset + (size_t)i * H * 2, (size_t)H * 2);
        }
        mm_enc_barrier(ctx_);
        if (lB <= 5u) {
            enc_rms_norm_hsum(s_mlp_g_.gpu_addr, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, lB, H);
            mm_enc_barrier(ctx_);
            enc_mlx8_linear_nohsum(s_norm_.gpu_addr, weights_.lm_head, 0, s_logits_.gpu_addr, lB, 0u);
        } else {
            enc_rms_norm(s_mlp_g_.gpu_addr, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, lB, H);
            mm_enc_barrier(ctx_);
            enc_mlx8_linear(s_norm_.gpu_addr, weights_.lm_head, 0, s_logits_.gpu_addr, lB, 0u);
        }
        mm_enc_barrier(ctx_);
        if (topk_req >= 1u && topk_req <= 64u) {
            enc_topk_dyn(s_logits_.gpu_addr, lB, topk_req);
        } else {
            last_topk_k_ = 0u;
            enc_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, s_out_margin_.gpu_addr, lB);
        }
    }

    void encode_gdn_commit_prefix(int slot, uint32_t n_commit, uint32_t row_off) {
        uint32_t mask = gdn_cur_buf_[slot] ? (1u << slot) : 0u;
        GdnParams gp{n_commit, n_commit, (uint32_t)slot, row_off, mask, mask, num_slots_,
                     Qwen38Config::GDN_CONV_DIM, Qwen38Config::GDN_IN_ALL_DIM, gdn_conv_stride_, gdn_ssm_stride_, Qwen38Config::RMS_EPS};
        uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));
        for (uint32_t v = 0; v < Qwen38Config::NUM_GDN_LAYERS; ++v) {
            mm_enc_set_pipeline(ctx_, p_gdn_conv_commit_);
            mm_argtable_set_addr(at_, 0, ver_conv_x_[v].gpu_addr);
            mm_argtable_set_addr(at_, 1, gdn_conv_[v].gpu_addr);
            mm_argtable_set_addr(at_, 2, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 80u, 1, 1, 128, 1, 1);

            mm_enc_set_pipeline(ctx_, p_gdn_rec_);
            mm_argtable_set_addr(at_, 0, ver_q_[v].gpu_addr);
            mm_argtable_set_addr(at_, 1, ver_k_[v].gpu_addr);
            mm_argtable_set_addr(at_, 2, ver_v_[v].gpu_addr);
            mm_argtable_set_addr(at_, 3, ver_gb_[v].gpu_addr);
            mm_argtable_set_addr(at_, 4, gdn_ssm_[v].gpu_addr);
            mm_argtable_set_addr(at_, 5, gdn_ssm_[v].gpu_addr);
            mm_argtable_set_addr(at_, 6, s_slot_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 7, 0ull);
            mm_argtable_set_addr(at_, 8, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 48u, 32u, 1, 128, 1, 1);
        }
        mm_enc_barrier(ctx_);
    }

    void encode_dflash_ingest(int slot, uint32_t row_off, uint32_t count, uint32_t start_pos) {
        constexpr uint32_t H = Qwen38Config::H;
        const auto& DF = weights_.dflash;
        {
            DFlashConcatParams cp{count, H};
            mm_enc_set_pipeline(ctx_, p_df_concat5_);
            for (int k = 0; k < 5; ++k) mm_argtable_set_addr(at_, k, s_df_cap_h_[k].gpu_addr + (uint64_t)row_off * H * 2);
            mm_argtable_set_addr(at_, 5, s_df_concat_.gpu_addr);
            mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, count, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        enc_q4_linear(s_df_concat_.gpu_addr, DF.fc_w, 0, s_df_ctx_proj_.gpu_addr, count, 1u);
        mm_enc_barrier(ctx_);
        enc_rms_norm(s_df_ctx_proj_.gpu_addr, DF.hidden_norm.gpu_addr, s_df_ctx_norm_.gpu_addr, count, H);
        mm_enc_barrier(ctx_);

        for (uint32_t l = 0; l < Qwen38Config::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            uint64_t k_ring = df_k_ring_[l].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;
            uint64_t v_ring = df_v_ring_[l].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;
            enc_q4_linear(s_df_ctx_norm_.gpu_addr, DL.k_proj, 0, s_df_ctx_kv_.gpu_addr, count, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlash2HeadParams hp{count, Qwen38Config::DF_KV_HEADS, start_pos, 1u, DF_RING, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qk_prep_);
                mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, k_ring);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &hp, sizeof(hp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::DF_KV_HEADS, count, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q4_linear(s_df_ctx_norm_.gpu_addr, DL.v_proj, 0, s_df_ctx_kv_.gpu_addr, count, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlash2HeadParams hp{count, Qwen38Config::DF_KV_HEADS, start_pos, 1u, DF_RING, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_v_ring_);
                mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, v_ring);
                mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &hp, sizeof(hp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen38Config::DF_KV_HEADS, count, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
        }
    }

    void dflash_ingest_captured(int slot, uint32_t row_off, uint32_t count, uint32_t start_pos) {
        if (count == 0 || !weights_.dflash.loaded) return;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_dflash_ingest(slot, row_off, count, start_pos);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void encode_tree_kv_commit(int slot, uint32_t tree_idx, uint32_t start_pos, uint32_t n_commit) {
        size_t copy_bytes = (size_t)n_commit * Qwen38Config::FA_HEAD_DIM * 2;
        uint32_t kv_base = slot_kv_base_[slot];
        for (uint32_t v = 0; v < Qwen38Config::NUM_FA_LAYERS; ++v) {
            for (uint32_t h = 0; h < Qwen38Config::FA_KV_HEADS; ++h) {
                size_t dst_off = ((size_t)h * kv_pool_tokens_ + kv_base + start_pos) * Qwen38Config::FA_HEAD_DIM * 2;
                size_t src_off = ((size_t)tree_idx * Qwen38Config::FA_KV_HEADS + h) * 8u * Qwen38Config::FA_HEAD_DIM * 2;
                mm_enc_copy_buf(ctx_, s_tree_k_[v].buf, s_tree_k_[v].offset + src_off,
                                fa_k_cache_[v].buf, fa_k_cache_[v].offset + dst_off, copy_bytes);
                mm_enc_copy_buf(ctx_, s_tree_v_[v].buf, s_tree_v_[v].offset + src_off,
                                fa_v_cache_[v].buf, fa_v_cache_[v].offset + dst_off, copy_bytes);
            }
        }
        mm_enc_barrier(ctx_);
    }

    void encode_dflash_ingest_gather(uint32_t tot_cnt) {
        if (tot_cnt == 0 || !weights_.dflash.loaded) return;
        constexpr uint32_t H = Qwen38Config::H;
        const auto& DF = weights_.dflash;
        {
            DFlashConcatParams cp{tot_cnt, H};
            mm_enc_set_pipeline(ctx_, p_df_concat5_gather_);
            for (int k = 0; k < 5; ++k) mm_argtable_set_addr(at_, k, s_df_cap_h_[k].gpu_addr);
            mm_argtable_set_addr(at_, 5, s_df_ing_rows_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_df_concat_.gpu_addr);
            mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, tot_cnt, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        enc_q4_linear(s_df_concat_.gpu_addr, DF.fc_w, 0, s_df_ctx_proj_.gpu_addr, tot_cnt, 1u);
        mm_enc_barrier(ctx_);
        enc_rms_norm(s_df_ctx_proj_.gpu_addr, DF.hidden_norm.gpu_addr, s_df_ctx_norm_.gpu_addr, tot_cnt, H);
        mm_enc_barrier(ctx_);

        DFlash2ScatterParams sp{tot_cnt, Qwen38Config::DF_KV_HEADS, DF_RING, df_kv_stride_, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
        uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
        for (uint32_t l = 0; l < Qwen38Config::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            enc_q4_linear(s_df_ctx_norm_.gpu_addr, DL.k_proj, 0, s_df_ctx_kv_.gpu_addr, tot_cnt, 1u);
            mm_enc_barrier(ctx_);
            mm_enc_set_pipeline(ctx_, p_df_k_scatter_);
            mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
            mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_df_ing_slots_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_df_ing_pos_.gpu_addr);
            mm_argtable_set_addr(at_, 4, df_k_ring_[l].gpu_addr);
            mm_argtable_set_addr(at_, 5, spa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen38Config::DF_KV_HEADS, tot_cnt, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            enc_q4_linear(s_df_ctx_norm_.gpu_addr, DL.v_proj, 0, s_df_ctx_kv_.gpu_addr, tot_cnt, 1u);
            mm_enc_barrier(ctx_);
            mm_enc_set_pipeline(ctx_, p_df_v_scatter_);
            mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_df_ing_slots_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_df_ing_pos_.gpu_addr);
            mm_argtable_set_addr(at_, 3, df_v_ring_[l].gpu_addr);
            mm_argtable_set_addr(at_, 4, spa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen38Config::DF_KV_HEADS, tot_cnt, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
        }
    }

    void flush_slot_pending(int slot) {
        bool need_solo    = (pending_solo_cnt_[slot] > 0);
        bool need_tkv     = (pending_tree_kv_cnt_[slot] > 0);
        bool need_gdn     = (pending_gdn_commit_[slot] > 0);
        bool need_df      = (pending_df_cnt_[slot] > 0 && weights_.dflash.loaded);
        bool need_solo_df = (pending_solo_df_cnt_[slot] > 0 && weights_.dflash.loaded);
        if (!need_solo && !need_tkv && !need_gdn && !need_df && !need_solo_df) return;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (need_solo) { encode_solo_commit(slot); }
        if (need_tkv) { encode_tree_kv_commit(slot, pending_tree_kv_src_[slot], pending_tree_kv_pos_[slot], pending_tree_kv_cnt_[slot]); pending_tree_kv_cnt_[slot] = 0; }
        if (need_gdn) { encode_gdn_commit_prefix(slot, pending_gdn_commit_[slot], pending_gdn_row_off_[slot]); pending_gdn_commit_[slot] = 0; }
        if (need_df)  { encode_dflash_ingest(slot, pending_df_row_off_[slot], pending_df_cnt_[slot], pending_df_pos_[slot]); pending_df_cnt_[slot] = 0; }
        if (need_solo_df) {
            uint32_t cnt = pending_solo_df_cnt_[slot];
            uint32_t* rows_p  = static_cast<uint32_t*>(s_df_ing_rows_.cpu_ptr);
            int32_t*  slots_p = static_cast<int32_t*>(s_df_ing_slots_.cpu_ptr);
            uint32_t* pos_p   = static_cast<uint32_t*>(s_df_ing_pos_.cpu_ptr);
            for (uint32_t k = 0; k < cnt; ++k) {
                rows_p[k]  = (uint32_t)pending_solo_nodes_[slot][k];
                slots_p[k] = slot;
                pos_p[k]   = pending_solo_pos_[slot] + k;
            }
            pending_solo_df_cnt_[slot] = 0;
            encode_dflash_ingest_gather(cnt);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }
    void flush_all_pending() { for (uint32_t s = 0; s < num_slots_; ++s) flush_slot_pending((int)s); }

    void encode_flush_all_pending() {
        for (uint32_t s = 0; s < num_slots_; ++s) {
            if (pending_solo_cnt_[s] > 0) encode_solo_commit((int)s);
            if (pending_tree_kv_cnt_[s] > 0) {
                encode_tree_kv_commit((int)s, pending_tree_kv_src_[s], pending_tree_kv_pos_[s], pending_tree_kv_cnt_[s]);
                pending_tree_kv_cnt_[s] = 0;
            }
            if (pending_gdn_commit_[s] > 0) {
                encode_gdn_commit_prefix((int)s, pending_gdn_commit_[s], pending_gdn_row_off_[s]);
                pending_gdn_commit_[s] = 0;
            }
        }
        if (!weights_.dflash.loaded) return;
        // Move 37 R3 + Prompt 4: Batched multi-slot DFlash2 context ingest (handles DFlash2 + SoloSpec + N-Gram!)
        for (uint32_t s = 0; s < num_slots_; ++s) {
            if (pending_df_cnt_[s] > PREFILL_CHUNK) {
                encode_dflash_ingest((int)s, pending_df_row_off_[s], pending_df_cnt_[s], pending_df_pos_[s]);
                pending_df_cnt_[s] = 0;
            }
        }
        uint32_t tot_cnt = 0;
        uint32_t* rows_p  = static_cast<uint32_t*>(s_df_ing_rows_.cpu_ptr);
        int32_t*  slots_p = static_cast<int32_t*>(s_df_ing_slots_.cpu_ptr);
        uint32_t* pos_p   = static_cast<uint32_t*>(s_df_ing_pos_.cpu_ptr);
        for (uint32_t s = 0; s < num_slots_; ++s) {
            uint32_t scnt = pending_solo_df_cnt_[s];
            if (scnt > 0 && tot_cnt + scnt <= PREFILL_CHUNK) {
                for (uint32_t k = 0; k < scnt; ++k) {
                    rows_p[tot_cnt]  = (uint32_t)pending_solo_nodes_[s][k];
                    slots_p[tot_cnt] = (int32_t)s;
                    pos_p[tot_cnt]   = pending_solo_pos_[s] + k;
                    ++tot_cnt;
                }
                pending_solo_df_cnt_[s] = 0;
            }
            uint32_t cnt = pending_df_cnt_[s];
            if (cnt == 0) continue;
            if (tot_cnt + cnt > PREFILL_CHUNK) {
                encode_dflash_ingest((int)s, pending_df_row_off_[s], cnt, pending_df_pos_[s]);
                pending_df_cnt_[s] = 0;
                continue;
            }
            for (uint32_t k = 0; k < cnt; ++k) {
                rows_p[tot_cnt]  = pending_df_row_off_[s] + k;
                slots_p[tot_cnt] = (int32_t)s;
                pos_p[tot_cnt]   = pending_df_pos_[s] + k;
                ++tot_cnt;
            }
            pending_df_cnt_[s] = 0;
        }
        encode_dflash_ingest_gather(tot_cnt);
    }

    void dflash2_draft_block(int slot, int32_t anchor_tok, uint32_t start_pos) {
        constexpr uint32_t BS = Qwen38Config::DF_BLOCK;
        constexpr uint32_t K  = BS - 1u;
        constexpr uint32_t H  = Qwen38Config::H;
        const auto& DF = weights_.dflash;

        uint8_t* dst = static_cast<uint8_t*>(s_df_res_.cpu_ptr);
        const uint8_t* emb_a = static_cast<const uint8_t*>(weights_.embed_tokens.cpu_ptr) + (size_t)anchor_tok * H * 2;
        const uint8_t* emb_m = static_cast<const uint8_t*>(weights_.embed_tokens.cpu_ptr) + (size_t)Qwen38Config::DF_MASK_TOKEN * H * 2;
        std::memcpy(dst, emb_a, H * 2);
        for (uint32_t i = 1; i < BS; ++i) std::memcpy(dst + (size_t)i * H * 2, emb_m, H * 2);

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_flush_all_pending();

        for (uint32_t l = 0; l < Qwen38Config::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            uint64_t k_ring = df_k_ring_[l].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;
            uint64_t v_ring = df_v_ring_[l].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;

            if (l == 0) {
                enc_rms_norm(s_df_res_.gpu_addr, DL.input_norm.gpu_addr, s_df_norm_.gpu_addr, BS, H);
                mm_enc_barrier(ctx_);
            } else {
                const auto& PL = DF.layers[l - 1];
                DraftConvParams cp{BS, H, Qwen38Config::DF_CONV_GROUP, Qwen38Config::DF_CONV_GROUPS, BS, 1u, 1u, Qwen38Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
                mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, PL.mlp_conv_base.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 4, DL.input_norm.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_bf16_linear(s_df_norm_.gpu_addr, DL.attn_conv_proj.gpu_addr, 0, s_df_cproj_.gpu_addr, BS, Qwen38Config::DF_CONV_PROJ, H, 1u);
            mm_enc_barrier(ctx_);
            {
                DraftConvParams cp{BS, H, Qwen38Config::DF_CONV_GROUP, Qwen38Config::DF_CONV_GROUPS, BS, 0u, 0u, Qwen38Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_prep_);
                mm_argtable_set_addr(at_, 0, s_df_norm_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_cout_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_q4_linear(s_df_cout_.gpu_addr, DL.qkv_proj, 0, s_df_qkv_.gpu_addr, BS, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlash2HeadParams qp{BS, 48u, start_pos, 0u, DF_RING, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qkv_prep_);
                mm_argtable_set_addr(at_, 0, s_df_qkv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_df_v_.gpu_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &qp, sizeof(qp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 48u, BS, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                DFlash2AttnParams ap{BS, start_pos, Qwen38Config::DF_WINDOW, DF_RING, 1.0f / std::sqrt(128.0f)};
                bool use_r4 = (start_pos >= 512u);
                mm_enc_set_pipeline(ctx_, use_r4 ? p_df_sdpa_r4_ : p_df_sdpa_blk_);
                mm_argtable_set_addr(at_, 0, s_df_q_rot_.gpu_addr); mm_argtable_set_addr(at_, 1, k_ring);
                mm_argtable_set_addr(at_, 2, v_ring); mm_argtable_set_addr(at_, 3, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_df_v_.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_aout_.gpu_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, Qwen38Config::DF_Q_HEADS, use_r4 ? ((BS + 3u) >> 2) : 1u, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_q4_linear(s_df_aout_.gpu_addr, DL.o_proj, 0, s_df_branch_.gpu_addr, BS, 1u);
            mm_enc_barrier(ctx_);

            {
                DraftConvParams cp{BS, H, Qwen38Config::DF_CONV_GROUP, Qwen38Config::DF_CONV_GROUPS, BS, 1u, 1u, Qwen38Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
                mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 4, DL.post_norm.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_bf16_linear(s_df_norm_.gpu_addr, DL.mlp_conv_proj.gpu_addr, 0, s_df_cproj_.gpu_addr, BS, Qwen38Config::DF_CONV_PROJ, H, 1u);
            mm_enc_barrier(ctx_);
            {
                DraftConvParams cp{BS, H, Qwen38Config::DF_CONV_GROUP, Qwen38Config::DF_CONV_GROUPS, BS, 0u, 0u, Qwen38Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_prep_);
                mm_argtable_set_addr(at_, 0, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_cout_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q4_gu_silu(s_df_cout_.gpu_addr, DL.gate_proj, DL.up_proj, s_df_mlp_.gpu_addr, BS);
            mm_enc_barrier(ctx_);
            enc_q4_linear(s_df_mlp_.gpu_addr, DL.down_proj, 0, s_df_branch_.gpu_addr, BS, 1u);
            mm_enc_barrier(ctx_);
        }

        {
            const auto& LL = DF.layers[Qwen38Config::DF_LAYERS - 1];
            DraftConvParams cp{BS, H, Qwen38Config::DF_CONV_GROUP, Qwen38Config::DF_CONV_GROUPS, BS, 1u, 1u, Qwen38Config::RMS_EPS};
            mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
            mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
            mm_argtable_set_addr(at_, 2, LL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
            mm_argtable_set_addr(at_, 4, DF.final_norm.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        // Draft-only Q4_0 lm_head (715 MB, 100% lossless since target verify uses untouched MLX8 lm_head!)
        uint64_t pred_h = s_df_norm_.gpu_addr + (uint64_t)H * 2;
        if (use_q4_draft_head_) enc_q4_linear(pred_h, DF.lm_head_q4, 0, s_df_logits_.gpu_addr, K, 0u);
        else                    enc_mlx8_linear(pred_h, weights_.lm_head, 0, s_df_logits_.gpu_addr, K, 0u);
        enc_bf16_linear(pred_h, DF.sel_hidden_proj.gpu_addr, 0, s_df_sel_h_.gpu_addr, K, Qwen38Config::DF_SEL_RANK, H, 1u);
        mm_enc_barrier(ctx_);

        {
            uint32_t chunks = (Qwen38Config::VOCAB_SIZE + 1023u) / 1024u;
            ArgmaxParams tp{K, Qwen38Config::VOCAB_SIZE, chunks};
            uint64_t tpa = mm_push_constants(ctx_, &tp, sizeof(tp));
            mm_enc_set_pipeline(ctx_, p_topk16_1_);
            mm_argtable_set_addr(at_, 0, s_df_logits_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_topk_pv_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_df_topk_pi_.gpu_addr); mm_argtable_set_addr(at_, 3, tpa);
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, chunks, K, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_topk16_2_);
            mm_argtable_set_addr(at_, 0, s_df_topk_pv_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_topk_pi_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_df_topk_val_.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_topk_id_.gpu_addr);
            mm_argtable_set_addr(at_, 4, tpa);
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, K, 1, 1, 256, 1, 1);
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void dflash2_draft_batch(const int32_t* slots, const int32_t* anchor_toks,
                             const uint32_t* start_pos_arr, uint32_t B_streams,
                             uint32_t K_pred = Qwen38Config::DF_BLOCK - 1u) {
        constexpr uint32_t BS = Qwen38Config::DF_BLOCK;
        uint32_t K = std::clamp<uint32_t>(K_pred, 1u, BS - 1u);
        constexpr uint32_t H  = Qwen38Config::H;
        const auto& DF = weights_.dflash;
        uint32_t B_tot = B_streams * BS;
        uint32_t K_tot = B_streams * K;

        uint8_t* dst = static_cast<uint8_t*>(s_df_res_.cpu_ptr);
        const uint8_t* emb_m = static_cast<const uint8_t*>(weights_.embed_tokens.cpu_ptr) + (size_t)Qwen38Config::DF_MASK_TOKEN * H * 2;
        uint32_t* pos_p = static_cast<uint32_t*>(s_df_pos_ids_.cpu_ptr);
        int32_t* sl_p   = static_cast<int32_t*>(s_df_stream_slots_.cpu_ptr);
        uint32_t* ce_p  = static_cast<uint32_t*>(s_df_ctx_ends_.cpu_ptr);
        for (uint32_t s = 0; s < B_streams; ++s) {
            sl_p[s] = slots[s]; ce_p[s] = start_pos_arr[s];
            const uint8_t* emb_a = static_cast<const uint8_t*>(weights_.embed_tokens.cpu_ptr) + (size_t)anchor_toks[s] * H * 2;
            uint8_t* blk_dst = dst + (size_t)(s * BS) * H * 2;
            std::memcpy(blk_dst, emb_a, H * 2);
            pos_p[s * BS] = start_pos_arr[s];
            for (uint32_t i = 1; i < BS; ++i) {
                std::memcpy(blk_dst + (size_t)i * H * 2, emb_m, H * 2);
                pos_p[s * BS + i] = start_pos_arr[s] + i;
            }
        }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_flush_all_pending();

        for (uint32_t l = 0; l < Qwen38Config::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            if (l == 0) {
                enc_rms_norm(s_df_res_.gpu_addr, DL.input_norm.gpu_addr, s_df_norm_.gpu_addr, B_tot, H);
                mm_enc_barrier(ctx_);
            } else {
                const auto& PL = DF.layers[l - 1];
                DraftConvParams cp{B_tot, H, Qwen38Config::DF_CONV_GROUP, Qwen38Config::DF_CONV_GROUPS, BS, 1u, 1u, Qwen38Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
                mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, PL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 4, DL.input_norm.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_bf16_linear(s_df_norm_.gpu_addr, DL.attn_conv_proj.gpu_addr, 0, s_df_cproj_.gpu_addr, B_tot, Qwen38Config::DF_CONV_PROJ, H, 1u);
            mm_enc_barrier(ctx_);
            {
                DraftConvParams cp{B_tot, H, Qwen38Config::DF_CONV_GROUP, Qwen38Config::DF_CONV_GROUPS, BS, 0u, 0u, Qwen38Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_prep_);
                mm_argtable_set_addr(at_, 0, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_cout_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_q4_linear(s_df_cout_.gpu_addr, DL.qkv_proj, 0, s_df_qkv_.gpu_addr, B_tot, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlash2HeadParams qp{B_tot, 48u, 0u, 0u, DF_RING, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qkv_batch_);
                mm_argtable_set_addr(at_, 0, s_df_qkv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_df_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_v_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &qp, sizeof(qp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 48u, B_tot, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                DFlash2BatchAttnParams ap{B_streams, BS, Qwen38Config::DF_WINDOW, DF_RING, df_kv_stride_, 1.0f / std::sqrt(128.0f)};
                uint32_t max_ce = 0u;
                for (uint32_t si = 0; si < B_streams; ++si) max_ce = std::max(max_ce, start_pos_arr[si]);
                bool use_r4 = (max_ce >= 512u);
                mm_enc_set_pipeline(ctx_, use_r4 ? p_df_sdpa_batch_r4_ : p_df_sdpa_batch_blk_);
                mm_argtable_set_addr(at_, 0, s_df_q_rot_.gpu_addr); mm_argtable_set_addr(at_, 1, df_k_ring_[l].gpu_addr);
                mm_argtable_set_addr(at_, 2, df_v_ring_[l].gpu_addr); mm_argtable_set_addr(at_, 3, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_df_v_.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_stream_slots_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_ctx_ends_.gpu_addr); mm_argtable_set_addr(at_, 7, s_df_aout_.gpu_addr);
                mm_argtable_set_addr(at_, 8, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, Qwen38Config::DF_Q_HEADS, use_r4 ? ((B_tot + 3u) >> 2) : B_streams, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_q4_linear(s_df_aout_.gpu_addr, DL.o_proj, 0, s_df_branch_.gpu_addr, B_tot, 1u);
            mm_enc_barrier(ctx_);

            {
                DraftConvParams cp{B_tot, H, Qwen38Config::DF_CONV_GROUP, Qwen38Config::DF_CONV_GROUPS, BS, 1u, 1u, Qwen38Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
                mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 4, DL.post_norm.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_bf16_linear(s_df_norm_.gpu_addr, DL.mlp_conv_proj.gpu_addr, 0, s_df_cproj_.gpu_addr, B_tot, Qwen38Config::DF_CONV_PROJ, H, 1u);
            mm_enc_barrier(ctx_);
            {
                DraftConvParams cp{B_tot, H, Qwen38Config::DF_CONV_GROUP, Qwen38Config::DF_CONV_GROUPS, BS, 0u, 0u, Qwen38Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_prep_);
                mm_argtable_set_addr(at_, 0, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_cout_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q4_gu_silu(s_df_cout_.gpu_addr, DL.gate_proj, DL.up_proj, s_df_mlp_.gpu_addr, B_tot);
            mm_enc_barrier(ctx_);
            enc_q4_linear(s_df_mlp_.gpu_addr, DL.down_proj, 0, s_df_branch_.gpu_addr, B_tot, 1u);
            mm_enc_barrier(ctx_);
        }

        {
            const auto& LL = DF.layers[Qwen38Config::DF_LAYERS - 1];
            DraftConvParams cp{B_tot, H, Qwen38Config::DF_CONV_GROUP, Qwen38Config::DF_CONV_GROUPS, BS, 1u, 1u, Qwen38Config::RMS_EPS};
            mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
            mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
            mm_argtable_set_addr(at_, 2, LL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
            mm_argtable_set_addr(at_, 4, DF.final_norm.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        {
            GatherPredParams gp{B_streams, H, K};
            mm_enc_set_pipeline(ctx_, p_df_gather_pred_);
            mm_argtable_set_addr(at_, 0, s_df_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_df_pred_h_.gpu_addr);
            mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &gp, sizeof(gp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, K_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        // Move 37 R7: Lossless 100K-vocab Q4_0 NAX draft shortlist + K_pred truncation (c8: 56->24 rows, 2.48x fewer vocab rows!)
        uint32_t V_df = (df_prune_v_ < Qwen38Config::VOCAB_SIZE) ? (df_prune_v_ & ~63u) : Qwen38Config::VOCAB_SIZE;
        if (use_q4_draft_head_) {
            Q4Linear lm_sub = DF.lm_head_q4; lm_sub.N = V_df;
            enc_q4_linear(s_df_pred_h_.gpu_addr, lm_sub, 0, s_df_logits_.gpu_addr, K_tot, 0u);
        } else {
            Mlx8Linear lm_sub = weights_.lm_head; lm_sub.N = V_df;
            enc_mlx8_linear(s_df_pred_h_.gpu_addr, lm_sub, 0, s_df_logits_.gpu_addr, K_tot, 0u);
        }
        enc_bf16_linear(s_df_pred_h_.gpu_addr, DF.sel_hidden_proj.gpu_addr, 0, s_df_sel_h_.gpu_addr, K_tot, Qwen38Config::DF_SEL_RANK, H, 1u);
        mm_enc_barrier(ctx_);

        {
            uint32_t chunks = (V_df + 1023u) / 1024u;
            ArgmaxParams tp{K_tot, V_df, chunks};
            uint64_t tpa = mm_push_constants(ctx_, &tp, sizeof(tp));
            mm_enc_set_pipeline(ctx_, p_topk16_1_);
            mm_argtable_set_addr(at_, 0, s_df_logits_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_topk_pv_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_df_topk_pi_.gpu_addr); mm_argtable_set_addr(at_, 3, tpa);
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, chunks, K_tot, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_topk16_2_);
            mm_argtable_set_addr(at_, 0, s_df_topk_pv_.gpu_addr); mm_argtable_set_addr(at_, 1, s_df_topk_pi_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_df_topk_val_.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_topk_id_.gpu_addr);
            mm_argtable_set_addr(at_, 4, tpa);
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, K_tot, 1, 1, 256, 1, 1);
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    // Move 37 R3: GPU-Resident Prefix Pool Save/Restore via mm_enc_copy_buf (1-3 ms vs 500+ ms CPU memcpy, 0 heap bloat!)
    // Capped at prefix_max_ctx_ (32768 -> max 2 GiB/slot) and bypassed for multimodal prompts!
    void save_prefix_snapshot(int slot) {
        if (slot_is_multimodal_[slot]) return;
        uint32_t len = slot_seq_len_[slot];
        if (len < 128 || len > prefix_max_ctx_) return;
        for (uint32_t pi = 0; pi < MAX_PREFIX_SLOTS; ++pi) {
            if (prefix_pool_[pi].len == len && prefix_pool_[pi].tokens == slot_tokens_[slot]) {
                prefix_pool_[pi].lru_seq = ++prefix_lru_clock_;
                return;
            }
        }
        // Pick an empty slot or LRU victim
        uint32_t victim = 0;
        for (uint32_t pi = 0; pi < MAX_PREFIX_SLOTS; ++pi) {
            if (prefix_pool_[pi].len == 0) { victim = pi; break; }
            if (prefix_pool_[pi].lru_seq < prefix_pool_[victim].lru_seq) victim = pi;
        }
        ensure_prefix_slot_alloc(victim);
        auto& snap = prefix_pool_[victim];
        snap.tokens = slot_tokens_[slot];
        snap.len = len;
        snap.lru_seq = ++prefix_lru_clock_;
        snap.df_len = (weights_.dflash.loaded && slot_df_len_[slot] == len) ? std::min(len, DF_RING) : 0u;

        size_t head_bytes = (size_t)len * Qwen38Config::FA_HEAD_DIM * 2;
        size_t pcap_bytes = (size_t)prefix_max_ctx_ * Qwen38Config::FA_HEAD_DIM * 2;
        uint32_t kv_base  = slot_kv_base_[slot];
        uint32_t cur_slot = (uint32_t)slot + (gdn_cur_buf_[slot] ? num_slots_ : 0u);

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (uint32_t v = 0; v < Qwen38Config::NUM_FA_LAYERS; ++v) {
            for (uint32_t h = 0; h < Qwen38Config::FA_KV_HEADS; ++h) {
                size_t src_off = ((size_t)h * kv_pool_tokens_ + kv_base) * Qwen38Config::FA_HEAD_DIM * 2;
                size_t dst_off = (size_t)h * pcap_bytes;
                mm_enc_copy_buf(ctx_, fa_k_cache_[v].buf, fa_k_cache_[v].offset + src_off,
                                snap.fa_k[v].buf, snap.fa_k[v].offset + dst_off, head_bytes);
                mm_enc_copy_buf(ctx_, fa_v_cache_[v].buf, fa_v_cache_[v].offset + src_off,
                                snap.fa_v[v].buf, snap.fa_v[v].offset + dst_off, head_bytes);
            }
        }
        for (uint32_t v = 0; v < Qwen38Config::NUM_GDN_LAYERS; ++v) {
            mm_enc_copy_buf(ctx_, gdn_conv_[v].buf, gdn_conv_[v].offset + (size_t)cur_slot * gdn_conv_stride_ * 2,
                            snap.gdn_conv[v].buf, snap.gdn_conv[v].offset, (size_t)gdn_conv_stride_ * 2);
            mm_enc_copy_buf(ctx_, gdn_ssm_[v].buf, gdn_ssm_[v].offset + (size_t)cur_slot * gdn_ssm_stride_ * 4,
                            snap.gdn_ssm[v].buf, snap.gdn_ssm[v].offset, (size_t)gdn_ssm_stride_ * 4);
        }
        if (snap.df_len > 0) {
            for (uint32_t l = 0; l < Qwen38Config::DF_LAYERS; ++l) {
                mm_enc_copy_buf(ctx_, df_k_ring_[l].buf, df_k_ring_[l].offset + (size_t)slot * df_kv_stride_ * 2,
                                snap.df_k[l].buf, snap.df_k[l].offset, (size_t)df_kv_stride_ * 2);
                mm_enc_copy_buf(ctx_, df_v_ring_[l].buf, df_v_ring_[l].offset + (size_t)slot * df_kv_stride_ * 2,
                                snap.df_v[l].buf, snap.df_v[l].offset, (size_t)df_kv_stride_ * 2);
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void encode_zero_gdn_slot(int slot) {
        uint32_t nc = (uint32_t)((size_t)gdn_conv_stride_ * 2 / 16);
        uint32_t ns = (uint32_t)((size_t)gdn_ssm_stride_ * 4 / 16);
        struct { uint32_t n; } pc{nc}, ps{ns};
        uint64_t pca = mm_push_constants(ctx_, &pc, sizeof(pc));
        uint64_t psa = mm_push_constants(ctx_, &ps, sizeof(ps));
        mm_enc_set_pipeline(ctx_, p_zero_buf_u4_r9_);
        for (uint32_t v = 0; v < Qwen38Config::NUM_GDN_LAYERS; ++v) {
            mm_argtable_set_addr(at_, 0, gdn_conv_[v].gpu_addr + (size_t)slot * gdn_conv_stride_ * 2);
            mm_argtable_set_addr(at_, 1, pca);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, nc, 1, 1, 256, 1, 1);
            mm_argtable_set_addr(at_, 0, gdn_ssm_[v].gpu_addr + (size_t)slot * gdn_ssm_stride_ * 4);
            mm_argtable_set_addr(at_, 1, psa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, ns, 1, 1, 256, 1, 1);
        }
    }

    void encode_restore_prefix_snapshot(int slot, const PrefixSlot& snap) {
        size_t head_bytes = (size_t)snap.len * Qwen38Config::FA_HEAD_DIM * 2;
        size_t pcap_bytes = (size_t)prefix_max_ctx_ * Qwen38Config::FA_HEAD_DIM * 2;
        uint32_t kv_base  = slot_kv_base_[slot];
        gdn_cur_buf_[slot] = 0;
        for (uint32_t v = 0; v < Qwen38Config::NUM_FA_LAYERS; ++v) {
            for (uint32_t h = 0; h < Qwen38Config::FA_KV_HEADS; ++h) {
                size_t src_off = (size_t)h * pcap_bytes;
                size_t dst_off = ((size_t)h * kv_pool_tokens_ + kv_base) * Qwen38Config::FA_HEAD_DIM * 2;
                mm_enc_copy_buf(ctx_, snap.fa_k[v].buf, snap.fa_k[v].offset + src_off,
                                fa_k_cache_[v].buf, fa_k_cache_[v].offset + dst_off, head_bytes);
                mm_enc_copy_buf(ctx_, snap.fa_v[v].buf, snap.fa_v[v].offset + src_off,
                                fa_v_cache_[v].buf, fa_v_cache_[v].offset + dst_off, head_bytes);
            }
        }
        for (uint32_t v = 0; v < Qwen38Config::NUM_GDN_LAYERS; ++v) {
            mm_enc_copy_buf(ctx_, snap.gdn_conv[v].buf, snap.gdn_conv[v].offset,
                            gdn_conv_[v].buf, gdn_conv_[v].offset + (size_t)slot * gdn_conv_stride_ * 2,
                            (size_t)gdn_conv_stride_ * 2);
            mm_enc_copy_buf(ctx_, snap.gdn_ssm[v].buf, snap.gdn_ssm[v].offset,
                            gdn_ssm_[v].buf, gdn_ssm_[v].offset + (size_t)slot * gdn_ssm_stride_ * 4,
                            (size_t)gdn_ssm_stride_ * 4);
        }
        if (weights_.dflash.loaded && snap.df_len > 0) {
            for (uint32_t l = 0; l < Qwen38Config::DF_LAYERS; ++l) {
                mm_enc_copy_buf(ctx_, snap.df_k[l].buf, snap.df_k[l].offset,
                                df_k_ring_[l].buf, df_k_ring_[l].offset + (size_t)slot * df_kv_stride_ * 2,
                                (size_t)df_kv_stride_ * 2);
                mm_enc_copy_buf(ctx_, snap.df_v[l].buf, snap.df_v[l].offset,
                                df_v_ring_[l].buf, df_v_ring_[l].offset + (size_t)slot * df_kv_stride_ * 2,
                                (size_t)df_kv_stride_ * 2);
            }
        }
    }

    void restore_prefix_snapshot(int slot, const PrefixSlot& snap) {
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_restore_prefix_snapshot(slot, snap);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    MMContext* ctx_ = nullptr;
    MMArgTable* at_ = nullptr;
    std::unique_ptr<MetalArena> w_arena_;
    std::unique_ptr<MetalArena> solo_arena_;
    std::unique_ptr<MetalArena> kv_arena_;
    std::unique_ptr<MetalArena> s_arena_;
    bool is_ultra_ = false;
    std::unique_ptr<MetalArena> p_arena_;
    Qwen38Weights weights_;

    uint32_t max_ctx_ = 262144;
    uint32_t num_slots_ = MAX_SLOTS;
    uint32_t kv_sub_ctx_ = 32768;
    uint32_t max_subs_per_slot_ = 8;
    uint32_t kv_num_sub_ = 16;
    uint32_t kv_pool_tokens_ = 524288;
    uint32_t prefix_max_ctx_ = 32768;
    uint32_t gdn_conv_stride_ = 0, gdn_ssm_stride_ = 0, df_kv_stride_ = 0;
    uint32_t gdn_id_[Qwen38Config::NUM_LAYERS] = {};
    uint32_t fa_id_[Qwen38Config::NUM_LAYERS]  = {};

    int32_t  kv_sub_owner_[MAX_SUB_SLOTS] = {};
    uint32_t slot_kv_sub_start_[MAX_SLOTS] = {};
    uint32_t slot_kv_sub_cnt_[MAX_SLOTS] = {};
    uint32_t slot_kv_base_[MAX_SLOTS] = {};
    uint32_t slot_kv_cap_[MAX_SLOTS] = {};
    int32_t  slot_rope_delta_[MAX_SLOTS] = {};
    bool     slot_is_multimodal_[MAX_SLOTS] = {};

    uint32_t slot_seq_len_[MAX_SLOTS] = {};
    uint32_t slot_df_len_[MAX_SLOTS] = {};
    int      gdn_cur_buf_[MAX_SLOTS] = {};
    uint32_t pending_gdn_commit_[MAX_SLOTS] = {};
    uint32_t pending_tree_kv_cnt_[MAX_SLOTS] = {};
    uint32_t pending_tree_kv_src_[MAX_SLOTS] = {};
    uint32_t pending_tree_kv_pos_[MAX_SLOTS] = {};
    uint32_t pending_gdn_row_off_[MAX_SLOTS] = {};
    uint32_t pending_df_row_off_[MAX_SLOTS] = {};
    uint32_t pending_df_pos_[MAX_SLOTS] = {};
    uint32_t pending_df_cnt_[MAX_SLOTS] = {};
    uint32_t pending_solo_cnt_[MAX_SLOTS] = {};
    uint32_t pending_solo_df_cnt_[MAX_SLOTS] = {};
    uint32_t pending_solo_pos_[MAX_SLOTS] = {};
    uint8_t  pending_solo_nodes_[MAX_SLOTS][32] = {};
    uint32_t ngram_cooldown_[MAX_SLOTS] = {};
    uint8_t  ngram_streak_[MAX_SLOTS] = {};
    std::vector<int32_t> slot_tokens_[MAX_SLOTS];
    bool pending_snap_slot_[MAX_SLOTS] = {};
    PrefixSlot prefix_pool_[MAX_PREFIX_SLOTS];
    uint64_t prefix_lru_clock_ = 0;

    bool dflash_enabled_ = true;
    int  draft_mode_ = 3; // 0=none, 1=dflash2, 2=solospec, 3=auto
    bool solo_q4_draft_ = true;
    bool solo_trace_ = false;
    bool ngram_enabled_ = true;
    bool use_q4_draft_head_ = true;
    bool use_bayes_pruner_ = true;
    float dflash_tau_ = 0.0f;
    // Move 37 R3: Online self-calibrating verify latency table (ms) for B=1..8 + Tree BR=2/4!
    uint32_t max_tree_br_ = 4u;
    uint32_t split_k_ = 4u;
    bool use_gdn_wy_ = true;
    int prefill_mode_ = 2;
    float t_verify_ema_[9] = {0.0f, 51.7f, 51.5f, 51.6f, 53.2f, 55.0f, 57.1f, 57.6f, 58.0f};
    float t_ver_2_ema_ = 61.8f;
    float t_ver_4_ema_ = 74.9f;
    uint32_t ver_2_samples_ = 0u, ver_4_samples_ = 0u;
    uint32_t verify_scale_inited_ = 0u;
    float t_prop_ema_ = 6.5f;
    uint32_t c8_max_b_ = 32u;
    bool c4_tree_enabled_ = false;
    uint32_t mb_max_b_ = 5u;
    int hetero_batch_ = 0; // Move 37 R7: Heterogeneous Per-Stream Marginal-Gain Bayes Packing (100% lossless!)
    float t_ver_b16_ema_ = 61.9f, t_ver_b32_ema_ = 75.8f, t_ver_b64_ema_ = 98.0f, t_df_b_ema_ = 9.5f;
    uint32_t ver_b16_cal_ = 0u, ver_b32_cal_ = 0u;
    uint32_t df_prune_v_ = 151936u; // Move 37 R7: Lossless 100K Q4_0 DFlash2 draft shortlist (2.48x faster draft lm_head + topk16!)
    int fa_pf_mode_ = 1;
    float slot_acc_num_[MAX_SLOTS] = {};
    float slot_conf_den_[MAX_SLOTS] = {};
    float slot_cal_[MAX_SLOTS] = {};
    DFlashStats df_stats_;

    MMPipeline* p_first_touch_ = nullptr;
    MMPipeline* p_embed_ = nullptr;
    MMPipeline* p_rms_norm_ = nullptr;
    MMPipeline* p_rms_norm_hsum_ = nullptr;
    MMPipeline* p_silu_pair_ = nullptr;
    MMPipeline* p_silu_pair_hsum_ = nullptr;
    MMPipeline* p_bf16_mb_ = nullptr;
    MMPipeline* p_bf16_nax_ = nullptr;
    MMPipeline* p_bf16_nax_64x128_ = nullptr;
    MMPipeline* p_bf16_nax_m32_ = nullptr;
    MMPipeline* p_bf16_nax_m16_ = nullptr;
    MMPipeline* p_q8_mb_ = nullptr;
    MMPipeline* p_q8_gu_mb_ = nullptr;
    MMPipeline* p_q4_mb_ = nullptr;
    MMPipeline* p_q4_gu_mb_ = nullptr;
    MMPipeline* p_q4_nax_m8_ = nullptr;
    MMPipeline* p_q4_nax_m16_ = nullptr;
    MMPipeline* p_q4_nax_m32_ = nullptr;
    MMPipeline* p_mlx8_mb_ = nullptr;
    MMPipeline* p_mlx8_mb_2r_ = nullptr;
    MMPipeline* p_mlx8_gu_mb_ = nullptr;
    MMPipeline* p_mlx8_nax_m16_ = nullptr;
    MMPipeline* p_mlx8_nax_m32_ = nullptr;
    MMPipeline* p_mlx8_nax_m32_n128_ = nullptr;
    MMPipeline* p_mlx8_nax_prefill_ = nullptr;
    MMPipeline* p_mlx8_bn32_m8_ = nullptr;
    MMPipeline* p_mlx8_bn32_m16_ = nullptr;
    MMPipeline* p_mlx8_bn32_m32_ = nullptr;
    MMPipeline* p_mlx8_bn32_m64_ = nullptr;
    MMPipeline* p_mlx8_bn16_m8_ = nullptr;
    MMPipeline* p_mlx8_bn16_m16_ = nullptr;
    MMPipeline* p_mlx8_bn16_m32_ = nullptr;
    MMPipeline* p_mlx8_bn16_m64_ = nullptr;
    MMPipeline* p_mlx8_bn32_sk_m8_ = nullptr;
    MMPipeline* p_mlx8_bn32_sk_m16_ = nullptr;
    MMPipeline* p_mlx8_bn32_sk_m32_ = nullptr;
    MMPipeline* p_mlx8_bn32_sk_m64_ = nullptr;
    MMPipeline* p_mlx8_bn16_sk_m8_ = nullptr;
    MMPipeline* p_mlx8_bn16_sk_m16_ = nullptr;
    MMPipeline* p_mlx8_bn16_sk_m32_ = nullptr;
    MMPipeline* p_mlx8_bn16_sk_m64_ = nullptr;
    MMPipeline* p_splitk_red_ = nullptr;
    MMPipeline* p_splitk_gu_silu_ = nullptr;
    MMPipeline* p_deq_mlx8_ = nullptr;
    MMPipeline* p_x_hsum_ = nullptr;
    MMPipeline* p_argmax1_ = nullptr;
    MMPipeline* p_argmax2_ = nullptr;
    MMPipeline* p_topk16_1_ = nullptr;
    MMPipeline* p_topk16_2_ = nullptr;
    MMPipeline* p_gdn_conv_ = nullptr;
    MMPipeline* p_gdn_conv_pf_ = nullptr;
    MMPipeline* p_gdn_gb_ = nullptr;
    MMPipeline* p_gdn_rec_ = nullptr;
    MMPipeline* p_gdn_rec_pf_ = nullptr;
    MMPipeline* p_gdn_rec_4dv_ = nullptr;
    MMPipeline* p_gdn_norm_gate_ = nullptr;
    MMPipeline* p_gdn_save_x_ = nullptr;
    MMPipeline* p_gdn_conv_commit_ = nullptr;
    MMPipeline* p_fa_prep_ = nullptr;
    MMPipeline* p_fa_prep_mrope_ = nullptr;
    MMPipeline* p_fa_dec_ = nullptr;
    MMPipeline* p_fa_prefill_ = nullptr;
    MMPipeline* p_fa_prep_tree_ = nullptr;
    MMPipeline* p_fa_dec_tree_ = nullptr;
    MMPipeline* p_df_concat5_ = nullptr;
    MMPipeline* p_df_concat5_gather_ = nullptr;
    MMPipeline* p_df_conv_prep_ = nullptr;
    MMPipeline* p_df_conv_fin_ = nullptr;
    MMPipeline* p_df_qk_prep_ = nullptr;
    MMPipeline* p_df_v_ring_ = nullptr;
    MMPipeline* p_df_k_scatter_ = nullptr;
    MMPipeline* p_df_v_scatter_ = nullptr;
    MMPipeline* p_df_sdpa_ = nullptr;
    MMPipeline* p_df_qk_batch_ = nullptr;
    MMPipeline* p_df_sdpa_batch_ = nullptr;
    MMPipeline* p_df_gather_pred_ = nullptr;
    MMPipeline* p_q4_bn32_m8_ = nullptr, *p_q4_bn32_m16_ = nullptr, *p_q4_bn32_m32_ = nullptr, *p_q4_bn32_m64_ = nullptr;
    MMPipeline* p_q4_bn32_sk_m8_ = nullptr, *p_q4_bn32_sk_m16_ = nullptr, *p_q4_bn32_sk_m32_ = nullptr, *p_q4_bn32_sk_m64_ = nullptr;
    MMPipeline* p_df_qkv_prep_ = nullptr, *p_df_qkv_batch_ = nullptr;
    MMPipeline* p_df_sdpa_blk_ = nullptr, *p_df_sdpa_batch_blk_ = nullptr;
    MMPipeline* p_gdn_wy_prep_ = nullptr, *p_gdn_wy_scan_ = nullptr;
    MMPipeline* p_mlx8_64x64_db_ = nullptr, *p_mlx8_128x64_sb_ = nullptr;
    MMPipeline* p_quant_i8_ = nullptr, *p_mlx8_i8_64_ = nullptr, *p_mlx8_i8_128_ = nullptr;
    MMPipeline* p_quant_q4_ = nullptr, *p_bf16_m32_solo_ = nullptr, *p_solo_rms1e5_ = nullptr, *p_solo_vocab_post_ = nullptr;
    MMPipeline* p_fa_prep_solo_ = nullptr, *p_fa_dec_solo_ = nullptr, *p_fa_commit_path_ = nullptr;
    MMPipeline* p_gdn_conv_solo_ = nullptr, *p_gdn_rec_solo_ = nullptr, *p_gdn_conv_commit_path_ = nullptr, *p_gdn_ssm_commit_path_ = nullptr;
    MMPipeline* p_solo_topk1_ = nullptr, *p_solo_topk2_ = nullptr, *p_lt_ln_mw_ = nullptr, *p_lt_scores_ = nullptr;
    MMPipeline* p_quant_i8_g32_ = nullptr, *p_q4_i8_m32_ = nullptr, *p_q4_i8_sk_m32_ = nullptr;
    MMPipeline* p_lora_a_sk_ = nullptr, *p_gdn_rec_solodraft_4dv_ = nullptr, *p_rms_norm_i8g32_ = nullptr;
    MMPipeline* p_q4_i8_bk128_m32_ = nullptr, *p_q4_i8_bk128_sk_m32_ = nullptr, *p_mlx8_bn64_sk_m32_ = nullptr;
    MMPipeline* p_q4_i8_bk64_db_m32_ = nullptr, *p_q4_i8_bk64_db_sk_m32_ = nullptr;
    MMPipeline* p_topk_s1_ = nullptr, *p_topk_s2_ = nullptr;
    MMPipeline* p_fa_prefill_sk_ = nullptr, *p_fa_prefill_sk_red_ = nullptr, *p_fa_prefill_gqa30_ = nullptr;
    MMPipeline* p_df_sdpa_r4_ = nullptr, *p_df_sdpa_batch_r4_ = nullptr;
    MMPipeline* p_silu_quant_i8_ = nullptr, *p_rms_quant_i8_ = nullptr;
    MMPipeline* p_gdn_norm_gate_i8_ = nullptr, *p_fa_prefill_bk128_ = nullptr;
    MMPipeline* p_mlx8_bn32_bk64_db_sk_m8_ = nullptr, *p_mlx8_bn32_bk64_db_sk_m16_ = nullptr, *p_mlx8_bn32_bk64_db_sk_m32_ = nullptr, *p_mlx8_bn32_bk64_db_sk_m64_ = nullptr;
    MMPipeline* p_mlx8_bn64_bk64_sk_m16_8sg_ = nullptr, *p_mlx8_bn64_bk64_sk_m32_8sg_ = nullptr, *p_mlx8_bn64_bk64_sk_m64_8sg_ = nullptr, *p_mlx8_bn64_bk64_m64_8sg_ = nullptr;
    MMPipeline* p_zero_buf_u4_r9_ = nullptr;
    uint32_t last_topk_k_ = 0u;

    Slice s_solo_k_[Qwen38Config::NUM_FA_LAYERS], s_solo_v_[Qwen38Config::NUM_FA_LAYERS];
    Slice s_solo_lora_tmp_, s_solo_topk_pv_, s_solo_topk_pi_, s_solo_topk_pmax_, s_solo_topk_psum_;
    Slice s_solo_ids_, s_solo_lp_, s_solo_none0_, s_lt_norm_, s_lt_raw_, s_lt_hp_, s_lt_mhm_, s_lt_scores_;

    Slice fa_k_cache_[Qwen38Config::NUM_FA_LAYERS], fa_v_cache_[Qwen38Config::NUM_FA_LAYERS];
    Slice s_tree_k_[Qwen38Config::NUM_FA_LAYERS], s_tree_v_[Qwen38Config::NUM_FA_LAYERS];
    Slice gdn_conv_[Qwen38Config::NUM_GDN_LAYERS], gdn_ssm_[Qwen38Config::NUM_GDN_LAYERS];
    Slice ver_conv_x_[Qwen38Config::NUM_GDN_LAYERS], ver_q_[Qwen38Config::NUM_GDN_LAYERS];
    Slice ver_k_[Qwen38Config::NUM_GDN_LAYERS], ver_v_[Qwen38Config::NUM_GDN_LAYERS], ver_gb_[Qwen38Config::NUM_GDN_LAYERS];
    Slice df_k_ring_[Qwen38Config::DF_LAYERS], df_v_ring_[Qwen38Config::DF_LAYERS];

    Slice s_w_deq_, s_w_deq2_, s_x_hsum_, s_splitk_, s_splitk2_, s_gdn_conv_tmp_;
    Slice s_tok_ids_, s_slot_ids_, s_pos_ids_, s_pos_3d_;
    Slice s_hidden_, s_norm_, s_proj_;
    Slice s_gdn_q_, s_gdn_k_, s_gdn_v_, s_gdn_gb_, s_gdn_y_;
    Slice s_attn_out_, s_fa_q_, s_fa_gate_, s_mlp_g_, s_mlp_u_;
    Slice s_logits_, s_part_val_, s_part_val2_, s_part_idx_, s_out_tok_, s_out_margin_;

    Slice s_df_cap_h_[5];
    Slice s_df_concat_, s_df_ctx_proj_, s_df_ctx_norm_, s_df_ctx_kv_;
    Slice s_df_res_, s_df_norm_, s_df_cproj_, s_df_cout_, s_df_branch_;
    Slice s_df_qkv_, s_df_q_, s_df_q_rot_, s_df_k_, s_df_k_rot_, s_df_v_, s_df_aout_, s_df_mlp_;
    Slice s_df_pred_h_, s_df_pos_ids_, s_df_stream_slots_, s_df_ctx_ends_;
    Slice s_df_ing_rows_, s_df_ing_slots_, s_df_ing_pos_;
    Slice s_df_logits_, s_df_topk_val_, s_df_topk_id_, s_df_topk_pv_, s_df_topk_pi_, s_df_sel_h_;
};

} // namespace qwen38
