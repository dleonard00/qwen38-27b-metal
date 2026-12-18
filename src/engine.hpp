#pragma once
#include <algorithm>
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
};
struct FaPrepParams {
    uint32_t B, q_heads, kv_heads, head_dim, qkv_dim, max_ctx, q_head_major, slot_stride;
    float rope_theta, eps;
};
struct FaAttnParams {
    uint32_t B, start_pos, slot, q_heads, kv_heads, max_ctx, slot_stride;
    float scale;
};
struct DFlashConcatParams { uint32_t B, H; };
struct DraftConvParams { uint32_t B, H, group_size, num_groups, block_size, side, has_norm; float eps; };
struct DFlash2HeadParams { uint32_t B, n_heads, start_pos, write_kv, ring_cap; float eps, rope_theta; };
struct DFlash2ScatterParams { uint32_t B, n_heads, ring_cap, kv_stride; float eps, rope_theta; };
struct DFlash2AttnParams { uint32_t q_len, ctx_end, window, ring_cap; float scale; };
struct DFlash2BatchAttnParams { uint32_t B_streams, block_size, window, ring_cap, kv_stride; float scale; };
struct GatherPredParams { uint32_t B_streams, H; };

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
    Slice fa_k[Qwen38Config::NUM_FA_LAYERS];
    Slice fa_v[Qwen38Config::NUM_FA_LAYERS];
    Slice gdn_conv[Qwen38Config::NUM_GDN_LAYERS];
    Slice gdn_ssm[Qwen38Config::NUM_GDN_LAYERS];
    Slice df_k[Qwen38Config::DF_LAYERS];
    Slice df_v[Qwen38Config::DF_LAYERS];
};

class Qwen38Engine {
public:
    static constexpr uint32_t MAX_SLOTS        = 4;
    static constexpr uint32_t MAX_PREFIX_SLOTS = 2;
    static constexpr uint32_t PREFILL_CHUNK    = 2048;
    static constexpr uint32_t MAX_VERIFY_B     = 32;
    static constexpr uint32_t DF_RING          = 2048;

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
        dp(p_fa_prep_); dp(p_fa_dec_); dp(p_fa_prefill_); dp(p_fa_prep_tree_); dp(p_fa_dec_tree_);
        dp(p_df_concat5_); dp(p_df_concat5_gather_); dp(p_df_conv_prep_); dp(p_df_conv_fin_);
        dp(p_df_qk_prep_); dp(p_df_v_ring_); dp(p_df_k_scatter_); dp(p_df_v_scatter_);
        dp(p_df_sdpa_); dp(p_df_qk_batch_); dp(p_df_sdpa_batch_); dp(p_df_gather_pred_);
        p_arena_.reset();
        w_arena_.reset();
        s_arena_.reset();
        mm_destroy(ctx_);
        ctx_ = nullptr;
    }

    bool init(const std::string& model_dir, const std::string& metallib_path,
              const std::string& dflash_dir = "", uint32_t max_ctx = 32768, uint32_t num_slots = MAX_SLOTS) {
        mm_set_qos_interactive();
        auto t0 = std::chrono::steady_clock::now();
        max_ctx_ = max_ctx;
        num_slots_ = std::min(num_slots, MAX_SLOTS);

        ctx_ = mm_init(metallib_path.c_str());
        if (!ctx_) return false;

        MMDeviceInfo di{};
        mm_get_device_info(ctx_, &di);
        fprintf(stderr, "[qwen38] Device: %s (%.1f GiB RAM, Metal4=%u)\n",
                di.device_name, (double)di.memory_size / (1024.0 * 1024.0 * 1024.0), di.supports_metal4);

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
        p_mlx8_bn16_m8_     = load_p("gemm_mlx8_bn16_bk128_m8");
        p_mlx8_bn16_m16_    = load_p("gemm_mlx8_bn16_bk128_m16");
        p_mlx8_bn16_m32_    = load_p("gemm_mlx8_bn16_bk128_m32");
        p_mlx8_bn32_sk_m8_  = load_p("gemm_mlx8_bn32_bk128_sk_m8");
        p_mlx8_bn32_sk_m16_ = load_p("gemm_mlx8_bn32_bk128_sk_m16");
        p_mlx8_bn32_sk_m32_ = load_p("gemm_mlx8_bn32_bk128_sk_m32");
        p_mlx8_bn16_sk_m8_  = load_p("gemm_mlx8_bn16_bk128_sk_m8");
        p_mlx8_bn16_sk_m16_ = load_p("gemm_mlx8_bn16_bk128_sk_m16");
        p_mlx8_bn16_sk_m32_ = load_p("gemm_mlx8_bn16_bk128_sk_m32");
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

        if (!p_first_touch_ || !p_mlx8_mb_ || !p_mlx8_bn32_m8_ || !p_mlx8_bn16_m8_ || !p_mlx8_bn32_sk_m8_ || !p_gdn_conv_pf_ || !p_gdn_rec_4dv_ || !p_fa_prefill_ || !p_df_sdpa_batch_) return false;
        at_ = mm_argtable_create(ctx_, 16);

        w_arena_ = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, 40ull << 30, false, false);
        if (!weights_.load(model_dir, dflash_dir, *w_arena_, p_first_touch_)) return false;

        build_layer_maps();

        s_arena_ = std::make_unique<MetalArena>(ctx_, 2ull << 30, 0, false, false);
        alloc_runtime_buffers();
        s_arena_->commit_and_first_touch(p_first_touch_);

        // Lazy GPU-resident prefix pool (committed to residency, NOT first-touched -> 0 RSS/0 ms at cold start!)
        p_arena_ = std::make_unique<MetalArena>(ctx_, 512ull << 20, 0, false, false);
        alloc_prefix_pool();
        mm_residency_commit(ctx_);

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

        auto t1 = std::chrono::steady_clock::now();
        fprintf(stderr, "[qwen38] Ready in %.2fs (weights=%.2f GiB, runtime=%.2f GiB, dflash2=%s, tree_br=%u, max_ctx=%u, slots=%u)\n",
                std::chrono::duration<double>(t1 - t0).count(),
                (double)w_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)s_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                dflash_enabled() ? "ON" : "OFF", max_tree_br_, max_ctx_, num_slots_);
        return true;
    }

    uint32_t max_ctx() const { return max_ctx_; }
    uint32_t seq_len(int slot) const { return slot_seq_len_[slot]; }
    bool dflash_enabled() const { return dflash_enabled_ && weights_.dflash.loaded; }
    const DFlashStats& dflash_stats() const { return df_stats_; }
    const float* last_logits(uint32_t row = 0) const {
        return static_cast<const float*>(s_logits_.cpu_ptr) + (uint64_t)row * Qwen38Config::VOCAB_SIZE;
    }

    void reset_slot(int slot) {
        slot_seq_len_[slot] = 0;
        slot_df_len_[slot] = 0;
        pending_df_cnt_[slot] = 0;
        pending_gdn_commit_[slot] = 0;
        pending_gdn_row_off_[slot] = 0;
        gdn_cur_buf_[slot] = 0;
        slot_acc_num_[slot] = 3.0f;
        slot_conf_den_[slot] = 3.1f;
        slot_cal_[slot] = 0.97f;
        slot_tokens_[slot].clear();
        for (uint32_t v = 0; v < Qwen38Config::NUM_GDN_LAYERS; ++v) {
            std::memset(static_cast<uint8_t*>(gdn_conv_[v].cpu_ptr) + (size_t)slot * gdn_conv_stride_ * 2,
                        0, (size_t)gdn_conv_stride_ * 2);
            std::memset(static_cast<uint8_t*>(gdn_ssm_[v].cpu_ptr) + (size_t)slot * gdn_ssm_stride_ * 4,
                        0, (size_t)gdn_ssm_stride_ * 4);
        }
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
        for (uint32_t i = 0; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];
        float inv_t = 1.0f / std::max(temp, 1e-5f);
        float thresh = max_l - 18.0f * std::max(temp, 1e-5f);
        d.items.reserve(256);
        for (uint32_t i = 0; i < V; ++i) {
            if (logits[i] >= thresh) d.items.emplace_back((int32_t)i, std::exp((logits[i] - max_l) * inv_t));
        }
        std::sort(d.items.begin(), d.items.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        if (top_k > 0 && (size_t)top_k < d.items.size()) d.items.resize((size_t)top_k);
        if (top_p > 0.0f && top_p < 1.0f && d.items.size() > 1) {
            double norm = 0.0; for (const auto& kv : d.items) norm += kv.second;
            double cum = 0.0; size_t keep = 1;
            for (size_t i = 0; i < d.items.size(); ++i) {
                cum += d.items[i].second / norm; keep = i + 1;
                if (cum >= (double)top_p) break;
            }
            d.items.resize(keep);
        }
        double z = 0.0; for (const auto& kv : d.items) z += kv.second;
        float inv_z = (z > 0.0) ? (float)(1.0 / z) : 1.0f;
        for (auto& kv : d.items) kv.second *= inv_z;
        return d;
    }
    static float dist_prob(const FilteredDist& d, int32_t tok) {
        for (const auto& kv : d.items) if (kv.first == tok) return kv.second;
        return 0.0f;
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
        bool compute_all_logits, bool capture_dflash_h, bool verify_mode = false
    ) {
        std::memcpy(s_tok_ids_.cpu_ptr, tokens, B * sizeof(int32_t));
        int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        for (uint32_t i = 0; i < B; ++i) { sl[i] = slot; ps[i] = start_pos + i; }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_target(B, B, slot, start_pos, compute_all_logits, capture_dflash_h, verify_mode);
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
        encode_target(B, 1u, 0, 0, true, false, false);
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
        uint32_t* cached_out = nullptr, double* prefill_ms_out = nullptr
    ) {
        auto t0 = std::chrono::steady_clock::now();
        flush_all_pending();
        reset_slot(slot);
        uint32_t N = (uint32_t)prompt.size();
        uint32_t matched = 0;

        const PrefixSlot* best_snap = nullptr;
        for (uint32_t pi = 0; pi < MAX_PREFIX_SLOTS; ++pi) {
            const auto& snap = prefix_pool_[pi];
            if (snap.len > 0 && snap.len < N && snap.len > matched) {
                if (std::memcmp(snap.tokens.data(), prompt.data(), snap.len * sizeof(int32_t)) == 0) {
                    matched = snap.len;
                    best_snap = &snap;
                }
            }
        }
        if (best_snap && matched > 0) {
            restore_prefix_snapshot(slot, *best_snap);
            slot_seq_len_[slot] = matched;
            slot_df_len_[slot] = best_snap->df_len > 0 ? matched : 0;
            slot_tokens_[slot].assign(prompt.begin(), prompt.begin() + matched);
        }

        uint32_t pos = matched;
        uint32_t df_need_from = (N > DF_RING) ? (N - DF_RING) : 0u;
        bool want_df = init_dflash && dflash_enabled();
        if (want_df && slot_df_len_[slot] < df_need_from) slot_df_len_[slot] = df_need_from;

        // Move 37 R3 Dual-Checkpoint Prefix Cache (64-tok NAX-aligned): on long prompts (N >= 512),
        // checkpoint at snap_pos = floor((N - 96) / 64) * 64 via GPU blit (1-3 ms!), so warm follow-ups
        // with a different suffix hit ~98-99% cache even when N lands past a PREFILL_CHUNK boundary!
        const uint32_t snap_pos = (N >= 512u) ? (((N - 96u) / 64u) * 64u) : 0u;
        int32_t first_argmax = 0;
        while (pos < N) {
            uint32_t rem = N - pos;
            uint32_t chunk = std::min(PREFILL_CHUNK, rem);
            bool save_near_end = false;
            if (snap_pos >= 256u && snap_pos > pos && snap_pos <= pos + chunk) {
                chunk = snap_pos - pos;
                save_near_end = true;
            }
            bool cap_df = want_df && (pos + chunk > df_need_from);
            first_argmax = forward_single_slot(slot, prompt.data() + pos, chunk, pos, false, cap_df, false);
            if (cap_df) {
                uint32_t keep_off = (pos < df_need_from) ? (df_need_from - pos) : 0u;
                uint32_t keep_cnt = chunk - keep_off;
                dflash_ingest_captured(slot, keep_off, keep_cnt, pos + keep_off);
                slot_df_len_[slot] = pos + chunk;
            }
            pos += chunk;
            slot_seq_len_[slot] = pos;
            if (save_near_end && pos < N && pos > matched) {
                slot_tokens_[slot].assign(prompt.begin(), prompt.begin() + pos);
                save_prefix_snapshot(slot);
            }
        }
        slot_tokens_[slot] = prompt;
        pending_snap_slot_[slot] = (N >= 128);

        int32_t tok = first_argmax;
        if (temp > 0.0f) {
            auto dist = build_filtered_dist(last_logits(0), Qwen38Config::VOCAB_SIZE, temp, top_k, top_p);
            tok = sample_dist(dist, rng);
        }
        auto t1 = std::chrono::steady_clock::now();
        if (cached_out) *cached_out = matched;
        if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return tok;
    }

    void commit_pending_prefix_snapshot(int slot) {
        if (slot < 0 || slot >= (int)num_slots_ || !pending_snap_slot_[slot]) return;
        pending_snap_slot_[slot] = false;
        flush_slot_pending(slot);
        save_prefix_snapshot(slot);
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

        // Unified Bayes-Optimal Decision: Global Argmax over {Linear k=0..7} U {Tree BR=2 (B=16), BR=4 (B=32)}!
        struct AltCand { double ev; uint32_t sk; int32_t tok; };
        AltCand cands[14];
        int ncands = 0;
        float cal = slot_cal_[slot];
        double best_rate = 1.0 / ((double)t_verify_ema_[1] + (double)t_prop_ema_);
        uint32_t eff_K = 0u;
        uint32_t n_br = 1u;
        double surv = 1.0, E1 = 1.0;

        for (uint32_t j = 1u; j <= K; ++j) {
            uint32_t sk = j - 1u;
            double pj = std::clamp((double)slot_confs[sk] * (double)cal, 0.02, 0.99);
            if (sk < K - 1u && max_tree_br_ >= 2u) {
                double p_rej = 1.0 - pj;
                double denom = std::max(1e-3, 1.0 - p_raw[sk]);
                double tail_ev = 1.0 + 0.35 * (double)(K - 1u - sk);
                for (int r = 0; r < 2; ++r) {
                    if (alt_ids[sk][r] != branches[0][1u + sk] && alt_probs[sk][r] > 1e-4) {
                        double p_hit = surv * p_rej * std::min(1.0, alt_probs[sk][r] / denom);
                        cands[ncands++] = {p_hit * tail_ev, sk, alt_ids[sk][r]};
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

        if (max_tree_br_ >= 2u && ncands >= 1) {
            std::sort(cands, cands + ncands, [](const AltCand& a, const AltCand& b) { return a.ev > b.ev; });
            double E2 = E1 + cands[0].ev;
            double r2 = E2 / ((double)t_ver_2_ema_ + (double)t_prop_ema_);
            double E4 = E2 + ((ncands >= 2) ? cands[1].ev : 0.0) + ((ncands >= 3) ? cands[2].ev : 0.0);
            double r4 = E4 / ((double)t_ver_4_ema_ + (double)t_prop_ema_);
            if (max_tree_br_ >= 4u && ncands >= 3 && r4 > r2 * 1.01 && r4 > best_rate * 1.015) {
                n_br = 4u; eff_K = K;
            } else if (r2 > best_rate * 1.01) {
                n_br = 2u; eff_K = K;
            }
        }

        // Build alt branches 1..n_br-1 on CPU (~0.04 ms, zero extra GPU draft pass!)
        uint64_t br_rng = rng ^ 0xA5A5A5A55A5A5A5Aull;
        for (uint32_t bi = 1; bi < n_br; ++bi) {
            uint32_t sp_sk = cands[bi - 1].sk;
            int32_t  sp_tok = cands[bi - 1].tok;
            branches[bi][0] = anchor_tok;
            for (uint32_t sk = 0; sk < sp_sk; ++sk) {
                branches[bi][1u + sk] = branches[0][1u + sk];
                if (temp > 0.0f) q_dists[bi][sk] = q_dists[0][sk];
            }
            branches[bi][1u + sp_sk] = sp_tok;
            int32_t pv = sp_tok;
            for (uint32_t sk = sp_sk + 1u; sk < K; ++sk) {
                std::pair<double, int32_t> sc[TOPK];
                score_slot(sk, pv, sc);
                if (temp <= 0.0f) {
                    branches[bi][1u + sk] = sc[0].second;
                    pv = sc[0].second;
                } else {
                    double inv_t = 1.0 / std::max((double)temp, 1e-4);
                    double best_sc = sc[0].first, sum_p = 0.0;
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
                    branches[bi][1u + sk] = q_dists[bi][sk].items[pick].first;
                    pv = branches[bi][1u + sk];
                }
            }
        }

        uint32_t eff_B = eff_K + 1u;
        auto tv0 = std::chrono::steady_clock::now();
        if (n_br == 1u) {
            forward_single_slot(slot, branches[0], eff_B, start, true, true, true);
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
            encode_target(B_tot, BS, slot, start, true, true, true, true);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
        }
        double ver_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        if (ver_ms > 2.0 && ver_ms < 500.0) {
            if (n_br == 1u && eff_B >= 1u && eff_B <= 8u) {
                if (!verify_scale_inited_) {
                    float scale = std::clamp((float)ver_ms / t_verify_ema_[eff_B], 0.25f, 3.0f);
                    for (int b = 1; b <= 8; ++b) t_verify_ema_[b] *= scale;
                    t_ver_2_ema_ *= scale;
                    t_ver_4_ema_ *= scale;
                    verify_scale_inited_ = true;
                }
                t_verify_ema_[eff_B] = 0.85f * t_verify_ema_[eff_B] + 0.15f * (float)ver_ms;
            } else if (n_br == 2u) {
                t_ver_2_ema_ = (ver_2_samples_++ == 0) ? (float)ver_ms : (0.85f * t_ver_2_ema_ + 0.15f * (float)ver_ms);
            } else if (n_br == 4u) {
                t_ver_4_ema_ = (ver_4_samples_++ == 0) ? (float)ver_ms : (0.85f * t_ver_4_ema_ + 0.15f * (float)ver_ms);
            }
        }

        // Exact Lossless Verification (bit-identical T=0 greedy & exact Leviathan-Chen T>0!)
        uint32_t win_br = 0u;
        uint32_t acc = 0u;
        uint32_t b0_acc = 0u;
        int32_t bonus = 0;
        if (temp <= 0.0f) {
            const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
            while (acc < eff_K && branches[0][1u + acc] == targ[acc]) {
                emitted_out.push_back(branches[0][1u + acc]);
                ++acc;
            }
            b0_acc = acc;
            bonus = targ[acc];
            emitted_out.push_back(bonus);
            if (n_br > 1u && acc < K) {
                for (uint32_t bi = 1; bi < n_br; ++bi) {
                    bool pfx_ok = true;
                    for (uint32_t j = 0; j < acc; ++j) if (branches[bi][1u + j] != branches[0][1u + j]) { pfx_ok = false; break; }
                    if (pfx_ok && branches[bi][1u + acc] == bonus) {
                        win_br = bi;
                        uint32_t base = bi * BS;
                        ++acc;
                        while (acc < K && branches[bi][1u + acc] == targ[base + acc]) {
                            emitted_out.push_back(branches[bi][1u + acc]);
                            ++acc;
                        }
                        bonus = targ[base + acc];
                        emitted_out.push_back(bonus);
                        break;
                    }
                }
            }
        } else {
            bool rejected = false;
            for (uint32_t i = 0; i < eff_K; ++i) {
                auto p_dist = build_filtered_dist(last_logits(i), Qwen38Config::VOCAB_SIZE, temp, top_k, top_p);
                int32_t dtok = branches[0][1u + i];
                float pv = dist_prob(p_dist, dtok);
                float qv = dist_prob(q_dists[0][i], dtok);
                float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                if (rand_u01(rng) <= ratio) {
                    emitted_out.push_back(dtok);
                    ++acc;
                } else {
                    b0_acc = acc;
                    bonus = sample_residual(p_dist, q_dists[0][i], rng);
                    emitted_out.push_back(bonus);
                    rejected = true;
                    if (n_br > 1u) {
                        for (uint32_t bi = 1; bi < n_br; ++bi) {
                            bool pfx_ok = true;
                            for (uint32_t j = 0; j < acc; ++j) if (branches[bi][1u + j] != branches[0][1u + j]) { pfx_ok = false; break; }
                            if (pfx_ok && branches[bi][1u + acc] == bonus) {
                                win_br = bi;
                                uint32_t base = bi * BS;
                                ++acc;
                                bool rej2 = false;
                                for (uint32_t m = acc; m < K; ++m) {
                                    auto p2 = build_filtered_dist(last_logits(base + m), Qwen38Config::VOCAB_SIZE, temp, top_k, top_p);
                                    int32_t dt2 = branches[bi][1u + m];
                                    float pv2 = dist_prob(p2, dt2);
                                    float qv2 = dist_prob(q_dists[bi][m], dt2);
                                    float rat2 = (qv2 > 0.0f) ? std::min(1.0f, pv2 / qv2) : 0.0f;
                                    if (rand_u01(rng) <= rat2) {
                                        emitted_out.push_back(dt2);
                                        ++acc;
                                    } else {
                                        bonus = sample_residual(p2, q_dists[bi][m], rng);
                                        emitted_out.push_back(bonus);
                                        rej2 = true;
                                        break;
                                    }
                                }
                                if (!rej2) {
                                    auto p_last = build_filtered_dist(last_logits(base + K), Qwen38Config::VOCAB_SIZE, temp, top_k, top_p);
                                    bonus = sample_dist(p_last, rng);
                                    emitted_out.push_back(bonus);
                                }
                                break;
                            }
                        }
                    }
                    break;
                }
            }
            if (!rejected) {
                b0_acc = acc;
                auto p_last = build_filtered_dist(last_logits(eff_K), Qwen38Config::VOCAB_SIZE, temp, top_k, top_p);
                bonus = sample_dist(p_last, rng);
                emitted_out.push_back(bonus);
            }
        }

        // Exact State Commit (copy <= 8 FA KV rows only if win_br > 0, zero-copy GDN swap if win_br==0 && full accept!)
        uint32_t n_commit = acc + 1u;
        if (win_br > 0u) {
            size_t copy_bytes = (size_t)n_commit * Qwen38Config::FA_HEAD_DIM * 2;
            for (uint32_t v = 0; v < Qwen38Config::NUM_FA_LAYERS; ++v) {
                uint16_t* kd = static_cast<uint16_t*>(fa_k_cache_[v].cpu_ptr) + (size_t)slot * fa_kv_stride_;
                uint16_t* vd = static_cast<uint16_t*>(fa_v_cache_[v].cpu_ptr) + (size_t)slot * fa_kv_stride_;
                const uint16_t* ks = static_cast<const uint16_t*>(s_tree_k_[v].cpu_ptr);
                const uint16_t* vs = static_cast<const uint16_t*>(s_tree_v_[v].cpu_ptr);
                for (uint32_t h = 0; h < Qwen38Config::FA_KV_HEADS; ++h) {
                    size_t dst_off = ((size_t)h * max_ctx_ + start) * Qwen38Config::FA_HEAD_DIM;
                    size_t src_off = ((size_t)(win_br - 1u) * Qwen38Config::FA_KV_HEADS + h) * 8u * Qwen38Config::FA_HEAD_DIM;
                    std::memcpy(kd + dst_off, ks + src_off, copy_bytes);
                    std::memcpy(vd + dst_off, vs + src_off, copy_bytes);
                }
            }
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

    // Batched c2..c4 Lossless DFlash2 Block-8 Speculative Step (up to B=32 via direct MLX8 NAX!)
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
        uint32_t B_tot = B_streams * BS;

        uint32_t starts[MAX_SLOTS];
        for (uint32_t s = 0; s < B_streams; ++s) starts[s] = slot_seq_len_[slots[s]];

        dflash2_draft_batch(slots, anchor_toks, starts, B_streams);

        const float* tk_vals    = static_cast<const float*>(s_df_topk_val_.cpu_ptr);
        const int32_t* tk_ids   = static_cast<const int32_t*>(s_df_topk_id_.cpu_ptr);
        const uint16_t* g_all   = static_cast<const uint16_t*>(s_df_sel_h_.cpu_ptr);
        const uint16_t* pred_cb = static_cast<const uint16_t*>(weights_.dflash.sel_pred_cb.cpu_ptr);
        const uint16_t* succ_cb = static_cast<const uint16_t*>(weights_.dflash.sel_succ_cb.cpu_ptr);

        int32_t block_toks[MAX_VERIFY_B];
        std::vector<std::vector<FilteredDist>> q_dists(B_streams, std::vector<FilteredDist>(K));

        for (uint32_t s = 0; s < B_streams; ++s) {
            block_toks[s * BS] = anchor_toks[s];
            int32_t prev_tok = anchor_toks[s];
            float temp = temps[s];
            for (uint32_t sk = 0; sk < K; ++sk) {
                uint32_t row = s * K + sk;
                float q_vec[RANK];
                const uint16_t* p_row = pred_cb + (size_t)prev_tok * RANK;
                const uint16_t* g_row = g_all + (size_t)row * RANK;
                for (uint32_t r = 0; r < RANK; ++r) q_vec[r] = bf16_to_f32(p_row[r]) * bf16_to_f32(g_row[r]);

                double scores[TOPK];
                int32_t cids[TOPK];
                uint32_t best_c = 0;
                double best_sc = -1e30;
                for (uint32_t c = 0; c < TOPK; ++c) {
                    int32_t cid = tk_ids[row * TOPK + c];
                    cids[c] = cid;
                    const uint16_t* s_row = succ_cb + (size_t)cid * RANK;
                    float dv = 0.0f;
                    for (uint32_t r = 0; r < RANK; ++r) dv += q_vec[r] * bf16_to_f32(s_row[r]);
                    double sc = (double)tk_vals[row * TOPK + c] + (double)dv;
                    scores[c] = sc;
                    if (sc > best_sc) { best_sc = sc; best_c = c; }
                }

                if (temp <= 0.0f) {
                    int32_t chosen = cids[best_c];
                    block_toks[s * BS + 1u + sk] = chosen;
                    prev_tok = chosen;
                } else {
                    double inv_t = 1.0 / std::max((double)temp, 1e-4);
                    double sum_p = 0.0;
                    q_dists[s][sk].items.resize(TOPK);
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        double pr = std::exp((scores[c] - best_sc) * inv_t);
                        q_dists[s][sk].items[c] = {cids[c], (float)pr};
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
                    block_toks[s * BS + 1u + sk] = cids[pick];
                    prev_tok = cids[pick];
                }
            }
        }

        std::memcpy(s_tok_ids_.cpu_ptr, block_toks, B_tot * sizeof(int32_t));
        int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        for (uint32_t s = 0; s < B_streams; ++s) {
            for (uint32_t k = 0; k < BS; ++k) {
                sl[s * BS + k] = slots[s];
                ps[s * BS + k] = starts[s] + k;
            }
        }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_target(B_tot, BS, 0, 0, true, true, true);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
        for (uint32_t s = 0; s < B_streams; ++s) {
            int slot = slots[s];
            uint32_t base = s * BS;
            int32_t* out_s = emitted_flat + base;
            uint32_t acc = 0;
            if (temps[s] <= 0.0f) {
                while (acc < K && block_toks[base + 1u + acc] == targ[base + acc]) {
                    out_s[acc] = block_toks[base + 1u + acc];
                    ++acc;
                }
                out_s[acc] = targ[base + acc];
            } else {
                bool rejected = false;
                for (uint32_t i = 0; i < K; ++i) {
                    auto p_dist = build_filtered_dist(last_logits(base + i), Qwen38Config::VOCAB_SIZE, temps[s], top_ks[s], top_ps[s]);
                    int32_t dtok = block_toks[base + 1u + i];
                    float pv = dist_prob(p_dist, dtok);
                    float qv = dist_prob(q_dists[s][i], dtok);
                    float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                    if (rand_u01(rngs[s]) <= ratio) out_s[acc++] = dtok;
                    else { out_s[acc] = sample_residual(p_dist, q_dists[s][i], rngs[s]); rejected = true; break; }
                }
                if (!rejected) {
                    auto p_last = build_filtered_dist(last_logits(base + K), Qwen38Config::VOCAB_SIZE, temps[s], top_ks[s], top_ps[s]);
                    out_s[acc] = sample_dist(p_last, rngs[s]);
                }
            }

            uint32_t n_commit = acc + 1u;
            emitted_counts[s] = (int32_t)n_commit;
            if (n_commit == BS) {
                gdn_cur_buf_[slot] ^= 1;
                pending_gdn_commit_[slot] = 0;
            } else {
                pending_gdn_commit_[slot] = n_commit;
                pending_gdn_row_off_[slot] = base;
            }
            slot_seq_len_[slot] = starts[s] + n_commit;
            pending_df_row_off_[slot] = base;
            pending_df_pos_[slot] = starts[s];
            pending_df_cnt_[slot] = n_commit;
            slot_df_len_[slot] = starts[s] + n_commit;

            df_stats_.cycles += 1;
            df_stats_.proposed += K;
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
        int32_t toks32[32];
        for (int i = 0; i < 32; ++i) toks32[i] = anchor_tok + i;
        if (dflash_enabled()) dflash2_draft_block(slot, anchor_tok, start);
        forward_single_slot(slot, toks32, 8u, start, true, true, true);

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
        }
        for (uint32_t B : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u, 32u}) {
            double ms = bench_ms([&]() { forward_single_slot(slot, toks32, B, start, (B <= 8u), false, (B <= 8u)); }, 3);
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
            FaAttnParams ap{PB, 0u, 0u, Qwen38Config::FA_Q_HEADS, Qwen38Config::FA_KV_HEADS, max_ctx_, fa_kv_stride_, 0.0625f};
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

        fa_kv_stride_ = (uint32_t)((uint64_t)Qwen38Config::FA_KV_HEADS * max_ctx_ * Qwen38Config::FA_HEAD_DIM);
        for (uint32_t v = 0; v < Qwen38Config::NUM_FA_LAYERS; ++v) {
            fa_k_cache_[v] = s_arena_->alloc((size_t)num_slots_ * fa_kv_stride_ * 2);
            fa_v_cache_[v] = s_arena_->alloc((size_t)num_slots_ * fa_kv_stride_ * 2);
        }

        gdn_conv_stride_ = 3u * Qwen38Config::GDN_CONV_DIM;
        gdn_ssm_stride_  = Qwen38Config::GDN_V_HEADS * Qwen38Config::GDN_HEAD_DIM * Qwen38Config::GDN_HEAD_DIM;
        for (uint32_t v = 0; v < Qwen38Config::NUM_GDN_LAYERS; ++v) {
            gdn_conv_[v]   = s_arena_->alloc((size_t)(2u * num_slots_) * gdn_conv_stride_ * 2);
            gdn_ssm_[v]    = s_arena_->alloc((size_t)(2u * num_slots_) * gdn_ssm_stride_ * 4);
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
            s_tree_k_[v] = s_arena_->alloc((size_t)3u * Qwen38Config::FA_KV_HEADS * 8u * Qwen38Config::FA_HEAD_DIM * 2);
            s_tree_v_[v] = s_arena_->alloc((size_t)3u * Qwen38Config::FA_KV_HEADS * 8u * Qwen38Config::FA_HEAD_DIM * 2);
        }

        s_tok_ids_  = s_arena_->alloc(MAX_B * sizeof(int32_t));
        s_slot_ids_ = s_arena_->alloc(MAX_B * sizeof(int32_t));
        s_pos_ids_  = s_arena_->alloc(MAX_B * sizeof(uint32_t));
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
                df_k_ring_[l] = s_arena_->alloc((size_t)num_slots_ * df_kv_stride_ * 2);
                df_v_ring_[l] = s_arena_->alloc((size_t)num_slots_ * df_kv_stride_ * 2);
            }
            for (int k = 0; k < 5; ++k) s_df_cap_h_[k] = s_arena_->alloc((size_t)MAX_B * H * 2);
            s_df_concat_   = s_arena_->alloc((size_t)MAX_B * 5u * H * 2);
            s_df_ctx_proj_ = s_arena_->alloc((size_t)MAX_B * H * 2);
            s_df_ctx_norm_ = s_arena_->alloc((size_t)MAX_B * H * 2);
            s_df_ctx_kv_   = s_arena_->alloc((size_t)MAX_B * Qwen38Config::DF_KV_DIM * 2);

            constexpr uint32_t DF_MAX_B = MAX_SLOTS * Qwen38Config::DF_BLOCK;
            constexpr uint32_t DF_MAX_K = MAX_SLOTS * (Qwen38Config::DF_BLOCK - 1u);
            s_df_res_          = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
            s_df_norm_         = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
            s_df_cproj_        = s_arena_->alloc((size_t)DF_MAX_B * Qwen38Config::DF_CONV_PROJ * 2);
            s_df_cout_         = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
            s_df_branch_       = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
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
            s_df_ing_rows_     = s_arena_->alloc((size_t)MAX_VERIFY_B * sizeof(uint32_t));
            s_df_ing_slots_    = s_arena_->alloc((size_t)MAX_VERIFY_B * sizeof(int32_t));
            s_df_ing_pos_      = s_arena_->alloc((size_t)MAX_VERIFY_B * sizeof(uint32_t));
            s_df_logits_       = s_arena_->alloc((size_t)DF_MAX_K * V * sizeof(float));
            s_df_topk_val_     = s_arena_->alloc((size_t)DF_MAX_K * Qwen38Config::DF_SEL_TOPK * sizeof(float));
            s_df_topk_id_      = s_arena_->alloc((size_t)DF_MAX_K * Qwen38Config::DF_SEL_TOPK * sizeof(int32_t));
            s_df_topk_pv_      = s_arena_->alloc((size_t)DF_MAX_K * chunks * 16u * sizeof(float));
            s_df_topk_pi_      = s_arena_->alloc((size_t)DF_MAX_K * chunks * 16u * sizeof(int32_t));
            s_df_sel_h_        = s_arena_->alloc((size_t)DF_MAX_K * Qwen38Config::DF_SEL_RANK * 2);
        }
    }

    void alloc_prefix_pool() {
        for (uint32_t pi = 0; pi < MAX_PREFIX_SLOTS; ++pi) {
            auto& ps = prefix_pool_[pi];
            ps.len = 0; ps.df_len = 0; ps.lru_seq = 0; ps.tokens.clear();
            for (uint32_t v = 0; v < Qwen38Config::NUM_FA_LAYERS; ++v) {
                ps.fa_k[v] = p_arena_->alloc((size_t)fa_kv_stride_ * 2);
                ps.fa_v[v] = p_arena_->alloc((size_t)fa_kv_stride_ * 2);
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
        }
    }

    void enc_rms_norm(uint64_t x, uint64_t w, uint64_t y, uint32_t B, uint32_t D) {
        RmsNormParams p{B, D, Qwen38Config::RMS_EPS};
        mm_enc_set_pipeline(ctx_, p_rms_norm_);
        mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
        mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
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
        bool use_bn16 = (B > 16u);
        MMPipeline* p = (B <= 8u) ? p_mlx8_bn32_sk_m8_ : ((B <= 16u) ? p_mlx8_bn32_sk_m16_ : p_mlx8_bn16_sk_m32_);
        uint32_t mt = (B <= 8u) ? 1u : ((B <= 16u) ? ((B + 15u) >> 4) : ((B + 31u) >> 5));
        mm_enc_set_pipeline(ctx_, p);
        mm_argtable_set_addr(at_, 0, x);
        mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, w.b.gpu_addr);
        mm_argtable_set_addr(at_, 4, c_part);
        mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &sp, sizeof(sp)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, use_bn16 ? ((w.N + 15u) >> 4) : ((w.N + 31u) >> 5), mt, split_k, 128, 1, 1);
    }

    void enc_mlx8_linear(uint64_t x, const Mlx8Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        if (B <= 5u) {
            enc_x_hsum(x, B, w.K);
            mm_enc_barrier(ctx_);
            enc_mlx8_linear_nohsum(x, w, aux, y, B, flags);
        } else if (B <= 32u && w.N <= Qwen38Config::INTER) {
            // Move 37 R3: Coalesced 128B-burst Split-K NAX (default SK=4 on M5 Max, tunable via QWEN38_SPLIT_K on M5 Ultra)
            const uint32_t SK = split_k_;
            SplitKParams sp{B, w.N, w.K, flags, SK};
            uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
            bool use_bn16 = (B > 16u);
            MMPipeline* p = (B <= 8u) ? p_mlx8_bn32_sk_m8_ : ((B <= 16u) ? p_mlx8_bn32_sk_m16_ : p_mlx8_bn16_sk_m32_);
            uint32_t mt = (B <= 8u) ? 1u : ((B <= 16u) ? ((B + 15u) >> 4) : ((B + 31u) >> 5));
            mm_enc_set_pipeline(ctx_, p);
            mm_argtable_set_addr(at_, 0, x);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, w.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, s_splitk_.gpu_addr);
            mm_argtable_set_addr(at_, 5, spa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, use_bn16 ? ((w.N + 15u) >> 4) : ((w.N + 31u) >> 5), mt, SK, 128, 1, 1);
            mm_enc_barrier(ctx_);
            mm_enc_set_pipeline(ctx_, p_splitk_red_);
            mm_argtable_set_addr(at_, 0, s_splitk_.gpu_addr);
            mm_argtable_set_addr(at_, 1, aux ? aux : y);
            mm_argtable_set_addr(at_, 2, y);
            mm_argtable_set_addr(at_, 3, spa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, (B * w.N) >> 2, 1, 1, 256, 1, 1);
        } else if (B <= 32u) {
            // lm_head (N=248320): Coalesced 128B-burst BN=32 (M<=16: 534 GB/s!) / BN=16 (M=17..32: 429 GB/s!)
            Mlx8Params p{B, w.N, w.K, flags};
            bool use_bn16 = (B > 16u);
            MMPipeline* pipe = (B <= 8u) ? p_mlx8_bn32_m8_ : ((B <= 16u) ? p_mlx8_bn32_m16_ : p_mlx8_bn16_m32_);
            uint32_t mt = (B <= 8u) ? 1u : ((B <= 16u) ? ((B + 15u) >> 4) : ((B + 31u) >> 5));
            mm_enc_set_pipeline(ctx_, pipe);
            mm_argtable_set_addr(at_, 0, x);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, w.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, aux ? aux : y);
            mm_argtable_set_addr(at_, 5, y);
            mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, use_bn16 ? ((w.N + 15u) >> 4) : ((w.N + 31u) >> 5), mt, 1, 128, 1, 1);
        } else if (B < 192u || w.N > Qwen38Config::INTER) {
            Mlx8Params p{B, w.N, w.K, flags};
            bool use_8sg = (w.N < 10240u);
            mm_enc_set_pipeline(ctx_, use_8sg ? p_mlx8_nax_m32_n128_ : p_mlx8_nax_m32_);
            mm_argtable_set_addr(at_, 0, x);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, w.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, aux ? aux : y);
            mm_argtable_set_addr(at_, 5, y);
            mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + 31u) >> 5, 1, use_8sg ? 256 : 128, 1, 1);
        } else {
            // Prefill B >= 64: 128-bit uint4 dequant MLX8 -> BF16 scratch + 128x128xdyn NAX!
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

    void enc_q4_linear(uint64_t x, const Q4Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        Q8GemvParams p{B, w.N, w.K, flags};
        mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.s.gpu_addr); mm_argtable_set_addr(at_, 3, aux ? aux : y);
        mm_argtable_set_addr(at_, 4, y); mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        if (B <= 5u) {
            mm_enc_set_pipeline(ctx_, p_q4_mb_);
            mm_enc_dispatch_tg(ctx_, (w.N + 3u) >> 2, (B + 7u) >> 3, 1, 128, 1, 1);
        } else if (B <= 8u) {
            mm_enc_set_pipeline(ctx_, p_q4_nax_m8_);
            mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, 1, 1, 128, 1, 1);
        } else if (B <= 16u) {
            mm_enc_set_pipeline(ctx_, p_q4_nax_m16_);
            mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + 15u) >> 4, 1, 128, 1, 1);
        } else {
            mm_enc_set_pipeline(ctx_, p_q4_nax_m32_);
            mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + 31u) >> 5, 1, 128, 1, 1);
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
        } else {
            // B=6..32: Direct Q4 NAX gate + up -> SiLU! Beats scalar FP32 GEMV on B=8 AND reads weights ONCE for c2..c4!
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
                          uint32_t start_pos, bool verify_mode, bool tree_mode = false) {
        constexpr uint32_t H = Qwen38Config::H;
        constexpr uint32_t I = Qwen38Config::INTER;
        const auto& L = weights_.layers[l];
        bool single_slot = (toks_per_slot == B);

        if (B <= 5u) enc_rms_norm_hsum(s_hidden_.gpu_addr, L.attn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
        else         enc_rms_norm(s_hidden_.gpu_addr, L.attn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
        mm_enc_barrier(ctx_);

        if (!L.is_full) {
            uint32_t vid = gdn_id_[l];
            uint32_t in_mask = 0u;
            for (uint32_t s = 0; s < num_slots_; ++s) if (gdn_cur_buf_[s]) in_mask |= (1u << s);
            // CRITICAL: mask ~in_mask to 16 bits so bit 31 (tree_mode flag) is ONLY set when tree_mode == true!
            uint32_t out_mask = verify_mode ? ((~in_mask) & 0xFFFFu) : in_mask;
            if (tree_mode) out_mask |= 0x80000000u;
            uint32_t n_streams = B / toks_per_slot;

            if (B <= 5u) enc_mlx8_linear_nohsum(s_norm_.gpu_addr, L.gdn.in_proj_all, 0, s_proj_.gpu_addr, B, 1u);
            else         enc_mlx8_linear(s_norm_.gpu_addr, L.gdn.in_proj_all, 0, s_proj_.gpu_addr, B, 1u);
            mm_enc_barrier(ctx_);

            GdnParams gp{B, toks_per_slot, (uint32_t)slot, 0u, in_mask, out_mask, num_slots_,
                         Qwen38Config::GDN_CONV_DIM, Qwen38Config::GDN_IN_ALL_DIM, gdn_conv_stride_, gdn_ssm_stride_, Qwen38Config::RMS_EPS};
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
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 80u, n_streams, 1, 128, 1, 1);
            }

            mm_enc_set_pipeline(ctx_, p_gdn_gb_);
            mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
            mm_argtable_set_addr(at_, 1, L.gdn.A_log.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.gdn.dt_bias.gpu_addr);
            mm_argtable_set_addr(at_, 3, gb_dst);
            mm_argtable_set_addr(at_, 4, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 64, 1, 1);

            if (verify_mode) {
                mm_enc_set_pipeline(ctx_, p_gdn_save_x_);
                mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
                mm_argtable_set_addr(at_, 1, ver_conv_x_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 2, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (Qwen38Config::GDN_CONV_DIM >> 2) / 256u, B, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx_);

            if (use_conv_pf) {
                uint32_t out_slot = (uint32_t)slot + (((out_mask >> slot) & 1u) ? num_slots_ : 0u);
                mm_enc_copy_buf(ctx_, s_gdn_conv_tmp_.buf, s_gdn_conv_tmp_.offset,
                                gdn_conv_[vid].buf, gdn_conv_[vid].offset + (size_t)out_slot * gdn_conv_stride_ * 2,
                                (size_t)gdn_conv_stride_ * 2);
            }

            if (toks_per_slot >= 4u) {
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

            mm_enc_set_pipeline(ctx_, p_gdn_norm_gate_);
            mm_argtable_set_addr(at_, 0, s_gdn_y_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_proj_.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.gdn.norm_w.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
            mm_argtable_set_addr(at_, 4, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 48u, B, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            enc_mlx8_linear(s_attn_out_.gpu_addr, L.gdn.out_proj, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 3u);
            mm_enc_barrier(ctx_);
        } else {
            uint32_t vid = fa_id_[l];
            bool use_prefill_nax = (single_slot && B >= 16u);

            if (B <= 5u) enc_mlx8_linear_nohsum(s_norm_.gpu_addr, L.fa.qkv_proj, 0, s_proj_.gpu_addr, B, 1u);
            else         enc_mlx8_linear(s_norm_.gpu_addr, L.fa.qkv_proj, 0, s_proj_.gpu_addr, B, 1u);
            mm_enc_barrier(ctx_);

            FaPrepParams fp{B, Qwen38Config::FA_Q_HEADS, Qwen38Config::FA_KV_HEADS, Qwen38Config::FA_HEAD_DIM,
                            Qwen38Config::FA_QKV_DIM, max_ctx_, (use_prefill_nax && !tree_mode) ? 1u : 0u, fa_kv_stride_,
                            Qwen38Config::ROPE_THETA, Qwen38Config::RMS_EPS};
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

            FaAttnParams ap{B, start_pos, (uint32_t)slot, Qwen38Config::FA_Q_HEADS, Qwen38Config::FA_KV_HEADS,
                            max_ctx_, fa_kv_stride_, 1.0f / std::sqrt((float)Qwen38Config::FA_HEAD_DIM)};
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
        if (B <= 5u) enc_rms_norm_hsum(s_hidden_.gpu_addr, L.ffn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
        else         enc_rms_norm(s_hidden_.gpu_addr, L.ffn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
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
        } else if (B == 5u) {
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
        } else if (B <= 32u) {
            // Move 37 R3: Parallel Split-K Gate+Up -> Fused splitk_reduce_gu_silu -> Split-K Down!
            const uint32_t SK = split_k_;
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
                       bool compute_all_logits, bool capture_dflash_h, bool verify_mode, bool tree_mode = false) {
        constexpr uint32_t H = Qwen38Config::H;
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
            encode_one_layer(l, B, toks_per_slot, slot, start_pos, verify_mode, tree_mode);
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
        enc_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, s_out_margin_.gpu_addr, lB);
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

    void flush_slot_pending(int slot) {
        bool need_gdn = (pending_gdn_commit_[slot] > 0);
        bool need_df  = (pending_df_cnt_[slot] > 0 && weights_.dflash.loaded);
        if (!need_gdn && !need_df) return;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (need_gdn) { encode_gdn_commit_prefix(slot, pending_gdn_commit_[slot], pending_gdn_row_off_[slot]); pending_gdn_commit_[slot] = 0; }
        if (need_df)  { encode_dflash_ingest(slot, pending_df_row_off_[slot], pending_df_cnt_[slot], pending_df_pos_[slot]); pending_df_cnt_[slot] = 0; }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }
    void flush_all_pending() { for (uint32_t s = 0; s < num_slots_; ++s) flush_slot_pending((int)s); }

    void encode_flush_all_pending() {
        for (uint32_t s = 0; s < num_slots_; ++s) {
            if (pending_gdn_commit_[s] > 0) {
                encode_gdn_commit_prefix((int)s, pending_gdn_commit_[s], pending_gdn_row_off_[s]);
                pending_gdn_commit_[s] = 0;
            }
        }
        if (!weights_.dflash.loaded) return;
        // Move 37 R3: Batched multi-slot DFlash2 context ingest (reads fc_w & 5L k/v ONCE for all active slots!)
        uint32_t tot_cnt = 0;
        uint32_t* rows_p  = static_cast<uint32_t*>(s_df_ing_rows_.cpu_ptr);
        int32_t*  slots_p = static_cast<int32_t*>(s_df_ing_slots_.cpu_ptr);
        uint32_t* pos_p   = static_cast<uint32_t*>(s_df_ing_pos_.cpu_ptr);
        for (uint32_t s = 0; s < num_slots_; ++s) {
            uint32_t cnt = pending_df_cnt_[s];
            if (cnt == 0) continue;
            for (uint32_t k = 0; k < cnt; ++k) {
                rows_p[tot_cnt]  = pending_df_row_off_[s] + k;
                slots_p[tot_cnt] = (int32_t)s;
                pos_p[tot_cnt]   = pending_df_pos_[s] + k;
                ++tot_cnt;
            }
            pending_df_cnt_[s] = 0;
        }
        if (tot_cnt == 0) return;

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

            enc_q4_linear(s_df_cout_.gpu_addr, DL.q_proj, 0, s_df_q_.gpu_addr, BS, 1u);
            enc_q4_linear(s_df_cout_.gpu_addr, DL.k_proj, 0, s_df_k_.gpu_addr, BS, 1u);
            enc_q4_linear(s_df_cout_.gpu_addr, DL.v_proj, 0, s_df_v_.gpu_addr, BS, 1u);
            mm_enc_barrier(ctx_);

            {
                DFlash2HeadParams qp{BS, Qwen38Config::DF_Q_HEADS, start_pos, 0u, DF_RING, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qk_prep_);
                mm_argtable_set_addr(at_, 0, s_df_q_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_q_rot_.gpu_addr); mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &qp, sizeof(qp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, Qwen38Config::DF_Q_HEADS, BS, 1, 128, 1, 1);

                DFlash2HeadParams kp{BS, Qwen38Config::DF_KV_HEADS, start_pos, 0u, DF_RING, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qk_prep_);
                mm_argtable_set_addr(at_, 0, s_df_k_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_k_rot_.gpu_addr); mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &kp, sizeof(kp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, Qwen38Config::DF_KV_HEADS, BS, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                DFlash2AttnParams ap{BS, start_pos, Qwen38Config::DF_WINDOW, DF_RING, 1.0f / std::sqrt(128.0f)};
                mm_enc_set_pipeline(ctx_, p_df_sdpa_);
                mm_argtable_set_addr(at_, 0, s_df_q_rot_.gpu_addr); mm_argtable_set_addr(at_, 1, k_ring);
                mm_argtable_set_addr(at_, 2, v_ring); mm_argtable_set_addr(at_, 3, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_df_v_.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_aout_.gpu_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, Qwen38Config::DF_Q_HEADS, BS, 1, 256, 1, 1);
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
                             const uint32_t* start_pos_arr, uint32_t B_streams) {
        constexpr uint32_t BS = Qwen38Config::DF_BLOCK;
        constexpr uint32_t K  = BS - 1u;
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

            enc_q4_linear(s_df_cout_.gpu_addr, DL.q_proj, 0, s_df_q_.gpu_addr, B_tot, 1u);
            enc_q4_linear(s_df_cout_.gpu_addr, DL.k_proj, 0, s_df_k_.gpu_addr, B_tot, 1u);
            enc_q4_linear(s_df_cout_.gpu_addr, DL.v_proj, 0, s_df_v_.gpu_addr, B_tot, 1u);
            mm_enc_barrier(ctx_);

            {
                DFlash2HeadParams qp{B_tot, Qwen38Config::DF_Q_HEADS, 0u, 0u, DF_RING, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qk_batch_);
                mm_argtable_set_addr(at_, 0, s_df_q_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_pos_ids_.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &qp, sizeof(qp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, Qwen38Config::DF_Q_HEADS, B_tot, 1, 128, 1, 1);

                DFlash2HeadParams kp{B_tot, Qwen38Config::DF_KV_HEADS, 0u, 0u, DF_RING, Qwen38Config::RMS_EPS, Qwen38Config::ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qk_batch_);
                mm_argtable_set_addr(at_, 0, s_df_k_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_pos_ids_.gpu_addr); mm_argtable_set_addr(at_, 3, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &kp, sizeof(kp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, Qwen38Config::DF_KV_HEADS, B_tot, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                DFlash2BatchAttnParams ap{B_streams, BS, Qwen38Config::DF_WINDOW, DF_RING, df_kv_stride_, 1.0f / std::sqrt(128.0f)};
                mm_enc_set_pipeline(ctx_, p_df_sdpa_batch_);
                mm_argtable_set_addr(at_, 0, s_df_q_rot_.gpu_addr); mm_argtable_set_addr(at_, 1, df_k_ring_[l].gpu_addr);
                mm_argtable_set_addr(at_, 2, df_v_ring_[l].gpu_addr); mm_argtable_set_addr(at_, 3, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_df_v_.gpu_addr); mm_argtable_set_addr(at_, 5, s_df_stream_slots_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_ctx_ends_.gpu_addr); mm_argtable_set_addr(at_, 7, s_df_aout_.gpu_addr);
                mm_argtable_set_addr(at_, 8, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, Qwen38Config::DF_Q_HEADS, B_tot, 1, 256, 1, 1);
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
            GatherPredParams gp{B_streams, H};
            mm_enc_set_pipeline(ctx_, p_df_gather_pred_);
            mm_argtable_set_addr(at_, 0, s_df_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_df_pred_h_.gpu_addr);
            mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &gp, sizeof(gp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, K_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        // Batched Q4_0 NAX draft lm_head (reads 715 MB ONCE for all K_tot=28 rows!)
        if (use_q4_draft_head_) enc_q4_linear(s_df_pred_h_.gpu_addr, DF.lm_head_q4, 0, s_df_logits_.gpu_addr, K_tot, 0u);
        else                    enc_mlx8_linear(s_df_pred_h_.gpu_addr, weights_.lm_head, 0, s_df_logits_.gpu_addr, K_tot, 0u);
        enc_bf16_linear(s_df_pred_h_.gpu_addr, DF.sel_hidden_proj.gpu_addr, 0, s_df_sel_h_.gpu_addr, K_tot, Qwen38Config::DF_SEL_RANK, H, 1u);
        mm_enc_barrier(ctx_);

        {
            uint32_t chunks = (Qwen38Config::VOCAB_SIZE + 1023u) / 1024u;
            ArgmaxParams tp{K_tot, Qwen38Config::VOCAB_SIZE, chunks};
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
    void save_prefix_snapshot(int slot) {
        uint32_t len = slot_seq_len_[slot];
        if (len < 128 || len > max_ctx_) return;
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
        auto& snap = prefix_pool_[victim];
        snap.tokens = slot_tokens_[slot];
        snap.len = len;
        snap.lru_seq = ++prefix_lru_clock_;
        snap.df_len = (weights_.dflash.loaded && slot_df_len_[slot] == len) ? std::min(len, DF_RING) : 0u;

        size_t head_bytes = (size_t)len * Qwen38Config::FA_HEAD_DIM * 2;
        size_t fcap_bytes = (size_t)max_ctx_ * Qwen38Config::FA_HEAD_DIM * 2;
        uint32_t cur_slot = (uint32_t)slot + (gdn_cur_buf_[slot] ? num_slots_ : 0u);

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (uint32_t v = 0; v < Qwen38Config::NUM_FA_LAYERS; ++v) {
            size_t slot_off = (size_t)slot * fa_kv_stride_ * 2;
            for (uint32_t h = 0; h < Qwen38Config::FA_KV_HEADS; ++h) {
                size_t h_off = (size_t)h * fcap_bytes;
                mm_enc_copy_buf(ctx_, fa_k_cache_[v].buf, fa_k_cache_[v].offset + slot_off + h_off,
                                snap.fa_k[v].buf, snap.fa_k[v].offset + h_off, head_bytes);
                mm_enc_copy_buf(ctx_, fa_v_cache_[v].buf, fa_v_cache_[v].offset + slot_off + h_off,
                                snap.fa_v[v].buf, snap.fa_v[v].offset + h_off, head_bytes);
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

    void restore_prefix_snapshot(int slot, const PrefixSlot& snap) {
        size_t head_bytes = (size_t)snap.len * Qwen38Config::FA_HEAD_DIM * 2;
        size_t fcap_bytes = (size_t)max_ctx_ * Qwen38Config::FA_HEAD_DIM * 2;
        gdn_cur_buf_[slot] = 0;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (uint32_t v = 0; v < Qwen38Config::NUM_FA_LAYERS; ++v) {
            size_t slot_off = (size_t)slot * fa_kv_stride_ * 2;
            for (uint32_t h = 0; h < Qwen38Config::FA_KV_HEADS; ++h) {
                size_t h_off = (size_t)h * fcap_bytes;
                mm_enc_copy_buf(ctx_, snap.fa_k[v].buf, snap.fa_k[v].offset + h_off,
                                fa_k_cache_[v].buf, fa_k_cache_[v].offset + slot_off + h_off, head_bytes);
                mm_enc_copy_buf(ctx_, snap.fa_v[v].buf, snap.fa_v[v].offset + h_off,
                                fa_v_cache_[v].buf, fa_v_cache_[v].offset + slot_off + h_off, head_bytes);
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
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    MMContext* ctx_ = nullptr;
    MMArgTable* at_ = nullptr;
    std::unique_ptr<MetalArena> w_arena_;
    std::unique_ptr<MetalArena> s_arena_;
    std::unique_ptr<MetalArena> p_arena_;
    Qwen38Weights weights_;

    uint32_t max_ctx_ = 32768;
    uint32_t num_slots_ = MAX_SLOTS;
    uint32_t fa_kv_stride_ = 0, gdn_conv_stride_ = 0, gdn_ssm_stride_ = 0, df_kv_stride_ = 0;
    uint32_t gdn_id_[Qwen38Config::NUM_LAYERS] = {};
    uint32_t fa_id_[Qwen38Config::NUM_LAYERS]  = {};

    uint32_t slot_seq_len_[MAX_SLOTS] = {};
    uint32_t slot_df_len_[MAX_SLOTS] = {};
    int      gdn_cur_buf_[MAX_SLOTS] = {};
    uint32_t pending_gdn_commit_[MAX_SLOTS] = {};
    uint32_t pending_gdn_row_off_[MAX_SLOTS] = {};
    uint32_t pending_df_row_off_[MAX_SLOTS] = {};
    uint32_t pending_df_pos_[MAX_SLOTS] = {};
    uint32_t pending_df_cnt_[MAX_SLOTS] = {};
    std::vector<int32_t> slot_tokens_[MAX_SLOTS];
    bool pending_snap_slot_[MAX_SLOTS] = {};
    PrefixSlot prefix_pool_[MAX_PREFIX_SLOTS];
    uint64_t prefix_lru_clock_ = 0;

    bool dflash_enabled_ = true;
    bool use_q4_draft_head_ = true;
    bool use_bayes_pruner_ = true;
    float dflash_tau_ = 0.0f;
    // Move 37 R3: Online self-calibrating verify latency table (ms) for B=1..8 + Tree BR=2/4!
    uint32_t max_tree_br_ = 4u;
    uint32_t split_k_ = 4u;
    float t_verify_ema_[9] = {0.0f, 51.7f, 51.5f, 51.6f, 53.2f, 55.0f, 57.1f, 57.6f, 58.0f};
    float t_ver_2_ema_ = 61.8f;
    float t_ver_4_ema_ = 74.9f;
    uint32_t ver_2_samples_ = 0u, ver_4_samples_ = 0u;
    bool verify_scale_inited_ = false;
    float t_prop_ema_ = 6.5f;
    float slot_acc_num_[MAX_SLOTS] = {3.0f, 3.0f, 3.0f, 3.0f};
    float slot_conf_den_[MAX_SLOTS] = {3.1f, 3.1f, 3.1f, 3.1f};
    float slot_cal_[MAX_SLOTS] = {0.97f, 0.97f, 0.97f, 0.97f};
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
    MMPipeline* p_mlx8_bn16_m8_ = nullptr;
    MMPipeline* p_mlx8_bn16_m16_ = nullptr;
    MMPipeline* p_mlx8_bn16_m32_ = nullptr;
    MMPipeline* p_mlx8_bn32_sk_m8_ = nullptr;
    MMPipeline* p_mlx8_bn32_sk_m16_ = nullptr;
    MMPipeline* p_mlx8_bn32_sk_m32_ = nullptr;
    MMPipeline* p_mlx8_bn16_sk_m8_ = nullptr;
    MMPipeline* p_mlx8_bn16_sk_m16_ = nullptr;
    MMPipeline* p_mlx8_bn16_sk_m32_ = nullptr;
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

    Slice fa_k_cache_[Qwen38Config::NUM_FA_LAYERS], fa_v_cache_[Qwen38Config::NUM_FA_LAYERS];
    Slice s_tree_k_[Qwen38Config::NUM_FA_LAYERS], s_tree_v_[Qwen38Config::NUM_FA_LAYERS];
    Slice gdn_conv_[Qwen38Config::NUM_GDN_LAYERS], gdn_ssm_[Qwen38Config::NUM_GDN_LAYERS];
    Slice ver_conv_x_[Qwen38Config::NUM_GDN_LAYERS], ver_q_[Qwen38Config::NUM_GDN_LAYERS];
    Slice ver_k_[Qwen38Config::NUM_GDN_LAYERS], ver_v_[Qwen38Config::NUM_GDN_LAYERS], ver_gb_[Qwen38Config::NUM_GDN_LAYERS];
    Slice df_k_ring_[Qwen38Config::DF_LAYERS], df_v_ring_[Qwen38Config::DF_LAYERS];

    Slice s_w_deq_, s_w_deq2_, s_x_hsum_, s_splitk_, s_splitk2_, s_gdn_conv_tmp_;
    Slice s_tok_ids_, s_slot_ids_, s_pos_ids_;
    Slice s_hidden_, s_norm_, s_proj_;
    Slice s_gdn_q_, s_gdn_k_, s_gdn_v_, s_gdn_gb_, s_gdn_y_;
    Slice s_attn_out_, s_fa_q_, s_fa_gate_, s_mlp_g_, s_mlp_u_;
    Slice s_logits_, s_part_val_, s_part_val2_, s_part_idx_, s_out_tok_, s_out_margin_;

    Slice s_df_cap_h_[5];
    Slice s_df_concat_, s_df_ctx_proj_, s_df_ctx_norm_, s_df_ctx_kv_;
    Slice s_df_res_, s_df_norm_, s_df_cproj_, s_df_cout_, s_df_branch_;
    Slice s_df_q_, s_df_q_rot_, s_df_k_, s_df_k_rot_, s_df_v_, s_df_aout_, s_df_mlp_;
    Slice s_df_pred_h_, s_df_pos_ids_, s_df_stream_slots_, s_df_ctx_ends_;
    Slice s_df_ing_rows_, s_df_ing_slots_, s_df_ing_pos_;
    Slice s_df_logits_, s_df_topk_val_, s_df_topk_id_, s_df_topk_pv_, s_df_topk_pi_, s_df_sel_h_;
};

} // namespace qwen38
