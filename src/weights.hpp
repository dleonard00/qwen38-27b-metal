#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "arena.hpp"
#include "metal_bridge.h"
#include "safetensors.hpp"

namespace qwen38 {

using ergo::MetalArena;
using ergo::SafetensorsIndex;
using ergo::Slice;
using ergo::TensorInfo;

struct Qwen38Config {
    static constexpr uint32_t NUM_LAYERS      = 64;
    static constexpr uint32_t H               = 5120;
    static constexpr uint32_t INTER           = 17408;
    static constexpr uint32_t VOCAB_SIZE      = 248320;
    static constexpr float    RMS_EPS         = 1e-6f;
    static constexpr float    ROPE_THETA      = 10000000.0f;

    // Gated DeltaNet (48 layers)
    static constexpr uint32_t GDN_K_HEADS     = 16;
    static constexpr uint32_t GDN_V_HEADS     = 48;
    static constexpr uint32_t GDN_HEAD_DIM    = 128;
    static constexpr uint32_t GDN_Q_DIM       = 2048;  // 16 * 128
    static constexpr uint32_t GDN_K_DIM       = 2048;  // 16 * 128
    static constexpr uint32_t GDN_V_DIM       = 6144;  // 48 * 128
    static constexpr uint32_t GDN_CONV_DIM    = 10240; // Q+K+V
    static constexpr uint32_t GDN_Z_DIM       = 6144;  // 48 * 128
    static constexpr uint32_t GDN_IN_ALL_DIM  = 16480; // qkv(10240) + z(6144) + b(48) + a(48)

    // Full Attention (16 layers: 3, 7, ..., 63)
    static constexpr uint32_t FA_Q_HEADS      = 24;
    static constexpr uint32_t FA_KV_HEADS     = 4;
    static constexpr uint32_t FA_HEAD_DIM     = 256;
    static constexpr uint32_t FA_Q_OUT_DIM    = 12288; // 24 * 256 * 2 (Q + gate interleaved per head!)
    static constexpr uint32_t FA_KV_DIM       = 1024;  // 4 * 256
    static constexpr uint32_t FA_QKV_DIM      = 14336; // 12288 + 1024 + 1024
    static constexpr uint32_t FA_O_IN_DIM     = 6144;  // 24 * 256

    static constexpr uint32_t NUM_GDN_LAYERS  = 48;
    static constexpr uint32_t NUM_FA_LAYERS   = 16;

    // DFlash2 (incoai/Qwen3.8-27B-DFlash2)
    static constexpr uint32_t DF_LAYERS       = 5;
    static constexpr uint32_t DF_BLOCK        = 8;
    static constexpr uint32_t DF_Q_HEADS      = 32;
    static constexpr uint32_t DF_KV_HEADS     = 8;
    static constexpr uint32_t DF_HEAD_DIM     = 128;
    static constexpr uint32_t DF_Q_DIM        = 4096;
    static constexpr uint32_t DF_KV_DIM       = 1024;
    static constexpr uint32_t DF_INTER        = 17408;
    static constexpr uint32_t DF_WINDOW       = 2048;
    static constexpr uint32_t DF_CONV_GROUP   = 16;
    static constexpr uint32_t DF_CONV_GROUPS  = 320;
    static constexpr uint32_t DF_CONV_PROJ    = 1280;
    static constexpr uint32_t DF_SEL_RANK     = 256;
    static constexpr uint32_t DF_SEL_TOPK     = 16;
    static constexpr uint32_t DF_MASK_TOKEN   = 248070;
    static constexpr int      DF_TAPS[5]      = {5, 19, 33, 47, 61};

    // SoloSpec (nvidia/Qwen3.8-27B-SoloSpec)
    static constexpr uint32_t SOLO_BLOCK      = 32;
    static constexpr uint32_t SOLO_DEPTH      = 31;
    static constexpr uint32_t SOLO_TOPK       = 20;
    static constexpr uint32_t SOLO_NSLOT      = 21;
    static constexpr uint32_t SOLO_LORA_RANK  = 128;
    static constexpr float    SOLO_LORA_SCALE = 2.0f; // lora_alpha(256) / r(128)
    static constexpr uint32_t SOLO_LT_R       = 512;
    static constexpr uint32_t SOLO_LT_HID     = 512;
    static constexpr uint32_t SOLO_LT_MH      = 32;
    static constexpr uint32_t SOLO_MASK_TOKEN = 248070;

    static constexpr bool is_full_attn(int l) { return (l % 4) == 3; }
};

struct Mlx8Linear {
    Slice w; // [N, K] uint8 (stored as U32 [N, K/4] on disk)
    Slice s; // [N, K/64] BF16 scales
    Slice b; // [N, K/64] BF16 biases
    uint32_t N = 0, K = 0;
};

struct Q8Linear {
    Slice w; // [N, K] int8
    Slice s; // [N, K/32] half
    uint32_t N = 0, K = 0;
};

// Group-32 de-interleaved Q4_0: byte[0..15] low nibble = elem[0..15]+8, high nibble = elem[16..31]+8!
struct Q4Linear {
    Slice w; // [N, K/2] uint8
    Slice s; // [N, K/32] half
    uint32_t N = 0, K = 0;
};

struct GdnWeights {
    Mlx8Linear in_proj_all; // [16480, 5120]
    Slice conv_w;           // [10240, 4] BF16
    Slice A_log;            // [48] F32
    Slice dt_bias;          // [48] BF16
    Slice norm_w;           // [128] F32 (1-centered)
    Mlx8Linear out_proj;    // [5120, 6144]
};

struct FullAttnWeights {
    Mlx8Linear qkv_proj;    // [14336, 5120]
    Slice q_norm;           // [256] BF16 (1-centered in MLX checkpoint!)
    Slice k_norm;           // [256] BF16 (1-centered)
    Mlx8Linear o_proj;      // [5120, 6144]
};

struct LayerWeights {
    bool is_full = false;
    Slice attn_norm;        // [5120] BF16 (1-centered)
    Slice ffn_norm;         // [5120] BF16 (1-centered)
    GdnWeights gdn;
    FullAttnWeights fa;
    Mlx8Linear gate_proj;   // [17408, 5120]
    Mlx8Linear up_proj;     // [17408, 5120]
    Mlx8Linear down_proj;   // [5120, 17408]
};

struct DFlash2LayerWeights {
    Slice input_norm;
    Slice post_norm;
    Slice attn_conv_base;
    Slice attn_conv_proj;
    Slice mlp_conv_base;
    Slice mlp_conv_proj;
    Slice q_norm;
    Slice k_norm;
    Q4Linear qkv_proj; // Zero-copy concatenated Q(4096) + K(1024) + V(1024) = [6144, 5120]!
    Q4Linear q_proj;   // sub-slice of qkv_proj
    Q4Linear k_proj;   // sub-slice of qkv_proj
    Q4Linear v_proj;   // sub-slice of qkv_proj
    Q4Linear o_proj;
    Q4Linear gate_proj;
    Q4Linear up_proj;
    Q4Linear down_proj;
};

struct DFlash2Weights {
    bool loaded = false;
    Q4Linear fc_w;         // [5120, 25600] Q4_0 (73 MB vs 262 MB BF16 — 3.6x faster ingest!)
    Slice hidden_norm;     // [5120] BF16
    Slice final_norm;      // [5120] BF16
    Slice sel_hidden_proj; // [256, 5120] BF16
    Slice sel_pred_cb;     // [248320, 256] BF16
    Slice sel_succ_cb;     // [248320, 256] BF16
    Q4Linear lm_head_q4;   // [248320, 5120] Q4_0 draft-only LM head (715 MB; target verify uses untouched MLX8!)
    DFlash2LayerWeights layers[Qwen38Config::DF_LAYERS];
};

struct SoloSpecLayerQ4 {
    Q4Linear in_proj_all; // GDN [16480, 5120]
    Q4Linear out_proj;    // GDN [5120, 6144]
    Q4Linear qkv_proj;    // FA  [14336, 5120]
    Q4Linear o_proj;      // FA  [5120, 6144]
    Q4Linear gate_proj;   // MLP [17408, 5120]
    Q4Linear up_proj;     // MLP [17408, 5120]
    Q4Linear down_proj;   // MLP [5120, 17408]
};

struct SoloSpecWeights {
    bool loaded = false;
    bool q4_draft = false;
    Slice lora_A[Qwen38Config::NUM_LAYERS]; // [128, 6144] BF16
    Slice lora_B[Qwen38Config::NUM_LAYERS]; // [5120, 128] BF16 (pre-scaled by 2.0)
    SoloSpecLayerQ4 q4_layers[Qwen38Config::NUM_LAYERS];
    Q4Linear lm_head_q4;                    // [248320, 5120] Q4_0 draft-only LM head

    // LiteTree head weights (projected on GPU at startup)
    Slice lt_w;       // [5120] F32
    Slice lt_Wv;      // [512, 5120] BF16
    Slice lt_Wu;      // [512, 5120] BF16
    Slice lt_unary;   // [248320] F32
    Slice lt_child;   // [248320, 512] F16
    Slice lt_parent;  // [248320, 512] F16
    Slice lt_Wh;      // [512, 5120] BF16
    Slice lt_mix;     // [512, 544] F32 (cat(M, Wm, dim=0).T)
    Slice lt_W1_rowT; // [104, 512] F32 (cat(context[512,72], hidden[512,32], dim=1).T)
    Slice lt_W1_slotT;// [21, 512] F32
    Slice lt_w_plp;   // [512] F32
    Slice lt_W1_pinT; // [21, 512] F32
    Slice lt_b1;      // [512] F32
    Slice lt_W2T;     // [512, 22] F32
    Slice lt_b2;      // [22] F32
    Slice lt_q_nxt;   // [21] F32
    Slice lt_q_prv;   // [21] F32
    Slice lt_g;       // [31, 512] F32
    Slice lt_gh;      // [31, 512] F32
    Slice lt_log_a;   // [31] F32
    Slice lt_eq;      // [31] F32
    Slice lt_bn;      // [31] F32
    Slice lt_T;       // [31, 21, 20] F32
};

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static inline uint16_t f32_to_fp16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

static void quantize_bf16_to_q8(const uint16_t* src, int8_t* dst_w, uint16_t* dst_s, uint32_t N, uint32_t K) {
    uint32_t kg = K >> 5;
    for (uint32_t r = 0; r < N; ++r) {
        const uint16_t* row = src + (size_t)r * K;
        int8_t* wr = dst_w + (size_t)r * K;
        uint16_t* sr = dst_s + (size_t)r * kg;
        for (uint32_t g = 0; g < kg; ++g) {
            const uint16_t* grp = row + (size_t)g * 32u;
            float amax = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                float v = bf16_to_f32(grp[i]);
                vals[i] = v;
                float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
            sr[g] = f32_to_fp16(sc);
            int8_t* wg = wr + (size_t)g * 32u;
            for (int i = 0; i < 32; ++i) {
                int q = (int)std::lrintf(vals[i] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                wg[i] = (int8_t)q;
            }
        }
    }
}

static void quantize_bf16_to_q4(const uint16_t* src, uint8_t* dst_w, uint16_t* dst_s, uint32_t N, uint32_t K) {
    uint32_t kg = K >> 5;
    size_t row_bytes = (size_t)K >> 1;
    for (uint32_t r = 0; r < N; ++r) {
        const uint16_t* row = src + (size_t)r * K;
        uint8_t* wr = dst_w + (size_t)r * row_bytes;
        uint16_t* sr = dst_s + (size_t)r * kg;
        for (uint32_t g = 0; g < kg; ++g) {
            const uint16_t* grp = row + (size_t)g * 32u;
            float amax = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                float v = bf16_to_f32(grp[i]);
                vals[i] = v;
                float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (7.0f / amax) : 0.0f;
            sr[g] = f32_to_fp16(sc);
            uint8_t* wg = wr + (size_t)g * 16u;
            for (int i = 0; i < 16; ++i) {
                int q0 = std::clamp((int)std::lrintf(vals[i] * inv), -8, 7) + 8;
                int q1 = std::clamp((int)std::lrintf(vals[i + 16] * inv), -8, 7) + 8;
                wg[i] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
            }
        }
    }
}

static void quantize_mlx8_to_q4_rows(
    const uint8_t* w8, const uint16_t* s8, const uint16_t* b8,
    uint8_t* dst_w, uint16_t* dst_s, uint32_t r0, uint32_t r1, uint32_t K
) {
    uint32_t kg64 = K >> 6;
    uint32_t kg32 = K >> 5;
    size_t row_bytes = (size_t)K >> 1;
    for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* wr8 = w8 + (size_t)r * K;
        const uint16_t* sr8 = s8 + (size_t)r * kg64;
        const uint16_t* br8 = b8 + (size_t)r * kg64;
        uint8_t* wr4 = dst_w + (size_t)r * row_bytes;
        uint16_t* sr4 = dst_s + (size_t)r * kg32;
        for (uint32_t g = 0; g < kg32; ++g) {
            float sc8 = bf16_to_f32(sr8[g >> 1]);
            float bi8 = bf16_to_f32(br8[g >> 1]);
            const uint8_t* grp = wr8 + (size_t)g * 32u;
            float amax = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                float v = (float)grp[i] * sc8 + bi8;
                vals[i] = v;
                float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (7.0f / amax) : 0.0f;
            sr4[g] = f32_to_fp16(sc);
            uint8_t* wg = wr4 + (size_t)g * 16u;
            for (int i = 0; i < 16; ++i) {
                int q0 = std::clamp((int)std::lrintf(vals[i] * inv), -8, 7) + 8;
                int q1 = std::clamp((int)std::lrintf(vals[i + 16] * inv), -8, 7) + 8;
                wg[i] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
            }
        }
    }
}

struct CopyJob {
    std::string file_path;
    uint64_t file_offset = 0;
    size_t nbytes = 0;
    void* dst = nullptr;
    bool bf16_to_f32 = false;
};

static bool run_copy_jobs(const std::vector<CopyJob>& jobs) {
    if (jobs.empty()) return true;
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    unsigned nthreads = std::min<unsigned>(12, std::max<unsigned>(4, std::thread::hardware_concurrency()));
    std::vector<std::thread> workers;
    workers.reserve(nthreads);
    for (unsigned t = 0; t < nthreads; ++t) {
        workers.emplace_back([&]() {
            std::unordered_map<std::string, int> fds;
            std::vector<uint16_t> tmp;
            while (ok.load(std::memory_order_relaxed)) {
                size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= jobs.size()) break;
                const auto& j = jobs[i];
                int fd = -1;
                auto it = fds.find(j.file_path);
                if (it != fds.end()) fd = it->second;
                else {
                    fd = ::open(j.file_path.c_str(), O_RDONLY);
                    if (fd < 0) { ok.store(false); break; }
                    fds[j.file_path] = fd;
                }
                if (j.bf16_to_f32) {
                    tmp.resize(j.nbytes >> 1);
                    ssize_t nr = ::pread(fd, tmp.data(), j.nbytes, (off_t)j.file_offset);
                    if (nr != (ssize_t)j.nbytes) { ok.store(false); break; }
                    float* out = static_cast<float*>(j.dst);
                    for (size_t k = 0; k < tmp.size(); ++k) out[k] = bf16_to_f32(tmp[k]);
                } else {
                    size_t done = 0;
                    uint8_t* dp = static_cast<uint8_t*>(j.dst);
                    while (done < j.nbytes) {
                        size_t chunk = std::min<size_t>(j.nbytes - done, 64ull << 20);
                        ssize_t nr = ::pread(fd, dp + done, chunk, (off_t)(j.file_offset + done));
                        if (nr <= 0) { ok.store(false); break; }
                        done += (size_t)nr;
                    }
                }
            }
            for (auto& kv : fds) ::close(kv.second);
        });
    }
    for (auto& w : workers) w.join();
    return ok.load();
}

struct Qwen38Weights {
    Slice embed_tokens; // [248320, 5120] BF16
    Slice final_norm;   // [5120] BF16 (1-centered)
    Mlx8Linear lm_head; // [248320, 5120] MLX8 (shared with DFlash2!)
    LayerWeights layers[Qwen38Config::NUM_LAYERS];
    DFlash2Weights dflash;
    SoloSpecWeights solo;

    bool load(const std::string& model_dir, const std::string& dflash_dir,
              MetalArena& arena, MMPipeline* first_touch_pso) {
        auto t0 = std::chrono::steady_clock::now();
        SafetensorsIndex idx;
        if (!idx.load_directory(model_dir)) { fprintf(stderr, "[weights] load_directory failed: %s\n", model_dir.c_str()); return false; }
        fprintf(stderr, "[weights] Indexed %zu tensors across %zu shards\n", idx.tensors.size(), idx.shard_files.size());

        constexpr uint32_t H = Qwen38Config::H;
        constexpr uint32_t I = Qwen38Config::INTER;
        constexpr uint32_t V = Qwen38Config::VOCAB_SIZE;
        std::vector<CopyJob> jobs;

        auto enqueue_raw = [&](const std::string& name, void* dst, size_t expected, bool bf16_to_f32 = false) -> bool {
            auto it = idx.tensors.find(name);
            if (it == idx.tensors.end() || it->second.nbytes != expected) {
                fprintf(stderr, "[weights] Missing/bad tensor %s (got %llu expected %zu)\n",
                        name.c_str(), (unsigned long long)(it == idx.tensors.end() ? 0 : it->second.nbytes), expected);
                return false;
            }
            jobs.push_back(CopyJob{it->second.file_path, it->second.file_offset, expected, dst, bf16_to_f32});
            return true;
        };

        auto alloc_bf16 = [&](const std::string& name, size_t elems, Slice& out) -> bool {
            out = arena.alloc(elems * 2);
            return enqueue_raw(name, out.cpu_ptr, elems * 2, false);
        };
        auto alloc_f32 = [&](const std::string& name, size_t elems, Slice& out) -> bool {
            auto it = idx.tensors.find(name);
            if (it == idx.tensors.end()) { fprintf(stderr, "[weights] Missing %s\n", name.c_str()); return false; }
            out = arena.alloc(elems * 4);
            bool is_bf = (it->second.dtype == "BF16");
            return enqueue_raw(name, out.cpu_ptr, is_bf ? (elems * 2) : (elems * 4), is_bf);
        };
        auto alloc_mlx8 = [&](const std::string& base, uint32_t N, uint32_t K, Mlx8Linear& out) -> bool {
            out.N = N; out.K = K;
            size_t kg = K >> 6;
            out.w = arena.alloc((size_t)N * K);
            out.s = arena.alloc((size_t)N * kg * 2);
            out.b = arena.alloc((size_t)N * kg * 2);
            return enqueue_raw(base + ".weight", out.w.cpu_ptr, (size_t)N * K)
                && enqueue_raw(base + ".scales", out.s.cpu_ptr, (size_t)N * kg * 2)
                && enqueue_raw(base + ".biases", out.b.cpu_ptr, (size_t)N * kg * 2);
        };
        auto alloc_mlx8_fused = [&](const std::vector<std::pair<std::string, uint32_t>>& parts,
                                    uint32_t K, Mlx8Linear& out) -> bool {
            uint32_t total_N = 0;
            for (const auto& pr : parts) total_N += pr.second;
            out.N = total_N; out.K = K;
            size_t kg = K >> 6;
            out.w = arena.alloc((size_t)total_N * K);
            out.s = arena.alloc((size_t)total_N * kg * 2);
            out.b = arena.alloc((size_t)total_N * kg * 2);
            size_t row_off = 0;
            for (const auto& pr : parts) {
                uint8_t* dw = static_cast<uint8_t*>(out.w.cpu_ptr) + row_off * K;
                uint8_t* ds = static_cast<uint8_t*>(out.s.cpu_ptr) + row_off * kg * 2;
                uint8_t* db = static_cast<uint8_t*>(out.b.cpu_ptr) + row_off * kg * 2;
                if (!enqueue_raw(pr.first + ".weight", dw, (size_t)pr.second * K)) return false;
                if (!enqueue_raw(pr.first + ".scales", ds, (size_t)pr.second * kg * 2)) return false;
                if (!enqueue_raw(pr.first + ".biases", db, (size_t)pr.second * kg * 2)) return false;
                row_off += pr.second;
            }
            return true;
        };

        if (!alloc_bf16("language_model.model.embed_tokens.weight", (size_t)V * H, embed_tokens)) return false;
        if (!alloc_bf16("language_model.model.norm.weight", H, final_norm)) return false;
        if (!alloc_mlx8("language_model.lm_head", V, H, lm_head)) return false;

        for (int l = 0; l < (int)Qwen38Config::NUM_LAYERS; ++l) {
            auto& L = layers[l];
            L.is_full = Qwen38Config::is_full_attn(l);
            std::string pfx = "language_model.model.layers." + std::to_string(l) + ".";
            if (!alloc_bf16(pfx + "input_layernorm.weight", H, L.attn_norm)) return false;
            if (!alloc_bf16(pfx + "post_attention_layernorm.weight", H, L.ffn_norm)) return false;

            if (!L.is_full) {
                std::string lp = pfx + "linear_attn.";
                if (!alloc_mlx8_fused({
                        {lp + "in_proj_qkv", Qwen38Config::GDN_CONV_DIM},
                        {lp + "in_proj_z",   Qwen38Config::GDN_Z_DIM},
                        {lp + "in_proj_b",   Qwen38Config::GDN_V_HEADS},
                        {lp + "in_proj_a",   Qwen38Config::GDN_V_HEADS},
                    }, H, L.gdn.in_proj_all)) return false;
                if (!alloc_bf16(lp + "conv1d.weight", (size_t)Qwen38Config::GDN_CONV_DIM * 4u, L.gdn.conv_w)) return false;
                if (!alloc_f32(lp + "A_log", Qwen38Config::GDN_V_HEADS, L.gdn.A_log)) return false;
                if (!alloc_bf16(lp + "dt_bias", Qwen38Config::GDN_V_HEADS, L.gdn.dt_bias)) return false;
                if (!alloc_f32(lp + "norm.weight", Qwen38Config::GDN_HEAD_DIM, L.gdn.norm_w)) return false;
                if (!alloc_mlx8(lp + "out_proj", H, Qwen38Config::GDN_V_DIM, L.gdn.out_proj)) return false;
            } else {
                std::string sp = pfx + "self_attn.";
                if (!alloc_mlx8_fused({
                        {sp + "q_proj", Qwen38Config::FA_Q_OUT_DIM},
                        {sp + "k_proj", Qwen38Config::FA_KV_DIM},
                        {sp + "v_proj", Qwen38Config::FA_KV_DIM},
                    }, H, L.fa.qkv_proj)) return false;
                if (!alloc_bf16(sp + "q_norm.weight", Qwen38Config::FA_HEAD_DIM, L.fa.q_norm)) return false;
                if (!alloc_bf16(sp + "k_norm.weight", Qwen38Config::FA_HEAD_DIM, L.fa.k_norm)) return false;
                if (!alloc_mlx8(sp + "o_proj", H, Qwen38Config::FA_O_IN_DIM, L.fa.o_proj)) return false;
            }

            if (!alloc_mlx8(pfx + "mlp.gate_proj", I, H, L.gate_proj)) return false;
            if (!alloc_mlx8(pfx + "mlp.up_proj",   I, H, L.up_proj)) return false;
            if (!alloc_mlx8(pfx + "mlp.down_proj", H, I, L.down_proj)) return false;
        }

        // Load DFlash2 (Q4_0 5L + draft-only Q4_0 lm_head; target verify uses untouched exact MLX8 lm_head!)
        std::vector<CopyJob> df_jobs;
        struct Q4Job { std::string name; uint32_t N, K; Q4Linear* dst; uint32_t row_off; };
        std::vector<Q4Job> qjobs;
        SafetensorsIndex df_idx;
        std::string df_file;
        bool want_df = !dflash_dir.empty();
        if (want_df && df_idx.load_directory(dflash_dir)) {
            df_file = dflash_dir + "/model.safetensors";
            auto alloc_df_bf16 = [&](const std::string& name, size_t expected, Slice& out) -> bool {
                auto it = df_idx.tensors.find(name);
                if (it == df_idx.tensors.end() || it->second.nbytes != expected) return false;
                out = arena.alloc(expected);
                df_jobs.push_back(CopyJob{it->second.file_path, it->second.file_offset, expected, out.cpu_ptr, false});
                return true;
            };
            auto add_q4 = [&](const std::string& name, uint32_t N, uint32_t K, Q4Linear& dst) -> bool {
                if (df_idx.tensors.find(name) == df_idx.tensors.end()) return false;
                dst.N = N; dst.K = K;
                dst.w = arena.alloc((size_t)N * (K >> 1));
                dst.s = arena.alloc((size_t)N * (K >> 5) * 2);
                qjobs.push_back(Q4Job{name, N, K, &dst, 0u});
                return true;
            };
            bool df_ok = true;
            df_ok &= add_q4("fc.weight", H, 5u * H, dflash.fc_w);
            df_ok &= alloc_df_bf16("hidden_norm.weight", H * 2, dflash.hidden_norm);
            df_ok &= alloc_df_bf16("norm.weight", H * 2, dflash.final_norm);
            df_ok &= alloc_df_bf16("candidate_selector.hidden_projection.weight", (size_t)Qwen38Config::DF_SEL_RANK * H * 2, dflash.sel_hidden_proj);
            df_ok &= alloc_df_bf16("candidate_selector.predecessor_codebook", (size_t)V * Qwen38Config::DF_SEL_RANK * 2, dflash.sel_pred_cb);
            df_ok &= alloc_df_bf16("candidate_selector.successor_codebook",   (size_t)V * Qwen38Config::DF_SEL_RANK * 2, dflash.sel_succ_cb);
            dflash.lm_head_q4.N = V; dflash.lm_head_q4.K = H;
            dflash.lm_head_q4.w = arena.alloc((size_t)V * (H >> 1));
            dflash.lm_head_q4.s = arena.alloc((size_t)V * (H >> 5) * 2);
            for (int l = 0; l < (int)Qwen38Config::DF_LAYERS && df_ok; ++l) {
                auto& DL = dflash.layers[l];
                std::string pfx = "layers." + std::to_string(l) + ".";
                df_ok &= alloc_df_bf16(pfx + "input_layernorm.weight", H * 2, DL.input_norm);
                df_ok &= alloc_df_bf16(pfx + "post_attention_layernorm.weight", H * 2, DL.post_norm);
                df_ok &= alloc_df_bf16(pfx + "attention_conv.base_kernel", 2ull * 2 * H * 2, DL.attn_conv_base);
                df_ok &= alloc_df_bf16(pfx + "attention_conv.kernel_projection.weight", (size_t)Qwen38Config::DF_CONV_PROJ * H * 2, DL.attn_conv_proj);
                df_ok &= alloc_df_bf16(pfx + "mlp_conv.base_kernel", 2ull * 2 * H * 2, DL.mlp_conv_base);
                df_ok &= alloc_df_bf16(pfx + "mlp_conv.kernel_projection.weight", (size_t)Qwen38Config::DF_CONV_PROJ * H * 2, DL.mlp_conv_proj);
                df_ok &= alloc_df_bf16(pfx + "self_attn.q_norm.weight", 128ull * 2, DL.q_norm);
                df_ok &= alloc_df_bf16(pfx + "self_attn.k_norm.weight", 128ull * 2, DL.k_norm);
                {
                    uint32_t nq = Qwen38Config::DF_Q_DIM, nkv = Qwen38Config::DF_KV_DIM, ntot = nq + 2u * nkv;
                    std::string sq = pfx + "self_attn.q_proj.weight";
                    std::string sk = pfx + "self_attn.k_proj.weight";
                    std::string sv = pfx + "self_attn.v_proj.weight";
                    if (df_idx.tensors.count(sq) && df_idx.tensors.count(sk) && df_idx.tensors.count(sv)) {
                        DL.qkv_proj.N = ntot; DL.qkv_proj.K = H;
                        DL.qkv_proj.w = arena.alloc((size_t)ntot * (H >> 1));
                        DL.qkv_proj.s = arena.alloc((size_t)ntot * (H >> 5) * 2);
                        DL.q_proj.N = nq;  DL.q_proj.K = H;
                        DL.k_proj.N = nkv; DL.k_proj.K = H;
                        DL.v_proj.N = nkv; DL.v_proj.K = H;
                        qjobs.push_back(Q4Job{sq, nq,  H, &DL.qkv_proj, 0u});
                        qjobs.push_back(Q4Job{sk, nkv, H, &DL.qkv_proj, nq});
                        qjobs.push_back(Q4Job{sv, nkv, H, &DL.qkv_proj, nq + nkv});
                    } else { df_ok = false; }
                }
                df_ok &= add_q4(pfx + "self_attn.o_proj.weight", H, Qwen38Config::DF_Q_DIM, DL.o_proj);
                df_ok &= add_q4(pfx + "mlp.gate_proj.weight", Qwen38Config::DF_INTER, H, DL.gate_proj);
                df_ok &= add_q4(pfx + "mlp.up_proj.weight",   Qwen38Config::DF_INTER, H, DL.up_proj);
                df_ok &= add_q4(pfx + "mlp.down_proj.weight", H, Qwen38Config::DF_INTER, DL.down_proj);
            }
            dflash.loaded = df_ok;
        }

        // Single arena commit + parallel pread + parallel DFlash2 Q4_0 + draft lm_head_q4 quantization!
        arena.commit_and_first_touch(first_touch_pso);
        if (dflash.loaded) {
            auto sub_slice = [](const Slice& base, size_t byte_off, size_t nbytes) -> Slice {
                Slice r = base;
                r.offset += byte_off;
                r.gpu_addr += byte_off;
                r.cpu_ptr = static_cast<uint8_t*>(base.cpu_ptr) + byte_off;
                r.size = nbytes;
                return r;
            };
            uint32_t nq = Qwen38Config::DF_Q_DIM, nkv = Qwen38Config::DF_KV_DIM;
            size_t wb_row = H >> 1, sb_row = (size_t)(H >> 5) * 2;
            for (int l = 0; l < (int)Qwen38Config::DF_LAYERS; ++l) {
                auto& DL = dflash.layers[l];
                DL.q_proj.w = sub_slice(DL.qkv_proj.w, 0, (size_t)nq * wb_row);
                DL.q_proj.s = sub_slice(DL.qkv_proj.s, 0, (size_t)nq * sb_row);
                DL.k_proj.w = sub_slice(DL.qkv_proj.w, (size_t)nq * wb_row, (size_t)nkv * wb_row);
                DL.k_proj.s = sub_slice(DL.qkv_proj.s, (size_t)nq * sb_row, (size_t)nkv * sb_row);
                DL.v_proj.w = sub_slice(DL.qkv_proj.w, (size_t)(nq + nkv) * wb_row, (size_t)nkv * wb_row);
                DL.v_proj.s = sub_slice(DL.qkv_proj.s, (size_t)(nq + nkv) * sb_row, (size_t)nkv * sb_row);
            }
        }
        jobs.insert(jobs.end(), df_jobs.begin(), df_jobs.end());
        if (!run_copy_jobs(jobs)) { fprintf(stderr, "[weights] run_copy_jobs failed!\n"); return false; }

        if (dflash.loaded && !qjobs.empty()) {
            std::atomic<size_t> qnext{0};
            unsigned nthreads = std::min<unsigned>(12, std::max<unsigned>(4, std::thread::hardware_concurrency()));
            std::vector<std::thread> qw;
            // Quantize DFlash2 5L + draft-only lm_head_q4 concurrently!
            constexpr uint32_t LM_CHUNKS = 32;
            size_t total_tasks = qjobs.size() + LM_CHUNKS;
            for (unsigned t = 0; t < nthreads; ++t) {
                qw.emplace_back([&]() {
                    int fd = ::open(df_file.c_str(), O_RDONLY);
                    std::vector<uint16_t> buf;
                    while (true) {
                        size_t i = qnext.fetch_add(1, std::memory_order_relaxed);
                        if (i >= total_tasks) break;
                        if (i < qjobs.size()) {
                            const auto& qj = qjobs[i];
                            const auto& ti = df_idx.tensors.at(qj.name);
                            buf.resize(ti.nbytes >> 1);
                            ::pread(fd, buf.data(), ti.nbytes, (off_t)ti.file_offset);
                            uint8_t* dw = static_cast<uint8_t*>(qj.dst->w.cpu_ptr) + (size_t)qj.row_off * (qj.K >> 1);
                            uint16_t* ds = static_cast<uint16_t*>(qj.dst->s.cpu_ptr) + (size_t)qj.row_off * (qj.K >> 5);
                            quantize_bf16_to_q4(buf.data(), dw, ds, qj.N, qj.K);
                        } else {
                            uint32_t ci = (uint32_t)(i - qjobs.size());
                            uint32_t r0 = (uint32_t)((uint64_t)V * ci / LM_CHUNKS);
                            uint32_t r1 = (uint32_t)((uint64_t)V * (ci + 1u) / LM_CHUNKS);
                            quantize_mlx8_to_q4_rows(
                                static_cast<const uint8_t*>(lm_head.w.cpu_ptr),
                                static_cast<const uint16_t*>(lm_head.s.cpu_ptr),
                                static_cast<const uint16_t*>(lm_head.b.cpu_ptr),
                                static_cast<uint8_t*>(dflash.lm_head_q4.w.cpu_ptr),
                                static_cast<uint16_t*>(dflash.lm_head_q4.s.cpu_ptr),
                                r0, r1, H);
                        }
                    }
                    if (fd >= 0) ::close(fd);
                });
            }
            for (auto& w : qw) w.join();
        }

        auto t1 = std::chrono::steady_clock::now();
        fprintf(stderr, "[weights] Loaded Qwen3.8-27B MLX-8bit%s in %.2fs (%.2f GiB across %zu slabs)\n",
                dflash.loaded ? " + Q4_0 DFlash2" : "",
                std::chrono::duration<double>(t1 - t0).count(),
                (double)arena.total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                arena.num_slabs());
        return true;
    }

    bool load_solospec(const std::string& solospec_dir, bool enable_q4_draft,
                       MetalArena& solo_arena, MMPipeline* first_touch_pso) {
        if (solospec_dir.empty()) return false;
        auto t0 = std::chrono::steady_clock::now();
        SafetensorsIndex ad_idx, lt_idx;
        if (!ad_idx.parse_shard_header(solospec_dir + "/adapter_model.safetensors")) {
            fprintf(stderr, "[solospec] Failed to open %s/adapter_model.safetensors\n", solospec_dir.c_str());
            return false;
        }
        if (!lt_idx.parse_shard_header(solospec_dir + "/litetree/head.safetensors")) {
            fprintf(stderr, "[solospec] Failed to open %s/litetree/head.safetensors\n", solospec_dir.c_str());
            return false;
        }
        constexpr uint32_t H = Qwen38Config::H;
        constexpr uint32_t I = Qwen38Config::INTER;
        constexpr uint32_t V = Qwen38Config::VOCAB_SIZE;
        constexpr uint32_t R = Qwen38Config::SOLO_LORA_RANK;
        constexpr uint32_t D_IN = 6144;
        constexpr uint32_t LT_R = Qwen38Config::SOLO_LT_R;
        constexpr uint32_t LT_HID = Qwen38Config::SOLO_LT_HID;

        // Allocate LoRA BF16 tensors (176 MiB)
        for (uint32_t l = 0; l < Qwen38Config::NUM_LAYERS; ++l) {
            solo.lora_A[l] = solo_arena.alloc((size_t)R * D_IN * 2);
            solo.lora_B[l] = solo_arena.alloc((size_t)H * R * 2);
        }
        // Allocate LiteTree tensors (~495 MiB including vocab tables)
        solo.lt_w        = solo_arena.alloc((size_t)H * 4);
        solo.lt_Wv       = solo_arena.alloc((size_t)LT_R * H * 2);
        solo.lt_Wu       = solo_arena.alloc((size_t)LT_R * H * 2);
        solo.lt_unary    = solo_arena.alloc((size_t)V * 4);
        solo.lt_child    = solo_arena.alloc((size_t)V * LT_R * 2);
        solo.lt_parent   = solo_arena.alloc((size_t)V * LT_R * 2);
        solo.lt_Wh       = solo_arena.alloc((size_t)LT_R * H * 2);
        solo.lt_mix      = solo_arena.alloc((size_t)LT_R * 544u * 4);
        solo.lt_W1_rowT  = solo_arena.alloc((size_t)104u * LT_HID * 4);
        solo.lt_W1_slotT = solo_arena.alloc((size_t)21u * LT_HID * 4);
        solo.lt_w_plp    = solo_arena.alloc((size_t)LT_HID * 4);
        solo.lt_W1_pinT  = solo_arena.alloc((size_t)21u * LT_HID * 4);
        solo.lt_b1       = solo_arena.alloc((size_t)LT_HID * 4);
        solo.lt_W2T      = solo_arena.alloc((size_t)LT_HID * 22u * 4);
        solo.lt_b2       = solo_arena.alloc((size_t)22u * 4);
        solo.lt_q_nxt    = solo_arena.alloc((size_t)21u * 4);
        solo.lt_q_prv    = solo_arena.alloc((size_t)21u * 4);
        solo.lt_g        = solo_arena.alloc((size_t)31u * LT_R * 4);
        solo.lt_gh       = solo_arena.alloc((size_t)31u * LT_R * 4);
        solo.lt_log_a    = solo_arena.alloc((size_t)31u * 4);
        solo.lt_eq       = solo_arena.alloc((size_t)31u * 4);
        solo.lt_bn       = solo_arena.alloc((size_t)31u * 4);
        solo.lt_T        = solo_arena.alloc((size_t)31u * 21u * 20u * 4);

        auto alloc_q4 = [&](uint32_t N, uint32_t K, Q4Linear& out) {
            out.N = N; out.K = K;
            out.w = solo_arena.alloc((size_t)N * (K >> 1));
            out.s = solo_arena.alloc((size_t)N * (K >> 5) * 2);
        };
        if (enable_q4_draft) {
            for (uint32_t l = 0; l < Qwen38Config::NUM_LAYERS; ++l) {
                auto& QL = solo.q4_layers[l];
                if (!layers[l].is_full) {
                    alloc_q4(Qwen38Config::GDN_IN_ALL_DIM, H, QL.in_proj_all);
                    alloc_q4(H, Qwen38Config::GDN_V_DIM, QL.out_proj);
                } else {
                    alloc_q4(Qwen38Config::FA_QKV_DIM, H, QL.qkv_proj);
                    alloc_q4(H, Qwen38Config::FA_O_IN_DIM, QL.o_proj);
                }
                alloc_q4(I, H, QL.gate_proj);
                alloc_q4(I, H, QL.up_proj);
                alloc_q4(H, I, QL.down_proj);
            }
            if (dflash.loaded) {
                solo.lm_head_q4 = dflash.lm_head_q4;
            } else {
                alloc_q4(V, H, solo.lm_head_q4);
            }
        }

        solo_arena.commit_and_first_touch(first_touch_pso);

        // Read & convert F32 LoRA weights -> BF16 (pre-baking scale=2.0 into lora_B!)
        auto read_f32_tensor = [](const SafetensorsIndex& sidx, int fd, const std::string& name, std::vector<float>& out) -> bool {
            auto it = sidx.tensors.find(name);
            if (it == sidx.tensors.end() || it->second.dtype != "F32") {
                fprintf(stderr, "[solospec] Missing/non-F32 tensor %s\n", name.c_str());
                return false;
            }
            out.resize(it->second.nbytes >> 2);
            size_t done = 0;
            uint8_t* dp = reinterpret_cast<uint8_t*>(out.data());
            while (done < it->second.nbytes) {
                ssize_t nr = ::pread(fd, dp + done, it->second.nbytes - done, (off_t)(it->second.file_offset + done));
                if (nr <= 0) return false;
                done += (size_t)nr;
            }
            return true;
        };

        {
            std::atomic<uint32_t> next_l{0};
            std::atomic<bool> ok{true};
            unsigned nt = 8;
            std::vector<std::thread> workers;
            std::string ad_path = solospec_dir + "/adapter_model.safetensors";
            for (unsigned t = 0; t < nt; ++t) {
                workers.emplace_back([&]() {
                    int fd = ::open(ad_path.c_str(), O_RDONLY);
                    if (fd < 0) { ok.store(false); return; }
                    std::vector<float> buf;
                    while (ok.load(std::memory_order_relaxed)) {
                        uint32_t l = next_l.fetch_add(1, std::memory_order_relaxed);
                        if (l >= Qwen38Config::NUM_LAYERS) break;
                        std::string base = "base_model.model.model.layers." + std::to_string(l) +
                                           (layers[l].is_full ? ".self_attn.o_proj" : ".linear_attn.out_proj");
                        if (!read_f32_tensor(ad_idx, fd, base + ".lora_A.weight", buf) || buf.size() != (size_t)R * D_IN) {
                            ok.store(false); break;
                        }
                        uint16_t* dA = static_cast<uint16_t*>(solo.lora_A[l].cpu_ptr);
                        for (size_t i = 0; i < buf.size(); ++i) dA[i] = f32_to_bf16(buf[i]);
                        if (!read_f32_tensor(ad_idx, fd, base + ".lora_B.weight", buf) || buf.size() != (size_t)H * R) {
                            ok.store(false); break;
                        }
                        uint16_t* dB = static_cast<uint16_t*>(solo.lora_B[l].cpu_ptr);
                        for (size_t i = 0; i < buf.size(); ++i) dB[i] = f32_to_bf16(buf[i] * Qwen38Config::SOLO_LORA_SCALE);
                    }
                    ::close(fd);
                });
            }
            for (auto& w : workers) w.join();
            if (!ok.load()) return false;
        }

        // Read & pack LiteTree head tensors (exact match to LiteTreeScorer.__init__)
        {
            int fd = ::open((solospec_dir + "/litetree/head.safetensors").c_str(), O_RDONLY);
            if (fd < 0) return false;
            std::vector<float> buf, buf2;
            auto copy_f32 = [&](const std::string& name, Slice& dst, size_t n) -> bool {
                if (!read_f32_tensor(lt_idx, fd, name, buf) || buf.size() != n) return false;
                std::memcpy(dst.cpu_ptr, buf.data(), n * 4);
                return true;
            };
            auto copy_bf16 = [&](const std::string& name, Slice& dst, size_t n) -> bool {
                if (!read_f32_tensor(lt_idx, fd, name, buf) || buf.size() != n) return false;
                uint16_t* dp = static_cast<uint16_t*>(dst.cpu_ptr);
                for (size_t i = 0; i < n; ++i) dp[i] = f32_to_bf16(buf[i]);
                return true;
            };
            bool ok = true;
            ok &= copy_f32 ("w.weight",   solo.lt_w,  H);
            ok &= copy_bf16("Wv.weight",  solo.lt_Wv, (size_t)LT_R * H);
            ok &= copy_bf16("Wu.weight",  solo.lt_Wu, (size_t)LT_R * H);
            ok &= copy_bf16("Wh.weight",  solo.lt_Wh, (size_t)LT_R * H);
            ok &= copy_f32 ("mlp.0.bias", solo.lt_b1, LT_HID);
            ok &= copy_f32 ("mlp.2.bias", solo.lt_b2, 22);
            ok &= copy_f32 ("g",          solo.lt_g,  31u * LT_R);
            ok &= copy_f32 ("gh",         solo.lt_gh, 31u * LT_R);
            ok &= copy_f32 ("log_a",      solo.lt_log_a, 31);
            ok &= copy_f32 ("eq",         solo.lt_eq, 31);
            ok &= copy_f32 ("bn",         solo.lt_bn, 31);
            ok &= copy_f32 ("T",          solo.lt_T,  31u * 21u * 20u);

            // q.weight [1, 42] -> q_nxt [21], q_prv [21]
            if (ok && read_f32_tensor(lt_idx, fd, "q.weight", buf) && buf.size() == 42) {
                std::memcpy(solo.lt_q_nxt.cpu_ptr, buf.data(), 21 * 4);
                std::memcpy(solo.lt_q_prv.cpu_ptr, buf.data() + 21, 21 * 4);
            } else ok = false;

            // mix = cat(M[512, 512], Wm[32, 512], dim=0).T -> [512, 544]
            if (ok && read_f32_tensor(lt_idx, fd, "M.weight", buf) && buf.size() == LT_R * LT_R
                   && read_f32_tensor(lt_idx, fd, "Wm.weight", buf2) && buf2.size() == 32u * LT_R) {
                float* dst = static_cast<float*>(solo.lt_mix.cpu_ptr);
                for (uint32_t k = 0; k < LT_R; ++k) {
                    for (uint32_t c = 0; c < LT_R; ++c) dst[(size_t)k * 544u + c] = buf[(size_t)c * LT_R + k];
                    for (uint32_t c = 0; c < 32u;  ++c) dst[(size_t)k * 544u + LT_R + c] = buf2[(size_t)c * LT_R + k];
                }
            } else ok = false;

            // mlp.0.weight [512, 147] -> split (72 context, 21 slot, 1 log_p, 21 rank, 32 hidden)
            if (ok && read_f32_tensor(lt_idx, fd, "mlp.0.weight", buf) && buf.size() == LT_HID * 147u) {
                float* d_row  = static_cast<float*>(solo.lt_W1_rowT.cpu_ptr);  // [104, 512]
                float* d_slot = static_cast<float*>(solo.lt_W1_slotT.cpu_ptr); // [21, 512]
                float* d_plp  = static_cast<float*>(solo.lt_w_plp.cpu_ptr);    // [512]
                float* d_pin  = static_cast<float*>(solo.lt_W1_pinT.cpu_ptr);  // [21, 512]
                for (uint32_t h = 0; h < LT_HID; ++h) {
                    const float* row = buf.data() + (size_t)h * 147u;
                    for (uint32_t i = 0; i < 72u; ++i) d_row[(size_t)i * LT_HID + h] = row[i];
                    for (uint32_t i = 0; i < 21u; ++i) d_slot[(size_t)i * LT_HID + h] = row[72u + i];
                    d_plp[h] = row[93u];
                    for (uint32_t i = 0; i < 21u; ++i) d_pin[(size_t)i * LT_HID + h] = row[94u + i];
                    for (uint32_t i = 0; i < 32u; ++i) d_row[(size_t)(72u + i) * LT_HID + h] = row[115u + i];
                }
            } else ok = false;

            // mlp.2.weight [22, 512].T -> [512, 22]
            if (ok && read_f32_tensor(lt_idx, fd, "mlp.2.weight", buf) && buf.size() == 22u * LT_HID) {
                float* d_w2 = static_cast<float*>(solo.lt_W2T.cpu_ptr);
                for (uint32_t h = 0; h < LT_HID; ++h)
                    for (uint32_t o = 0; o < 22u; ++o)
                        d_w2[(size_t)h * 22u + o] = buf[(size_t)o * LT_HID + h];
            } else ok = false;

            ::close(fd);
            if (!ok) return false;
        }

        solo.loaded = true;
        solo.q4_draft = enable_q4_draft;
        auto t1 = std::chrono::steady_clock::now();
        fprintf(stderr, "[solospec] Loaded rank-128 LoRA + LiteTree head (%s) in %.2fs (%.2f GiB solo arena)\n",
                enable_q4_draft ? "Q4_0 draft turbo" : "MLX8 draft",
                std::chrono::duration<double>(t1 - t0).count(),
                (double)solo_arena.total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0));
        return true;
    }
};

} // namespace qwen38
