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
    Q4Linear q_proj;
    Q4Linear k_proj;
    Q4Linear v_proj;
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
    unsigned nthreads = std::min<unsigned>(16, std::max<unsigned>(4, std::thread::hardware_concurrency()));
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
        struct Q4Job { std::string name; uint32_t N, K; Q4Linear* dst; };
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
                qjobs.push_back(Q4Job{name, N, K, &dst});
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
                df_ok &= add_q4(pfx + "self_attn.q_proj.weight", Qwen38Config::DF_Q_DIM, H, DL.q_proj);
                df_ok &= add_q4(pfx + "self_attn.k_proj.weight", Qwen38Config::DF_KV_DIM, H, DL.k_proj);
                df_ok &= add_q4(pfx + "self_attn.v_proj.weight", Qwen38Config::DF_KV_DIM, H, DL.v_proj);
                df_ok &= add_q4(pfx + "self_attn.o_proj.weight", H, Qwen38Config::DF_Q_DIM, DL.o_proj);
                df_ok &= add_q4(pfx + "mlp.gate_proj.weight", Qwen38Config::DF_INTER, H, DL.gate_proj);
                df_ok &= add_q4(pfx + "mlp.up_proj.weight",   Qwen38Config::DF_INTER, H, DL.up_proj);
                df_ok &= add_q4(pfx + "mlp.down_proj.weight", H, Qwen38Config::DF_INTER, DL.down_proj);
            }
            dflash.loaded = df_ok;
        }

        // Single arena commit + parallel pread + parallel DFlash2 Q4_0 + draft lm_head_q4 quantization!
        arena.commit_and_first_touch(first_touch_pso);
        jobs.insert(jobs.end(), df_jobs.begin(), df_jobs.end());
        if (!run_copy_jobs(jobs)) { fprintf(stderr, "[weights] run_copy_jobs failed!\n"); return false; }

        if (dflash.loaded && !qjobs.empty()) {
            std::atomic<size_t> qnext{0};
            unsigned nthreads = std::min<unsigned>(16, std::max<unsigned>(4, std::thread::hardware_concurrency()));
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
                            quantize_bf16_to_q4(buf.data(), static_cast<uint8_t*>(qj.dst->w.cpu_ptr),
                                                static_cast<uint16_t*>(qj.dst->s.cpu_ptr), qj.N, qj.K);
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
};

} // namespace qwen38
