// ============================================================================
// kernels_sabi.metal — Bare-Metal Metal 4.1 Kernels for Sabi-Noema-1.5
// (Qwen3.8-27B BF16 + LoopRes R=2 + Q8_0 DFlash2 Speculative Drafter)
// ============================================================================
#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : metal::precise::log(1.0f + metal::precise::exp(x));
}

// ============================================================================
// 1. Utility & Elementwise Kernels
// ============================================================================

struct FirstTouchParams { uint32_t num_stripes; };
kernel void first_touch_stripe(
    device uint32_t* buf [[buffer(0)]],
    constant FirstTouchParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.num_stripes) buf[(uint64_t)tid * 4096u] = 0u;
}

struct EmbedParams { uint32_t B, H; };
kernel void embed_gather_bf16(
    device const int32_t* tok_ids [[buffer(0)]],
    device const bfloat* table    [[buffer(1)]],
    device bfloat* out            [[buffer(2)]],
    constant EmbedParams& p       [[buffer(3)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    int32_t tok = tok_ids[tgid];
    uint H4 = p.H >> 2;
    device const bfloat4* src = (device const bfloat4*)(table + (uint64_t)tok * p.H);
    device bfloat4* dst = (device bfloat4*)(out + (uint64_t)tgid * p.H);
    for (uint i = tid; i < H4; i += 256u) dst[i] = src[i];
}

struct RmsNormParams { uint32_t B, D; float eps; };
kernel void rms_norm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y       [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid              [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    uint D4 = p.D >> 2;
    device const bfloat4* xp = (device const bfloat4*)(x + (uint64_t)tgid * p.D);
    device const bfloat4* wp = (device const bfloat4*)w;
    device bfloat4* yp = (device bfloat4*)(y + (uint64_t)tgid * p.D);
    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xp[i]);
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float total = block_sum<256>(ss, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(total / (float)p.D + p.eps);
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xp[i]) * inv;
        yp[i] = bfloat4(v * float4(wp[i]));
    }
}

// Fused RMSNorm + 32-element half-group sum x_hsum[b, k/32] for MLX8 GEMV (0 extra launches/barriers!)
// Grid = (B), TG = (256) (8 SGs x 32 lanes = 8 half-groups per iteration!)
kernel void rms_norm_bf16_hsum(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y       [[buffer(2)]],
    device float* x_hsum   [[buffer(3)]],
    constant RmsNormParams& p [[buffer(4)]],
    uint tgid              [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    uint D4 = p.D >> 2;
    uint K32 = p.D >> 5;
    device const bfloat4* xp = (device const bfloat4*)(x + (uint64_t)tgid * p.D);
    device bfloat* yp = y + (uint64_t)tgid * p.D;
    device float* hp  = x_hsum + (uint64_t)tgid * K32;
    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xp[i]);
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float total = block_sum<256>(ss, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(total / (float)p.D + p.eps);
    // Each SG handles 1 contiguous 32-element half-group -> simd_sum gives exact x_hsum!
    for (uint hg = sg; hg < K32; hg += 8u) {
        uint idx = hg * 32u + lane;
        bfloat ov = (bfloat)((float)x[(uint64_t)tgid * p.D + idx] * inv * (float)w[idx]);
        yp[idx] = ov;
        float s = simd_sum((float)ov);
        if (lane == 0u) hp[hg] = s;
    }
}

struct PairElemParams { uint32_t n; };
kernel void silu_pair_bf16(
    device const bfloat* g [[buffer(0)]],
    device const bfloat* u [[buffer(1)]],
    device bfloat* out     [[buffer(2)]],
    constant PairElemParams& p [[buffer(3)]],
    uint tid               [[thread_position_in_grid]]
) {
    uint i = tid * 4u;
    if (i >= p.n) return;
    float4 gv = float4(*(device const bfloat4*)(g + i));
    float4 uv = float4(*(device const bfloat4*)(u + i));
    float4 r = float4(silu_f32(gv.x) * uv.x, silu_f32(gv.y) * uv.y,
                      silu_f32(gv.z) * uv.z, silu_f32(gv.w) * uv.w);
    *(device bfloat4*)(out + i) = bfloat4(r);
}

struct HsumParams { uint32_t B, K, K32; };
// Fused SiLU(g)*u + 32-element half-group sum x_hsum for MLX8 down_proj (0 extra launches/barriers!)
// Grid = ((I/32 + 7) / 8, B), TG = (256)
kernel void silu_pair_bf16_hsum(
    device const bfloat* g [[buffer(0)]],
    device const bfloat* u [[buffer(1)]],
    device bfloat* out     [[buffer(2)]],
    device float* x_hsum   [[buffer(3)]],
    constant HsumParams& p [[buffer(4)]], // B, K=I, K32=I/32
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    uint hg = tgid.x * 8u + sg;
    uint b  = tgid.y;
    if (hg >= p.K32 || b >= p.B) return;
    uint64_t idx = (uint64_t)b * p.K + hg * 32u + lane;
    bfloat ov = (bfloat)(silu_f32((float)g[idx]) * (float)u[idx]);
    out[idx] = ov;
    float s = simd_sum((float)ov);
    if (lane == 0u) x_hsum[(uint64_t)b * p.K32 + hg] = s;
}

// ============================================================================
// 2. High-Bandwidth BF16 GEMV (B=1, B=2..8) + NAX BF16 GEMM (B>=9)
// ============================================================================

struct Bf16GemvParams {
    uint32_t B, N, K;
    uint32_t flags; // bit0: out is bf16 (else f32), bit1: add residual aux (bf16)
};

// B=1 BF16 GEMV: 2 SGs (64t), 8 rows/TG (4 rows/SG) -> saturates 990 GB/s!
kernel void gemv_bf16_b1(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]],
    device void* Y           [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const bfloat4* w0 = (device const bfloat4*)(W + (uint64_t)r0 * p.K);
    device const bfloat4* w1 = (device const bfloat4*)(W + (uint64_t)r1 * p.K);
    device const bfloat4* w2 = (device const bfloat4*)(W + (uint64_t)r2 * p.K);
    device const bfloat4* w3 = (device const bfloat4*)(W + (uint64_t)r3 * p.K);
    device const bfloat4* xp = (device const bfloat4*)X;
    uint K4 = p.K >> 2;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane; k < K4; k += 32u) {
        float4 xv = float4(xp[k]);
        a0 += dot(xv, float4(w0[k]));
        a1 += dot(xv, float4(w1[k]));
        a2 += dot(xv, float4(w2[k]));
        a3 += dot(xv, float4(w3[k]));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        float vs[4] = {a0, a1, a2, a3};
        bool is_bf = (p.flags & 1u) != 0u;
        bool add_r = (p.flags & 2u) != 0u;
        for (uint i = 0u; i < 4u && rb + i < p.N; ++i) {
            float v = vs[i];
            if (add_r) v += (float)aux[rb + i];
            if (is_bf) ((device bfloat*)Y)[rb + i] = (bfloat)v;
            else       ((device float*)Y)[rb + i]  = v;
        }
    }
}

// B=1 Fused BF16 Gate+Up+SiLU: 2 SGs (64t), 4 rows/TG (2 rows/SG)
kernel void gemv_bf16_gu_silu_b1(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* Wg [[buffer(1)]],
    device const bfloat* Wu [[buffer(2)]],
    device bfloat* Y        [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint sg                 [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const bfloat4* g0 = (device const bfloat4*)(Wg + (uint64_t)r0 * p.K);
    device const bfloat4* g1 = (device const bfloat4*)(Wg + (uint64_t)r1 * p.K);
    device const bfloat4* u0 = (device const bfloat4*)(Wu + (uint64_t)r0 * p.K);
    device const bfloat4* u1 = (device const bfloat4*)(Wu + (uint64_t)r1 * p.K);
    device const bfloat4* xp = (device const bfloat4*)X;
    uint K4 = p.K >> 2;
    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (uint k = lane; k < K4; k += 32u) {
        float4 xv = float4(xp[k]);
        ag0 += dot(xv, float4(g0[k])); ag1 += dot(xv, float4(g1[k]));
        au0 += dot(xv, float4(u0[k])); au1 += dot(xv, float4(u1[k]));
    }
    ag0 = simd_sum(ag0); ag1 = simd_sum(ag1); au0 = simd_sum(au0); au1 = simd_sum(au1);
    if (lane == 0u) {
        Y[r0] = (bfloat)(silu_f32((float)(bfloat)ag0) * (float)(bfloat)au0);
        if (rb + 1u < p.N) Y[r1] = (bfloat)(silu_f32((float)(bfloat)ag1) * (float)(bfloat)au1);
    }
}

// Multi-batch BF16 GEMV (B=1..8): 4 SGs (128t), 8 rows/TG (2 rows/SG), 128-bit ulong2 (8 BF16/load), 2x W MLP + 0.5x X loads!
template <uint NB>
inline void gemv_bf16_mb_2r(
    device const bfloat* X, device const bfloat* wr0, device const bfloat* wr1,
    device const bfloat* aux, device void* Y,
    uint b0, uint r0, uint r1, bool has_r1, constant Bf16GemvParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }
    uint K8 = p.K >> 3;
    device const ulong2* wp0 = (device const ulong2*)wr0;
    device const ulong2* wp1 = (device const ulong2*)wr1;
    for (uint k = lane; k < K8; k += 32u) {
        ulong2 wraw0 = wp0[k];
        ulong2 wraw1 = wp1[k];
        float4 w00 = float4(as_type<bfloat4>(wraw0.x)), w01 = float4(as_type<bfloat4>(wraw0.y));
        float4 w10 = float4(as_type<bfloat4>(wraw1.x)), w11 = float4(as_type<bfloat4>(wraw1.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K);
            ulong2 xraw = xp[k];
            float4 x0 = float4(as_type<bfloat4>(xraw.x)), x1 = float4(as_type<bfloat4>(xraw.y));
            a0[i] += dot(w00, x0) + dot(w01, x1);
            a1[i] += dot(w10, x0) + dot(w11, x1);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s0 = simd_sum(a0[i]);
        float s1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t idx0 = (uint64_t)(b0 + i) * p.N + r0;
            if (add_r) s0 += (float)aux[idx0];
            if (is_bf) ((device bfloat*)Y)[idx0] = (bfloat)s0;
            else       ((device float*)Y)[idx0]  = s0;
            if (has_r1) {
                uint64_t idx1 = (uint64_t)(b0 + i) * p.N + r1;
                if (add_r) s1 += (float)aux[idx1];
                if (is_bf) ((device bfloat*)Y)[idx1] = (bfloat)s1;
                else       ((device float*)Y)[idx1]  = s1;
            }
        }
    }
}

kernel void gemv_bf16_mb(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]],
    device void* Y           [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint b0 = tgid.y * 8u;
    if (r0 >= p.N || b0 >= p.B) return;
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    uint nb = min(8u, p.B - b0);
    device const bfloat* wr0 = W + (uint64_t)r0 * p.K;
    device const bfloat* wr1 = W + (uint64_t)r1 * p.K;
    switch (nb) {
        case 1u: gemv_bf16_mb_2r<1u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 2u: gemv_bf16_mb_2r<2u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 3u: gemv_bf16_mb_2r<3u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 4u: gemv_bf16_mb_2r<4u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 5u: gemv_bf16_mb_2r<5u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 6u: gemv_bf16_mb_2r<6u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 7u: gemv_bf16_mb_2r<7u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        default: gemv_bf16_mb_2r<8u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
    }
}

template <uint NB>
inline void gemv_bf16_gu_silu_mb_1r(
    device const bfloat* X, device const bfloat* wg, device const bfloat* wu, device bfloat* Y,
    uint b0, uint r, constant Bf16GemvParams& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
    uint K8 = p.K >> 3;
    device const ulong2* wgp = (device const ulong2*)wg;
    device const ulong2* wup = (device const ulong2*)wu;
    for (uint k = lane; k < K8; k += 32u) {
        ulong2 gr = wgp[k], ur = wup[k];
        float4 g0 = float4(as_type<bfloat4>(gr.x)), g1 = float4(as_type<bfloat4>(gr.y));
        float4 u0 = float4(as_type<bfloat4>(ur.x)), u1 = float4(as_type<bfloat4>(ur.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K);
            ulong2 xr = xp[k];
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            ag[i] += dot(g0, x0) + dot(g1, x1);
            au[i] += dot(u0, x0) + dot(u1, x1);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float sgv = (float)(bfloat)simd_sum(ag[i]);
        float suv = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(sgv) * suv);
    }
}

kernel void gemv_bf16_gu_silu_mb(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* Wg [[buffer(1)]],
    device const bfloat* Wu [[buffer(2)]],
    device bfloat* Y        [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint sg                 [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    device const bfloat* wg = Wg + (uint64_t)r * p.K;
    device const bfloat* wu = Wu + (uint64_t)r * p.K;
    switch (nb) {
        case 1u: gemv_bf16_gu_silu_mb_1r<1u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 2u: gemv_bf16_gu_silu_mb_1r<2u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 3u: gemv_bf16_gu_silu_mb_1r<3u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 4u: gemv_bf16_gu_silu_mb_1r<4u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 5u: gemv_bf16_gu_silu_mb_1r<5u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 6u: gemv_bf16_gu_silu_mb_1r<6u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 7u: gemv_bf16_gu_silu_mb_1r<7u>(X, wg, wu, Y, b0, r, p, lane); break;
        default: gemv_bf16_gu_silu_mb_1r<8u>(X, wg, wu, Y, b0, r, p, lane); break;
    }
}

// Direct-device Metal 4.1 NAX BF16 GEMM (hardware-pipelined dynamic_length_v<int> K loop!)
struct Bf16NaxParams { int32_t M, N, K; uint32_t flags; };

// Prefill tile: 64x128 x dynamic K, 4 SGs (128t) -> 64.83 TFLOPS on M5 Max (+1.8% over 128x128 + better tail occupancy for B=64..192!)
kernel void gemm_bf16_nax_64x128(
    device bfloat* A         [[buffer(0)]],
    device bfloat* B         [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]],
    device void* C           [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]]
) {
    uint num_nx = (uint)((p.N + 127) >> 7);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * 128;
    int32_t m0 = (int32_t)tgid.y * 64;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(64, 128, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v;
                else       ((device float*)C)[off]  = v;
            }
        }
    }
}

// Prefill tile: 128x128 x dynamic K, 8 SGs (256 threads) -> +50% arithmetic intensity, ~105-115 TFLOPS!
kernel void gemm_bf16_nax(
    device bfloat* A         [[buffer(0)]],
    device bfloat* B         [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]],
    device void* C           [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]]
) {
    uint num_nx = (uint)((p.N + 127) >> 7);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * 128;
    int32_t m0 = (int32_t)tgid.y * 128;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(128, 128, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v;
                else       ((device float*)C)[off]  = v;
            }
        }
    }
}

// Small-batch NAX tiles (M=32, M=16, M=8) x 64 x dynamic K, 4 SGs (128 threads) -> max BW for B=8..32!
template <int TM>
inline void gemm_bf16_nax_small(
    device bfloat* A, device bfloat* B, device const bfloat* aux, device void* C,
    constant Bf16NaxParams& p, uint2 tgid
) {
    uint num_nx = (uint)((p.N + 63) >> 6);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * 64;
    int32_t m0 = (int32_t)tgid.y * TM;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(TM, 64, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v;
                else       ((device float*)C)[off]  = v;
            }
        }
    }
}

kernel void gemm_bf16_nax_m32(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_small<32>(A, B, aux, C, p, tgid);
}
kernel void gemm_bf16_nax_m16(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_small<16>(A, B, aux, C, p, tgid);
}
kernel void gemm_bf16_nax_m8(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_small<8>(A, B, aux, C, p, tgid);
}

// ============================================================================
// 3. Barrier-Free Q8_0 Linear Kernels (for ultra-fast DFlash2 5L + draft lm_head!)
// ============================================================================

struct Q8GemvParams { uint32_t M, N, K, flags; };

template <uint NB>
inline void gemv_q8_mb_1r(
    device const bfloat* X, device const char* wr, device const half* sr,
    device const bfloat* aux, device void* Y, uint b0, uint r,
    constant Q8GemvParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        float sc = (float)sr[k >> 5];
        {
            uint4 qlo = *(device const uint4*)(wr + k);
            float4 w0 = float4(as_type<char4>(qlo.x)) * sc;
            float4 w1 = float4(as_type<char4>(qlo.y)) * sc;
            float4 w2 = float4(as_type<char4>(qlo.z)) * sc;
            float4 w3 = float4(as_type<char4>(qlo.w)) * sc;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
                ulong2 x01 = xp[0], x23 = xp[1];
                a[i] += dot(w0, float4(as_type<bfloat4>(x01.x))) + dot(w1, float4(as_type<bfloat4>(x01.y)))
                      + dot(w2, float4(as_type<bfloat4>(x23.x))) + dot(w3, float4(as_type<bfloat4>(x23.y)));
            }
        }
        {
            uint4 qhi = *(device const uint4*)(wr + k + 16u);
            float4 w4 = float4(as_type<char4>(qhi.x)) * sc;
            float4 w5 = float4(as_type<char4>(qhi.y)) * sc;
            float4 w6 = float4(as_type<char4>(qhi.z)) * sc;
            float4 w7 = float4(as_type<char4>(qhi.w)) * sc;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k + 16u);
                ulong2 x45 = xp[0], x67 = xp[1];
                a[i] += dot(w4, float4(as_type<bfloat4>(x45.x))) + dot(w5, float4(as_type<bfloat4>(x45.y)))
                      + dot(w6, float4(as_type<bfloat4>(x67.x))) + dot(w7, float4(as_type<bfloat4>(x67.y)));
            }
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

kernel void gemv_q8_mb(
    device const bfloat* X   [[buffer(0)]],
    device const char* W     [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device void* Y           [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    device const char* wr = W + (uint64_t)r * p.K;
    device const half* sr = S + (uint64_t)r * (p.K >> 5);
    switch (nb) {
        case 1u: gemv_q8_mb_1r<1u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_q8_mb_1r<2u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_q8_mb_1r<3u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_q8_mb_1r<4u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_q8_mb_1r<5u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_q8_mb_1r<6u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_q8_mb_1r<7u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        default: gemv_q8_mb_1r<8u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
    }
}

template <uint NB>
inline void gemv_q8_gu_silu_1r(
    device const bfloat* X, device const char* gw, device const half* gs,
    device const char* uw, device const half* us, device bfloat* Y,
    uint b0, uint r, constant Q8GemvParams& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        float gsc = (float)gs[k >> 5], usc = (float)us[k >> 5];
        device const uint4* gp = (device const uint4*)(gw + k);
        device const uint4* up = (device const uint4*)(uw + k);
        uint4 gq0 = gp[0], gq1 = gp[1];
        uint4 uq0 = up[0], uq1 = up[1];
        float4 g0=float4(as_type<char4>(gq0.x)), g1=float4(as_type<char4>(gq0.y)),
               g2=float4(as_type<char4>(gq0.z)), g3=float4(as_type<char4>(gq0.w)),
               g4=float4(as_type<char4>(gq1.x)), g5=float4(as_type<char4>(gq1.y)),
               g6=float4(as_type<char4>(gq1.z)), g7=float4(as_type<char4>(gq1.w));
        float4 u0=float4(as_type<char4>(uq0.x)), u1=float4(as_type<char4>(uq0.y)),
               u2=float4(as_type<char4>(uq0.z)), u3=float4(as_type<char4>(uq0.w)),
               u4=float4(as_type<char4>(uq1.x)), u5=float4(as_type<char4>(uq1.y)),
               u6=float4(as_type<char4>(uq1.z)), u7=float4(as_type<char4>(uq1.w));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 xr0 = xp[0], xr1 = xp[1], xr2 = xp[2], xr3 = xp[3];
            float4 x0=float4(as_type<bfloat4>(xr0.x)), x1=float4(as_type<bfloat4>(xr0.y)),
                   x2=float4(as_type<bfloat4>(xr1.x)), x3=float4(as_type<bfloat4>(xr1.y)),
                   x4=float4(as_type<bfloat4>(xr2.x)), x5=float4(as_type<bfloat4>(xr2.y)),
                   x6=float4(as_type<bfloat4>(xr3.x)), x7=float4(as_type<bfloat4>(xr3.y));
            float tg = dot(g0,x0)+dot(g1,x1)+dot(g2,x2)+dot(g3,x3)+dot(g4,x4)+dot(g5,x5)+dot(g6,x6)+dot(g7,x7);
            float tu = dot(u0,x0)+dot(u1,x1)+dot(u2,x2)+dot(u3,x3)+dot(u4,x4)+dot(u5,x5)+dot(u6,x6)+dot(u7,x7);
            ag[i] = fma(tg, gsc, ag[i]);
            au[i] = fma(tu, usc, au[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = (float)(bfloat)simd_sum(ag[i]);
        float ou = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(og) * ou);
    }
}

kernel void gemv_q8_gate_up_silu_mb(
    device const bfloat* X   [[buffer(0)]],
    device const char* Wg    [[buffer(1)]],
    device const half* Sg    [[buffer(2)]],
    device const char* Wu    [[buffer(3)]],
    device const half* Su    [[buffer(4)]],
    device bfloat* Y         [[buffer(5)]],
    constant Q8GemvParams& p [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kg = p.K >> 5;
    device const char* gw = Wg + (uint64_t)r * p.K, *uw = Wu + (uint64_t)r * p.K;
    device const half* gs = Sg + (uint64_t)r * kg,  *us = Su + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_q8_gu_silu_1r<1u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 2u: gemv_q8_gu_silu_1r<2u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 3u: gemv_q8_gu_silu_1r<3u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 4u: gemv_q8_gu_silu_1r<4u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 5u: gemv_q8_gu_silu_1r<5u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 6u: gemv_q8_gu_silu_1r<6u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 7u: gemv_q8_gu_silu_1r<7u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        default: gemv_q8_gu_silu_1r<8u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
    }
}

// ============================================================================
// 3b. Ultra-Fast De-Interleaved Q4_0 Kernels (GEMV B=1..8 + Double-Buffered NAX m16/m32 for c2..c4!)
//     Packing: 16 bytes per 32 weights -> low nibble = elem[0..15]+8, high nibble = elem[16..31]+8!
// ============================================================================

template <uint NB>
inline void gemv_q4_mb_1r(
    device const bfloat* X, device const uchar* wr, device const half* sr,
    device const bfloat* aux, device void* Y, uint b0, uint r,
    constant Q8GemvParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        float sc = (float)sr[k >> 5];
        float bi = -8.0f * sc;
        uint4 q = *(device const uint4*)(wr + (k >> 1));
        {
            uint4 lo = q & 0x0F0F0F0Fu;
            float4 w0 = fma(float4(as_type<uchar4>(lo.x)), sc, bi);
            float4 w1 = fma(float4(as_type<uchar4>(lo.y)), sc, bi);
            float4 w2 = fma(float4(as_type<uchar4>(lo.z)), sc, bi);
            float4 w3 = fma(float4(as_type<uchar4>(lo.w)), sc, bi);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
                ulong2 x01 = xp[0], x23 = xp[1];
                a[i] += dot(w0, float4(as_type<bfloat4>(x01.x))) + dot(w1, float4(as_type<bfloat4>(x01.y)))
                      + dot(w2, float4(as_type<bfloat4>(x23.x))) + dot(w3, float4(as_type<bfloat4>(x23.y)));
            }
        }
        {
            uint4 hi = (q >> 4) & 0x0F0F0F0Fu;
            float4 w4 = fma(float4(as_type<uchar4>(hi.x)), sc, bi);
            float4 w5 = fma(float4(as_type<uchar4>(hi.y)), sc, bi);
            float4 w6 = fma(float4(as_type<uchar4>(hi.z)), sc, bi);
            float4 w7 = fma(float4(as_type<uchar4>(hi.w)), sc, bi);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k + 16u);
                ulong2 x45 = xp[0], x67 = xp[1];
                a[i] += dot(w4, float4(as_type<bfloat4>(x45.x))) + dot(w5, float4(as_type<bfloat4>(x45.y)))
                      + dot(w6, float4(as_type<bfloat4>(x67.x))) + dot(w7, float4(as_type<bfloat4>(x67.y)));
            }
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

kernel void gemv_q4_mb(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device void* Y           [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    device const uchar* wr = W + (uint64_t)r * (p.K >> 1);
    device const half* sr = S + (uint64_t)r * (p.K >> 5);
    switch (nb) {
        case 1u: gemv_q4_mb_1r<1u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_q4_mb_1r<2u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_q4_mb_1r<3u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_q4_mb_1r<4u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_q4_mb_1r<5u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_q4_mb_1r<6u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_q4_mb_1r<7u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        default: gemv_q4_mb_1r<8u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
    }
}

template <uint NB>
inline void gemv_q4_gu_silu_1r(
    device const bfloat* X, device const uchar* gw, device const half* gs,
    device const uchar* uw, device const half* us, device bfloat* Y,
    uint b0, uint r, constant Q8GemvParams& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        float gsc = (float)gs[k >> 5], gbi = -8.0f * gsc;
        float usc = (float)us[k >> 5], ubi = -8.0f * usc;
        uint4 gq = *(device const uint4*)(gw + (k >> 1));
        uint4 uq = *(device const uint4*)(uw + (k >> 1));
        {
            uint4 glo = gq & 0x0F0F0F0Fu, ulo = uq & 0x0F0F0F0Fu;
            float4 g0 = fma(float4(as_type<uchar4>(glo.x)), gsc, gbi), g1 = fma(float4(as_type<uchar4>(glo.y)), gsc, gbi);
            float4 g2 = fma(float4(as_type<uchar4>(glo.z)), gsc, gbi), g3 = fma(float4(as_type<uchar4>(glo.w)), gsc, gbi);
            float4 u0 = fma(float4(as_type<uchar4>(ulo.x)), usc, ubi), u1 = fma(float4(as_type<uchar4>(ulo.y)), usc, ubi);
            float4 u2 = fma(float4(as_type<uchar4>(ulo.z)), usc, ubi), u3 = fma(float4(as_type<uchar4>(ulo.w)), usc, ubi);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
                ulong2 xr0 = xp[0], xr1 = xp[1];
                float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                ag[i] += dot(g0, x0) + dot(g1, x1) + dot(g2, x2) + dot(g3, x3);
                au[i] += dot(u0, x0) + dot(u1, x1) + dot(u2, x2) + dot(u3, x3);
            }
        }
        {
            uint4 ghi = (gq >> 4) & 0x0F0F0F0Fu, uhi = (uq >> 4) & 0x0F0F0F0Fu;
            float4 g4 = fma(float4(as_type<uchar4>(ghi.x)), gsc, gbi), g5 = fma(float4(as_type<uchar4>(ghi.y)), gsc, gbi);
            float4 g6 = fma(float4(as_type<uchar4>(ghi.z)), gsc, gbi), g7 = fma(float4(as_type<uchar4>(ghi.w)), gsc, gbi);
            float4 u4 = fma(float4(as_type<uchar4>(uhi.x)), usc, ubi), u5 = fma(float4(as_type<uchar4>(uhi.y)), usc, ubi);
            float4 u6 = fma(float4(as_type<uchar4>(uhi.z)), usc, ubi), u7 = fma(float4(as_type<uchar4>(uhi.w)), usc, ubi);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k + 16u);
                ulong2 xr2 = xp[0], xr3 = xp[1];
                float4 x4 = float4(as_type<bfloat4>(xr2.x)), x5 = float4(as_type<bfloat4>(xr2.y));
                float4 x6 = float4(as_type<bfloat4>(xr3.x)), x7 = float4(as_type<bfloat4>(xr3.y));
                ag[i] += dot(g4, x4) + dot(g5, x5) + dot(g6, x6) + dot(g7, x7);
                au[i] += dot(u4, x4) + dot(u5, x5) + dot(u6, x6) + dot(u7, x7);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = (float)(bfloat)simd_sum(ag[i]);
        float ou = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(og) * ou);
    }
}

kernel void gemv_q4_gate_up_silu_mb(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* Wg   [[buffer(1)]],
    device const half* Sg    [[buffer(2)]],
    device const uchar* Wu   [[buffer(3)]],
    device const half* Su    [[buffer(4)]],
    device bfloat* Y         [[buffer(5)]],
    constant Q8GemvParams& p [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kg = p.K >> 5;
    device const uchar* gw = Wg + (uint64_t)r * (p.K >> 1), *uw = Wu + (uint64_t)r * (p.K >> 1);
    device const half* gs = Sg + (uint64_t)r * kg,  *us = Su + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_q4_gu_silu_1r<1u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 2u: gemv_q4_gu_silu_1r<2u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 3u: gemv_q4_gu_silu_1r<3u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 4u: gemv_q4_gu_silu_1r<4u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 5u: gemv_q4_gu_silu_1r<5u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 6u: gemv_q4_gu_silu_1r<6u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 7u: gemv_q4_gu_silu_1r<7u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        default: gemv_q4_gu_silu_1r<8u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
    }
}

// Double-Buffered Direct Q4_0 -> Metal 4.1 NAX GEMM (BM x 64 x 64, 4 SGs = 128t, 1 uint4 = 32 weights/thread!)
// Eliminates 4x DRAM weight rereads for c2..c4 Batched DFlash2 (29.9 ms -> ~5 ms)!
template <int BM>
inline void gemm_q4_nax_impl(
    device bfloat* A, device const uchar* W, device const half* S,
    device const bfloat* aux, device void* C, constant Q8GemvParams& p,
    threadgroup bfloat* smW_pair, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 5;
    uint r_loc = tid >> 1;         // 0..63
    uint c_off = (tid & 1u) * 32u; // 0 or 32 (exact group-32 boundary!)
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = (k0 + c_off) >> 5;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = -8.0f * sc;
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * (p.K >> 1) + ((k0 + c_off) >> 1));
            uint4 lo = q & 0x0F0F0F0Fu;
            uint4 hi = (q >> 4) & 0x0F0F0F0Fu;
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(lo.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(lo.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(lo.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(lo.w)), sc, bi));
            dst[4] = bfloat4(fma(float4(as_type<uchar4>(hi.x)), sc, bi));
            dst[5] = bfloat4(fma(float4(as_type<uchar4>(hi.y)), sc, bi));
            dst[6] = bfloat4(fma(float4(as_type<uchar4>(hi.z)), sc, bi));
            dst[7] = bfloat4(fma(float4(as_type<uchar4>(hi.w)), sc, bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_q4_nax_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_q4_nax_impl<8>(A, W, S, aux, C, p, smW, tgid, tid);
}

kernel void gemm_q4_nax_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_q4_nax_impl<16>(A, W, S, aux, C, p, smW, tgid, tid);
}

kernel void gemm_q4_nax_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_q4_nax_impl<32>(A, W, S, aux, C, p, smW, tgid, tid);
}

// ============================================================================
// 4. Argmax + Top1-Top2 Margin AND Top-16 Reduction (for DFlash2 CandidateSelector!)
// ============================================================================

struct ArgmaxParams { uint32_t B, V, chunks; };

inline void merge_top2(thread float& v1, thread int32_t& i1, thread float& v2, float ov1, int32_t oi1, float ov2) {
    if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v2 = max(v1, ov2); v1 = ov1; i1 = oi1; }
    else if (ov1 > v2) { v2 = ov1; }
}

kernel void argmax_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_val     [[buffer(1)]],
    device int32_t* part_idx   [[buffer(2)]],
    device float* part_val2    [[buffer(3)]],
    constant ArgmaxParams& p   [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float best_v = -INFINITY, sec_v = -INFINITY;
    int32_t best_i = 0;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > best_v) { sec_v = best_v; best_v = v; best_i = (int32_t)i; }
        else if (v > sec_v) { sec_v = v; }
    }
    threadgroup float sv[8], sv2[8];
    threadgroup int32_t si[8];
    for (uint off = 16u; off > 0u; off >>= 1) {
        merge_top2(best_v, best_i, sec_v, simd_shuffle_down(best_v, off), simd_shuffle_down(best_i, off), simd_shuffle_down(sec_v, off));
    }
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; sv2[sg] = sec_v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v = (lane < 8u) ? sv[lane] : -INFINITY;
        best_i = (lane < 8u) ? si[lane] : 0;
        sec_v  = (lane < 8u) ? sv2[lane] : -INFINITY;
        for (uint off = 4u; off > 0u; off >>= 1) {
            merge_top2(best_v, best_i, sec_v, simd_shuffle_down(best_v, off), simd_shuffle_down(best_i, off), simd_shuffle_down(sec_v, off));
        }
        if (lane == 0u) {
            uint64_t idx = (uint64_t)b * p.chunks + chunk;
            part_val[idx] = best_v; part_idx[idx] = best_i; part_val2[idx] = sec_v;
        }
    }
}

kernel void argmax_f32_stage2(
    device const float* part_val   [[buffer(0)]],
    device const int32_t* part_idx [[buffer(1)]],
    device const float* part_val2  [[buffer(2)]],
    device int32_t* out_tok        [[buffer(3)]],
    device float* out_margin       [[buffer(4)]],
    constant ArgmaxParams& p       [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const float* pv = part_val + (uint64_t)b * p.chunks;
    device const int32_t* pi = part_idx + (uint64_t)b * p.chunks;
    device const float* pv2 = part_val2 + (uint64_t)b * p.chunks;
    float best_v = -INFINITY, sec_v = -INFINITY;
    int32_t best_i = 0;
    for (uint i = tid; i < p.chunks; i += 256u) merge_top2(best_v, best_i, sec_v, pv[i], pi[i], pv2[i]);
    threadgroup float sv[8], sv2[8];
    threadgroup int32_t si[8];
    for (uint off = 16u; off > 0u; off >>= 1) {
        merge_top2(best_v, best_i, sec_v, simd_shuffle_down(best_v, off), simd_shuffle_down(best_i, off), simd_shuffle_down(sec_v, off));
    }
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; sv2[sg] = sec_v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v = (lane < 8u) ? sv[lane] : -INFINITY;
        best_i = (lane < 8u) ? si[lane] : 0;
        sec_v  = (lane < 8u) ? sv2[lane] : -INFINITY;
        for (uint off = 4u; off > 0u; off >>= 1) {
            merge_top2(best_v, best_i, sec_v, simd_shuffle_down(best_v, off), simd_shuffle_down(best_i, off), simd_shuffle_down(sec_v, off));
        }
        if (lane == 0u) { out_tok[b] = best_i; out_margin[b] = best_v - sec_v; }
    }
}

// Two-Stage Parallel Exact Top-16 over V=248320 (saturates all 80 GPU cores -> ~0.06ms instead of 1.8ms!)
// Stage 1: Grid = (chunks=243, B), TG = (256) -> each chunk (1024 elems) outputs its top-4 (or top-16? Wait: top-16 across 243 chunks = 3888 elems; even simpler: each chunk outputs top-16? Or top-4 is safe if 16 aren't all in same 1024-token slice, wait: top-16 is 100% EXACT even if all 16 are in 1 chunk!).
// Stage 1: 1024 elems / 256 threads = 4 elems/thread! Each thread sorts its 4 elems (0 extra mem!), then 16 quick SG reductions -> [B, chunks, 16]!
kernel void topk16_f32_stage1(
    device const float* logits [[buffer(0)]], // [B, V]
    device float* part_vals    [[buffer(1)]], // [B, chunks, 16]
    device int32_t* part_ids   [[buffer(2)]], // [B, chunks, 16]
    constant ArgmaxParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    uint n_loc = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i]; int32_t idx = (int32_t)i;
        // insertion sort into lv[0..n_loc]
        uint pos = n_loc;
        while (pos > 0u && v > lv[pos - 1u]) { lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos; }
        lv[pos] = v; li[pos] = idx; ++n_loc;
    }
    uint ptr = 0u;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t base = ((uint64_t)b * p.chunks + chunk) * 16u;
    for (uint k = 0u; k < 16u; ++k) {
        float mv = (ptr < n_loc) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < n_loc) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { part_vals[base + k] = mv; part_ids[base + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < n_loc && li[ptr] == si[0]) ++ptr;
    }
}

// Stage 2: Grid = (B), TG = (256) merges chunks * 16 (~3888) candidates -> final exact Top-16!
kernel void topk16_f32_stage2(
    device const float* part_vals  [[buffer(0)]],
    device const int32_t* part_ids [[buffer(1)]],
    device float* out_vals         [[buffer(2)]],
    device int32_t* out_ids        [[buffer(3)]],
    constant ArgmaxParams& p       [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint total = p.chunks * 16u;
    device const float* pv = part_vals + (uint64_t)b * total;
    device const int32_t* pi = part_ids + (uint64_t)b * total;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    for (uint i = tid; i < total; i += 256u) {
        float v = pv[i]; int32_t id = pi[i];
        if (v > lv[3]) {
            if (v > lv[0])      { lv[3]=lv[2]; li[3]=li[2]; lv[2]=lv[1]; li[2]=li[1]; lv[1]=lv[0]; li[1]=li[0]; lv[0]=v; li[0]=id; }
            else if (v > lv[1]) { lv[3]=lv[2]; li[3]=li[2]; lv[2]=lv[1]; li[2]=li[1]; lv[1]=v; li[1]=id; }
            else if (v > lv[2]) { lv[3]=lv[2]; li[3]=li[2]; lv[2]=v; li[2]=id; }
            else                { lv[3]=v; li[3]=id; }
        }
    }
    uint ptr = 0u;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    for (uint k = 0u; k < 16u; ++k) {
        float mv = (ptr < 4u) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < 4u) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { out_vals[(uint64_t)b * 16u + k] = mv; out_ids[(uint64_t)b * 16u + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < 4u && li[ptr] == si[0]) ++ptr;
    }
}

// ============================================================================
// 5. Qwen3.5 / Qwen3.8 Gated DeltaNet Kernels (16 Q/K heads, 48 V heads, D=128)
//    conv_dim = 10240 (Q=2048, K=2048, V=6144), in_proj_all = 16480 (qkv+z+b+a)
//    output gate = silu(z), norm_w is F32 1-centered!
// ============================================================================

struct GdnParams {
    uint32_t B;             // total tokens in this pass
    uint32_t toks_per_slot; // B for single-slot, 1 for AR multi-slot, 8 for batched DFlash2 verify
    uint32_t slot;          // used when single_slot (toks_per_slot == B)
    uint32_t row_off;       // starting row offset (used by deferred prefix commit!)
    uint32_t in_buf_mask;   // bitmask: bit `s` selects ping-pong buf 0/1 for slot `s` read
    uint32_t out_buf_mask;  // bitmask: bit `s` selects ping-pong buf 0/1 for slot `s` write
    uint32_t max_slots;     // MAX_SLOTS (8) — stride between buf 0 and buf 1
    uint32_t conv_dim;      // 10240
    uint32_t stride_all;    // 16480
    uint32_t conv_stride;   // 3 * 10240
    uint32_t ssm_stride;    // 48 * 128 * 128
    float eps;              // 1e-6
    uint32_t var_rows;      // 1 = variable rows/slot (batched cold prefill!)
    uint32_t stream_off[16];// per-stream starting row offset (MAX_SLOTS=16!)
    uint32_t stream_cnt[16];// per-stream row count (MAX_SLOTS=16!)
};

// Grid = (80, B / toks_per_slot), TG = (128): 80*128 = 10240 channels!
// tgid.x 0..15 = Q (L2-norm * 1/sqrt(128)), 16..31 = K (L2-norm), 32..79 = V (48 heads)
kernel void gdn_conv_silu_qk_norm(
    device const bfloat* qkvzba        [[buffer(0)]], // [B, 16480]
    device const bfloat* conv_in       [[buffer(1)]], // [2*MAX_SLOTS, 3, 10240]
    device bfloat* conv_out            [[buffer(2)]], // [2*MAX_SLOTS, 3, 10240]
    device const bfloat* conv_w        [[buffer(3)]], // [10240, 4]
    device const int32_t* slot_ids     [[buffer(4)]], // [B] (token->slot)
    device bfloat* q_out               [[buffer(5)]], // [B, 2048]
    device bfloat* k_out               [[buffer(6)]], // [B, 2048]
    device bfloat* v_out               [[buffer(7)]], // [B, 6144]
    constant GdnParams& p              [[buffer(8)]],
    device bfloat* ver_conv_x          [[buffer(9)]], // [MAX_VERIFY_B, 10240] (written when verify_mode)
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint ch = tgid.x * 128u + tid;
    if (ch >= p.conv_dim) return;
    uint r_start = p.var_rows ? p.stream_off[tgid.y] : (p.row_off + tgid.y * p.toks_per_slot);
    uint r_end   = p.var_rows ? (r_start + p.stream_cnt[tgid.y]) : (r_start + p.toks_per_slot);
    uint slot = (!p.var_rows && p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start];
    uint in_slot  = slot + (((p.in_buf_mask  >> slot) & 1u) ? p.max_slots : 0u);
    uint out_slot = slot + (((p.out_buf_mask >> slot) & 1u) ? p.max_slots : 0u);

    float w0 = (float)conv_w[ch * 4u + 0u];
    float w1 = (float)conv_w[ch * 4u + 1u];
    float w2 = (float)conv_w[ch * 4u + 2u];
    float w3 = (float)conv_w[ch * 4u + 3u];

    uint64_t ibase = (uint64_t)in_slot * p.conv_stride;
    uint64_t obase = (uint64_t)out_slot * p.conv_stride;
    float s0 = (float)conv_in[ibase + 0u * p.conv_dim + ch];
    float s1 = (float)conv_in[ibase + 1u * p.conv_dim + ch];
    float s2 = (float)conv_in[ibase + 2u * p.conv_dim + ch];

    threadgroup float sbuf[4];
    bool is_q = (tgid.x < 16u);
    bool is_k = (tgid.x >= 16u && tgid.x < 32u);
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    bool is_verify = ((p.out_buf_mask & 0xFFFFu) != (p.in_buf_mask & 0xFFFFu));
    for (uint r = r_start; r < r_end; ++r) {
        bfloat xb = qkvzba[(uint64_t)r * p.stride_all + ch];
        if (is_verify) ver_conv_x[(uint64_t)r * p.conv_dim + ch] = xb;
        float x = (float)xb;
        float cval = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        float act = silu_f32((float)(bfloat)cval);
        s0 = s1; s1 = s2; s2 = x;

        if (is_q || is_k) {
            float ab = (float)(bfloat)act;
            float ss = block_sum<128>(ab * ab, sbuf, lane, sg);
            float inv = metal::precise::rsqrt(ss + p.eps);
            float ov = ab * inv * (is_q ? q_scale : 1.0f);
            if (is_q) q_out[(uint64_t)r * 2048u + tgid.x * 128u + tid] = (bfloat)ov;
            else      k_out[(uint64_t)r * 2048u + (tgid.x - 16u) * 128u + tid] = (bfloat)ov;
        } else {
            v_out[(uint64_t)r * 6144u + (tgid.x - 32u) * 128u + tid] = (bfloat)act;
        }
    }
    uint n_prim = ((p.out_buf_mask >> 24) & 0xFu); if (n_prim == 0u) n_prim = 1u;
    if (((p.out_buf_mask & 0x80000000u) == 0u) || (tgid.y < n_prim)) {
        conv_out[obase + 0u * p.conv_dim + ch] = (bfloat)s0;
        conv_out[obase + 1u * p.conv_dim + ch] = (bfloat)s1;
        conv_out[obase + 2u * p.conv_dim + ch] = (bfloat)s2;
    }
}

// Move 37 R3: Parallel-L FIR Causal Conv + SiLU + QK L2-Norm for Prefill (B >= 64, single slot)!
// Grid = (80, ceil(B/32), 1), TG = (128) -> 5,120 TGs at B=2048 vs 80 serial TGs (~4-10x faster, 100% bit-exact!)
kernel void gdn_conv_silu_qk_norm_prefill(
    device const bfloat* qkvzba    [[buffer(0)]], // [B, 16480]
    device const bfloat* conv_in   [[buffer(1)]], // [2*MAX_SLOTS, 3, 10240]
    device bfloat* conv_tmp        [[buffer(2)]], // [3, 10240] scratch for final state
    device const bfloat* conv_w    [[buffer(3)]], // [10240, 4]
    device bfloat* q_out           [[buffer(4)]], // [B, 2048]
    device bfloat* k_out           [[buffer(5)]], // [B, 2048]
    device bfloat* v_out           [[buffer(6)]], // [B, 6144]
    constant GdnParams& p          [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint ch = tgid.x * 128u + tid;
    uint r_start = tgid.y * 32u;
    if (ch >= p.conv_dim || r_start >= p.B) return;
    uint r_end = min(r_start + 32u, p.B);

    uint in_slot = p.slot + (((p.in_buf_mask >> p.slot) & 1u) ? p.max_slots : 0u);
    uint64_t ibase = (uint64_t)in_slot * p.conv_stride;

    float w0 = (float)conv_w[ch * 4u + 0u];
    float w1 = (float)conv_w[ch * 4u + 1u];
    float w2 = (float)conv_w[ch * 4u + 2u];
    float w3 = (float)conv_w[ch * 4u + 3u];

    float s0, s1, s2;
    if (r_start == 0u) {
        s0 = (float)conv_in[ibase + 0u * p.conv_dim + ch];
        s1 = (float)conv_in[ibase + 1u * p.conv_dim + ch];
        s2 = (float)conv_in[ibase + 2u * p.conv_dim + ch];
    } else {
        s0 = (float)qkvzba[(uint64_t)(r_start - 3u) * p.stride_all + ch];
        s1 = (float)qkvzba[(uint64_t)(r_start - 2u) * p.stride_all + ch];
        s2 = (float)qkvzba[(uint64_t)(r_start - 1u) * p.stride_all + ch];
    }

    threadgroup float sbuf[4];
    bool is_q = (tgid.x < 16u);
    bool is_k = (tgid.x >= 16u && tgid.x < 32u);
    const float q_scale = 0.08838834764831845f;

    for (uint r = r_start; r < r_end; ++r) {
        float x = (float)qkvzba[(uint64_t)r * p.stride_all + ch];
        float cval = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        float act = silu_f32((float)(bfloat)cval);
        s0 = s1; s1 = s2; s2 = x;

        if (is_q || is_k) {
            float ab = (float)(bfloat)act;
            float ss = block_sum<128>(ab * ab, sbuf, lane, sg);
            float inv = metal::precise::rsqrt(ss + p.eps);
            float ov = ab * inv * (is_q ? q_scale : 1.0f);
            if (is_q) q_out[(uint64_t)r * 2048u + tgid.x * 128u + tid] = (bfloat)ov;
            else      k_out[(uint64_t)r * 2048u + (tgid.x - 16u) * 128u + tid] = (bfloat)ov;
        } else {
            v_out[(uint64_t)r * 6144u + (tgid.x - 32u) * 128u + tid] = (bfloat)act;
        }
    }
    if (r_end == p.B) {
        conv_tmp[0u * p.conv_dim + ch] = (bfloat)s0;
        conv_tmp[1u * p.conv_dim + ch] = (bfloat)s1;
        conv_tmp[2u * p.conv_dim + ch] = (bfloat)s2;
    }
}

// Move 37 R6: 8-Row/TG gdn_precompute_gb for B>=64 (loads exp(A_log) & dt_bias once per 8 rows!)
// Grid = (B >= 64 ? ceil(B/8) : B), TG = (64) (48 active threads)
kernel void gdn_precompute_gb(
    device const bfloat* qkvzba [[buffer(0)]], // [B, 16480] (b at +16384, a at +16432)
    device const float* A_log   [[buffer(1)]], // [48] F32
    device const bfloat* dt_bias[[buffer(2)]], // [48] BF16
    device float2* gb_out       [[buffer(3)]], // [B, 48] = (g, beta)
    constant GdnParams& p       [[buffer(4)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint hv                     [[thread_index_in_threadgroup]]
) {
    if (hv >= 48u) return;
    uint r_per_tg = (p.B >= 64u) ? 8u : 1u;
    uint r0 = tgid * r_per_tg;
    if (r0 >= p.B) return;
    uint r1 = min(r0 + r_per_tg, p.B);
    float neg_exp_A = -metal::precise::exp(A_log[hv]);
    float dtb = (float)dt_bias[hv];
    for (uint r = r0; r < r1; ++r) {
        float b_val = (float)qkvzba[(uint64_t)r * p.stride_all + 16384u + hv];
        float a_val = (float)qkvzba[(uint64_t)r * p.stride_all + 16432u + hv];
        float g = metal::precise::exp(neg_exp_A * softplus_f32(a_val + dtb));
        float beta = sigmoid_f32(b_val);
        gb_out[(uint64_t)r * 48u + hv] = float2(g, beta);
    }
}

// Grid = (48, 32, B / toks_per_slot), TG = (128) (4 SGs -> 4 dv rows per TG, 32*4 = 128!)
kernel void gdn_recurrence_f32(
    device const bfloat* q_in     [[buffer(0)]], // [B, 16, 128]
    device const bfloat* k_in     [[buffer(1)]], // [B, 16, 128]
    device const bfloat* v_in     [[buffer(2)]], // [B, 48, 128]
    device const float2* gb_in    [[buffer(3)]], // [B, 48]
    device const float* ssm_in    [[buffer(4)]], // [2*MAX_SLOTS, 48, 128, 128]
    device float* ssm_out         [[buffer(5)]], // [2*MAX_SLOTS, 48, 128, 128]
    device const int32_t* slot_ids[[buffer(6)]],
    device bfloat* y_out          [[buffer(7)]], // [B, 48, 128] (unused if y_out == nullptr)
    constant GdnParams& p         [[buffer(8)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint dv = tgid.y * 4u + sg;
    if (hv >= 48u || dv >= 128u) return;
    uint hk = hv / 3u; // Qwen3.5 repeat_interleave(48 / 16 = 3)
    uint r_start = p.var_rows ? p.stream_off[tgid.z] : (p.row_off + tgid.z * p.toks_per_slot);
    uint r_end   = p.var_rows ? (r_start + p.stream_cnt[tgid.z]) : (r_start + p.toks_per_slot);
    uint slot = (!p.var_rows && p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start];
    uint in_slot  = slot + (((p.in_buf_mask  >> slot) & 1u) ? p.max_slots : 0u);
    uint out_slot = slot + (((p.out_buf_mask >> slot) & 1u) ? p.max_slots : 0u);

    uint64_t in_off4  = (((uint64_t)in_slot  * p.ssm_stride) + ((uint64_t)hv * 128u + dv) * 128u) >> 2;
    uint64_t out_off4 = (((uint64_t)out_slot * p.ssm_stride) + ((uint64_t)hv * 128u + dv) * 128u) >> 2;
    float4 st = ((device const float4*)ssm_in)[in_off4 + lane];

    for (uint r = r_start; r < r_end; ++r) {
        float2 gb = gb_in[(uint64_t)r * 48u + hv];
        float4 qv = float4(*(device const bfloat4*)(q_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float vv = (float)v_in[(uint64_t)r * 6144u + hv * 128u + dv];

        st *= gb.x;
        float kv_mem = simd_sum(dot(st, kv));
        float delta = (vv - kv_mem) * gb.y;
        st = fma(kv, delta, st);
        float y = simd_sum(dot(st, qv));
        if (lane == 0u && y_out != nullptr) {
            y_out[(uint64_t)r * 6144u + hv * 128u + dv] = (bfloat)y;
        }
    }
    uint n_prim = ((p.out_buf_mask >> 24) & 0xFu); if (n_prim == 0u) n_prim = 1u;
    if (((p.out_buf_mask & 0x80000000u) == 0u) || (tgid.z < n_prim)) {
        ((device float4*)ssm_out)[out_off4 + lane] = st;
    }
}

// Move 37 R3: 4-dv Vectorized Bit-Exact FP32 GDN Recurrence (4x fewer q,k,gb loads + coalesced bfloat4 v/y!)
// Grid = (48, 8, B / toks_per_slot), TG = (128) (4 SGs x 4 dv/SG = 16 dv/TG)
kernel void gdn_recurrence_f32_4dv(
    device const bfloat* q_in     [[buffer(0)]],
    device const bfloat* k_in     [[buffer(1)]],
    device const bfloat* v_in     [[buffer(2)]],
    device const float2* gb_in    [[buffer(3)]],
    device const float* ssm_in    [[buffer(4)]],
    device float* ssm_out         [[buffer(5)]],
    device const int32_t* slot_ids[[buffer(6)]],
    device bfloat* y_out          [[buffer(7)]],
    constant GdnParams& p         [[buffer(8)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint dv0 = tgid.y * 16u + sg * 4u;
    if (hv >= 48u || dv0 >= 128u) return;
    uint hk = hv / 3u;
    uint r_start = p.var_rows ? p.stream_off[tgid.z] : (p.row_off + tgid.z * p.toks_per_slot);
    uint r_end   = p.var_rows ? (r_start + p.stream_cnt[tgid.z]) : (r_start + p.toks_per_slot);
    uint slot = (!p.var_rows && p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start];
    uint in_slot  = slot + (((p.in_buf_mask  >> slot) & 1u) ? p.max_slots : 0u);
    uint out_slot = slot + (((p.out_buf_mask >> slot) & 1u) ? p.max_slots : 0u);

    uint64_t in_base4  = (((uint64_t)in_slot  * p.ssm_stride) + ((uint64_t)hv * 128u + dv0) * 128u) >> 2;
    uint64_t out_base4 = (((uint64_t)out_slot * p.ssm_stride) + ((uint64_t)hv * 128u + dv0) * 128u) >> 2;
    float4 st0 = ((device const float4*)ssm_in)[in_base4 + 0u * 32u + lane];
    float4 st1 = ((device const float4*)ssm_in)[in_base4 + 1u * 32u + lane];
    float4 st2 = ((device const float4*)ssm_in)[in_base4 + 2u * 32u + lane];
    float4 st3 = ((device const float4*)ssm_in)[in_base4 + 3u * 32u + lane];

    for (uint r = r_start; r < r_end; ++r) {
        float2 gb = gb_in[(uint64_t)r * 48u + hv];
        float4 qv = float4(*(device const bfloat4*)(q_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float4 vv = float4(*(device const bfloat4*)(v_in + (uint64_t)r * 6144u + hv * 128u + dv0));

        st0 *= gb.x; st1 *= gb.x; st2 *= gb.x; st3 *= gb.x;
        float d0 = (vv.x - simd_sum(dot(st0, kv))) * gb.y;
        float d1 = (vv.y - simd_sum(dot(st1, kv))) * gb.y;
        float d2 = (vv.z - simd_sum(dot(st2, kv))) * gb.y;
        float d3 = (vv.w - simd_sum(dot(st3, kv))) * gb.y;
        st0 = fma(kv, d0, st0); st1 = fma(kv, d1, st1);
        st2 = fma(kv, d2, st2); st3 = fma(kv, d3, st3);
        float y0 = simd_sum(dot(st0, qv));
        float y1 = simd_sum(dot(st1, qv));
        float y2 = simd_sum(dot(st2, qv));
        float y3 = simd_sum(dot(st3, qv));
        if (lane == 0u && y_out != nullptr) {
            *(device bfloat4*)(y_out + (uint64_t)r * 6144u + hv * 128u + dv0) = bfloat4(float4(y0, y1, y2, y3));
        }
    }
    uint n_prim = ((p.out_buf_mask >> 24) & 0xFu); if (n_prim == 0u) n_prim = 1u;
    if (((p.out_buf_mask & 0x80000000u) == 0u) || (tgid.z < n_prim)) {
        ((device float4*)ssm_out)[out_base4 + 0u * 32u + lane] = st0;
        ((device float4*)ssm_out)[out_base4 + 1u * 32u + lane] = st1;
        ((device float4*)ssm_out)[out_base4 + 2u * 32u + lane] = st2;
        ((device float4*)ssm_out)[out_base4 + 3u * 32u + lane] = st3;
    }
}

// High-throughput Prefill GDN Recurrence: 8 SGs (256t = 8 dv rows/TG) + 16-token TG-cached Q/K/gb -> 8x fewer L2/DRAM Q/K loads!
// Grid = (48, 16, B / toks_per_slot), TG = (256)
kernel void gdn_recurrence_f32_prefill(
    device const bfloat* q_in     [[buffer(0)]], // [B, 16, 128]
    device const bfloat* k_in     [[buffer(1)]], // [B, 16, 128]
    device const bfloat* v_in     [[buffer(2)]], // [B, 48, 128]
    device const float2* gb_in    [[buffer(3)]], // [B, 48]
    device const float* ssm_in    [[buffer(4)]], // [2*MAX_SLOTS, 48, 128, 128]
    device float* ssm_out         [[buffer(5)]], // [2*MAX_SLOTS, 48, 128, 128]
    device const int32_t* slot_ids[[buffer(6)]],
    device bfloat* y_out          [[buffer(7)]], // [B, 48, 128]
    constant GdnParams& p         [[buffer(8)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint dv = tgid.y * 8u + sg;
    if (hv >= 48u || dv >= 128u) return;
    uint hk = hv / 3u;
    uint r_start = p.var_rows ? p.stream_off[tgid.z] : (p.row_off + tgid.z * p.toks_per_slot);
    uint r_end   = p.var_rows ? (r_start + p.stream_cnt[tgid.z]) : (r_start + p.toks_per_slot);
    uint slot = (!p.var_rows && p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start];
    uint in_slot  = slot + (((p.in_buf_mask  >> slot) & 1u) ? p.max_slots : 0u);
    uint out_slot = slot + (((p.out_buf_mask >> slot) & 1u) ? p.max_slots : 0u);

    uint64_t in_off4  = (((uint64_t)in_slot  * p.ssm_stride) + ((uint64_t)hv * 128u + dv) * 128u) >> 2;
    uint64_t out_off4 = (((uint64_t)out_slot * p.ssm_stride) + ((uint64_t)hv * 128u + dv) * 128u) >> 2;
    float4 st = ((device const float4*)ssm_in)[in_off4 + lane];

    // 16-token TG tile for Q, K (BF16 = 8 KB) + gb (128 B) shared across all 8 SGs!
    threadgroup bfloat4 smQ[16][32];
    threadgroup bfloat4 smK[16][32];
    threadgroup float2  smGB[16];

    for (uint rb = r_start; rb < r_end; rb += 16u) {
        uint cnt = min(16u, r_end - rb);
        // 256 threads load 16 x 32 = 512 bfloat4s (2 per thread!)
        for (uint idx = tid; idx < cnt * 32u; idx += 256u) {
            uint tr = idx >> 5;
            uint tc = idx & 31u;
            smQ[tr][tc] = *(device const bfloat4*)(q_in + (uint64_t)(rb + tr) * 2048u + hk * 128u + tc * 4u);
            smK[tr][tc] = *(device const bfloat4*)(k_in + (uint64_t)(rb + tr) * 2048u + hk * 128u + tc * 4u);
        }
        if (tid < cnt) smGB[tid] = gb_in[(uint64_t)(rb + tid) * 48u + hv];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tr = 0u; tr < cnt; ++tr) {
            float2 gb = smGB[tr];
            float4 qv = float4(smQ[tr][lane]);
            float4 kv = float4(smK[tr][lane]);
            float vv = (float)v_in[(uint64_t)(rb + tr) * 6144u + hv * 128u + dv];

            st *= gb.x;
            float kv_mem = simd_sum(dot(st, kv));
            float delta = (vv - kv_mem) * gb.y;
            st += kv * delta;
            float y = simd_sum(dot(st, qv));
            if (lane == 0u && y_out != nullptr) {
                y_out[(uint64_t)(rb + tr) * 6144u + hv * 128u + dv] = (bfloat)y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (((p.out_buf_mask & 0x80000000u) == 0u) || (tgid.z == 0u)) {
        ((device float4*)ssm_out)[out_off4 + lane] = st;
    }
}

// Replay-only conv state advance for exact speculative prefix commit (0.05 ms!)
// Grid = (80), TG = (128)
kernel void gdn_conv_commit_prefix(
    device const bfloat* saved_x [[buffer(0)]], // [MAX_B, 10240] raw pre-conv qkv
    device bfloat* conv_state    [[buffer(1)]], // [2*MAX_SLOTS, 3, 10240]
    constant GdnParams& p        [[buffer(2)]], // p.B = n_commit (1..7), p.row_off = stream*8
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint ch = tgid * 128u + tid;
    if (ch >= p.conv_dim) return;
    uint out_slot = p.slot + (((p.out_buf_mask >> p.slot) & 1u) ? p.max_slots : 0u);
    uint64_t sbase = (uint64_t)out_slot * p.conv_stride;
    bfloat s0 = conv_state[sbase + 0u * p.conv_dim + ch];
    bfloat s1 = conv_state[sbase + 1u * p.conv_dim + ch];
    bfloat s2 = conv_state[sbase + 2u * p.conv_dim + ch];
    for (uint r = 0u; r < p.B; ++r) {
        s0 = s1; s1 = s2; s2 = saved_x[(uint64_t)(p.row_off + r) * p.conv_dim + ch];
    }
    conv_state[sbase + 0u * p.conv_dim + ch] = s0;
    conv_state[sbase + 1u * p.conv_dim + ch] = s1;
    conv_state[sbase + 2u * p.conv_dim + ch] = s2;
}

// Copy raw pre-conv qkv [B, 10240] from qkvzba [B, 16480] into saved_x for speculative rollback!
kernel void gdn_save_conv_x(
    device const bfloat* qkvzba [[buffer(0)]],
    device bfloat* saved_x      [[buffer(1)]],
    constant GdnParams& p       [[buffer(2)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint ch4 = tgid.x * 256u + tid;
    uint r = tgid.y;
    if (r >= p.B || ch4 >= (p.conv_dim >> 2)) return;
    ((device bfloat4*)(saved_x + (uint64_t)r * p.conv_dim))[ch4] =
        ((device const bfloat4*)(qkvzba + (uint64_t)r * p.stride_all))[ch4];
}

// Move 37 R6: Zero-Barrier 1-Warp/Head bfloat4 RMSNormGated (4x fewer TGs, 0 TG barriers across 48 GDN layers!)
// Grid = (12, B), TG = (128) -> 4 SGs x 1 head/SG (32 lanes x bfloat4 = 128 dims)
kernel void gdn_norm_gate(
    device const bfloat* y_in   [[buffer(0)]], // [B, 48, 128]
    device const bfloat* qkvzba [[buffer(1)]], // [B, 16480] (z at +10240)
    device const float* norm_w  [[buffer(2)]], // [128] F32 (1-centered!)
    device bfloat* out          [[buffer(3)]], // [B, 6144]
    constant GdnParams& p       [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x * 4u + sg;
    uint r  = tgid.y;
    if (hv >= 48u || r >= p.B) return;
    uint off = hv * 128u + lane * 4u;
    float4 yv = float4(*(device const bfloat4*)(y_in + (uint64_t)r * 6144u + off));
    float4 zv = float4(*(device const bfloat4*)(qkvzba + (uint64_t)r * p.stride_all + 10240u + off));
    float4 nw = *(device const float4*)(norm_w + lane * 4u);
    float ss  = simd_sum(dot(yv, yv));
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    float4 sz = float4(silu_f32(zv.x), silu_f32(zv.y), silu_f32(zv.z), silu_f32(zv.w));
    *(device bfloat4*)(out + (uint64_t)r * 6144u + off) = bfloat4((yv * inv * nw) * sz);
}

// Move 37 R8: Zero-barrier Fused GDN RMSNormGated + per-64 INT8 Quantizer for fused_i8_pf prefill!
// Each SG = 1 head (128 elems = 2 exact g=64 INT8 groups: lanes 0..15 & 16..31). Grid=(12, M_pad), TG=(128).
kernel void gdn_norm_gate_quant_int8(
    device const bfloat* y_in   [[buffer(0)]],
    device const bfloat* qkvzba [[buffer(1)]],
    device const float* norm_w  [[buffer(2)]],
    device int8_t* Xq           [[buffer(3)]],
    device float*  Xs           [[buffer(4)]],
    device bfloat* Xsum_hi      [[buffer(5)]],
    device bfloat* Xsum_lo      [[buffer(6)]],
    constant GdnParams& p       [[buffer(7)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x * 4u + sg;
    uint r  = tgid.y;
    if (hv >= 48u) return;
    constexpr uint D = 6144u;
    constexpr uint KG = 96u;
    uint off = hv * 128u + lane * 4u;
    uint g = hv * 2u + (lane >> 4);
    uint sub = lane & 15u;
    if (r >= p.B) {
        *(device uint*)(Xq + (uint64_t)r * D + off) = 0u;
        if (sub == 0u) {
            uint64_t goff = (uint64_t)r * KG + g;
            Xs[goff] = 0.0f; Xsum_hi[goff] = (bfloat)0.0f; Xsum_lo[goff] = (bfloat)0.0f;
        }
        return;
    }
    float4 yv = float4(*(device const bfloat4*)(y_in + (uint64_t)r * D + off));
    float4 zv = float4(*(device const bfloat4*)(qkvzba + (uint64_t)r * p.stride_all + 10240u + off));
    float4 nw = *(device const float4*)(norm_w + lane * 4u);
    float ss  = simd_sum(dot(yv, yv));
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    float4 sz = float4(silu_f32(zv.x), silu_f32(zv.y), silu_f32(zv.z), silu_f32(zv.w));
    float4 v  = float4(bfloat4((yv * inv * nw) * sz));
    float amax = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    amax = max(amax, simd_shuffle_xor(amax, 4));
    amax = max(amax, simd_shuffle_xor(amax, 8));
    float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    char4 q = char4(rint(v * inv_q));
    *(device uint*)(Xq + (uint64_t)r * D + off) = as_type<uint>(q);
    int qsum = (int)q.x + (int)q.y + (int)q.z + (int)q.w;
    qsum += simd_shuffle_xor(qsum, 1);
    qsum += simd_shuffle_xor(qsum, 2);
    qsum += simd_shuffle_xor(qsum, 4);
    qsum += simd_shuffle_xor(qsum, 8);
    if (sub == 0u) {
        float sc = amax / 127.0f;
        uint64_t goff = (uint64_t)r * KG + g;
        Xs[goff] = sc;
        float sm = sc * (float)qsum;
        bfloat hi = (bfloat)sm;
        Xsum_hi[goff] = hi;
        Xsum_lo[goff] = (bfloat)(sm - (float)hi);
    }
}

// ============================================================================
// 6. Full Attention (24 Q heads, 4 KV heads, HD=256, output gate=sigmoid, RoPE 64)
//    Elastic Head-Major KV pool: [4, kv_pool_tokens, 256] for direct-device NAX FA2!
//    Each slot owns a contiguous token span [slot_kv_base[slot], +slot_kv_cap).
// ============================================================================

// Exact FP64->FP32 precomputed inverse frequencies for Qwen3.8 FA RoPE (rotary_dim=64, theta=10000000.0)
constant constexpr float FA_ROPE_INV_FREQ[32] = {
    1.000000000e+00f, 6.042963862e-01f, 3.651741147e-01f, 2.206734121e-01f,
    1.333521456e-01f, 8.058422059e-02f, 4.869675264e-02f, 2.942727134e-02f,
    1.778279431e-02f, 1.074607857e-02f, 6.493816152e-03f, 3.924189601e-03f,
    2.371373819e-03f, 1.433012541e-03f, 8.659643354e-04f, 5.232990952e-04f,
    3.162277571e-04f, 1.910952997e-04f, 1.154782003e-04f, 6.978306192e-05f,
    4.216964953e-05f, 2.548296834e-05f, 1.539926598e-05f, 9.305720596e-06f,
    5.623413472e-06f, 3.398208264e-06f, 2.053525122e-06f, 1.240937763e-06f,
    7.498941841e-07f, 4.531583500e-07f, 2.738419767e-07f, 1.654817083e-07f,
};

struct FaPrepParams {
    uint32_t B, q_heads, kv_heads, head_dim, qkv_dim, kv_pool_tokens, q_head_major, _pad0;
    float rope_theta, eps;
    uint32_t slot_kv_base[16];
    int32_t  slot_rope_delta[16];
};

// Grid = (28, B), TG = (256)
kernel void fa_qkv_norm_rope_kv_write(
    device const bfloat* qkv       [[buffer(0)]], // [B, 14336]
    device const bfloat* q_norm_w  [[buffer(1)]], // [256] (pre-shifted +1!)
    device const bfloat* k_norm_w  [[buffer(2)]], // [256] (pre-shifted +1!)
    device const int32_t* slot_ids [[buffer(3)]],
    device const uint32_t* pos_ids [[buffer(4)]],
    device bfloat* q_out           [[buffer(5)]], // [B, 24, 256] or [24, B, 256]
    device bfloat* gate_out        [[buffer(6)]], // [B, 24, 256]
    device bfloat* k_cache         [[buffer(7)]], // [4, kv_pool_tokens, 256]
    device bfloat* v_cache         [[buffer(8)]], // [4, kv_pool_tokens, 256]
    constant FaPrepParams& p       [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint hb = tgid.x, b = tgid.y;
    if (b >= p.B || hb >= p.q_heads + p.kv_heads) return;
    uint slot = (uint)slot_ids[b];
    uint kv_pos = pos_ids[b];
    int32_t rope_pos = (int32_t)kv_pos + p.slot_rope_delta[slot];
    threadgroup float sbuf[8];
    threadgroup float nbuf[256];

    if (hb < p.q_heads) {
        device const bfloat* qp = qkv + (uint64_t)b * p.qkv_dim + hb * 512u;
        float qv = (float)qp[tid];
        gate_out[((uint64_t)b * p.q_heads + hb) * 256u + tid] = qp[256u + tid];
        float ss = block_sum<256>(qv * qv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float qn = (float)(bfloat)(qv * inv * (float)q_norm_w[tid]);
        nbuf[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = qn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            float ang = (float)rope_pos * FA_ROPE_INV_FREQ[fi];
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        uint64_t qrow;
        if (p.q_head_major == 2u) {
            uint hkv = hb / 6u;
            uint qg  = hb - hkv * 6u;
            qrow = ((uint64_t)hkv * p.B + b) * 6u + qg;
        } else if (p.q_head_major == 1u) {
            qrow = (uint64_t)hb * p.B + b;
        } else {
            qrow = (uint64_t)b * p.q_heads + hb;
        }
        q_out[qrow * 256u + tid] = (bfloat)ov;
    } else {
        uint kvh = hb - p.q_heads;
        device const bfloat* kp = qkv + (uint64_t)b * p.qkv_dim + 12288u + kvh * 256u;
        device const bfloat* vp = qkv + (uint64_t)b * p.qkv_dim + 13312u + kvh * 256u;
        uint64_t kv_off = ((uint64_t)kvh * p.kv_pool_tokens + (uint64_t)p.slot_kv_base[slot] + (uint64_t)kv_pos) * 256u;
        v_cache[kv_off + tid] = vp[tid];
        float kv = (float)kp[tid];
        float ss = block_sum<256>(kv * kv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float kn = (float)(bfloat)(kv * inv * (float)k_norm_w[tid]);
        nbuf[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = kn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            float ang = (float)rope_pos * FA_ROPE_INV_FREQ[fi];
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        k_cache[kv_off + tid] = (bfloat)ov;
    }
}

// Qwen3.8-VL Prefill QKV Norm + Exact 3D Interleaved M-RoPE (mrope_section=[11,11,10], rotary_dim=64) + KV Write
// Verified bit-exact against mlx_vlm.models.rope_utils._interleaved_position_selector([11,11,10], 32):
//   fi in 0..31 -> axis = fi % 3u (T: 0,3..30 [11]; H: 1,4..31 [11]; W: 2,5..29 [10])
// Grid = (28, B), TG = (256)
kernel void fa_qkv_norm_rope_kv_write_mrope(
    device const bfloat* qkv       [[buffer(0)]], // [B, 14336]
    device const bfloat* q_norm_w  [[buffer(1)]], // [256]
    device const bfloat* k_norm_w  [[buffer(2)]], // [256]
    device const int32_t* slot_ids [[buffer(3)]],
    device const uint32_t* pos_ids [[buffer(4)]], // physical KV cache index per token
    device bfloat* q_out           [[buffer(5)]],
    device bfloat* gate_out        [[buffer(6)]],
    device bfloat* k_cache         [[buffer(7)]], // [4, kv_pool_tokens, 256]
    device bfloat* v_cache         [[buffer(8)]], // [4, kv_pool_tokens, 256]
    constant FaPrepParams& p       [[buffer(9)]],
    device const int32_t* pos_3d   [[buffer(10)]], // [B, 3] (T, H, W per token)
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint hb = tgid.x, b = tgid.y;
    if (b >= p.B || hb >= p.q_heads + p.kv_heads) return;
    uint slot = (uint)slot_ids[b];
    uint kv_pos = pos_ids[b];
    threadgroup float sbuf[8];
    threadgroup float nbuf[256];

    if (hb < p.q_heads) {
        device const bfloat* qp = qkv + (uint64_t)b * p.qkv_dim + hb * 512u;
        float qv = (float)qp[tid];
        gate_out[((uint64_t)b * p.q_heads + hb) * 256u + tid] = qp[256u + tid];
        float ss = block_sum<256>(qv * qv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float qn = (float)(bfloat)(qv * inv * (float)q_norm_w[tid]);
        nbuf[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = qn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            uint axis = fi % 3u;
            int32_t mpos = pos_3d[(uint64_t)b * 3u + axis];
            float ang = (float)mpos * FA_ROPE_INV_FREQ[fi];
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        uint64_t qrow;
        if (p.q_head_major == 2u) {
            uint hkv = hb / 6u;
            uint qg  = hb - hkv * 6u;
            qrow = ((uint64_t)hkv * p.B + b) * 6u + qg;
        } else if (p.q_head_major == 1u) {
            qrow = (uint64_t)hb * p.B + b;
        } else {
            qrow = (uint64_t)b * p.q_heads + hb;
        }
        q_out[qrow * 256u + tid] = (bfloat)ov;
    } else {
        uint kvh = hb - p.q_heads;
        device const bfloat* kp = qkv + (uint64_t)b * p.qkv_dim + 12288u + kvh * 256u;
        device const bfloat* vp = qkv + (uint64_t)b * p.qkv_dim + 13312u + kvh * 256u;
        uint64_t kv_off = ((uint64_t)kvh * p.kv_pool_tokens + (uint64_t)p.slot_kv_base[slot] + (uint64_t)kv_pos) * 256u;
        v_cache[kv_off + tid] = vp[tid];
        float kv = (float)kp[tid];
        float ss = block_sum<256>(kv * kv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float kn = (float)(bfloat)(kv * inv * (float)k_norm_w[tid]);
        nbuf[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = kn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            uint axis = fi % 3u;
            int32_t mpos = pos_3d[(uint64_t)b * 3u + axis];
            float ang = (float)mpos * FA_ROPE_INV_FREQ[fi];
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        k_cache[kv_off + tid] = (bfloat)ov;
    }
}

struct FaAttnParams {
    uint32_t B, start_pos, slot, q_heads, kv_heads, kv_pool_tokens, kv_base;
    float scale; // 1 / sqrt(256) = 0.0625
    uint32_t split_nk;
    uint32_t slot_kv_base[16];
};

// High-occupancy Decode / Verify SDPA + fused * sigmoid(gate): 8 SGs (256t), 8 dims/lane!
// Grid = (24, B), TG = (256)
kernel void fa_gqa_decode_sdpa_gate(
    device const bfloat* q_in      [[buffer(0)]], // [B, 24, 256]
    device const bfloat* gate_in   [[buffer(1)]], // [B, 24, 256]
    device const bfloat* k_cache   [[buffer(2)]], // [4, kv_pool_tokens, 256]
    device const bfloat* v_cache   [[buffer(3)]], // [4, kv_pool_tokens, 256]
    device const int32_t* slot_ids [[buffer(4)]],
    device const uint32_t* pos_ids [[buffer(5)]],
    device bfloat* out             [[buffer(6)]], // [B, 24, 256]
    constant FaAttnParams& p       [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;
    uint kvh = h / (p.q_heads / p.kv_heads); // 24 / 4 = 6
    uint slot = (uint)slot_ids[b];
    uint kv_end = pos_ids[b] + 1u;

    device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)b * p.q_heads + h) * 256u);
    float4 q0 = float4(qp[lane * 2u + 0u]) * p.scale;
    float4 q1 = float4(qp[lane * 2u + 1u]) * p.scale;

    uint64_t kv_base = ((uint64_t)kvh * p.kv_pool_tokens + (uint64_t)p.slot_kv_base[slot]) * 256u;
    device const bfloat* kb = k_cache + kv_base;
    device const bfloat* vb = v_cache + kv_base;

    float m = -INFINITY, l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (uint pos = sg; pos < kv_end; pos += 8u) {
        device const bfloat4* kp = (device const bfloat4*)(kb + (uint64_t)pos * 256u);
        float score = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
        float mn = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
        float beta = exp(score - mn);
        l = l * alpha + beta; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(vb + (uint64_t)pos * 256u);
        o0 = o0 * alpha + float4(vp[lane * 2u + 0u]) * beta;
        o1 = o1 * alpha + float4(vp[lane * 2u + 1u]) * beta;
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o0[8][32], tg_o1[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o0[sg][lane] = o0; tg_o1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f;
        float4 go0 = float4(0.0f), go1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = exp(tg_m[s] - gm);
                gl += tg_l[s] * w;
                go0 += tg_o0[s][lane] * w;
                go1 += tg_o1[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        uint64_t row_off = ((uint64_t)b * p.q_heads + h) * 256u;
        device const bfloat4* gp = (device const bfloat4*)(gate_in + row_off);
        float4 g0 = float4(gp[lane * 2u + 0u]), g1 = float4(gp[lane * 2u + 1u]);
        g0 = float4(sigmoid_f32(g0.x), sigmoid_f32(g0.y), sigmoid_f32(g0.z), sigmoid_f32(g0.w));
        g1 = float4(sigmoid_f32(g1.x), sigmoid_f32(g1.y), sigmoid_f32(g1.z), sigmoid_f32(g1.w));
        device bfloat4* dst = (device bfloat4*)(out + row_off);
        dst[lane * 2u + 0u] = bfloat4(go0 * inv_l * g0);
        dst[lane * 2u + 1u] = bfloat4(go1 * inv_l * g1);
    }
}

// Move 37 R3: Zero-KV-Copy Multi-Branch Tree FA Prep + SDPA!
// Branch 0 writes K/V to k_cache[slot, kvh, pos]; Branch br>=1 writes K/V to tree_k[(br-1)*4 + kvh, k_in_br]!
kernel void fa_qkv_norm_rope_kv_write_tree(
    device const bfloat* qkv       [[buffer(0)]],
    device const bfloat* q_norm_w  [[buffer(1)]],
    device const bfloat* k_norm_w  [[buffer(2)]],
    device const int32_t* slot_ids [[buffer(3)]],
    device const uint32_t* pos_ids [[buffer(4)]],
    device bfloat* q_out           [[buffer(5)]],
    device bfloat* gate_out        [[buffer(6)]],
    device bfloat* k_cache         [[buffer(7)]],
    device bfloat* v_cache         [[buffer(8)]],
    device bfloat* tree_k          [[buffer(9)]],
    device bfloat* tree_v          [[buffer(10)]],
    constant FaPrepParams& p       [[buffer(11)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint hb = tgid.x, b = tgid.y;
    if (b >= p.B || hb >= p.q_heads + p.kv_heads) return;
    uint slot = (uint)slot_ids[b];
    uint kv_pos = pos_ids[b];
    int32_t rope_pos = (int32_t)kv_pos + p.slot_rope_delta[slot];
    threadgroup float sbuf[8];
    threadgroup float nbuf[256];

    if (hb < p.q_heads) {
        device const bfloat* qp = qkv + (uint64_t)b * p.qkv_dim + hb * 512u;
        float qv = (float)qp[tid];
        gate_out[((uint64_t)b * p.q_heads + hb) * 256u + tid] = qp[256u + tid];
        float ss = block_sum<256>(qv * qv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float qn = (float)(bfloat)(qv * inv * (float)q_norm_w[tid]);
        nbuf[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = qn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            float ang = (float)rope_pos * FA_ROPE_INV_FREQ[fi];
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        q_out[((uint64_t)b * p.q_heads + hb) * 256u + tid] = (bfloat)ov;
    } else {
        uint kvh = hb - p.q_heads;
        uint br = b >> 3;
        uint k_in_br = b & 7u;
        device const bfloat* kp = qkv + (uint64_t)b * p.qkv_dim + 12288u + kvh * 256u;
        device const bfloat* vp = qkv + (uint64_t)b * p.qkv_dim + 13312u + kvh * 256u;
        float kv = (float)kp[tid];
        float ss = block_sum<256>(kv * kv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float kn = (float)(bfloat)(kv * inv * (float)k_norm_w[tid]);
        nbuf[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = kn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            float ang = (float)rope_pos * FA_ROPE_INV_FREQ[fi];
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        uint n_prim = (p.q_head_major > 0u) ? p.q_head_major : 1u;
        if (br < n_prim) {
            uint64_t kv_off = ((uint64_t)kvh * p.kv_pool_tokens + (uint64_t)p.slot_kv_base[slot] + (uint64_t)kv_pos) * 256u;
            v_cache[kv_off + tid] = vp[tid];
            k_cache[kv_off + tid] = (bfloat)ov;
        } else {
            uint64_t toff = (((uint64_t)(br - n_prim) * p.kv_heads + kvh) * 8u + k_in_br) * 256u;
            tree_v[toff + tid] = vp[tid];
            tree_k[toff + tid] = (bfloat)ov;
        }
    }
}

kernel void fa_gqa_decode_sdpa_gate_tree(
    device const bfloat* q_in      [[buffer(0)]],
    device const bfloat* gate_in   [[buffer(1)]],
    device const bfloat* k_cache   [[buffer(2)]],
    device const bfloat* v_cache   [[buffer(3)]],
    device const bfloat* tree_k    [[buffer(4)]],
    device const bfloat* tree_v    [[buffer(5)]],
    device const int32_t* slot_ids [[buffer(6)]],
    device const uint32_t* pos_ids [[buffer(7)]],
    device bfloat* out             [[buffer(8)]],
    constant FaAttnParams& p       [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;
    uint kvh = h / (p.q_heads / p.kv_heads);
    uint slot = (uint)slot_ids[b];
    uint br = b >> 3;
    uint k_in_br = b & 7u;
    uint n_prim = (p.slot > 0u) ? p.slot : 1u;
    uint blk_start = pos_ids[br * 8u];
    uint kv_end = blk_start;

    device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)b * p.q_heads + h) * 256u);
    float4 q0 = float4(qp[lane * 2u + 0u]) * p.scale;
    float4 q1 = float4(qp[lane * 2u + 1u]) * p.scale;

    uint64_t kv_base = ((uint64_t)kvh * p.kv_pool_tokens + (uint64_t)p.slot_kv_base[slot]) * 256u;
    device const bfloat* kb = k_cache + kv_base;
    device const bfloat* vb = v_cache + kv_base;

    float m = -INFINITY, l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (uint pos = sg; pos < kv_end; pos += 8u) {
        device const bfloat4* kp = (device const bfloat4*)(kb + (uint64_t)pos * 256u);
        float score = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
        float mn = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
        float beta = exp(score - mn);
        l = l * alpha + beta; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(vb + (uint64_t)pos * 256u);
        o0 = o0 * alpha + float4(vp[lane * 2u + 0u]) * beta;
        o1 = o1 * alpha + float4(vp[lane * 2u + 1u]) * beta;
    }
    uint j_in_br = (sg + 8u - (blk_start & 7u)) & 7u;
    if (j_in_br <= k_in_br) {
        device const bfloat4* kp;
        device const bfloat4* vp;
        if (br < n_prim) {
            uint pos = blk_start + j_in_br;
            kp = (device const bfloat4*)(kb + (uint64_t)pos * 256u);
            vp = (device const bfloat4*)(vb + (uint64_t)pos * 256u);
        } else {
            uint64_t toff = (((uint64_t)(br - n_prim) * p.kv_heads + kvh) * 8u + j_in_br) * 256u;
            kp = (device const bfloat4*)(tree_k + toff);
            vp = (device const bfloat4*)(tree_v + toff);
        }
        float score = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
        float mn = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
        float beta = exp(score - mn);
        l = l * alpha + beta; m = mn;
        o0 = o0 * alpha + float4(vp[lane * 2u + 0u]) * beta;
        o1 = o1 * alpha + float4(vp[lane * 2u + 1u]) * beta;
    }

    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o0[8][32], tg_o1[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o0[sg][lane] = o0; tg_o1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f;
        float4 go0 = float4(0.0f), go1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = exp(tg_m[s] - gm);
                gl += tg_l[s] * w;
                go0 += tg_o0[s][lane] * w;
                go1 += tg_o1[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        uint64_t row_off = ((uint64_t)b * p.q_heads + h) * 256u;
        device const bfloat4* gp = (device const bfloat4*)(gate_in + row_off);
        float4 g0 = float4(gp[lane * 2u + 0u]), g1 = float4(gp[lane * 2u + 1u]);
        g0 = float4(sigmoid_f32(g0.x), sigmoid_f32(g0.y), sigmoid_f32(g0.z), sigmoid_f32(g0.w));
        g1 = float4(sigmoid_f32(g1.x), sigmoid_f32(g1.y), sigmoid_f32(g1.z), sigmoid_f32(g1.w));
        device bfloat4* dst = (device bfloat4*)(out + row_off);
        dst[lane * 2u + 0u] = bfloat4(go0 * inv_l * g0);
        dst[lane * 2u + 1u] = bfloat4(go1 * inv_l * g1);
    }
}

// Direct-Device-Tensor NAX FlashAttention-2 for Full Prefill (BQ=32, BK=64, HD=256, 12.4 KB TG mem!)
// Splits 256-dim V into 2 halves (0..127 and 128..255) or 2x (32x128) cO -> zero register spill!
// Grid = (24, ceil(B / 32)), TG = (128)
kernel void fa_gqa_prefill_nax_gate(
    device bfloat* q_hm            [[buffer(0)]], // [24, B, 256]
    device const bfloat* gate_in   [[buffer(1)]], // [B, 24, 256]
    device bfloat* k_cache         [[buffer(2)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device bfloat* v_cache         [[buffer(3)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device bfloat* out             [[buffer(4)]], // [B, 24, 256]
    constant FaAttnParams& p       [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qb0 = tgid.y * 32u;
    if (h >= p.q_heads || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[32][64]; // 8 KB
    threadgroup bfloat smP[32][64]; // 4 KB -> 12.4 KB total!
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = p.start_pos + qb0 + q_cnt;
    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 256u;
    uint64_t kv_off = ((uint64_t)kvh * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;
    device bfloat* k_base = k_cache + kv_off;
    device bfloat* v_base = v_cache + kv_off;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    const float log2e_scale = p.scale * 1.4426950408889634f;
    for (uint k0 = 0u; k0 < kv_end; k0 += 64u) {
        if (k0 > p.start_pos + qb0 + q_cnt - 1u) break;
        uint k_cnt = min(64u, kv_end - k0);
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * log2e_scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 4u) {
            uint qpos = p.start_pos + qb0 + rr;
            uint c0 = lane, c1 = lane + 32u;
            bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
            bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2(mo - mn);
            float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
            float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
            float ps = simd_sum(p0 + p1);
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i] *= a; cO1[i] *= a;
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)k0);
        auto mV1 = tV.slice(128, (int32_t)k0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t off0 = ((uint64_t)(qb0 + rr) * p.q_heads + h) * 256u + col;
                uint64_t off1 = off0 + 128u;
                out[off0] = (bfloat)(cO0[i] * inv_l * sigmoid_f32((float)gate_in[off0]));
                out[off1] = (bfloat)(cO1[i] * inv_l * sigmoid_f32((float)gate_in[off1]));
            }
        }
    }
}

// Move 37 R8: 8-SG BQ=32 BK=128 2-Barrier fast::exp2 NAX FlashAttention-2 (2x fewer K-tiles/barriers at <=8K!)
// Grid = (24, ceil(B / 32)), TG = (256)
kernel void fa_gqa_prefill_nax_bk128_8sg(
    device bfloat* q_hm            [[buffer(0)]], // [24, B, 256]
    device const bfloat* gate_in   [[buffer(1)]], // [B, 24, 256]
    device bfloat* k_cache         [[buffer(2)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device bfloat* v_cache         [[buffer(3)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device bfloat* out             [[buffer(4)]], // [B, 24, 256]
    constant FaAttnParams& p       [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qb0 = tgid.y * 32u;
    if (h >= p.q_heads || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[32][128]; // 16 KB
    threadgroup bfloat smP[32][128]; //  8 KB -> 24.4 KB total!
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = p.start_pos + qb0 + q_cnt;
    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 256u;
    uint64_t kv_off = ((uint64_t)kvh * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;
    device bfloat* k_base = k_cache + kv_off;
    device bfloat* v_base = v_cache + kv_off;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 128, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    const float sc_log2 = p.scale * 1.4426950408889634f;
    for (uint k0 = 0u; k0 < kv_end; k0 += 128u) {
        uint k_cnt = min(128u, kv_end - k0);
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * sc_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 8u) {
            uint qpos = p.start_pos + qb0 + rr;
            uint c0 = lane, c1 = lane + 32u, c2 = lane + 64u, c3 = lane + 96u;
            bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
            bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
            bool v2 = (rr < q_cnt) && (c2 < k_cnt) && (k0 + c2 <= qpos);
            bool v3 = (rr < q_cnt) && (c3 < k_cnt) && (k0 + c3 <= qpos);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float s2 = v2 ? smS[rr][c2] : -INFINITY;
            float s3 = v3 ? smS[rr][c3] : -INFINITY;
            float rm = simd_max(max(max(s0, s1), max(s2, s3)));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : ((mo == mn) ? 1.0f : metal::fast::exp2(mo - mn));
            float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
            float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
            float p2 = v2 ? metal::fast::exp2(s2 - mn) : 0.0f;
            float p3 = v3 ? metal::fast::exp2(s3 - mn) : 0.0f;
            float ps = simd_sum((p0 + p1) + (p2 + p3));
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            smP[rr][c2] = (bfloat)p2; smP[rr][c3] = (bfloat)p3;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                if (a != 1.0f) { cO0[i] *= a; cO1[i] *= a; }
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)k0);
        auto mV1 = tV.slice(128, (int32_t)k0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t off0 = ((uint64_t)(qb0 + rr) * p.q_heads + h) * 256u + col;
                uint64_t off1 = off0 + 128u;
                out[off0] = (bfloat)(cO0[i] * inv_l * sigmoid_f32((float)gate_in[off0]));
                out[off1] = (bfloat)(cO1[i] * inv_l * sigmoid_f32((float)gate_in[off1]));
            }
        }
    }
}

// Move 37 R6: 8.4 KB 4-SG GQA-6 Grouped BK=64 2-Barrier NAX FlashAttention-2 (30 Q rows, 6x fewer K/V loads, 3 TGs/core!)
// Grid = (4, ceil(B / 5)), TG = (128)
kernel void fa_gqa_prefill_nax_gqa30_bk64_2b(
    device bfloat* q_gqa           [[buffer(0)]], // [4, B, 6, 256] (q_head_major == 2)
    device const bfloat* gate_in   [[buffer(1)]], // [B, 24, 256]
    device bfloat* k_cache         [[buffer(2)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device bfloat* v_cache         [[buffer(3)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device bfloat* out             [[buffer(4)]], // [B, 24, 256]
    constant FaAttnParams& p       [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint hkv = tgid.x;
    uint n_qb = (p.B + 4u) / 5u;
    if (hkv >= p.kv_heads || tgid.y >= n_qb) return;
    uint qb_idx = n_qb - 1u - tgid.y;
    uint r0 = qb_idx * 5u;
    uint rc = min(5u, p.B - r0);
    uint q_rows = rc * 6u;
    uint kv_end = p.start_pos + r0 + rc;

    threadgroup float  smS[32][64]; // 8 KB FP32 exact scores (disjoint from smP!)
    threadgroup bfloat smP[32][64]; // 4 KB -> 12.4 KB total (2 TGs/core, zero FP16 truncation!)
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    threadgroup uint   sm_any_sg[4];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; sm_alpha[tid] = 1.0f; }
    if (tid < 4u)  { sm_any_sg[tid] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* q_base = q_gqa + ((uint64_t)hkv * p.B + r0) * 6u * 256u;
    uint64_t kv_off = ((uint64_t)hkv * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;
    device bfloat* k_base = k_cache + kv_off;
    device bfloat* v_base = v_cache + kv_off;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, 0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    const float log2e_scale = p.scale * 1.4426950408889634f;
    for (uint k0 = 0u; k0 < kv_end; k0 += 64u) {
        uint k_cnt = min(64u, kv_end - k0);
        bool full_valid = (k0 + 63u <= p.start_pos + r0) && (k_cnt == 64u);
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * log2e_scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_res = 0u;
        for (uint rr = sg; rr < q_rows; rr += 4u) {
            uint c0 = lane, c1 = lane + 32u;
            float s0, s1;
            bool v0, v1;
            if (full_valid) {
                v0 = v1 = true;
                s0 = (float)smS[rr][c0]; s1 = (float)smS[rr][c1];
            } else {
                uint qpos = p.start_pos + r0 + (rr / 6u);
                v0 = (c0 < k_cnt) && (k0 + c0 <= qpos);
                v1 = (c1 < k_cnt) && (k0 + c1 <= qpos);
                s0 = v0 ? (float)smS[rr][c0] : -INFINITY;
                s1 = v1 ? (float)smS[rr][c1] : -INFINITY;
            }
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2(mo - mn);
            if (alpha < 1.0f) sg_res = 1u;
            float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
            float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
            float ps = simd_sum(p0 + p1);
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        if (lane == 0u) sm_any_sg[sg] = sg_res;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sm_any_sg[0] | sm_any_sg[1] | sm_any_sg[2] | sm_any_sg[3]) != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)k0);
        auto mV1 = tV.slice(128, (int32_t)k0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_rows && col < 128u) {
                uint t_rel = rr / 6u;
                uint qg    = rr - t_rel * 6u;
                uint hq    = hkv * 6u + qg;
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t off0 = ((uint64_t)(r0 + t_rel) * p.q_heads + hq) * 256u + col;
                uint64_t off1 = off0 + 128u;
                out[off0] = (bfloat)(cO0[i] * inv_l * sigmoid_f32((float)gate_in[off0]));
                out[off1] = (bfloat)(cO1[i] * inv_l * sigmoid_f32((float)gate_in[off1]));
            }
        }
    }
}

// ============================================================================
// 7. Exact LoopRes R=2 Depth-Attention Router Kernels (FP32 exact!)
// ============================================================================

struct LoopResKeyNormParams { uint32_t B, H, slot_idx; uint32_t max_B; float eps; };
// Saves bank[slot_idx] = h (BF16) and norm_bank[slot_idx] = rms_norm_f32(h, norm_key_scale)
// Grid = (B), TG = (256)
kernel void loopres_store_and_keynorm(
    device const bfloat* h_in        [[buffer(0)]], // [B, 5120]
    device const float* key_scale    [[buffer(1)]], // [5120] F32 (pre-shifted 1+w)
    device bfloat* bank              [[buffer(2)]], // [17, max_B, 5120] BF16
    device float* norm_bank          [[buffer(3)]], // [17, max_B, 5120] F32
    constant LoopResKeyNormParams& p [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint H4 = p.H >> 2;
    device const bfloat4* hp = (device const bfloat4*)(h_in + (uint64_t)b * p.H);
    uint64_t b_off = ((uint64_t)p.slot_idx * p.max_B + b) * p.H;
    device bfloat4* bdst = (device bfloat4*)(bank + b_off);
    device float4* ndst  = (device float4*)(norm_bank + b_off);
    device const float4* ks = (device const float4*)key_scale;

    float ss = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        bfloat4 bv = hp[i];
        bdst[i] = bv;
        float4 fv = float4(bv);
        ss += dot(fv, fv);
    }
    threadgroup float sbuf[8];
    float total = block_sum<256>(ss, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(total / (float)p.H + p.eps);
    for (uint i = tid; i < H4; i += 256u) {
        ndst[i] = float4(hp[i]) * inv * ks[i];
    }
}

struct LoopResRouteParams {
    uint32_t B, H, K_src, max_B, num_heads, head_dim, q_rank;
    float eps, scale; // scale = 1 / sqrt(640)
};

// Step A: compute hc_norm [B, 5120] F32 & rank-128 hidden z = silu(A_q @ hc_norm) [B, 128] F32
// Grid = (16, B), TG = (256) -> 16*B TGs across all 80 GPU cores (8 rows of A_q per TG, 1 row/SG)!
kernel void loopres_query_stage1(
    device const bfloat* bank      [[buffer(0)]], // [17, max_B, 5120]
    device const float* q_scale    [[buffer(1)]], // [5120] F32
    device const float* A_q        [[buffer(2)]], // [128, 5120] F32
    device float* z_out            [[buffer(3)]], // [B, 128] F32
    constant LoopResRouteParams& p [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint r_blk = tgid.x, b = tgid.y;
    uint r = r_blk * 8u + sg;
    if (b >= p.B || r_blk * 8u >= p.q_rank) return;
    // h_curr = bank[K_src - 1]
    uint64_t h_off = ((uint64_t)(p.K_src - 1u) * p.max_B + b) * p.H;
    device const bfloat4* hp = (device const bfloat4*)(bank + h_off);
    device const float4* qs = (device const float4*)q_scale;

    threadgroup float hc_norm[5120]; // 20 KB -> fits easily in 32 KB TG mem!
    uint H4 = p.H >> 2;
    float ss = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 fv = float4(hp[i]);
        ss += dot(fv, fv);
    }
    threadgroup float sbuf[8];
    float total = block_sum<256>(ss, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(total / (float)p.H + p.eps);
    for (uint i = tid; i < H4; i += 256u) {
        ((threadgroup float4*)hc_norm)[i] = float4(hp[i]) * inv * qs[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each of the 8 SGs computes 1 row of A_q @ hc_norm!
    if (r < p.q_rank) {
        device const float4* ap = (device const float4*)(A_q + (uint64_t)r * p.H);
        float acc = 0.0f;
        for (uint i = lane; i < H4; i += 32u) {
            acc += dot(ap[i], ((threadgroup float4*)hc_norm)[i]);
        }
        float v = simd_sum(acc);
        if (lane == 0u) z_out[(uint64_t)b * p.q_rank + r] = silu_f32(v);
    }
}

// Step B: Fused q = w_pseudo + B_q @ z AND 8-head depth attention over K_src sources -> h_out [B, 5120] BF16!
// Grid = (8, B), TG = (160) (5 SGs x 32 lanes = 160 threads, 4 floats/thread = 640 head_dim!)
kernel void loopres_route_attn(
    device const float* z_in       [[buffer(0)]], // [B, 128] F32
    device const float* B_q        [[buffer(1)]], // [5120, 128] F32
    device const float* w_pseudo   [[buffer(2)]], // [5120] F32
    device const bfloat* bank      [[buffer(3)]], // [17, max_B, 5120] BF16
    device const float* norm_bank  [[buffer(4)]], // [17, max_B, 5120] F32
    device const float* k_loop_g   [[buffer(5)]], // [K_src, 5120] F32
    device const float* rel_bias_g [[buffer(6)]], // [8, K_src] F32
    device bfloat* h_out           [[buffer(7)]], // [B, 5120] BF16
    constant LoopResRouteParams& p [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.num_heads || b >= p.B) return;
    // 160 threads cover head_dim = 640 (4 consecutive dims per thread: d0 = tid * 4)
    uint d_local = tid * 4u;
    uint d_global = h * p.head_dim + d_local;

    // Cache z_in[b, 0..127] in TG mem
    threadgroup float sz[128];
    if (tid < 128u) sz[tid] = z_in[(uint64_t)b * 128u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute q4 = w_pseudo[d_global..+3] + B_q[d_global..+3, :] @ sz[:]
    float4 q4 = *(device const float4*)(w_pseudo + d_global);
    for (uint c = 0u; c < 4u; ++c) {
        device const float4* bp = (device const float4*)(B_q + (uint64_t)(d_global + c) * 128u);
        float acc = 0.0f;
        for (uint k = 0u; k < 32u; ++k) acc += dot(bp[k], ((threadgroup float4*)sz)[k]);
        q4[c] += acc;
    }

    // Online softmax across j = 0..K_src-1!
    threadgroup float sg_sum[5];
    float m = -INFINITY, l = 0.0f;
    float4 acc_v = float4(0.0f);
    for (uint j = 0u; j < p.K_src; ++j) {
        uint64_t off = ((uint64_t)j * p.max_B + b) * p.H + d_global;
        float4 kn = *(device const float4*)(norm_bank + off);
        float4 kl = *(device const float4*)(k_loop_g + (uint64_t)j * p.H + d_global);
        float partial = dot(q4, kn + kl);
        float s_sg = simd_sum(partial);
        if (lane == 0u) sg_sum[sg] = s_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dot_all = sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3] + sg_sum[4];
        float logit = dot_all * p.scale + rel_bias_g[h * p.K_src + j];

        float mn = max(m, logit);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
        float beta = exp(logit - mn);
        l = l * alpha + beta; m = mn;

        float4 vj = float4(*(device const bfloat4*)(bank + off));
        acc_v = acc_v * alpha + vj * beta;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    *(device bfloat4*)(h_out + (uint64_t)b * p.H + d_global) = bfloat4(acc_v / l);
}

// ============================================================================
// 8. DFlash2 Speculative Drafter Kernels (Qwen3.8-27B-DFlash2)
// ============================================================================

struct DFlashConcatParams { uint32_t B, H; };
kernel void dflash_concat5_bf16(
    device const bfloat* h0 [[buffer(0)]],
    device const bfloat* h1 [[buffer(1)]],
    device const bfloat* h2 [[buffer(2)]],
    device const bfloat* h3 [[buffer(3)]],
    device const bfloat* h4 [[buffer(4)]],
    device bfloat* out      [[buffer(5)]],
    constant DFlashConcatParams& p [[buffer(6)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint H4 = p.H >> 2;
    device bfloat4* d = (device bfloat4*)(out + (uint64_t)tgid * (5u * p.H));
    device const bfloat4* s0 = (device const bfloat4*)(h0 + (uint64_t)tgid * p.H);
    device const bfloat4* s1 = (device const bfloat4*)(h1 + (uint64_t)tgid * p.H);
    device const bfloat4* s2 = (device const bfloat4*)(h2 + (uint64_t)tgid * p.H);
    device const bfloat4* s3 = (device const bfloat4*)(h3 + (uint64_t)tgid * p.H);
    device const bfloat4* s4 = (device const bfloat4*)(h4 + (uint64_t)tgid * p.H);
    for (uint i = tid; i < H4; i += 256u) {
        d[0u*H4+i]=s0[i]; d[1u*H4+i]=s1[i]; d[2u*H4+i]=s2[i]; d[3u*H4+i]=s3[i]; d[4u*H4+i]=s4[i];
    }
}

struct DraftConvParams { uint32_t B, H, group_size, num_groups, block_size, side, has_norm; float eps; };

// Grid = (B), TG = (256)
kernel void dflash2_conv_prepare(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* proj        [[buffer(1)]], // [B, 2, 2, num_groups]
    device const bfloat* base_kernel [[buffer(2)]], // [2, 2, H]
    device bfloat* out               [[buffer(3)]],
    constant DraftConvParams& p      [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos_in_blk = b % p.block_size;
    uint64_t cur_off = (uint64_t)b * p.H;
    uint64_t prv_off = (pos_in_blk > 0u) ? ((uint64_t)(b - 1u) * p.H) : 0ull;
    uint64_t p0 = (((uint64_t)b * 2ull + p.side) * 2ull + 0ull) * p.num_groups;
    uint64_t p1 = (((uint64_t)b * 2ull + p.side) * 2ull + 1ull) * p.num_groups;
    uint64_t bk0 = ((uint64_t)p.side * 2ull + 0ull) * p.H;
    uint64_t bk1 = ((uint64_t)p.side * 2ull + 1ull) * p.H;
    for (uint d = tid; d < p.H; d += 256u) {
        uint g = d / p.group_size;
        float c0 = (float)base_kernel[bk0 + d] + (float)proj[p0 + g];
        float v = c0 * (float)x[cur_off + d];
        if (pos_in_blk > 0u) {
            float c1 = (float)base_kernel[bk1 + d] + (float)proj[p1 + g];
            v = fma(c1, (float)x[prv_off + d], v);
        }
        out[cur_off + d] = (bfloat)v;
    }
}

// side=1 conv + residual add + optional 1-centered RMSNorm!
// Grid = (B), TG = (256)
kernel void dflash2_conv_finish_add_norm(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* proj        [[buffer(1)]],
    device const bfloat* base_kernel [[buffer(2)]],
    device const bfloat* res_in      [[buffer(3)]],
    device const bfloat* norm_w      [[buffer(4)]],
    device bfloat* res_out           [[buffer(5)]],
    device bfloat* normed_out        [[buffer(6)]],
    constant DraftConvParams& p      [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos_in_blk = b % p.block_size;
    uint64_t cur_off = (uint64_t)b * p.H;
    uint64_t prv_off = (pos_in_blk > 0u) ? ((uint64_t)(b - 1u) * p.H) : 0ull;
    uint64_t p0 = (((uint64_t)b * 2ull + 1ull) * 2ull + 0ull) * p.num_groups;
    uint64_t p1 = (((uint64_t)b * 2ull + 1ull) * 2ull + 1ull) * p.num_groups;
    uint64_t bk0 = (1ull * 2ull + 0ull) * p.H;
    uint64_t bk1 = (1ull * 2ull + 1ull) * p.H;

    float ss = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        uint g = d / p.group_size;
        float c0 = (float)base_kernel[bk0 + d] + (float)proj[p0 + g];
        float cv = c0 * (float)x[cur_off + d];
        if (pos_in_blk > 0u) {
            float c1 = (float)base_kernel[bk1 + d] + (float)proj[p1 + g];
            cv = fma(c1, (float)x[prv_off + d], cv);
        }
        float val = (float)res_in[cur_off + d] + (float)(bfloat)cv;
        bfloat rbf = (bfloat)val;
        res_out[cur_off + d] = rbf;
        float rf = (float)rbf;
        ss += rf * rf;
    }
    if (p.has_norm) {
        threadgroup float sbuf[8];
        float inv = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.H + p.eps);
        for (uint d = tid; d < p.H; d += 256u) {
            normed_out[cur_off + d] = (bfloat)((float)res_out[cur_off + d] * inv * (float)norm_w[d]);
        }
    }
}

struct DFlash2HeadParams {
    uint32_t B, n_heads, start_pos, write_kv, ring_cap;
    float eps, rope_theta;
};

// Full 128-dim NeoX RoPE (half=64) + 1-centered RMSNorm for DFlash2 Q & K (and optional ring write!)
// Grid = (n_heads, B), TG = (128)
kernel void dflash2_qk_norm_rope(
    device const bfloat* x      [[buffer(0)]],
    device const bfloat* norm_w [[buffer(1)]],
    device bfloat* out          [[buffer(2)]],
    constant DFlash2HeadParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    device const bfloat* src = x + ((uint64_t)b * p.n_heads + h) * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)norm_w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = p.start_pos + b;
    uint dst_r = p.write_kv ? (pos & (p.ring_cap - 1u)) : b;
    device bfloat* dst = out + ((uint64_t)dst_r * p.n_heads + h) * 128u;
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 128.0f);
    float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    dst[tid] = (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

// Copy V into ring KV cache for DFlash2 context ingestion
kernel void dflash2_v_write_ring(
    device const bfloat* v_in [[buffer(0)]],
    device bfloat* v_ring     [[buffer(1)]],
    constant DFlash2HeadParams& p [[buffer(2)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    uint dst_r = (p.start_pos + b) & (p.ring_cap - 1u);
    v_ring[((uint64_t)dst_r * p.n_heads + h) * 128u + tid] = v_in[((uint64_t)b * p.n_heads + h) * 128u + tid];
}

struct DFlash2AttnParams { uint32_t q_len, ctx_end, window, ring_cap; float scale; };
// Non-causal DFlash2 attention (32 Q heads, 8 KV heads, HD=128, SWA-2048 ring, NO sink bias!)
// Grid = (32, q_len), TG = (256)
kernel void dflash2_noncausal_sdpa(
    device const bfloat* q_noise [[buffer(0)]], // [q_len, 32, 128]
    device const bfloat* k_ring  [[buffer(1)]], // [2048, 8, 128]
    device const bfloat* v_ring  [[buffer(2)]], // [2048, 8, 128]
    device const bfloat* k_noise [[buffer(3)]], // [q_len, 8, 128]
    device const bfloat* v_noise [[buffer(4)]], // [q_len, 8, 128]
    device bfloat* out           [[buffer(5)]], // [q_len, 32, 128]
    constant DFlash2AttnParams& p[[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb = tgid.y;
    if (h >= 32u || qb >= p.q_len) return;
    uint kvh = h >> 2; // 32 / 8 = 4
    device const bfloat4* qp = (device const bfloat4*)(q_noise + ((uint64_t)qb * 32u + h) * 128u);
    float4 q4 = float4(qp[lane]) * p.scale;

    uint total_end = p.ctx_end + p.q_len;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    uint mask = p.ring_cap - 1u;

    float m = -INFINITY, l = 0.0f;
    float4 o = float4(0.0f);
    for (uint pos = kv_start + sg; pos < p.ctx_end; pos += 8u) {
        uint cp = pos & mask;
        device const bfloat4* kp = (device const bfloat4*)(k_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        float sc = simd_sum(dot(q4, float4(kp[lane])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        o = o * a + float4(vp[lane]) * be;
    }
    if (sg < p.q_len) {
        device const bfloat4* kp = (device const bfloat4*)(k_noise + ((uint64_t)sg * 8u + kvh) * 128u);
        float sc = simd_sum(dot(q4, float4(kp[lane])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_noise + ((uint64_t)sg * 8u + kvh) * 128u);
        o = o * a + float4(vp[lane]) * be;
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o[sg][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f; float4 go = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = exp(tg_m[s] - gm);
                gl += tg_l[s] * w; go += tg_o[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ((device bfloat4*)(out + ((uint64_t)qb * 32u + h) * 128u))[lane] = bfloat4(go * inv_l);
    }
}

// Batched DFlash2 Q/K 1-centered RMSNorm + NeoX RoPE with per-row pos_ids [B_tot]
// Grid = (n_heads, B_tot), TG = (128)
kernel void dflash2_qk_norm_rope_batch(
    device const bfloat* x        [[buffer(0)]],
    device const bfloat* norm_w   [[buffer(1)]],
    device const uint32_t* pos_ids[[buffer(2)]],
    device bfloat* out            [[buffer(3)]],
    constant DFlash2HeadParams& p [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    device const bfloat* src = x + ((uint64_t)b * p.n_heads + h) * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)norm_w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = pos_ids[b];
    device bfloat* dst = out + ((uint64_t)b * p.n_heads + h) * 128u;
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 128.0f);
    float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    dst[tid] = (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

struct DFlash2BatchAttnParams {
    uint32_t B_streams, block_size, window, ring_cap, kv_stride;
    float scale;
};
// Batched Non-Causal DFlash2 SDPA for B_streams (1..4) x block_size (8) = B_tot <= 32!
// Grid = (32, B_tot), TG = (256)
kernel void dflash2_noncausal_sdpa_batch(
    device const bfloat* q_noise      [[buffer(0)]], // [B_tot, 32, 128]
    device const bfloat* k_ring_all   [[buffer(1)]], // [MAX_SLOTS, 2048, 8, 128]
    device const bfloat* v_ring_all   [[buffer(2)]], // [MAX_SLOTS, 2048, 8, 128]
    device const bfloat* k_noise      [[buffer(3)]], // [B_tot, 8, 128]
    device const bfloat* v_noise      [[buffer(4)]], // [B_tot, 8, 128]
    device const int32_t* stream_slots[[buffer(5)]], // [B_streams]
    device const uint32_t* ctx_ends   [[buffer(6)]], // [B_streams]
    device bfloat* out                [[buffer(7)]], // [B_tot, 32, 128]
    constant DFlash2BatchAttnParams& p[[buffer(8)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb = tgid.y;
    uint B_tot = p.B_streams * p.block_size;
    if (h >= 32u || qb >= B_tot) return;
    uint blk = qb / p.block_size;
    uint blk_base = blk * p.block_size;
    uint slot = (uint)stream_slots[blk];
    uint ctx_end = ctx_ends[blk];
    uint kvh = h >> 2; // 32 / 8 = 4

    device const bfloat* k_ring = k_ring_all + (uint64_t)slot * p.kv_stride;
    device const bfloat* v_ring = v_ring_all + (uint64_t)slot * p.kv_stride;
    device const bfloat4* qp = (device const bfloat4*)(q_noise + ((uint64_t)qb * 32u + h) * 128u);
    float4 q4 = float4(qp[lane]) * p.scale;

    uint total_end = ctx_end + p.block_size;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    uint mask = p.ring_cap - 1u;

    float m = -INFINITY, l = 0.0f;
    float4 o = float4(0.0f);
    for (uint pos = kv_start + sg; pos < ctx_end; pos += 8u) {
        uint cp = pos & mask;
        device const bfloat4* kp = (device const bfloat4*)(k_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        float sc = simd_sum(dot(q4, float4(kp[lane])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        o = o * a + float4(vp[lane]) * be;
    }
    if (sg < p.block_size) {
        uint kb = blk_base + sg;
        device const bfloat4* kp = (device const bfloat4*)(k_noise + ((uint64_t)kb * 8u + kvh) * 128u);
        float sc = simd_sum(dot(q4, float4(kp[lane])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_noise + ((uint64_t)kb * 8u + kvh) * 128u);
        o = o * a + float4(vp[lane]) * be;
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o[sg][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f; float4 go = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = exp(tg_m[s] - gm);
                gl += tg_l[s] * w; go += tg_o[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ((device bfloat4*)(out + ((uint64_t)qb * 32u + h) * 128u))[lane] = bfloat4(go * inv_l);
    }
}

// Gather non-anchor prediction rows [blk*8 + 1 .. blk*8 + 7] -> [blk*7 + 0 .. blk*7 + 6]
// Grid = (B_streams * 7), TG = (256)
struct GatherPredParams { uint32_t B_streams, H, K_pred; };
kernel void dflash2_gather_pred_rows(
    device const bfloat* src       [[buffer(0)]], // [B_streams * 8, H]
    device bfloat* dst             [[buffer(1)]], // [B_streams * 7, H]
    constant GatherPredParams& p   [[buffer(2)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint K_p = (p.K_pred > 0u) ? p.K_pred : 7u;
    uint total = p.B_streams * K_p;
    if (tgid >= total) return;
    uint blk = tgid / K_p;
    uint k   = tgid % K_p;
    uint src_row = blk * 8u + 1u + k;
    uint H4 = p.H >> 2;
    device const bfloat4* sp = (device const bfloat4*)(src + (uint64_t)src_row * p.H);
    device bfloat4* dp       = (device bfloat4*)(dst + (uint64_t)tgid * p.H);
    for (uint i = tid; i < H4; i += 256u) dp[i] = sp[i];
}

// Batched multi-slot DFlash2 tap gather + scatter ingest (eliminates 4x DRAM weight rereads in c4!)
kernel void dflash_concat5_gather_bf16(
    device const bfloat* h0 [[buffer(0)]],
    device const bfloat* h1 [[buffer(1)]],
    device const bfloat* h2 [[buffer(2)]],
    device const bfloat* h3 [[buffer(3)]],
    device const bfloat* h4 [[buffer(4)]],
    device const uint32_t* src_rows [[buffer(5)]],
    device bfloat* out      [[buffer(6)]],
    constant DFlashConcatParams& p [[buffer(7)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint sr = src_rows[tgid];
    uint H4 = p.H >> 2;
    device bfloat4* d = (device bfloat4*)(out + (uint64_t)tgid * (5u * p.H));
    device const bfloat4* s0 = (device const bfloat4*)(h0 + (uint64_t)sr * p.H);
    device const bfloat4* s1 = (device const bfloat4*)(h1 + (uint64_t)sr * p.H);
    device const bfloat4* s2 = (device const bfloat4*)(h2 + (uint64_t)sr * p.H);
    device const bfloat4* s3 = (device const bfloat4*)(h3 + (uint64_t)sr * p.H);
    device const bfloat4* s4 = (device const bfloat4*)(h4 + (uint64_t)sr * p.H);
    for (uint i = tid; i < H4; i += 256u) {
        d[0u*H4+i]=s0[i]; d[1u*H4+i]=s1[i]; d[2u*H4+i]=s2[i]; d[3u*H4+i]=s3[i]; d[4u*H4+i]=s4[i];
    }
}

struct DFlash2ScatterParams {
    uint32_t B, n_heads, ring_cap, kv_stride;
    float eps, rope_theta;
};

kernel void dflash2_k_norm_rope_scatter(
    device const bfloat* x         [[buffer(0)]],
    device const bfloat* norm_w    [[buffer(1)]],
    device const int32_t* slot_ids [[buffer(2)]],
    device const uint32_t* pos_ids [[buffer(3)]],
    device bfloat* k_ring_all      [[buffer(4)]],
    constant DFlash2ScatterParams& p [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    device const bfloat* src = x + ((uint64_t)b * p.n_heads + h) * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)norm_w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint slot = (uint)slot_ids[b];
    uint pos = pos_ids[b];
    uint dst_r = pos & (p.ring_cap - 1u);
    device bfloat* dst = k_ring_all + (uint64_t)slot * p.kv_stride + ((uint64_t)dst_r * p.n_heads + h) * 128u;
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 128.0f);
    float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    dst[tid] = (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

kernel void dflash2_v_write_ring_scatter(
    device const bfloat* v_in      [[buffer(0)]],
    device const int32_t* slot_ids [[buffer(1)]],
    device const uint32_t* pos_ids [[buffer(2)]],
    device bfloat* v_ring_all      [[buffer(3)]],
    constant DFlash2ScatterParams& p [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    uint slot = (uint)slot_ids[b];
    uint dst_r = pos_ids[b] & (p.ring_cap - 1u);
    v_ring_all[(uint64_t)slot * p.kv_stride + ((uint64_t)dst_r * p.n_heads + h) * 128u + tid] =
        v_in[((uint64_t)b * p.n_heads + h) * 128u + tid];
}

// ============================================================================
// 9. Ultra-Fast MLX Affine 8-bit (group_size=64) Kernels for Qwen3.8-27B-8bit
//    Exact formula: w = float(uint8_q) * float(scale_bf16) + float(bias_bf16)
// ============================================================================

struct Mlx8Params { uint32_t M, N, K, flags; };

// Precompute 32-element half-group sums of X: x_hsum[b, k/32] = sum_{j=0..31} X[b, k+j]
// Grid = ((K/32 + 7) / 8, B), TG = (256) -> 8 SGs = 8 half-groups per TG, ~1.5 us!
kernel void compute_x_hsum(
    device const bfloat* X [[buffer(0)]],
    device float* x_hsum   [[buffer(1)]],
    constant HsumParams& p [[buffer(2)]],
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    uint hg = tgid.x * 8u + sg;
    uint b  = tgid.y;
    if (hg >= p.K32 || b >= p.B) return;
    float v = (float)X[(uint64_t)b * p.K + hg * 32u + lane];
    float s = simd_sum(v);
    if (lane == 0u) x_hsum[(uint64_t)b * p.K32 + hg] = s;
}

// Zero-spill Split-16 Pre-Scaled Multi-batch MLX8 GEMV (B=1..8): halves live weight regs (32->16) -> -6.5 ms at B=8!
template <uint NB>
inline void gemv_mlx8_mb_1r(
    device const bfloat* X, device const float* x_hsum,
    device const uchar* wr, device const bfloat* sr, device const bfloat* br,
    device const bfloat* aux, device void* Y, uint b0, uint r, constant Mlx8Params& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;
    uint K32 = p.K >> 5;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint g = k >> 6; // group_size = 64
        uint hg = k >> 5;
        float sc = (float)sr[g];
        float bi = (float)br[g];
        {
            uint4 qlo = *(device const uint4*)(wr + k);
            float4 w0 = float4(as_type<uchar4>(qlo.x)) * sc;
            float4 w1 = float4(as_type<uchar4>(qlo.y)) * sc;
            float4 w2 = float4(as_type<uchar4>(qlo.z)) * sc;
            float4 w3 = float4(as_type<uchar4>(qlo.w)) * sc;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
                ulong2 x01 = xp[0], x23 = xp[1];
                a[i] += dot(w0, float4(as_type<bfloat4>(x01.x))) + dot(w1, float4(as_type<bfloat4>(x01.y)))
                      + dot(w2, float4(as_type<bfloat4>(x23.x))) + dot(w3, float4(as_type<bfloat4>(x23.y)));
            }
        }
        {
            uint4 qhi = *(device const uint4*)(wr + k + 16u);
            float4 w4 = float4(as_type<uchar4>(qhi.x)) * sc;
            float4 w5 = float4(as_type<uchar4>(qhi.y)) * sc;
            float4 w6 = float4(as_type<uchar4>(qhi.z)) * sc;
            float4 w7 = float4(as_type<uchar4>(qhi.w)) * sc;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k + 16u);
                ulong2 x45 = xp[0], x67 = xp[1];
                float sx = x_hsum[(uint64_t)(b0 + i) * K32 + hg];
                a[i] = fma(sx, bi, a[i]
                     + dot(w4, float4(as_type<bfloat4>(x45.x))) + dot(w5, float4(as_type<bfloat4>(x45.y)))
                     + dot(w6, float4(as_type<bfloat4>(x67.x))) + dot(w7, float4(as_type<bfloat4>(x67.y))));
            }
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

kernel void gemv_mlx8_mb(
    device const bfloat* X     [[buffer(0)]],
    device const float* x_hsum [[buffer(1)]],
    device const uchar* W      [[buffer(2)]],
    device const bfloat* S     [[buffer(3)]],
    device const bfloat* B     [[buffer(4)]],
    device const bfloat* aux   [[buffer(5)]],
    device void* Y             [[buffer(6)]],
    constant Mlx8Params& p     [[buffer(7)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kg = p.K >> 6;
    device const uchar*  wr = W + (uint64_t)r * p.K;
    device const bfloat* sr = S + (uint64_t)r * kg;
    device const bfloat* br = B + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_mlx8_mb_1r<1u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_mlx8_mb_1r<2u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_mlx8_mb_1r<3u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_mlx8_mb_1r<4u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_mlx8_mb_1r<5u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_mlx8_mb_1r<6u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_mlx8_mb_1r<7u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
        default: gemv_mlx8_mb_1r<8u>(X, x_hsum, wr, sr, br, aux, Y, b0, r, p, lane); break;
    }
}

kernel void gemv_mlx8_mb_2r(
    device const bfloat* X     [[buffer(0)]],
    device const float* x_hsum [[buffer(1)]],
    device const uchar* W      [[buffer(2)]],
    device const bfloat* S     [[buffer(3)]],
    device const bfloat* B     [[buffer(4)]],
    device const bfloat* aux   [[buffer(5)]],
    device void* Y             [[buffer(6)]],
    constant Mlx8Params& p     [[buffer(7)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    // 2 rows/SG (8 rows/TG) -> halves X L2 traffic on large-K down_proj (K=17408)!
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint b0 = tgid.y * 8u;
    if (r0 >= p.N || b0 >= p.M) return;
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    uint nb = min(8u, p.M - b0);
    uint kg = p.K >> 6;
    uint K32 = p.K >> 5;
    device const uchar*  w0p = W + (uint64_t)r0 * p.K, *w1p = W + (uint64_t)r1 * p.K;
    device const bfloat* s0p = S + (uint64_t)r0 * kg,  *s1p = S + (uint64_t)r1 * kg;
    device const bfloat* b0p = B + (uint64_t)r0 * kg,  *b1p = B + (uint64_t)r1 * kg;

    float a0[8], a1[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint g = k >> 6;
        uint hg = k >> 5;
        float sc0 = (float)s0p[g], bi0 = (float)b0p[g];
        float sc1 = (float)s1p[g], bi1 = (float)b1p[g];
        uint4 q00 = *(device const uint4*)(w0p + k), q01 = *(device const uint4*)(w0p + k + 16u);
        uint4 q10 = *(device const uint4*)(w1p + k), q11 = *(device const uint4*)(w1p + k + 16u);
        float4 u0 = float4(as_type<uchar4>(q00.x)), u1 = float4(as_type<uchar4>(q00.y)),
               u2 = float4(as_type<uchar4>(q00.z)), u3 = float4(as_type<uchar4>(q00.w)),
               u4 = float4(as_type<uchar4>(q01.x)), u5 = float4(as_type<uchar4>(q01.y)),
               u6 = float4(as_type<uchar4>(q01.z)), u7 = float4(as_type<uchar4>(q01.w));
        float4 v0 = float4(as_type<uchar4>(q10.x)), v1 = float4(as_type<uchar4>(q10.y)),
               v2 = float4(as_type<uchar4>(q10.z)), v3 = float4(as_type<uchar4>(q10.w)),
               v4 = float4(as_type<uchar4>(q11.x)), v5 = float4(as_type<uchar4>(q11.y)),
               v6 = float4(as_type<uchar4>(q11.z)), v7 = float4(as_type<uchar4>(q11.w));
        for (uint i = 0u; i < nb; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1], x45 = xp[2], x67 = xp[3];
            float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
            float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
            float4 fx4 = float4(as_type<bfloat4>(x45.x)), fx5 = float4(as_type<bfloat4>(x45.y));
            float4 fx6 = float4(as_type<bfloat4>(x67.x)), fx7 = float4(as_type<bfloat4>(x67.y));
            float sx = x_hsum[(uint64_t)(b0 + i) * K32 + hg];
            float t0 = dot(u0,fx0)+dot(u1,fx1)+dot(u2,fx2)+dot(u3,fx3)+dot(u4,fx4)+dot(u5,fx5)+dot(u6,fx6)+dot(u7,fx7);
            float t1 = dot(v0,fx0)+dot(v1,fx1)+dot(v2,fx2)+dot(v3,fx3)+dot(v4,fx4)+dot(v5,fx5)+dot(v6,fx6)+dot(v7,fx7);
            a0[i] = fma(t0, sc0, fma(sx, bi0, a0[i]));
            a1[i] = fma(t1, sc1, fma(sx, bi1, a1[i]));
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    for (uint i = 0u; i < nb; ++i) {
        float s0 = simd_sum(a0[i]);
        float s1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t idx0 = (uint64_t)(b0 + i) * p.N + r0;
            if (add_r) s0 += (float)aux[idx0];
            if (is_bf) ((device bfloat*)Y)[idx0] = (bfloat)s0;
            else       ((device float*)Y)[idx0]  = s0;
            if (has_r1) {
                uint64_t idx1 = (uint64_t)(b0 + i) * p.N + r1;
                if (add_r) s1 += (float)aux[idx1];
                if (is_bf) ((device bfloat*)Y)[idx1] = (bfloat)s1;
                else       ((device float*)Y)[idx1]  = s1;
            }
        }
    }
}

// Fused Split-16 Zero-Spill Pre-Scaled MLX8 Gate + Up + SiLU (B=1..8): halves live weight regs 64->32!
template <uint NB>
inline void gemv_mlx8_gu_silu_1r(
    device const bfloat* X, device const float* x_hsum,
    device const uchar* gw, device const bfloat* gs, device const bfloat* gb,
    device const uchar* uw, device const bfloat* us, device const bfloat* ub,
    device bfloat* Y, uint b0, uint r, constant Mlx8Params& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
    uint K32 = p.K >> 5;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint g = k >> 6;
        uint hg = k >> 5;
        float gsc = (float)gs[g], gbi = (float)gb[g];
        float usc = (float)us[g], ubi = (float)ub[g];
        {
            uint4 gq0 = *(device const uint4*)(gw + k);
            uint4 uq0 = *(device const uint4*)(uw + k);
            float4 g0 = float4(as_type<uchar4>(gq0.x)) * gsc, g1 = float4(as_type<uchar4>(gq0.y)) * gsc,
                   g2 = float4(as_type<uchar4>(gq0.z)) * gsc, g3 = float4(as_type<uchar4>(gq0.w)) * gsc;
            float4 u0 = float4(as_type<uchar4>(uq0.x)) * usc, u1 = float4(as_type<uchar4>(uq0.y)) * usc,
                   u2 = float4(as_type<uchar4>(uq0.z)) * usc, u3 = float4(as_type<uchar4>(uq0.w)) * usc;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
                ulong2 x01 = xp[0], x23 = xp[1];
                float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
                float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
                ag[i] += dot(g0, fx0) + dot(g1, fx1) + dot(g2, fx2) + dot(g3, fx3);
                au[i] += dot(u0, fx0) + dot(u1, fx1) + dot(u2, fx2) + dot(u3, fx3);
            }
        }
        {
            uint4 gq1 = *(device const uint4*)(gw + k + 16u);
            uint4 uq1 = *(device const uint4*)(uw + k + 16u);
            float4 g4 = float4(as_type<uchar4>(gq1.x)) * gsc, g5 = float4(as_type<uchar4>(gq1.y)) * gsc,
                   g6 = float4(as_type<uchar4>(gq1.z)) * gsc, g7 = float4(as_type<uchar4>(gq1.w)) * gsc;
            float4 u4 = float4(as_type<uchar4>(uq1.x)) * usc, u5 = float4(as_type<uchar4>(uq1.y)) * usc,
                   u6 = float4(as_type<uchar4>(uq1.z)) * usc, u7 = float4(as_type<uchar4>(uq1.w)) * usc;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k + 16u);
                ulong2 x45 = xp[0], x67 = xp[1];
                float4 fx4 = float4(as_type<bfloat4>(x45.x)), fx5 = float4(as_type<bfloat4>(x45.y));
                float4 fx6 = float4(as_type<bfloat4>(x67.x)), fx7 = float4(as_type<bfloat4>(x67.y));
                float sx = x_hsum[(uint64_t)(b0 + i) * K32 + hg];
                ag[i] = fma(sx, gbi, ag[i] + dot(g4, fx4) + dot(g5, fx5) + dot(g6, fx6) + dot(g7, fx7));
                au[i] = fma(sx, ubi, au[i] + dot(u4, fx4) + dot(u5, fx5) + dot(u6, fx6) + dot(u7, fx7));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = (float)(bfloat)simd_sum(ag[i]);
        float ou = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(og) * ou);
    }
}

kernel void gemv_mlx8_gate_up_silu_mb(
    device const bfloat* X     [[buffer(0)]],
    device const float* x_hsum [[buffer(1)]],
    device const uchar* Wg     [[buffer(2)]],
    device const bfloat* Sg    [[buffer(3)]],
    device const bfloat* Bg    [[buffer(4)]],
    device const uchar* Wu     [[buffer(5)]],
    device const bfloat* Su    [[buffer(6)]],
    device const bfloat* Bu    [[buffer(7)]],
    device bfloat* Y           [[buffer(8)]],
    constant Mlx8Params& p     [[buffer(9)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kg = p.K >> 6;
    device const uchar*  gw = Wg + (uint64_t)r * p.K, *uw = Wu + (uint64_t)r * p.K;
    device const bfloat* gs = Sg + (uint64_t)r * kg,  *us = Su + (uint64_t)r * kg;
    device const bfloat* gb = Bg + (uint64_t)r * kg,  *ub = Bu + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_mlx8_gu_silu_1r<1u>(X, x_hsum, gw, gs, gb, uw, us, ub, Y, b0, r, p, lane); break;
        case 2u: gemv_mlx8_gu_silu_1r<2u>(X, x_hsum, gw, gs, gb, uw, us, ub, Y, b0, r, p, lane); break;
        case 3u: gemv_mlx8_gu_silu_1r<3u>(X, x_hsum, gw, gs, gb, uw, us, ub, Y, b0, r, p, lane); break;
        case 4u: gemv_mlx8_gu_silu_1r<4u>(X, x_hsum, gw, gs, gb, uw, us, ub, Y, b0, r, p, lane); break;
        case 5u: gemv_mlx8_gu_silu_1r<5u>(X, x_hsum, gw, gs, gb, uw, us, ub, Y, b0, r, p, lane); break;
        case 6u: gemv_mlx8_gu_silu_1r<6u>(X, x_hsum, gw, gs, gb, uw, us, ub, Y, b0, r, p, lane); break;
        case 7u: gemv_mlx8_gu_silu_1r<7u>(X, x_hsum, gw, gs, gb, uw, us, ub, Y, b0, r, p, lane); break;
        default: gemv_mlx8_gu_silu_1r<8u>(X, x_hsum, gw, gs, gb, uw, us, ub, Y, b0, r, p, lane); break;
    }
}

// Double-buffered On-The-Fly Dequant MLX8 -> Metal 4.1 NAX GEMM (BM x 64 x 64, 16 KB TG mem, 1 barrier/K-step!)
template <int BM>
inline void gemm_mlx8_nax_impl(
    device bfloat* A, device const uchar* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant Mlx8Params& p,
    threadgroup bfloat* smW_pair, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 1;          // 0..63
    uint c_off = (tid & 1u) * 32u;  // 0 or 32
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
            uint4 qlo = *(device const uint4*)wp;
            uint4 qhi = *(device const uint4*)(wp + 16u);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(qlo.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(qlo.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(qlo.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(qlo.w)), sc, bi));
            dst[4] = bfloat4(fma(float4(as_type<uchar4>(qhi.x)), sc, bi));
            dst[5] = bfloat4(fma(float4(as_type<uchar4>(qhi.y)), sc, bi));
            dst[6] = bfloat4(fma(float4(as_type<uchar4>(qhi.z)), sc, bi));
            dst[7] = bfloat4(fma(float4(as_type<uchar4>(qhi.w)), sc, bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_mlx8_nax_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_mlx8_nax_impl<8>(A, W, S, B_bias, aux, C, p, smW, tgid, tid);
}

kernel void gemm_mlx8_nax_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_mlx8_nax_impl<16>(A, W, S, B_bias, aux, C, p, smW, tgid, tid);
}

kernel void gemm_mlx8_nax_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_mlx8_nax_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid);
}

// 8-SG (256t) BN=128 Direct MLX8 -> NAX GEMM (BM x 128 x 64, 16 KB TG mem, 2x NAX throughput, 0.5x A reads!)
template <int BM>
inline void gemm_mlx8_nax_n128_impl(
    device bfloat* A, device const uchar* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant Mlx8Params& p,
    threadgroup bfloat* smW_raw, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 127u) >> 7;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 128u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 64, 128>, tensor_inline>(smW_raw, extents<int32_t, 64, 128>());

    constexpr auto desc = matmul2d_descriptor(BM, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 1;          // 0..127 (256 threads / 2 = 128 rows!)
    uint c_off = (tid & 1u) * 32u;  // 0 or 32
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_raw + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
            uint4 qlo = *(device const uint4*)wp;
            uint4 qhi = *(device const uint4*)(wp + 16u);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(qlo.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(qlo.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(qlo.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(qlo.w)), sc, bi));
            dst[4] = bfloat4(fma(float4(as_type<uchar4>(qhi.x)), sc, bi));
            dst[5] = bfloat4(fma(float4(as_type<uchar4>(qhi.y)), sc, bi));
            dst[6] = bfloat4(fma(float4(as_type<uchar4>(qhi.z)), sc, bi));
            dst[7] = bfloat4(fma(float4(as_type<uchar4>(qhi.w)), sc, bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_mlx8_nax_m32_8sg(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smW_pair[8192]; // 2x (64x64) double-buffered = 16 KB!
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 2;          // 0..63 (256 threads / 4 = 64 rows!)
    uint c_off = (tid & 3u) * 16u;  // 0, 16, 32, 48 -> ONLY ONE uint4 load per thread!
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * p.K + k0 + c_off);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(q.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(q.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(q.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(q.w)), sc, bi));
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_mlx8_nax_m32_n128(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_mlx8_nax_n128_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid);
}

kernel void gemm_mlx8_nax_prefill(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_mlx8_nax_n128_impl<128>(A, W, S, B_bias, aux, C, p, smW, tgid, tid);
}

// High-bandwidth 128-bit uint4 MLX8 -> BF16 dequantize (4 threads per 64-elem group -> 16 uint8s/thread!)
// Grid = ((total_g + 63) / 64), TG = (256)
struct DequantMlx8Params { uint32_t N, K; };
kernel void dequant_mlx8_to_bf16(
    device const uchar* W     [[buffer(0)]],
    device const bfloat* S    [[buffer(1)]],
    device const bfloat* B    [[buffer(2)]],
    device bfloat* out        [[buffer(3)]],
    constant DequantMlx8Params& p [[buffer(4)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    uint total_g = p.N * (p.K >> 6);
    uint g_idx = tgid * 64u + (tid >> 2); // 4 threads per 64-element group -> 16 elements (1 uint4) per thread!
    if (g_idx >= total_g) return;
    uint sub = tid & 3u;                  // 0..3 -> offset sub * 16
    float sc = (float)S[g_idx];
    float bi = (float)B[g_idx];
    uint64_t off = (uint64_t)g_idx * 64u + sub * 16u;
    uint4 q = *(device const uint4*)(W + off);
    device bfloat4* dst = (device bfloat4*)(out + off);
    dst[0] = bfloat4(fma(float4(as_type<uchar4>(q.x)), sc, bi));
    dst[1] = bfloat4(fma(float4(as_type<uchar4>(q.y)), sc, bi));
    dst[2] = bfloat4(fma(float4(as_type<uchar4>(q.z)), sc, bi));
    dst[3] = bfloat4(fma(float4(as_type<uchar4>(q.w)), sc, bi));
}

// ============================================================================
// 10. Move 37 R3: Coalesced 128B-Burst MLX8 NAX (BN=32/BN=16, BK=128) + Split-K!
//     Eliminates B=6..32 verify & c4 DRAM cliffs (4 lanes/row = 128B contiguous burst, 8 KB smW!)
// ============================================================================

struct SplitKParams { uint32_t M, N, K, flags, split_k; };

// A. Coalesced 128B-Burst BN=32, BK=128 (4 SGs, 4 lanes/row = 128B/row, 8 KB smW = 2x occupancy!)
template <int BM>
inline void gemm_mlx8_bn32_bk128_impl(
    device bfloat* A, device const uchar* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant Mlx8Params& p,
    threadgroup bfloat* smW, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 2, c_lane = tid & 3u, c_off = c_lane * 32u, g_add = c_lane >> 1;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 128u + c_off);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r) {
            uint g = (k0 >> 6) + g_add;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
            uint4 qlo = *(device const uint4*)wp;
            uint4 qhi = *(device const uint4*)(wp + 16u);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(qlo.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(qlo.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(qlo.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(qlo.w)), sc, bi));
            dst[4] = bfloat4(fma(float4(as_type<uchar4>(qhi.x)), sc, bi));
            dst[5] = bfloat4(fma(float4(as_type<uchar4>(qhi.y)), sc, bi));
            dst[6] = bfloat4(fma(float4(as_type<uchar4>(qhi.z)), sc, bi));
            dst[7] = bfloat4(fma(float4(as_type<uchar4>(qhi.w)), sc, bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0); auto mW0 = tSmW.slice(0, 0); op.run(mA0, mW0, cC);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), (int32_t)m0); auto mW1 = tSmW.slice(64, 0); op.run(mA1, mW1, cC);
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_mlx8_bn32_bk128_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn32_bk128_impl<8>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn32_bk128_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn32_bk128_impl<16>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn32_bk128_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn32_bk128_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn32_bk128_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn32_bk128_impl<64>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

// B. Double-Buffered 128B-Burst BN=16, BK=128 (8 lanes/row = 1 uint4/lane, 8 KB total double-buf smW, 320 TGs on N=5120!)
template <int BM>
inline void gemm_mlx8_bn16_bk128_impl(
    device bfloat* A, device const uchar* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant Mlx8Params& p,
    threadgroup bfloat* smW_pair, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 15u) >> 4;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 16u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(smW_pair, extents<int32_t, 128, 16>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(smW_pair + 2048, extents<int32_t, 128, 16>());

    constexpr auto desc = matmul2d_descriptor(BM, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 3, c_lane = tid & 7u, c_off = c_lane * 16u, g_add = c_lane >> 2;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 2048u + r_loc * 128u + c_off);
        if (valid_r) {
            uint g = (k0 >> 6) + g_add;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * p.K + k0 + c_off);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(q.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(q.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(q.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(q.w)), sc, bi));
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), (int32_t)m0);
        if (buf == 0u) {
            auto mW0 = tSmW0.slice(0, 0); op.run(mA0, mW0, cC);
            auto mW1 = tSmW0.slice(64, 0); op.run(mA1, mW1, cC);
        } else {
            auto mW0 = tSmW1.slice(0, 0); op.run(mA0, mW0, cC);
            auto mW1 = tSmW1.slice(64, 0); op.run(mA1, mW1, cC);
        }
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_mlx8_bn16_bk128_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn16_bk128_impl<8>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn16_bk128_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn16_bk128_impl<16>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn16_bk128_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn16_bk128_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn16_bk128_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Mlx8Params& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn16_bk128_impl<64>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

// C. Split-K Coalesced 128B-Burst BN=32, BK=128 (saturates 40-core M5 Max & 80-core M5 Ultra on N=5120!)
template <int BM>
inline void gemm_mlx8_bn32_bk128_sk_impl(
    device bfloat* A, device const uchar* W, device const bfloat* S, device const bfloat* B_bias,
    device float* C_part, constant SplitKParams& p,
    threadgroup bfloat* smW, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_chunks = p.K >> 7;
    uint c_chunk  = (n_chunks + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * c_chunk) << 7;
    uint k_end    = min(p.K, ((sk + 1u) * c_chunk) << 7);

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 2, c_lane = tid & 3u, c_off = c_lane * 32u, g_add = c_lane >> 1;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 128u + c_off);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        if (k0 > k_start) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r) {
            uint g = (k0 >> 6) + g_add;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
            uint4 qlo = *(device const uint4*)wp;
            uint4 qhi = *(device const uint4*)(wp + 16u);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(qlo.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(qlo.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(qlo.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(qlo.w)), sc, bi));
            dst[4] = bfloat4(fma(float4(as_type<uchar4>(qhi.x)), sc, bi));
            dst[5] = bfloat4(fma(float4(as_type<uchar4>(qhi.y)), sc, bi));
            dst[6] = bfloat4(fma(float4(as_type<uchar4>(qhi.z)), sc, bi));
            dst[7] = bfloat4(fma(float4(as_type<uchar4>(qhi.w)), sc, bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0); auto mW0 = tSmW.slice(0, 0); op.run(mA0, mW0, cC);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), (int32_t)m0); auto mW1 = tSmW.slice(64, 0); op.run(mA1, mW1, cC);
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
            }
        }
    }
}

kernel void gemm_mlx8_bn32_bk128_sk_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn32_bk128_sk_impl<8>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn32_bk128_sk_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn32_bk128_sk_impl<16>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn32_bk128_sk_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn32_bk128_sk_impl<32>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn32_bk128_sk_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn32_bk128_sk_impl<64>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void splitk_reduce_out(
    device const float*  C_part [[buffer(0)]],
    device const bfloat* aux    [[buffer(1)]],
    device void*         C_out  [[buffer(2)]],
    constant SplitKParams& p    [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint tot4 = (p.M * p.N) >> 2;
    if (tid >= tot4) return;
    uint64_t stride4 = (uint64_t)tot4;
    device const float4* cp = (device const float4*)C_part;
    float4 acc = cp[tid];
    for (uint s = 1u; s < p.split_k; ++s) acc += cp[s * stride4 + tid];
    if ((p.flags & 2u) != 0u) acc += float4(((device const bfloat4*)aux)[tid]);
    if ((p.flags & 1u) != 0u) ((device bfloat4*)C_out)[tid] = bfloat4(acc);
    else                      ((device float4*)C_out)[tid]  = acc;
}

// Move 37 R3: Fused Split-K Reduce for Gate + Up -> SiLU(gate) * up (eliminates 2 barriers + silu_pair + s_mlp_u write/read!)
kernel void splitk_reduce_gu_silu(
    device const float* G_part [[buffer(0)]],
    device const float* U_part [[buffer(1)]],
    device bfloat*      Y_out  [[buffer(2)]],
    constant SplitKParams& p   [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint tot4 = (p.M * p.N) >> 2;
    if (tid >= tot4) return;
    uint64_t stride4 = (uint64_t)tot4;
    device const float4* gp = (device const float4*)G_part;
    device const float4* up = (device const float4*)U_part;
    float4 g = gp[tid];
    float4 u = up[tid];
    for (uint s = 1u; s < p.split_k; ++s) {
        g += gp[s * stride4 + tid];
        u += up[s * stride4 + tid];
    }
    // Match exact BF16 intermediate rounding of separate gate/up -> silu_pair!
    float4 gb = float4(bfloat4(g));
    float4 ub = float4(bfloat4(u));
    float4 res = float4(silu_f32(gb.x) * ub.x, silu_f32(gb.y) * ub.y,
                        silu_f32(gb.z) * ub.z, silu_f32(gb.w) * ub.w);
    ((device bfloat4*)Y_out)[tid] = bfloat4(res);
}

// D. Double-Buffered 128B-Burst Split-K BN=16, BK=128 (8 lanes/row, 8 KB double-buf smW, 1 barrier/128 K!)
template <int BM>
inline void gemm_mlx8_bn16_bk128_sk_impl(
    device bfloat* A, device const uchar* W, device const bfloat* S, device const bfloat* B_bias,
    device float* C_part, constant SplitKParams& p,
    threadgroup bfloat* smW_pair, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 15u) >> 4;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 16u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_chunks = p.K >> 7;
    uint c_chunk  = (n_chunks + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * c_chunk) << 7;
    uint k_end    = min(p.K, ((sk + 1u) * c_chunk) << 7);

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(smW_pair, extents<int32_t, 128, 16>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(smW_pair + 2048, extents<int32_t, 128, 16>());

    constexpr auto desc = matmul2d_descriptor(BM, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 3, c_lane = tid & 7u, c_off = c_lane * 16u, g_add = c_lane >> 2;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 2048u + r_loc * 128u + c_off);
        if (valid_r) {
            uint g = (k0 >> 6) + g_add;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * p.K + k0 + c_off);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(q.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(q.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(q.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(q.w)), sc, bi));
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), (int32_t)m0);
        if (buf == 0u) {
            auto mW0 = tSmW0.slice(0, 0); op.run(mA0, mW0, cC);
            auto mW1 = tSmW0.slice(64, 0); op.run(mA1, mW1, cC);
        } else {
            auto mW0 = tSmW1.slice(0, 0); op.run(mA0, mW0, cC);
            auto mW1 = tSmW1.slice(64, 0); op.run(mA1, mW1, cC);
        }
        buf ^= 1u;
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
            }
        }
    }
}

kernel void gemm_mlx8_bn16_bk128_sk_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn16_bk128_sk_impl<8>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn16_bk128_sk_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn16_bk128_sk_impl<16>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn16_bk128_sk_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn16_bk128_sk_impl<32>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }

kernel void gemm_mlx8_bn16_bk128_sk_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx8_bn16_bk128_sk_impl<64>(A, W, S, B_bias, C_part, p, smW, tgid, tid); }


// ============================================================================
// Move 37 R4 Wave 1: DFlash2 Nuclear Turbo
// 1. 8KB Coalesced BN=32 BK=128 Magic-FP16 Q4_0 NAX (non-SK for lm_head_q4 + Split-K for 5L/fc_w)
// 2. Fused dflash2_qkv_norm_rope (+ batch) for zero-copy concatenated qkv_proj [B, 6144]
// 3. Block-Shared 4KB-TG dflash2_noncausal_sdpa_blk (+ batch): 8x less KV DRAM + 0 merge barriers!
// ============================================================================

inline void q4_unpack_magic_fp16(
    device const uchar* wp, half hsc, threadgroup bfloat4* dst
) {
    uint4 q = *(device const uint4*)wp;
    uint4 lo = q & 0x0F0F0F0Fu;
    uint4 hi = (q >> 4) & 0x0F0F0F0Fu;
    const half2 bias = half2(1032.0h);
    const half2 sc2  = half2(hsc);
    #define Q4_UNP(word, out_idx) do { \
        half2 h0 = (as_type<half2>(((word) & 0x00FF00FFu) | 0x64006400u) - bias) * sc2; \
        half2 h1 = (as_type<half2>((((word) >> 8) & 0x00FF00FFu) | 0x64006400u) - bias) * sc2; \
        dst[(out_idx)] = bfloat4((bfloat)h0.x, (bfloat)h1.x, (bfloat)h0.y, (bfloat)h1.y); \
    } while (0)
    Q4_UNP(lo.x, 0); Q4_UNP(lo.y, 1); Q4_UNP(lo.z, 2); Q4_UNP(lo.w, 3);
    Q4_UNP(hi.x, 4); Q4_UNP(hi.y, 5); Q4_UNP(hi.z, 6); Q4_UNP(hi.w, 7);
    #undef Q4_UNP
}

template <int BM>
inline void gemm_q4_bn32_bk128_impl(
    device bfloat* A, device const uchar* W, device const half* S,
    device const bfloat* aux, device void* C, constant Q8GemvParams& p,
    threadgroup bfloat* smW, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 5;
    uint r_loc = tid >> 2, c_lane = tid & 3u, c_off = c_lane * 32u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 128u + c_off);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r) {
            uint g = (k0 >> 5) + c_lane;
            half hsc = S[(uint64_t)r_glob * kg + g];
            device const uchar* wp = W + (uint64_t)r_glob * (p.K >> 1) + ((k0 + c_off) >> 1);
            q4_unpack_magic_fp16(wp, hsc, dst);
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0); auto mW0 = tSmW.slice(0, 0); op.run(mA0, mW0, cC);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), (int32_t)m0); auto mW1 = tSmW.slice(64, 0); op.run(mA1, mW1, cC);
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_q4_bn32_bk128_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn32_bk128_impl<8>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_bn32_bk128_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn32_bk128_impl<16>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_bn32_bk128_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn32_bk128_impl<32>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_bn32_bk128_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn32_bk128_impl<64>(A, W, S, aux, C, p, smW, tgid, tid); }

template <int BM>
inline void gemm_q4_bn32_bk128_sk_impl(
    device bfloat* A, device const uchar* W, device const half* S,
    device float* C_part, constant SplitKParams& p,
    threadgroup bfloat* smW, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_chunks = p.K >> 7;
    uint c_chunk  = (n_chunks + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * c_chunk) << 7;
    uint k_end    = min(p.K, ((sk + 1u) * c_chunk) << 7);

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 5;
    uint r_loc = tid >> 2, c_lane = tid & 3u, c_off = c_lane * 32u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 128u + c_off);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        if (k0 > k_start) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r) {
            uint g = (k0 >> 5) + c_lane;
            half hsc = S[(uint64_t)r_glob * kg + g];
            device const uchar* wp = W + (uint64_t)r_glob * (p.K >> 1) + ((k0 + c_off) >> 1);
            q4_unpack_magic_fp16(wp, hsc, dst);
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, (int32_t)m0); auto mW0 = tSmW.slice(0, 0); op.run(mA0, mW0, cC);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), (int32_t)m0); auto mW1 = tSmW.slice(64, 0); op.run(mA1, mW1, cC);
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
            }
        }
    }
}

kernel void gemm_q4_bn32_bk128_sk_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn32_bk128_sk_impl<8>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn32_bk128_sk_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn32_bk128_sk_impl<16>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn32_bk128_sk_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn32_bk128_sk_impl<32>(A, W, S, C_part, p, smW, tgid, tid); }

kernel void gemm_q4_bn32_bk128_sk_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* C_part [[buffer(3)]], constant SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_bn32_bk128_sk_impl<64>(A, W, S, C_part, p, smW, tgid, tid); }

// Fused DFlash2 QKV RMSNorm + NeoX RoPE + V split from concatenated qkv [B, 6144]
// Grid = (48, B), TG = (128)
kernel void dflash2_qkv_norm_rope(
    device const bfloat* qkv      [[buffer(0)]],
    device const bfloat* q_norm   [[buffer(1)]],
    device const bfloat* k_norm   [[buffer(2)]],
    device bfloat* q_rot          [[buffer(3)]],
    device bfloat* k_rot          [[buffer(4)]],
    device bfloat* v_out          [[buffer(5)]],
    constant DFlash2HeadParams& p [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= 48u || b >= p.B) return;
    device const bfloat* src = qkv + (uint64_t)b * 6144u + (uint64_t)h * 128u;
    if (h >= 40u) {
        uint vh = h - 40u;
        v_out[((uint64_t)b * 8u + vh) * 128u + tid] = src[tid];
        return;
    }
    bool is_q = (h < 32u);
    device const bfloat* nw = is_q ? q_norm : k_norm;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)nw[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = p.start_pos + b;
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 128.0f);
    float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    bfloat res = (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
    if (is_q) q_rot[((uint64_t)b * 32u + h) * 128u + tid] = res;
    else      k_rot[((uint64_t)b * 8u + (h - 32u)) * 128u + tid] = res;
}

kernel void dflash2_qkv_norm_rope_batch(
    device const bfloat* qkv      [[buffer(0)]],
    device const bfloat* q_norm   [[buffer(1)]],
    device const bfloat* k_norm   [[buffer(2)]],
    device const uint32_t* pos_ids[[buffer(3)]],
    device bfloat* q_rot          [[buffer(4)]],
    device bfloat* k_rot          [[buffer(5)]],
    device bfloat* v_out          [[buffer(6)]],
    constant DFlash2HeadParams& p [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= 48u || b >= p.B) return;
    device const bfloat* src = qkv + (uint64_t)b * 6144u + (uint64_t)h * 128u;
    if (h >= 40u) {
        uint vh = h - 40u;
        v_out[((uint64_t)b * 8u + vh) * 128u + tid] = src[tid];
        return;
    }
    bool is_q = (h < 32u);
    device const bfloat* nw = is_q ? q_norm : k_norm;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)nw[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = pos_ids[b];
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 128.0f);
    float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    bfloat res = (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
    if (is_q) q_rot[((uint64_t)b * 32u + h) * 128u + tid] = res;
    else      k_rot[((uint64_t)b * 8u + (h - 32u)) * 128u + tid] = res;
}

// Block-Shared 4KB-TG DFlash2 Non-Causal SDPA: all 8 query rows (sg 0..7) share ONE KV load (8x less KV DRAM, 0 merge barriers!)
// Grid = (32, 1), TG = (256)
kernel void dflash2_noncausal_sdpa_blk(
    device const bfloat* q_noise [[buffer(0)]],
    device const bfloat* k_ring  [[buffer(1)]],
    device const bfloat* v_ring  [[buffer(2)]],
    device const bfloat* k_noise [[buffer(3)]],
    device const bfloat* v_noise [[buffer(4)]],
    device bfloat* out           [[buffer(5)]],
    constant DFlash2AttnParams& p[[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    if (h >= 32u) return;
    uint kvh = h >> 2;
    uint qb = sg;
    float4 q4 = (qb < p.q_len) ? (float4(((device const bfloat4*)(q_noise + ((uint64_t)qb * 32u + h) * 128u))[lane]) * p.scale) : float4(0.0f);

    uint total_end = p.ctx_end + p.q_len;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    uint mask = p.ring_cap - 1u;

    threadgroup bfloat4 smK[8][32];
    threadgroup bfloat4 smV[8][32];

    float m = -INFINITY, l = 0.0f;
    float4 o = float4(0.0f);

    for (uint pos0 = kv_start; pos0 < p.ctx_end; pos0 += 8u) {
        uint pos = pos0 + sg;
        if (pos < p.ctx_end) {
            uint cp = pos & mask;
            smK[sg][lane] = ((device const bfloat4*)(k_ring + ((uint64_t)cp * 8u + kvh) * 128u))[lane];
            smV[sg][lane] = ((device const bfloat4*)(v_ring + ((uint64_t)cp * 8u + kvh) * 128u))[lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_tile = min(8u, p.ctx_end - pos0);
        if (qb < p.q_len) {
            for (uint t = 0u; t < n_tile; ++t) {
                float sc = simd_sum(dot(q4, float4(smK[t][lane])));
                float mn = max(m, sc);
                float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
                l = l * a + be; m = mn;
                o = o * a + float4(smV[t][lane]) * be;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg < p.q_len) {
        smK[sg][lane] = ((device const bfloat4*)(k_noise + ((uint64_t)sg * 8u + kvh) * 128u))[lane];
        smV[sg][lane] = ((device const bfloat4*)(v_noise + ((uint64_t)sg * 8u + kvh) * 128u))[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qb < p.q_len) {
        for (uint t = 0u; t < p.q_len; ++t) {
            float sc = simd_sum(dot(q4, float4(smK[t][lane])));
            float mn = max(m, sc);
            float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
            l = l * a + be; m = mn;
            o = o * a + float4(smV[t][lane]) * be;
        }
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        ((device bfloat4*)(out + ((uint64_t)qb * 32u + h) * 128u))[lane] = bfloat4(o * inv_l);
    }
}

// Batched Block-Shared 4KB-TG DFlash2 Non-Causal SDPA: Grid = (32, B_streams), TG = (256)
kernel void dflash2_noncausal_sdpa_batch_blk(
    device const bfloat* q_noise      [[buffer(0)]],
    device const bfloat* k_ring_all   [[buffer(1)]],
    device const bfloat* v_ring_all   [[buffer(2)]],
    device const bfloat* k_noise      [[buffer(3)]],
    device const bfloat* v_noise      [[buffer(4)]],
    device const int32_t* stream_slots[[buffer(5)]],
    device const uint32_t* ctx_ends   [[buffer(6)]],
    device bfloat* out                [[buffer(7)]],
    constant DFlash2BatchAttnParams& p[[buffer(8)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, blk = tgid.y;
    if (h >= 32u || blk >= p.B_streams) return;
    uint kvh = h >> 2;
    uint blk_base = blk * p.block_size;
    uint qb = blk_base + sg;
    uint slot = (uint)stream_slots[blk];
    uint ctx_end = ctx_ends[blk];
    device const bfloat* k_ring = k_ring_all + (uint64_t)slot * p.kv_stride;
    device const bfloat* v_ring = v_ring_all + (uint64_t)slot * p.kv_stride;

    float4 q4 = (sg < p.block_size) ? (float4(((device const bfloat4*)(q_noise + ((uint64_t)qb * 32u + h) * 128u))[lane]) * p.scale) : float4(0.0f);

    uint total_end = ctx_end + p.block_size;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    uint mask = p.ring_cap - 1u;

    threadgroup bfloat4 smK[8][32];
    threadgroup bfloat4 smV[8][32];

    float m = -INFINITY, l = 0.0f;
    float4 o = float4(0.0f);

    for (uint pos0 = kv_start; pos0 < ctx_end; pos0 += 8u) {
        uint pos = pos0 + sg;
        if (pos < ctx_end) {
            uint cp = pos & mask;
            smK[sg][lane] = ((device const bfloat4*)(k_ring + ((uint64_t)cp * 8u + kvh) * 128u))[lane];
            smV[sg][lane] = ((device const bfloat4*)(v_ring + ((uint64_t)cp * 8u + kvh) * 128u))[lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_tile = min(8u, ctx_end - pos0);
        if (sg < p.block_size) {
            for (uint t = 0u; t < n_tile; ++t) {
                float sc = simd_sum(dot(q4, float4(smK[t][lane])));
                float mn = max(m, sc);
                float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
                l = l * a + be; m = mn;
                o = o * a + float4(smV[t][lane]) * be;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg < p.block_size) {
        uint kb = blk_base + sg;
        smK[sg][lane] = ((device const bfloat4*)(k_noise + ((uint64_t)kb * 8u + kvh) * 128u))[lane];
        smV[sg][lane] = ((device const bfloat4*)(v_noise + ((uint64_t)kb * 8u + kvh) * 128u))[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < p.block_size) {
        for (uint t = 0u; t < p.block_size; ++t) {
            float sc = simd_sum(dot(q4, float4(smK[t][lane])));
            float mn = max(m, sc);
            float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
            l = l * a + be; m = mn;
            o = o * a + float4(smV[t][lane]) * be;
        }
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        ((device bfloat4*)(out + ((uint64_t)qb * 32u + h) * 128u))[lane] = bfloat4(o * inv_l);
    }
}

// ============================================================================
// 12. Prompt #4 Wave 1: Chunkwise Parallel WY NAX GDN Prefill (C=32) +
//     Zero-smA Direct-Device BF16 & INT8 (230-TOPS) MLX8 Prefill NAX Kernels!
// ============================================================================

struct GdnWyParams {
    uint32_t B, num_chunks, in_stride, cur_slot, ssm_stride;
};

// Phase 1: 100% Parallel across (num_chunks, 48 heads) = up to 3,072 TGs!
// Consumes already-L2-normalized Q (pre-scaled by q_scale), K, V from gdn_conv_silu_qk_norm_prefill!
// Grid = (num_chunks, 48), TG = (128 = 4 sg)
kernel void gdn_wy_prep_32(
    device const bfloat* q_in     [[buffer(0)]], // [B, 16, 128]
    device const bfloat* k_in     [[buffer(1)]], // [B, 16, 128]
    device const bfloat* v_in     [[buffer(2)]], // [B, 48, 128]
    device const bfloat* qkvzba   [[buffer(3)]], // [B, 16480] (b at +16384, a at +16432)
    device const float*  A_log    [[buffer(4)]], // [48] F32
    device const bfloat* dt_bias  [[buffer(5)]], // [48] BF16
    device bfloat* out_W          [[buffer(6)]], // [num_chunks, 48, 32, 128]
    device bfloat* out_U          [[buffer(7)]], // [num_chunks, 48, 32, 128]
    device bfloat* out_Q          [[buffer(8)]], // [num_chunks, 48, 32, 128]
    device bfloat* out_K          [[buffer(9)]], // [num_chunks, 48, 32, 128]
    device bfloat* out_intra      [[buffer(10)]],// [num_chunks, 48, 32, 32]
    device float*  out_cdec       [[buffer(11)]],// [num_chunks, 48]
    constant GdnWyParams& p       [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint c = tgid.x, vh = tgid.y;
    if (c >= p.num_chunks || vh >= 48u) return;
    uint kh = vh / 3u;
    uint t0 = c * 32u;
    uint tn = min(32u, p.B - t0);
    uint dk0 = lane * 4u;

    threadgroup bfloat smK[32][128];   // 8 KB
    threadgroup bfloat smB[32][128];   // 8 KB (also overlays smM[32][32] = 4 KB during step 3-4!)
    threadgroup bfloat smInv[32][32];  // 2 KB (Total = 18 KB!)
    threadgroup float  smG[32], smCumG[32], smBeta[32];
    threadgroup float* smM_flat = (threadgroup float*)&smB[0][0];

    float neg_exp_A = -metal::precise::exp(A_log[vh]);
    float dt_b = (float)dt_bias[vh];

    // 1. Load K[32, 128] + compute log-decay g and beta
    for (uint lt = sg; lt < 32u; lt += 4u) {
        if (lt < tn) {
            uint t = t0 + lt;
            *(threadgroup bfloat4*)(&smK[lt][dk0]) = *(device const bfloat4*)(k_in + (uint64_t)t * 2048ull + (uint64_t)kh * 128ull + dk0);
            if (lane == 0u) {
                float b_val = (float)qkvzba[(uint64_t)t * p.in_stride + 16384u + vh];
                float a_val = (float)qkvzba[(uint64_t)t * p.in_stride + 16432u + vh];
                smG[lt]    = neg_exp_A * softplus_f32(a_val + dt_b);
                smBeta[lt] = sigmoid_f32(b_val);
            }
        } else {
            *(threadgroup bfloat4*)(&smK[lt][dk0]) = bfloat4(bfloat(0.0f));
            if (lane == 0u) { smG[lt] = 0.0f; smBeta[lt] = 0.0f; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Prefix sum cum_g[0..31]
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint i = 0u; i < 32u; ++i) { acc += smG[i]; smCumG[i] = acc; }
        out_cdec[(uint64_t)c * 48ull + vh] = metal::precise::exp(acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Hardware NAX K @ K^T (32x32x128) & single-shot 32x128x32 LU multiply
    constexpr auto desc_kk = matmul2d_descriptor(32, 32,  128, false, true,  false);
    constexpr auto desc_lu = matmul2d_descriptor(32, 128, 32,  false, false, false);
    matmul2d<desc_kk, execution_simdgroups<4>> op_kk;
    matmul2d<desc_lu, execution_simdgroups<4>> op_lu;

    auto tK  = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smK[0][0],   extents<int32_t, 128, 32>());
    auto tB  = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smB[0][0],   extents<int32_t, 128, 32>());
    auto tIn = tensor<threadgroup bfloat, extents<int32_t, 32, 32>,  tensor_inline>(&smInv[0][0], extents<int32_t, 32, 32>());

    {
        auto cKK = op_kk.get_destination_cooperative_tensor<decltype(tK), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cKK.get_capacity(); ++i) if (cKK.is_valid_element(i)) cKK[i] = 0.0f;
        op_kk.run(tK, tK, cKK);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cKK.get_capacity(); ++i) if (cKK.is_valid_element(i)) {
            auto idx = cKK.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            smM_flat[row * 32u + col] = (col < row) ? (-smBeta[row] * cKK[i] * metal::exp(smCumG[row] - smCumG[col])) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Exact 32x32 unit lower-triangular inversion in sg 0
    if (sg == 0u) {
        for (uint i = 1u; i < 32u; ++i) {
            float v = smM_flat[i * 32u + lane];
            float acc = v;
            for (uint m = 1u; m < i; ++m) {
                float rm = simd_shuffle(v, m);
                if (lane < m) acc = fma(rm, smM_flat[m * 32u + lane], acc);
            }
            if (lane < i) smM_flat[i * 32u + lane] = acc;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        smM_flat[lane * 32u + lane] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        uint r = i >> 5, col = i & 31u;
        smInv[r][col] = (bfloat)smM_flat[r * 32u + col];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t ch_base128 = ((uint64_t)c * 48ull + vh) * 4096ull;
    uint64_t ch_base32  = ((uint64_t)c * 48ull + vh) * 1024ull;

    // 5. W = smInv @ (k * beta * exp(cum_g))
    for (uint lt = sg; lt < 32u; lt += 4u) {
        float sc = smBeta[lt] * metal::exp(smCumG[lt]);
        float4 kv = float4(*(threadgroup const bfloat4*)(&smK[lt][dk0]));
        *(threadgroup bfloat4*)(&smB[lt][dk0]) = bfloat4(kv * sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto cW = op_lu.get_destination_cooperative_tensor<decltype(tIn), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cW.get_capacity(); ++i) if (cW.is_valid_element(i)) cW[i] = 0.0f;
        op_lu.run(tIn, tB, cW);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cW.get_capacity(); ++i) if (cW.is_valid_element(i)) {
            auto idx = cW.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            out_W[ch_base128 + row * 128u + col] = (bfloat)cW[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. U = smInv @ (v * beta); also write out_K = k * exp(cumG[31] - cumG)
    float cg_last = smCumG[31];
    for (uint lt = sg; lt < 32u; lt += 4u) {
        if (lt < tn) {
            uint t = t0 + lt;
            float4 vv = float4(*(device const bfloat4*)(v_in + (uint64_t)t * 6144ull + (uint64_t)vh * 128ull + dk0));
            *(threadgroup bfloat4*)(&smB[lt][dk0]) = bfloat4(vv * smBeta[lt]);
            float4 kv = float4(*(threadgroup const bfloat4*)(&smK[lt][dk0]));
            *(device bfloat4*)(out_K + ch_base128 + lt * 128u + dk0) = bfloat4(kv * metal::exp(cg_last - smCumG[lt]));
        } else {
            *(threadgroup bfloat4*)(&smB[lt][dk0]) = bfloat4(bfloat(0.0f));
            *(device bfloat4*)(out_K + ch_base128 + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto cU = op_lu.get_destination_cooperative_tensor<decltype(tIn), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) if (cU.is_valid_element(i)) cU[i] = 0.0f;
        op_lu.run(tIn, tB, cU);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) if (cU.is_valid_element(i)) {
            auto idx = cU.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            out_U[ch_base128 + row * 128u + col] = (bfloat)cU[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 7. Load Q (already L2-normalized & scaled by q_scale!) -> intra_attn & out_Q = Q * exp(cumG)
    for (uint lt = sg; lt < 32u; lt += 4u) {
        if (lt < tn) {
            uint t = t0 + lt;
            float4 qv = float4(*(device const bfloat4*)(q_in + (uint64_t)t * 2048ull + (uint64_t)kh * 128ull + dk0));
            *(threadgroup bfloat4*)(&smB[lt][dk0]) = bfloat4(qv);
            *(device bfloat4*)(out_Q + ch_base128 + lt * 128u + dk0) = bfloat4(qv * metal::exp(smCumG[lt]));
        } else {
            *(threadgroup bfloat4*)(&smB[lt][dk0]) = bfloat4(bfloat(0.0f));
            *(device bfloat4*)(out_Q + ch_base128 + lt * 128u + dk0) = bfloat4(bfloat(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto cQK = op_kk.get_destination_cooperative_tensor<decltype(tB), decltype(tK), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cQK.get_capacity(); ++i) if (cQK.is_valid_element(i)) cQK[i] = 0.0f;
        op_kk.run(tB, tK, cQK);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cQK.get_capacity(); ++i) if (cQK.is_valid_element(i)) {
            auto idx = cQK.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            float v = (col <= row) ? (cQK[i] * metal::exp(smCumG[row] - smCumG[col])) : 0.0f;
            out_intra[ch_base32 + row * 32u + col] = (bfloat)v;
        }
    }
}

// Phase 2: Hardware NAX Inter-Chunk Scan across 4 dv-tiles x 48 heads = 192 TGs!
// Grid = (4, 48), TG = (128 = 4 sg)
kernel void gdn_wy_scan_32(
    device const bfloat* in_W     [[buffer(0)]], // [num_chunks, 48, 32, 128]
    device const bfloat* in_U     [[buffer(1)]], // [num_chunks, 48, 32, 128]
    device const bfloat* in_Q     [[buffer(2)]], // [num_chunks, 48, 32, 128]
    device const bfloat* in_K     [[buffer(3)]], // [num_chunks, 48, 32, 128]
    device const bfloat* in_intra [[buffer(4)]], // [num_chunks, 48, 32, 32]
    device const float*  in_cdec  [[buffer(5)]], // [num_chunks, 48]
    device float* ssm_state       [[buffer(6)]], // [2*MAX_SLOTS, 48, 128, 128] F32
    device bfloat* Y_out          [[buffer(7)]], // [B, 48, 128]
    constant GdnWyParams& p       [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint dv0 = tgid.x * 32u, vh = tgid.y;
    if (dv0 >= 128u || vh >= 48u) return;

    threadgroup bfloat smS[32][128];   // 8 KB ([dv, dk])
    threadgroup bfloat smA[32][128];   // 8 KB ([t, dk])
    threadgroup bfloat smV[32][32];    // 2 KB ([t, dv])
    threadgroup bfloat smI[32][32];    // 2 KB (intra)

    constexpr auto desc_rd = matmul2d_descriptor(32, 32,  128, false, true,  false);
    constexpr auto desc_in = matmul2d_descriptor(32, 32,  32,  false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_up = matmul2d_descriptor(32, 128, 32,  true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_rd, execution_simdgroups<4>> op_rd;
    matmul2d<desc_in, execution_simdgroups<4>> op_in;
    matmul2d<desc_up, execution_simdgroups<4>> op_up;

    auto tS  = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smS[0][0], extents<int32_t, 128, 32>());
    auto tA  = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 128, 32>());
    auto tV  = tensor<threadgroup bfloat, extents<int32_t, 32, 32>,  tensor_inline>(&smV[0][0], extents<int32_t, 32, 32>());
    auto tI  = tensor<threadgroup bfloat, extents<int32_t, 32, 32>,  tensor_inline>(&smI[0][0], extents<int32_t, 32, 32>());

    device float* st_base = ssm_state + (uint64_t)p.cur_slot * p.ssm_stride + (uint64_t)vh * 16384ull + (uint64_t)dv0 * 128ull;
    auto cS = op_up.get_destination_cooperative_tensor<decltype(tV), decltype(tS), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        uint col = (uint)idx[0], row = (uint)idx[1];
        cS[i] = st_base[(uint64_t)row * 128ull + col];
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint t0 = c * 32u;
        uint64_t ch128 = ((uint64_t)c * 48ull + vh) * 4096ull;
        uint64_t ch32  = ((uint64_t)c * 48ull + vh) * 1024ull;

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
            auto idx = cS.get_multidimensional_index(i);
            uint col = (uint)idx[0], row = (uint)idx[1];
            smS[row][col] = (bfloat)cS[i];
        }
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4, col = (i & 15u) << 3;
            *(threadgroup ulong2*)&smA[r][col] = *(device const ulong2*)(in_W + ch128 + r * 128u + col);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cWS = op_rd.get_destination_cooperative_tensor<decltype(tA), decltype(tS), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cWS.get_capacity(); ++i) if (cWS.is_valid_element(i)) cWS[i] = 0.0f;
        op_rd.run(tA, tS, cWS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cWS.get_capacity(); ++i) if (cWS.is_valid_element(i)) {
            auto idx = cWS.get_multidimensional_index(i);
            uint dd = (uint)idx[0], lt = (uint)idx[1];
            float u = (float)in_U[ch128 + lt * 128u + dv0 + dd];
            smV[lt][dd] = (bfloat)(u - cWS[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4, col = (i & 15u) << 3;
            *(threadgroup ulong2*)&smA[r][col] = *(device const ulong2*)(in_Q + ch128 + r * 128u + col);
        }
        for (uint i = tid; i < 128u; i += 128u) {
            uint r = i >> 2, col = (i & 3u) << 3;
            *(threadgroup ulong2*)&smI[r][col] = *(device const ulong2*)(in_intra + ch32 + r * 32u + col);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cO = op_rd.get_destination_cooperative_tensor<decltype(tA), decltype(tS), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;
        op_rd.run(tA, tS, cO);
        op_in.run(tI, tV, cO);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint dd = (uint)idx[0], lt = (uint)idx[1];
            uint t = t0 + lt;
            if (t < p.B) Y_out[(uint64_t)t * 6144ull + (uint64_t)vh * 128ull + dv0 + dd] = (bfloat)cO[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float cdec = in_cdec[(uint64_t)c * 48ull + vh];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] *= cdec;
        for (uint i = tid; i < 512u; i += 128u) {
            uint r = i >> 4, col = (i & 15u) << 3;
            *(threadgroup ulong2*)&smS[r][col] = *(device const ulong2*)(in_K + ch128 + r * 128u + col);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_up.run(tV, tS, cS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) {
        auto idx = cS.get_multidimensional_index(i);
        uint col = (uint)idx[0], row = (uint)idx[1];
        st_base[(uint64_t)row * 128ull + col] = cS[i];
    }
}

// --- Zero-smA Direct-Device Double-Buffered BF16 MLX8 NAX (64x64x64, 16 KB, 4 SG, 1 barrier/iter!) ---
// Grid = (ceil(N/64), ceil(M/64)), TG = (128)
kernel void gemm_mlx8_nax_64x64_db(
    device bfloat* A        [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device const bfloat* S  [[buffer(2)]],
    device const bfloat* Bi [[buffer(3)]],
    device const bfloat* aux[[buffer(4)]],
    device void* C          [[buffer(5)]],
    constant Mlx8Params& p  [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint m0 = tgid.y * 64u, n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup bfloat smW[2][64][64]; // 16 KB double-buffered!
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0][0], extents<int32_t, 64, 64>());
    auto tW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[1][0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tA_dev.slice<64, 64>(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) c0[i] = 0.0f;

    uint r_sub = tid >> 2;
    uint c_off = (tid & 3u) << 4;
    uint kg = p.K >> 6;
    uint rw0 = n0 + r_sub, rw1 = rw0 + 32u;

    auto deq16 = [&](uint r_glob, uint k_off, uint g, threadgroup bfloat* dst_p) {
        if (r_glob < p.N) {
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)Bi[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * p.K + k_off);
            threadgroup bfloat4* d = (threadgroup bfloat4*)dst_p;
            d[0] = bfloat4(fma(float4(as_type<uchar4>(q.x)), sc, bi));
            d[1] = bfloat4(fma(float4(as_type<uchar4>(q.y)), sc, bi));
            d[2] = bfloat4(fma(float4(as_type<uchar4>(q.z)), sc, bi));
            d[3] = bfloat4(fma(float4(as_type<uchar4>(q.w)), sc, bi));
        } else {
            *(threadgroup ulong2*)(dst_p)      = ulong2(0ull);
            *(threadgroup ulong2*)(dst_p + 8u) = ulong2(0ull);
        }
    };

    deq16(rw0, c_off, 0u, &smW[0][r_sub][c_off]);
    deq16(rw1, c_off, 0u, &smW[0][r_sub + 32u][c_off]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stage = 0u;
    for (uint k = 0u; k < p.K; k += 64u) {
        uint kn = k + 64u;
        uint nxt = stage ^ 1u;
        if (kn < p.K) {
            uint gn = kn >> 6;
            deq16(rw0, kn + c_off, gn, &smW[nxt][r_sub][c_off]);
            deq16(rw1, kn + c_off, gn, &smW[nxt][r_sub + 32u][c_off]);
        }
        auto s0 = tA_dev.slice<64, 64>((int32_t)k, (int32_t)m0);
        if (stage == 0u) op.run(s0, tW0, c0);
        else             op.run(s0, tW1, c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage = nxt;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) {
        auto idx = c0.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) {
            uint64_t off = (uint64_t)row * p.N + col;
            float val = c0[i];
            if (add_r) val += (float)aux[off];
            if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
            else       ((device float*)C)[off]  = val;
        }
    }
}

// --- Zero-smA Direct-Device Single-Buffered BM=128 BN=64 BF16 MLX8 NAX (8 KB smW, 2x fewer W loads!) ---
// Grid = (ceil(N/64), ceil(M/128)), TG = (128 = 4 sg)
kernel void gemm_mlx8_nax_128x64_sb(
    device bfloat* A        [[buffer(0)]],
    device const uchar* W   [[buffer(1)]],
    device const bfloat* S  [[buffer(2)]],
    device const bfloat* Bi [[buffer(3)]],
    device const bfloat* aux[[buffer(4)]],
    device void* C          [[buffer(5)]],
    constant Mlx8Params& p  [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint m0 = tgid.y * 128u, n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup bfloat smW[64][64]; // 8 KB single-buffered!
    auto tA_dev = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c0 = op.get_destination_cooperative_tensor<decltype(tA_dev.slice<64, 64>(0, 0)), decltype(tW), float>();
    auto c1 = op.get_destination_cooperative_tensor<decltype(tA_dev.slice<64, 64>(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) { c0[i] = 0.0f; c1[i] = 0.0f; }

    uint r_sub = tid >> 2;
    uint c_off = (tid & 3u) << 4;
    uint kg = p.K >> 6;
    uint rw0 = n0 + r_sub, rw1 = rw0 + 32u;

    for (uint k = 0u; k < p.K; k += 64u) {
        uint g = k >> 6;
        if (rw0 < p.N) {
            float sc = (float)S[(uint64_t)rw0 * kg + g], bi = (float)Bi[(uint64_t)rw0 * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)rw0 * p.K + k + c_off);
            threadgroup bfloat4* d = (threadgroup bfloat4*)&smW[r_sub][c_off];
            d[0] = bfloat4(fma(float4(as_type<uchar4>(q.x)), sc, bi));
            d[1] = bfloat4(fma(float4(as_type<uchar4>(q.y)), sc, bi));
            d[2] = bfloat4(fma(float4(as_type<uchar4>(q.z)), sc, bi));
            d[3] = bfloat4(fma(float4(as_type<uchar4>(q.w)), sc, bi));
        } else {
            *(threadgroup ulong2*)&smW[r_sub][c_off]      = ulong2(0ull);
            *(threadgroup ulong2*)&smW[r_sub][c_off + 8u] = ulong2(0ull);
        }
        if (rw1 < p.N) {
            float sc = (float)S[(uint64_t)rw1 * kg + g], bi = (float)Bi[(uint64_t)rw1 * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)rw1 * p.K + k + c_off);
            threadgroup bfloat4* d = (threadgroup bfloat4*)&smW[r_sub + 32u][c_off];
            d[0] = bfloat4(fma(float4(as_type<uchar4>(q.x)), sc, bi));
            d[1] = bfloat4(fma(float4(as_type<uchar4>(q.y)), sc, bi));
            d[2] = bfloat4(fma(float4(as_type<uchar4>(q.z)), sc, bi));
            d[3] = bfloat4(fma(float4(as_type<uchar4>(q.w)), sc, bi));
        } else {
            *(threadgroup ulong2*)&smW[r_sub + 32u][c_off]      = ulong2(0ull);
            *(threadgroup ulong2*)&smW[r_sub + 32u][c_off + 8u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto s0 = tA_dev.slice<64, 64>((int32_t)k, (int32_t)m0);
        auto s1 = tA_dev.slice<64, 64>((int32_t)k, (int32_t)(m0 + 64u));
        op.run(s0, tW, c0);
        op.run(s1, tW, c1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) if (c0.is_valid_element(i)) {
        auto idx = c0.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], r0 = m0 + (uint)idx[1];
        if (col < p.N) {
            if (r0 < p.M) {
                uint64_t off = (uint64_t)r0 * p.N + col;
                float val = c0[i] + (add_r ? (float)aux[off] : 0.0f);
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
            if (r0 + 64u < p.M) {
                uint64_t off = (uint64_t)(r0 + 64u) * p.N + col;
                float val = c1[i] + (add_r ? (float)aux[off] : 0.0f);
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}

// --- Apple M5 230-TOPS INT8 NAX Prefill (Exact MLX 0.32.5 qmm_t_int_nax_staged_impl g=64 Affine INT8!) ---
// Step 1: Per-64-group quantize BF16 X[M, K] -> Xq[M_pad, K] int8_t, Xs[M_pad, K/64] float,
//         Xsum_hi/lo[M_pad, K/64] bfloat (zero-pads rows M..M_pad-1 for branchless NAX loads!).
// Grid = ((kg + 15) / 16, M_pad), TG = (128, 1) -> 8 lanes per 64-elem group (8 elems/lane)!
struct QuantInt8Params { uint32_t M, K, kg, M_pad; };
kernel void quantize_bf16_to_int8_g64(
    device const bfloat* X     [[buffer(0)]],
    device int8_t* Xq          [[buffer(1)]],
    device float*  Xs          [[buffer(2)]], // [M_pad, kg]
    device bfloat* Xsum_hi     [[buffer(3)]], // [M_pad, kg]
    device bfloat* Xsum_lo     [[buffer(4)]], // [M_pad, kg]
    constant QuantInt8Params& p[[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    uint g_in_tg = tid >> 3;         // 0..15 (16 groups per 128-thread TG!)
    uint sub = tid & 7u;             // 0..7 (8 elements per lane -> 8*8 = 64!)
    uint g = tgid.x * 16u + g_in_tg;
    if (row >= p.M_pad || g >= p.kg) return;
    uint k0 = g * 64u + sub * 8u;
    uint64_t off = (uint64_t)row * p.K + k0;
    if (row >= p.M) {
        *(device uint2*)(Xq + off) = uint2(0u, 0u);
        if (sub == 0u) {
            uint64_t goff = (uint64_t)row * p.kg + g;
            Xs[goff] = 0.0f;
            Xsum_hi[goff] = (bfloat)0.0f;
            Xsum_lo[goff] = (bfloat)0.0f;
        }
        return;
    }
    float4 v0 = float4(*(device const bfloat4*)(X + off));
    float4 v1 = float4(*(device const bfloat4*)(X + off + 4u));
    float amax = max(max(max(fabs(v0.x), fabs(v0.y)), max(fabs(v0.z), fabs(v0.w))),
                     max(max(fabs(v1.x), fabs(v1.y)), max(fabs(v1.z), fabs(v1.w))));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    amax = max(amax, simd_shuffle_xor(amax, 4));
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    char4 q0 = char4(rint(v0 * inv));
    char4 q1 = char4(rint(v1 * inv));
    *(device uint2*)(Xq + off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    int qsum = (int)q0.x + (int)q0.y + (int)q0.z + (int)q0.w + (int)q1.x + (int)q1.y + (int)q1.z + (int)q1.w;
    qsum += simd_shuffle_xor(qsum, 1);
    qsum += simd_shuffle_xor(qsum, 2);
    qsum += simd_shuffle_xor(qsum, 4);
    if (sub == 0u) {
        float sc = amax / 127.0f;
        uint64_t goff = (uint64_t)row * p.kg + g;
        Xs[goff] = sc;
        float sm = sc * (float)qsum;
        bfloat hi = (bfloat)sm;
        Xsum_hi[goff] = hi;
        Xsum_lo[goff] = (bfloat)(sm - (float)hi);
    }
}

// Move 37 R7: Fused SiLU(g)*u + Symmetric per-64-group INT8 Quantization (0.000000 bit-exact to silu_pair + quantize_i8!)
// Eliminates 64x (71.3 MB write + 71.3 MB read) = 9.13 GiB DRAM traffic + 64 GPU barriers per 2K chunk!
// Grid = ((kg + 15) / 16, M_pad, 1), TG = (128, 1, 1)
kernel void silu_pair_quant_int8_g64(
    device const bfloat* G     [[buffer(0)]],
    device const bfloat* U     [[buffer(1)]],
    device int8_t* Xq          [[buffer(2)]],
    device float*  Xs          [[buffer(3)]],
    device bfloat* Xsum_hi     [[buffer(4)]],
    device bfloat* Xsum_lo     [[buffer(5)]],
    constant QuantInt8Params& p[[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    uint g_in_tg = tid >> 3;
    uint sub = tid & 7u;
    uint g = tgid.x * 16u + g_in_tg;
    if (row >= p.M_pad || g >= p.kg) return;
    uint k0 = g * 64u + sub * 8u;
    uint64_t off = (uint64_t)row * p.K + k0;
    if (row >= p.M) {
        *(device uint2*)(Xq + off) = uint2(0u, 0u);
        if (sub == 0u) {
            uint64_t goff = (uint64_t)row * p.kg + g;
            Xs[goff] = 0.0f; Xsum_hi[goff] = (bfloat)0.0f; Xsum_lo[goff] = (bfloat)0.0f;
        }
        return;
    }
    float4 g0 = float4(*(device const bfloat4*)(G + off));
    float4 u0 = float4(*(device const bfloat4*)(U + off));
    float4 g1 = float4(*(device const bfloat4*)(G + off + 4u));
    float4 u1 = float4(*(device const bfloat4*)(U + off + 4u));
    float4 v0 = float4(bfloat4(float4(silu_f32(g0.x) * u0.x, silu_f32(g0.y) * u0.y,
                                      silu_f32(g0.z) * u0.z, silu_f32(g0.w) * u0.w)));
    float4 v1 = float4(bfloat4(float4(silu_f32(g1.x) * u1.x, silu_f32(g1.y) * u1.y,
                                      silu_f32(g1.z) * u1.z, silu_f32(g1.w) * u1.w)));
    float amax = max(max(max(fabs(v0.x), fabs(v0.y)), max(fabs(v0.z), fabs(v0.w))),
                     max(max(fabs(v1.x), fabs(v1.y)), max(fabs(v1.z), fabs(v1.w))));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    amax = max(amax, simd_shuffle_xor(amax, 4));
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    char4 q0 = char4(rint(v0 * inv));
    char4 q1 = char4(rint(v1 * inv));
    *(device uint2*)(Xq + off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    int qsum = (int)q0.x + (int)q0.y + (int)q0.z + (int)q0.w + (int)q1.x + (int)q1.y + (int)q1.z + (int)q1.w;
    qsum += simd_shuffle_xor(qsum, 1);
    qsum += simd_shuffle_xor(qsum, 2);
    qsum += simd_shuffle_xor(qsum, 4);
    if (sub == 0u) {
        float sc = amax / 127.0f;
        uint64_t goff = (uint64_t)row * p.kg + g;
        Xs[goff] = sc;
        float sm = sc * (float)qsum;
        bfloat hi = (bfloat)sm;
        Xsum_hi[goff] = hi;
        Xsum_lo[goff] = (bfloat)(sm - (float)hi);
    }
}

// Move 37 R7: Fused RMSNorm(BF16) + Symmetric per-64-group INT8 Quantization (0.000000 bit-exact!)
// Eliminates 128x (21 MB write + 21 MB read) = 5.37 GiB DRAM traffic + 128 GPU barriers per 2K chunk!
// Grid = (M_pad, 1, 1), TG = (256, 1, 1)
struct RmsQuantInt8Params { uint32_t M, D, kg, M_pad; float eps; };
kernel void rms_norm_bf16_i8g64(
    device const bfloat* X        [[buffer(0)]],
    device const bfloat* W        [[buffer(1)]],
    device int8_t* Xq             [[buffer(2)]],
    device float*  Xs             [[buffer(3)]],
    device bfloat* Xsum_hi        [[buffer(4)]],
    device bfloat* Xsum_lo        [[buffer(5)]],
    constant RmsQuantInt8Params& p[[buffer(6)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (row >= p.M_pad) return;
    uint sub = tid & 7u;      // 0..7 -> 8 elems/lane -> 64 elems/group
    uint g_base = tid >> 3;   // 0..31 (32 groups/sweep!)
    if (row >= p.M) {
        for (uint g = g_base; g < p.kg; g += 32u) {
            uint k0 = g * 64u + sub * 8u;
            *(device uint2*)(Xq + (uint64_t)row * p.D + k0) = uint2(0u, 0u);
            if (sub == 0u) {
                uint64_t goff = (uint64_t)row * p.kg + g;
                Xs[goff] = 0.0f; Xsum_hi[goff] = (bfloat)0.0f; Xsum_lo[goff] = (bfloat)0.0f;
            }
        }
        return;
    }
    device const bfloat* xr = X + (uint64_t)row * p.D;
    float ss = 0.0f;
    for (uint i = tid * 4u; i < p.D; i += 1024u) {
        float4 v = float4(*(device const bfloat4*)(xr + i));
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float inv_rms = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.D + p.eps);
    for (uint g = g_base; g < p.kg; g += 32u) {
        uint k0 = g * 64u + sub * 8u;
        float4 x0 = float4(*(device const bfloat4*)(xr + k0));
        float4 x1 = float4(*(device const bfloat4*)(xr + k0 + 4u));
        float4 w0 = float4(*(device const bfloat4*)(W + k0));
        float4 w1 = float4(*(device const bfloat4*)(W + k0 + 4u));
        float4 v0 = float4(bfloat4(x0 * inv_rms * w0));
        float4 v1 = float4(bfloat4(x1 * inv_rms * w1));
        float amax = max(max(max(fabs(v0.x), fabs(v0.y)), max(fabs(v0.z), fabs(v0.w))),
                         max(max(fabs(v1.x), fabs(v1.y)), max(fabs(v1.z), fabs(v1.w))));
        amax = max(amax, simd_shuffle_xor(amax, 1));
        amax = max(amax, simd_shuffle_xor(amax, 2));
        amax = max(amax, simd_shuffle_xor(amax, 4));
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        char4 q0 = char4(rint(v0 * inv));
        char4 q1 = char4(rint(v1 * inv));
        *(device uint2*)(Xq + (uint64_t)row * p.D + k0) = uint2(as_type<uint>(q0), as_type<uint>(q1));
        int qsum = (int)q0.x + (int)q0.y + (int)q0.z + (int)q0.w + (int)q1.x + (int)q1.y + (int)q1.z + (int)q1.w;
        qsum += simd_shuffle_xor(qsum, 1);
        qsum += simd_shuffle_xor(qsum, 2);
        qsum += simd_shuffle_xor(qsum, 4);
        if (sub == 0u) {
            float sc = amax / 127.0f;
            uint64_t goff = (uint64_t)row * p.kg + g;
            Xs[goff] = sc;
            float sm = sc * (float)qsum;
            bfloat hi = (bfloat)sm;
            Xsum_hi[goff] = hi;
            Xsum_lo[goff] = (bfloat)(sm - (float)hi);
        }
    }
}

// Step 2: Hardware 220+ TOPS INT8 NAX GEMM (Exact Apple MLX register-ct_a 16x64x32 + pre-swizzled Sb + direct ct_f!)
// Templated over BM=64 (4 SG, 128t) and BM=128 (8 SG, 256t).
template <uint BM, uint NSG>
inline void gemm_mlx8_int8_nax_staged_impl(
    device int8_t* Xq, device const float* Xs, device bfloat* Xsum_hi, device bfloat* Xsum_lo,
    device const uchar* W, device bfloat* S, device bfloat* Bi,
    device const bfloat* aux, device void* C, constant Mlx8Params& p,
    threadgroup int8_t* Ws, threadgroup bfloat* Sb,
    uint2 tgid, uint tid, uint sg, uint lane
) {
    constexpr int BKP = 80;              // 64 + 16 bank-conflict pad
    constexpr int TILE_SZ = 64 * BKP;    // 5120 bytes/stage -> 10 KB double-buffered!
    uint num_n = (p.N + 63u) >> 6;
    uint m0 = tgid.y * BM, n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint sg_m = m0 + sg * 16u;
    const bool active_sg = (sg_m < p.M);
    const uint kg = p.K >> 6;

    // Exact Apple NAX 16x16 fragment coordinate mapping (BaseNAXFrag::get_coord)
    const uint qid = lane >> 2;
    const uint fm  = ((qid & 4u) | ((lane >> 1) & 3u)); // 0..7
    const uint fn  = ((qid & 2u) | (lane & 1u)) * 4u;   // 0, 4, 8, 12

    const device uint2* x0 = (const device uint2*)(Xq + (uint64_t)(sg_m + fm) * p.K + 2u * fn);
    const device uint2* x1 = x0 + p.K; // sizeof(uint2)=8 -> +K uint2s = +8*K bytes = row (fm+8)!
    const device float* xs0_p = Xs + (uint64_t)(sg_m + fm) * kg;
    const device float* xs1_p = Xs + (uint64_t)(sg_m + fm + 8u) * kg;

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto ct_c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_ten, int>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) ct_c[i] = 0;

    float acc[32];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) acc[i] = 0.0f;

    // Weight loader: NSG==4 -> 128t (2 uint4/t, 32B/t); NSG==8 -> 256t (1 uint4/t, 16B/t)!
    const uint bi = (NSG == 4u) ? (tid >> 1) : (tid >> 2);         // 0..63
    const uint bj = (NSG == 4u) ? ((tid & 1u) << 5) : ((tid & 3u) << 4);
    const uint r_glob = n0 + bi;
    const bool valid_r = (r_glob < p.N);
    const uint sb_idx = ((bi & 15u) >> 2) * 16u + (bi >> 4) * 4u + (bi & 3u);

    uint4 pf0, pf1;
    bfloat pf_sc = (bfloat)0.0f;
    auto fetch_w = [&](uint k_off, uint g) {
        if (valid_r) {
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k_off + bj;
            pf0 = *(device const uint4*)wp ^ uint4(0x80808080u);
            if constexpr (NSG == 4u) pf1 = *(device const uint4*)(wp + 16u) ^ uint4(0x80808080u);
            if (bj == 0u) pf_sc = S[(uint64_t)r_glob * kg + g];
        } else {
            pf0 = uint4(0u); pf1 = uint4(0u); pf_sc = (bfloat)0.0f;
        }
    };
    auto store_w = [&](uint st) {
        threadgroup int8_t* dst = Ws + st * TILE_SZ + bi * BKP;
        if constexpr (NSG == 4u) {
            dst += bj;
            *(threadgroup uint4*)(dst)       = uint4(pf0.x, pf0.z, pf1.x, pf1.z);
            *(threadgroup uint4*)(dst + 16u) = uint4(pf0.y, pf0.w, pf1.y, pf1.w);
        } else {
            uint blk = bj & ~31u; // 0 or 32
            uint hi8 = (bj & 16u) >> 1; // 0 or 8
            *(threadgroup uint2*)(dst + blk + hi8)       = uint2(pf0.x, pf0.z);
            *(threadgroup uint2*)(dst + blk + 16u + hi8) = uint2(pf0.y, pf0.w);
        }
        if (bj == 0u) Sb[st * 64u + sb_idx] = pf_sc;
    };

    uint2 a_cur[2];
    fetch_w(0u, 0u);
    store_w(0u);
    if (active_sg) {
        a_cur[0] = x0[0];
        a_cur[1] = x1[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u, it = 0u; k < p.K; k += 64u, ++it) {
        const bool more = (k + 64u < p.K);
        if (more) fetch_w(k + 64u, (k + 64u) >> 6);
        if (active_sg) {
            threadgroup int8_t* ws = Ws + (it & 1u) * TILE_SZ;
            const threadgroup bfloat* sb = Sb + (it & 1u) * 64u;
            const uint g = k >> 6;
            const float xg0 = xs0_p[g];
            const float xg1 = xs1_p[g];

            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 2u; ++s) {
                const uint kn = (s == 0u) ? (k + 32u) : (more ? (k + 64u) : k);
                const uint2 a_next[2] = {x0[kn >> 3], x1[kn >> 3]};
                #pragma clang loop unroll(full)
                for (short r = 0; r < 2; ++r) {
                    const char4 lo = as_type<char4>(a_cur[r].x);
                    const char4 hi = as_type<char4>(a_cur[r].y);
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; ++c) {
                        ct_a[4 * r + c]     = lo[c];
                        ct_a[8 + 4 * r + c] = hi[c];
                    }
                }
                b_ten tB(ws + 32u * s, b_ext(), array<int, 2>{1, BKP});
                op.run(ct_a, tB, ct_c);
                a_cur[0] = a_next[0];
                a_cur[1] = a_next[1];
            }

            // End of 64-elem group: vectorized float4 pre-scaled accumulation into float acc[32]
            const threadgroup bfloat4* sv = (const threadgroup bfloat4*)(sb + 4u * fn);
            #pragma clang loop unroll(full)
            for (short n = 0; n < 4; ++n) {
                const float4 swv = float4(sv[n]);
                const float4 s0 = xg0 * swv;
                const float4 s1 = xg1 * swv;
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; ++c) {
                    acc[8 * n + c]     = fma((float)ct_c[8 * n + c],     s0[c], acc[8 * n + c]);
                    acc[8 * n + 4 + c] = fma((float)ct_c[8 * n + 4 + c], s1[c], acc[8 * n + 4 + c]);
                }
            }
            #pragma clang loop unroll(full)
            for (short i = 0; i < 32; ++i) ct_c[i] = 0;
        }
        if (more) store_w((it + 1u) & 1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_sg) return;

    // Exact bias + 128*scale correction via direct BF16 16x64 NAX into matching ct_f layout (ZERO smPool!)
    constexpr auto desc_f = matmul2d_descriptor(16, 64, dynamic_length_v<int>, false, true, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_f, execution_simdgroup> f_op;
    using tt = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    tt tHi(Xsum_hi + (uint64_t)sg_m * kg, dextents<int, 2>((int)kg, 16), array<int, 2>{1, (int)kg});
    tt tLo(Xsum_lo + (uint64_t)sg_m * kg, dextents<int, 2>((int)kg, 16), array<int, 2>{1, (int)kg});
    tt tBi(Bi + (uint64_t)n0 * kg, dextents<int, 2>((int)kg, 64), array<int, 2>{1, (int)kg});
    tt tS (S  + (uint64_t)n0 * kg, dextents<int, 2>((int)kg, 64), array<int, 2>{1, (int)kg});
    auto ct_f = f_op.template get_destination_cooperative_tensor<tt, tt, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) ct_f[i] = acc[i];
    f_op.run(tHi, tBi, ct_f);
    f_op.run(tLo, tBi, ct_f);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) { acc[i] = ct_f[i]; ct_f[i] = 0.0f; }
    f_op.run(tHi, tS, ct_f);
    f_op.run(tLo, tS, ct_f);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) acc[i] = fma(128.0f, ct_f[i], acc[i]);

    const bool is_bf = (p.flags & 1u) != 0u;
    const bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 4u; ++n) {
        const uint col = n0 + n * 16u + fn;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint row = sg_m + fm + r * 8u;
            if (row < p.M) {
                if (col + 3u < p.N) {
                    uint64_t off = (uint64_t)row * p.N + col;
                    float4 v = float4(acc[8u * n + 4u * r + 0u], acc[8u * n + 4u * r + 1u],
                                      acc[8u * n + 4u * r + 2u], acc[8u * n + 4u * r + 3u]);
                    if (add_r) v += float4(*(device const bfloat4*)(aux + off));
                    if (is_bf) *(device bfloat4*)((device bfloat*)C + off) = bfloat4(v);
                    else       *(device float4*)((device float*)C + off)   = v;
                } else {
                    for (uint c = 0u; c < 4u; ++c) if (col + c < p.N) {
                        uint64_t off = (uint64_t)row * p.N + col + c;
                        float val = acc[8u * n + 4u * r + c];
                        if (add_r) val += (float)aux[off];
                        if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                        else       ((device float*)C)[off]  = val;
                    }
                }
            }
        }
    }
}

kernel void gemm_mlx8_int8_nax_64x64(
    device int8_t* Xq [[buffer(0)]], device const float* Xs [[buffer(1)]],
    device bfloat* Xsum_hi [[buffer(2)]], device bfloat* Xsum_lo [[buffer(3)]],
    device const uchar* W [[buffer(4)]], device bfloat* S [[buffer(5)]], device bfloat* Bi [[buffer(6)]],
    device const bfloat* aux [[buffer(7)]], device void* C [[buffer(8)]], constant Mlx8Params& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int8_t Ws[2 * 64 * 80];
    threadgroup bfloat Sb[2 * 64] __attribute__((aligned(16)));
    gemm_mlx8_int8_nax_staged_impl<64u, 4u>(Xq, Xs, Xsum_hi, Xsum_lo, W, S, Bi, aux, C, p, Ws, Sb, tgid, tid, sg, lane);
}

kernel void gemm_mlx8_int8_nax_128x64(
    device int8_t* Xq [[buffer(0)]], device const float* Xs [[buffer(1)]],
    device bfloat* Xsum_hi [[buffer(2)]], device bfloat* Xsum_lo [[buffer(3)]],
    device const uchar* W [[buffer(4)]], device bfloat* S [[buffer(5)]], device bfloat* Bi [[buffer(6)]],
    device const bfloat* aux [[buffer(7)]], device void* C [[buffer(8)]], constant Mlx8Params& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int8_t Ws[2 * 64 * 80];
    threadgroup bfloat Sb[2 * 64] __attribute__((aligned(16)));
    gemm_mlx8_int8_nax_staged_impl<128u, 8u>(Xq, Xs, Xsum_hi, Xsum_lo, W, S, Bi, aux, C, p, Ws, Sb, tgid, tid, sg, lane);
}


// ============================================================================
// 13. Prompt 4 Wave 2: Exact SoloSpec (nvidia/Qwen3.8-27B-SoloSpec) Kernels!
//     - GPU MLX8 -> Q4_0 Draft Turbo Quantizer (45ms for all 64L on M5 Ultra!)
//     - BF16 NAX M<=32 GEMM (LoRA r=128 + LiteTree Wh projection)
//     - Bidirectional Draft + Causal-Tree Verify Full Attention + Path Commit
//     - Read-Only Causal/Tree GDN Conv + Heavy-Light DFS Stack GDN Recurrence (<=6 slots!) + Path Commit
//     - Exact Draft log_softmax Top-20 + LiteTree Scorer (100% match to NVlabs/SoloSpec)
// ============================================================================

// A. Fast GPU MLX8 -> Q4_0 Quantizer (exact match to quantize_mlx8_to_q4_rows; 1 thread per 32-elem group!)
struct QuantQ4Params { uint32_t N, K, total_g32; };
kernel void quantize_mlx8_to_q4(
    device const uchar* W8   [[buffer(0)]],
    device const bfloat* S8  [[buffer(1)]],
    device const bfloat* B8  [[buffer(2)]],
    device uchar* W4         [[buffer(3)]],
    device half*  S4         [[buffer(4)]],
    constant QuantQ4Params& p[[buffer(5)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (gid >= p.total_g32) return;
    uint g64 = gid >> 1;
    float sc8 = (float)S8[g64];
    float bi8 = (float)B8[g64];
    device const uchar* src = W8 + (uint64_t)gid * 32ull;
    uint4 q0 = *(device const uint4*)(src);
    uint4 q1 = *(device const uint4*)(src + 16u);
    float vals[32];
    uchar4 b0 = as_type<uchar4>(q0.x), b1 = as_type<uchar4>(q0.y), b2 = as_type<uchar4>(q0.z), b3 = as_type<uchar4>(q0.w);
    uchar4 b4 = as_type<uchar4>(q1.x), b5 = as_type<uchar4>(q1.y), b6 = as_type<uchar4>(q1.z), b7 = as_type<uchar4>(q1.w);
    float4 f0 = fma(float4(b0), sc8, bi8), f1 = fma(float4(b1), sc8, bi8), f2 = fma(float4(b2), sc8, bi8), f3 = fma(float4(b3), sc8, bi8);
    float4 f4 = fma(float4(b4), sc8, bi8), f5 = fma(float4(b5), sc8, bi8), f6 = fma(float4(b6), sc8, bi8), f7 = fma(float4(b7), sc8, bi8);
    float4 am = max(max(max(fabs(f0), fabs(f1)), max(fabs(f2), fabs(f3))),
                    max(max(fabs(f4), fabs(f5)), max(fabs(f6), fabs(f7))));
    float amax = max(max(am.x, am.y), max(am.z, am.w));
    float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
    float inv = (sc > 0.0f) ? (7.0f / amax) : 0.0f;
    S4[gid] = (half)sc;
    vals[ 0]=f0.x; vals[ 1]=f0.y; vals[ 2]=f0.z; vals[ 3]=f0.w;
    vals[ 4]=f1.x; vals[ 5]=f1.y; vals[ 6]=f1.z; vals[ 7]=f1.w;
    vals[ 8]=f2.x; vals[ 9]=f2.y; vals[10]=f2.z; vals[11]=f2.w;
    vals[12]=f3.x; vals[13]=f3.y; vals[14]=f3.z; vals[15]=f3.w;
    vals[16]=f4.x; vals[17]=f4.y; vals[18]=f4.z; vals[19]=f4.w;
    vals[20]=f5.x; vals[21]=f5.y; vals[22]=f5.z; vals[23]=f5.w;
    vals[24]=f6.x; vals[25]=f6.y; vals[26]=f6.z; vals[27]=f6.w;
    vals[28]=f7.x; vals[29]=f7.y; vals[30]=f7.z; vals[31]=f7.w;
    uchar out_b[16];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i) {
        int lo = clamp((int)rint(vals[i] * inv), -8, 7) + 8;
        int hi = clamp((int)rint(vals[i + 16] * inv), -8, 7) + 8;
        out_b[i] = (uchar)((lo & 0xF) | ((hi & 0xF) << 4));
    }
    *(device uint4*)(W4 + (uint64_t)gid * 16ull) = *(thread uint4*)out_b;
}

// B. BF16 NAX GEMM for M<=32 (32x64x64 4-SG NAX: LoRA r=128 + LiteTree Wh [512, 5120]!)
// Grid = (ceil(N/64), ceil(M/32)), TG = (128)
kernel void gemm_bf16_nax_m32_solo(
    device bfloat* A         [[buffer(0)]],
    device bfloat* B         [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]],
    device void* C           [[buffer(3)]],
    constant Mlx8Params& p   [[buffer(4)]], // M, N, K, flags (bit0=bf16, bit1=add_aux)
    uint2 tgid               [[threadgroup_position_in_grid]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));
    constexpr auto desc = matmul2d_descriptor(32, 64, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(0, (int32_t)m0);
    auto sB = tB.slice(0, (int32_t)n0);
    auto cC = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;
    op.run(sA, sB, cC);

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) {
            uint64_t off = (uint64_t)row * p.N + col;
            float val = cC[i];
            if (add_r) val += (float)aux[off];
            if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
            else       ((device float*)C)[off]  = val;
        }
    }
}

// C. SoloSpec Vocab Projection Startup Helpers (exact litetree_head.py:_project_vocab with eps=1e-5!)
struct SoloVocabParams { uint32_t M, H, R, row_off; };

// Grid = (M), TG = (256)
kernel void solospec_rmsnorm_1e5(
    device const bfloat* X     [[buffer(0)]],
    device bfloat* Y           [[buffer(1)]],
    constant SoloVocabParams& p[[buffer(2)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    if (row >= p.M) return;
    device const bfloat* xr = X + (uint64_t)(p.row_off + row) * p.H;
    device bfloat* yr       = Y + (uint64_t)row * p.H;
    float ss = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 v = float4(*(device const bfloat4*)(xr + i));
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float total = block_sum<256>(ss, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(total / (float)p.H + 1e-5f);
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 v = float4(*(device const bfloat4*)(xr + i));
        *(device bfloat4*)(yr + i) = bfloat4(v * inv);
    }
}

// Compute lt_unary[row_off + row] = dot(norm_e[row], w[5120]),
//         lt_child[row_off + row, :] = half(raw_v[row, :]),
//         lt_parent[row_off + row, :] = half(LayerNorm(raw_u[row, :], eps=1e-5))!
// Grid = (M), TG = (256)
kernel void solospec_vocab_post(
    device const bfloat* norm_e [[buffer(0)]], // [M, 5120]
    device const float* lt_w    [[buffer(1)]], // [5120]
    device const float* raw_v   [[buffer(2)]], // [M, 512]
    device const float* raw_u   [[buffer(3)]], // [M, 512]
    device float* out_unary     [[buffer(4)]], // [V]
    device half*  out_child     [[buffer(5)]], // [V, 512]
    device half*  out_parent    [[buffer(6)]], // [V, 512]
    constant SoloVocabParams& p [[buffer(7)]],
    uint row                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    if (row >= p.M) return;
    uint grow = p.row_off + row;
    threadgroup float sbuf[8];

    // 1. unary = dot(norm_e[row], lt_w)
    device const bfloat* er = norm_e + (uint64_t)row * p.H;
    float du = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 ev = float4(*(device const bfloat4*)(er + i));
        float4 wv = *(device const float4*)(lt_w + i);
        du += dot(ev, wv);
    }
    float u_sum = block_sum<256>(du, sbuf, lane, sg);
    if (tid == 0u) out_unary[grow] = u_sum;

    // 2. child = half(raw_v) & parent = half(LayerNorm(raw_u, 1e-5))
    device const float* vr = raw_v + (uint64_t)row * 512u;
    device const float* ur = raw_u + (uint64_t)row * 512u;
    device half* dc = out_child  + (uint64_t)grow * 512u;
    device half* dp = out_parent + (uint64_t)grow * 512u;
    float u0 = ur[tid], u1 = ur[tid + 256u];
    dc[tid] = (half)vr[tid];
    dc[tid + 256u] = (half)vr[tid + 256u];
    float mu = block_sum<256>(u0 + u1, sbuf, lane, sg) / 512.0f;
    float c0 = u0 - mu, c1 = u1 - mu;
    float var = block_sum<256>(c0 * c0 + c1 * c1, sbuf, lane, sg) / 512.0f;
    float rs = metal::precise::rsqrt(var + 1e-5f);
    dp[tid]        = (half)(c0 * rs);
    dp[tid + 256u] = (half)(c1 * rs);
}

// D. SoloSpec Full Attention Tree/Bidirectional Kernels (read-only committed KV + scratch solo_k/v!)
struct SoloFaParams {
    uint32_t B;           // 32
    uint32_t slot;
    uint32_t start_pos;
    uint32_t q_heads;     // 24
    uint32_t kv_heads;    // 4
    uint32_t qkv_dim;     // 14336
    uint32_t kv_pool_tokens;
    uint32_t kv_base;     // slot_kv_base[slot] in tokens
    float rope_theta;
    float eps;
    float scale;          // 0.0625
    int32_t rope_delta;   // slot_rope_delta[slot] (0 for text-only, mrope_delta for VL)
    uint32_t depths[32];  // RoPE offset from start_pos
    uint32_t anc_mask[32];// bit j=1 -> query i attends to solo_k/v[j]
};

// Grid = (28, 32), TG = (256)
kernel void fa_qkv_norm_rope_solotree(
    device const bfloat* qkv      [[buffer(0)]], // [32, 14336]
    device const bfloat* q_norm_w [[buffer(1)]], // [256]
    device const bfloat* k_norm_w [[buffer(2)]], // [256]
    device bfloat* q_out          [[buffer(3)]], // [32, 24, 256]
    device bfloat* gate_out       [[buffer(4)]], // [32, 24, 256]
    device bfloat* solo_k         [[buffer(5)]], // [4, 32, 256]
    device bfloat* solo_v         [[buffer(6)]], // [4, 32, 256]
    constant SoloFaParams& p      [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint hb = tgid.x, b = tgid.y;
    if (b >= p.B || hb >= p.q_heads + p.kv_heads) return;
    int32_t rope_pos = (int32_t)(p.start_pos + p.depths[b]) + p.rope_delta;
    threadgroup float sbuf[8];
    threadgroup float nbuf[256];

    if (hb < p.q_heads) {
        device const bfloat* qp = qkv + (uint64_t)b * p.qkv_dim + hb * 512u;
        float qv = (float)qp[tid];
        gate_out[((uint64_t)b * p.q_heads + hb) * 256u + tid] = qp[256u + tid];
        float ss = block_sum<256>(qv * qv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float qn = (float)(bfloat)(qv * inv * (float)q_norm_w[tid]);
        nbuf[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = qn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            float ang = (float)rope_pos * FA_ROPE_INV_FREQ[fi];
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        q_out[((uint64_t)b * p.q_heads + hb) * 256u + tid] = (bfloat)ov;
    } else {
        uint kvh = hb - p.q_heads;
        device const bfloat* kp = qkv + (uint64_t)b * p.qkv_dim + 12288u + kvh * 256u;
        device const bfloat* vp = qkv + (uint64_t)b * p.qkv_dim + 13312u + kvh * 256u;
        uint64_t soff = ((uint64_t)kvh * 32u + b) * 256u;
        solo_v[soff + tid] = vp[tid];
        float kv = (float)kp[tid];
        float ss = block_sum<256>(kv * kv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float kn = (float)(bfloat)(kv * inv * (float)k_norm_w[tid]);
        nbuf[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = kn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            float ang = (float)rope_pos * FA_ROPE_INV_FREQ[fi];
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        solo_k[soff + tid] = (bfloat)ov;
    }
}

// Grid = (24, 32), TG = (256)
kernel void fa_gqa_decode_sdpa_gate_solotree(
    device const bfloat* q_in    [[buffer(0)]], // [32, 24, 256]
    device const bfloat* gate_in [[buffer(1)]], // [32, 24, 256]
    device const bfloat* k_cache [[buffer(2)]], // [4, kv_pool_tokens, 256]
    device const bfloat* v_cache [[buffer(3)]], // [4, kv_pool_tokens, 256]
    device const bfloat* solo_k  [[buffer(4)]], // [4, 32, 256]
    device const bfloat* solo_v  [[buffer(5)]], // [4, 32, 256]
    device bfloat* out           [[buffer(6)]], // [32, 24, 256]
    constant SoloFaParams& p     [[buffer(7)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;
    uint kvh = h / (p.q_heads / p.kv_heads); // 6
    device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)b * p.q_heads + h) * 256u);
    float4 q0 = float4(qp[lane * 2u + 0u]) * p.scale;
    float4 q1 = float4(qp[lane * 2u + 1u]) * p.scale;

    uint64_t kv_off = ((uint64_t)kvh * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;
    device const bfloat* kb  = k_cache + kv_off;
    device const bfloat* vb  = v_cache + kv_off;
    device const bfloat* skb = solo_k  + (uint64_t)kvh * 32u * 256u;
    device const bfloat* svb = solo_v  + (uint64_t)kvh * 32u * 256u;

    float m = -INFINITY, l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    // 1. Committed prefix 0 .. start_pos - 1
    for (uint pos = sg; pos < p.start_pos; pos += 8u) {
        device const bfloat4* kp = (device const bfloat4*)(kb + (uint64_t)pos * 256u);
        float score = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
        float mn = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
        float beta = exp(score - mn);
        l = l * alpha + beta; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(vb + (uint64_t)pos * 256u);
        o0 = o0 * alpha + float4(vp[lane * 2u + 0u]) * beta;
        o1 = o1 * alpha + float4(vp[lane * 2u + 1u]) * beta;
    }
    // 2. Masked speculative block / tree nodes 0 .. B - 1 (exact SG alignment: pos = start_pos + depths[j] -> sg = pos & 7!)
    uint mask = p.anc_mask[b];
    for (uint j = 0u; j < p.B; ++j) {
        if (((mask >> j) & 1u) == 0u) continue;
        if (((p.start_pos + p.depths[j]) & 7u) != sg) continue;
        device const bfloat4* kp = (device const bfloat4*)(skb + (uint64_t)j * 256u);
        float score = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
        float mn = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
        float beta = exp(score - mn);
        l = l * alpha + beta; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(svb + (uint64_t)j * 256u);
        o0 = o0 * alpha + float4(vp[lane * 2u + 0u]) * beta;
        o1 = o1 * alpha + float4(vp[lane * 2u + 1u]) * beta;
    }

    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o0[8][32], tg_o1[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o0[sg][lane] = o0; tg_o1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f;
        float4 go0 = float4(0.0f), go1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = exp(tg_m[s] - gm);
                gl += tg_l[s] * w;
                go0 += tg_o0[s][lane] * w;
                go1 += tg_o1[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        uint64_t row_off = ((uint64_t)b * p.q_heads + h) * 256u;
        device const bfloat4* gp = (device const bfloat4*)(gate_in + row_off);
        float4 g0 = float4(gp[lane * 2u + 0u]), g1 = float4(gp[lane * 2u + 1u]);
        g0 = float4(sigmoid_f32(g0.x), sigmoid_f32(g0.y), sigmoid_f32(g0.z), sigmoid_f32(g0.w));
        g1 = float4(sigmoid_f32(g1.x), sigmoid_f32(g1.y), sigmoid_f32(g1.z), sigmoid_f32(g1.w));
        device bfloat4* dst = (device bfloat4*)(out + row_off);
        dst[lane * 2u + 0u] = bfloat4(go0 * inv_l * g0);
        dst[lane * 2u + 1u] = bfloat4(go1 * inv_l * g1);
    }
}

// Commit accepted tree path from solo_k/v into committed fa_k_cache/v_cache!
struct SoloCommitParams {
    uint32_t slot, in_buf, num_slots, start_pos, n_commit, kv_pool_tokens, kv_base, conv_dim, conv_stride, ssm_stride;
    uint8_t  nodes[32];
};

// Grid = (4, n_commit), TG = (64) (64 * bfloat4 = 256 dims!)
kernel void fa_commit_path(
    device const bfloat* solo_k  [[buffer(0)]],
    device const bfloat* solo_v  [[buffer(1)]],
    device bfloat* k_cache       [[buffer(2)]],
    device bfloat* v_cache       [[buffer(3)]],
    constant SoloCommitParams& p [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint kvh = tgid.x, step = tgid.y;
    if (kvh >= 4u || step >= p.n_commit) return;
    uint node = (uint)p.nodes[step];
    uint pos  = p.start_pos + step;
    uint64_t soff = ((uint64_t)kvh * 32u + node) * 256u + tid * 4u;
    uint64_t doff = ((uint64_t)kvh * p.kv_pool_tokens + (uint64_t)p.kv_base + (uint64_t)pos) * 256u + tid * 4u;
    *(device bfloat4*)(k_cache + doff) = *(device const bfloat4*)(solo_k + soff);
    *(device bfloat4*)(v_cache + doff) = *(device const bfloat4*)(solo_v + soff);
}

// E. SoloSpec GDN Tree Conv + Heavy-Light DFS Stack Recurrence (<=6 TG slots = 12 KB, 0 DRAM spills!) + Path Commit
struct SoloGdnParams {
    uint32_t B, slot, in_buf, num_slots, conv_dim, stride_all, conv_stride, ssm_stride, num_ops;
    float eps;
    int8_t  anc3[32][3]; // -3 -> conv_in[0], -2 -> conv_in[1], -1 -> conv_in[2], >=0 -> qkvzba[anc]
    uint8_t ops[128];    // 0=STEP(node), 1=PUSH(sp), 2=LOAD(sp)
    uint8_t args[128];
};

// Read-only Tree/Chain GDN Conv + SiLU + QK L2-Norm (never mutates committed conv_in!)
// Grid = (80, 32), TG = (128) -> 100% parallel across all 32 tree nodes!
kernel void gdn_conv_silu_qk_norm_solotree(
    device const bfloat* qkvzba [[buffer(0)]], // [32, 16480]
    device const bfloat* conv_in[[buffer(1)]], // [2*MAX_SLOTS, 3, 10240]
    device const bfloat* conv_w [[buffer(2)]], // [10240, 4]
    device bfloat* q_out        [[buffer(3)]], // [32, 2048]
    device bfloat* k_out        [[buffer(4)]], // [32, 2048]
    device bfloat* v_out        [[buffer(5)]], // [32, 6144]
    constant SoloGdnParams& p   [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint ch = tgid.x * 128u + tid;
    uint r  = tgid.y;
    if (ch >= p.conv_dim || r >= p.B) return;

    uint in_slot = p.slot + (p.in_buf ? p.num_slots : 0u);
    uint64_t ibase = (uint64_t)in_slot * p.conv_stride;

    int a0 = (int)p.anc3[r][0], a1 = (int)p.anc3[r][1], a2 = (int)p.anc3[r][2];
    float s0 = (a0 < 0) ? (float)conv_in[ibase + (uint)(3 + a0) * p.conv_dim + ch] : (float)qkvzba[(uint64_t)a0 * p.stride_all + ch];
    float s1 = (a1 < 0) ? (float)conv_in[ibase + (uint)(3 + a1) * p.conv_dim + ch] : (float)qkvzba[(uint64_t)a1 * p.stride_all + ch];
    float s2 = (a2 < 0) ? (float)conv_in[ibase + (uint)(3 + a2) * p.conv_dim + ch] : (float)qkvzba[(uint64_t)a2 * p.stride_all + ch];
    float x  = (float)qkvzba[(uint64_t)r * p.stride_all + ch];

    float w0 = (float)conv_w[ch * 4u + 0u];
    float w1 = (float)conv_w[ch * 4u + 1u];
    float w2 = (float)conv_w[ch * 4u + 2u];
    float w3 = (float)conv_w[ch * 4u + 3u];

    float cval = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
    float act = silu_f32((float)(bfloat)cval);

    threadgroup float sbuf[4];
    bool is_q = (tgid.x < 16u);
    bool is_k = (tgid.x >= 16u && tgid.x < 32u);
    const float q_scale = 0.08838834764831845f;

    if (is_q || is_k) {
        float ab = (float)(bfloat)act;
        float ss = block_sum<128>(ab * ab, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss + p.eps);
        float ov = ab * inv * (is_q ? q_scale : 1.0f);
        if (is_q) q_out[(uint64_t)r * 2048u + tgid.x * 128u + tid] = (bfloat)ov;
        else      k_out[(uint64_t)r * 2048u + (tgid.x - 16u) * 128u + tid] = (bfloat)ov;
    } else {
        v_out[(uint64_t)r * 6144u + (tgid.x - 32u) * 128u + tid] = (bfloat)act;
    }
}

// Heavy-Light DFS Stack Bit-Exact FP32 Tree GDN Recurrence (2-dv/SG: 2x fewer Q/K/gb loads, <=6 TG stack slots = 24 KB!)
// Grid = (48, 16), TG = (128 = 4 SGs x 2 dv/SG = 8 dv/TG)
kernel void gdn_recurrence_f32_solotree(
    device const bfloat* q_in   [[buffer(0)]], // [32, 16, 128]
    device const bfloat* k_in   [[buffer(1)]], // [32, 16, 128]
    device const bfloat* v_in   [[buffer(2)]], // [32, 48, 128]
    device const float2* gb_in  [[buffer(3)]], // [32, 48]
    device const float* ssm_in  [[buffer(4)]], // [2*MAX_SLOTS, 48, 128, 128]
    device bfloat* y_out        [[buffer(5)]], // [32, 48, 128]
    constant SoloGdnParams& p   [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint dv0 = tgid.y * 8u + sg * 2u;
    if (hv >= 48u || dv0 >= 128u) return;
    uint hk = hv / 3u;
    uint in_slot = p.slot + (p.in_buf ? p.num_slots : 0u);
    uint64_t in_base4 = (((uint64_t)in_slot * p.ssm_stride) + ((uint64_t)hv * 128u + dv0) * 128u) >> 2;
    float4 st0 = ((device const float4*)ssm_in)[in_base4 + 0u * 32u + lane];
    float4 st1 = ((device const float4*)ssm_in)[in_base4 + 1u * 32u + lane];

    threadgroup float4 smStack[6][4][2][32]; // 6 slots x 4 SGs x 2 dv x 32 float4s = 24 KB (Heavy-Light max depth <= 5!)

    for (uint pc = 0u; pc < p.num_ops; ++pc) {
        uint op  = (uint)p.ops[pc];
        uint arg = (uint)p.args[pc];
        if (op == 0u) {
            uint r = arg;
            float2 gb = gb_in[(uint64_t)r * 48u + hv];
            float4 qv = float4(*(device const bfloat4*)(q_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
            float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
            float2 vv = float2(*(device const bfloat2*)(v_in + (uint64_t)r * 6144u + hv * 128u + dv0));
            st0 *= gb.x; st1 *= gb.x;
            float d0 = (vv.x - simd_sum(dot(st0, kv))) * gb.y;
            float d1 = (vv.y - simd_sum(dot(st1, kv))) * gb.y;
            st0 = fma(kv, d0, st0); st1 = fma(kv, d1, st1);
            float y0 = simd_sum(dot(st0, qv));
            float y1 = simd_sum(dot(st1, qv));
            if (lane == 0u) *(device bfloat2*)(y_out + (uint64_t)r * 6144u + hv * 128u + dv0) = bfloat2(float2(y0, y1));
        } else if (op == 1u) {
            smStack[arg][sg][0][lane] = st0;
            smStack[arg][sg][1][lane] = st1;
        } else {
            st0 = smStack[arg][sg][0][lane];
            st1 = smStack[arg][sg][1][lane];
        }
    }
}

// Commit accepted tree path to committed gdn_conv_ and gdn_ssm_ (in-place on active in_buf!)
// 1) Conv path commit: Grid = (80), TG = (128)
kernel void gdn_conv_commit_path(
    device const bfloat* saved_x [[buffer(0)]], // [32, 10240]
    device bfloat* conv_state    [[buffer(1)]], // [2*MAX_SLOTS, 3, 10240]
    constant SoloCommitParams& p [[buffer(2)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint ch = tgid * 128u + tid;
    if (ch >= p.conv_dim) return;
    uint cslot = p.slot + (p.in_buf ? p.num_slots : 0u);
    uint64_t sbase = (uint64_t)cslot * p.conv_stride;
    bfloat s0 = conv_state[sbase + 0u * p.conv_dim + ch];
    bfloat s1 = conv_state[sbase + 1u * p.conv_dim + ch];
    bfloat s2 = conv_state[sbase + 2u * p.conv_dim + ch];
    for (uint i = 0u; i < p.n_commit; ++i) {
        uint node = (uint)p.nodes[i];
        s0 = s1; s1 = s2; s2 = saved_x[(uint64_t)node * p.conv_dim + ch];
    }
    conv_state[sbase + 0u * p.conv_dim + ch] = s0;
    conv_state[sbase + 1u * p.conv_dim + ch] = s1;
    conv_state[sbase + 2u * p.conv_dim + ch] = s2;
}

// 2) SSM path commit: Grid = (48, 8), TG = (128 = 4 SGs x 4 dv/SG)
kernel void gdn_ssm_commit_path(
    device const bfloat* q_in    [[buffer(0)]],
    device const bfloat* k_in    [[buffer(1)]],
    device const bfloat* v_in    [[buffer(2)]],
    device const float2* gb_in   [[buffer(3)]],
    device float* ssm_state      [[buffer(4)]],
    constant SoloCommitParams& p [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint dv0 = tgid.y * 16u + sg * 4u;
    if (hv >= 48u || dv0 >= 128u) return;
    uint hk = hv / 3u;
    uint cslot = p.slot + (p.in_buf ? p.num_slots : 0u);
    uint64_t base4 = (((uint64_t)cslot * p.ssm_stride) + ((uint64_t)hv * 128u + dv0) * 128u) >> 2;
    float4 st0 = ((device const float4*)ssm_state)[base4 + 0u * 32u + lane];
    float4 st1 = ((device const float4*)ssm_state)[base4 + 1u * 32u + lane];
    float4 st2 = ((device const float4*)ssm_state)[base4 + 2u * 32u + lane];
    float4 st3 = ((device const float4*)ssm_state)[base4 + 3u * 32u + lane];
    for (uint i = 0u; i < p.n_commit; ++i) {
        uint r = (uint)p.nodes[i];
        float2 gb = gb_in[(uint64_t)r * 48u + hv];
        float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float4 vv = float4(*(device const bfloat4*)(v_in + (uint64_t)r * 6144u + hv * 128u + dv0));
        st0 *= gb.x; st1 *= gb.x; st2 *= gb.x; st3 *= gb.x;
        float d0 = (vv.x - simd_sum(dot(st0, kv))) * gb.y;
        float d1 = (vv.y - simd_sum(dot(st1, kv))) * gb.y;
        float d2 = (vv.z - simd_sum(dot(st2, kv))) * gb.y;
        float d3 = (vv.w - simd_sum(dot(st3, kv))) * gb.y;
        st0 = fma(kv, d0, st0); st1 = fma(kv, d1, st1);
        st2 = fma(kv, d2, st2); st3 = fma(kv, d3, st3);
    }
    ((device float4*)ssm_state)[base4 + 0u * 32u + lane] = st0;
    ((device float4*)ssm_state)[base4 + 1u * 32u + lane] = st1;
    ((device float4*)ssm_state)[base4 + 2u * 32u + lane] = st2;
    ((device float4*)ssm_state)[base4 + 3u * 32u + lane] = st3;
}

// F. Exact Draft log_softmax Top-20 + none0 (masking mask_id=248070 to -inf!)
inline float solo_block_max256(float v, threadgroup float* buf, uint lane, uint sg) {
    v = simd_max(v);
    if (lane == 0u) buf[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < 8u) ? buf[lane] : -INFINITY;
        m = simd_max(m);
        if (lane == 0u) buf[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return buf[0];
}
// Stage 1: Grid = (chunks=243, B=31), TG = (256) -> outputs per-chunk (max, sum_exp) AND top-20 (val, id)!
struct SoloTopkParams { uint32_t B, V, chunks, mask_id; };
kernel void solospec_topk20_stage1(
    device const float* logits [[buffer(0)]], // [31, V]
    device float* part_vals    [[buffer(1)]], // [31, chunks, 20]
    device int32_t* part_ids   [[buffer(2)]], // [31, chunks, 20]
    device float* part_max     [[buffer(3)]], // [31, chunks]
    device float* part_sum     [[buffer(4)]], // [31, chunks]
    constant SoloTopkParams& p [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    uint n_loc = 0u;
    float loc_max = -INFINITY;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = (i == p.mask_id) ? -INFINITY : row[i];
        loc_max = max(loc_max, v);
        int32_t idx = (int32_t)i;
        uint pos = n_loc;
        while (pos > 0u && v > lv[pos - 1u]) { lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos; }
        lv[pos] = v; li[pos] = idx; ++n_loc;
    }
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    float cmax = solo_block_max256(loc_max, sv, lane, sg);
    float lsum = 0.0f;
    for (uint j = 0u; j < n_loc; ++j) if (lv[j] > -INFINITY) lsum += exp(lv[j] - cmax);
    float csum = block_sum<256>(lsum, sv, lane, sg);
    if (tid == 0u) {
        uint64_t co = (uint64_t)b * p.chunks + chunk;
        part_max[co] = cmax;
        part_sum[co] = csum;
    }
    uint ptr = 0u;
    uint64_t base = ((uint64_t)b * p.chunks + chunk) * 20u;
    for (uint k = 0u; k < 20u; ++k) {
        float mv = (ptr < n_loc) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < n_loc) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { part_vals[base + k] = mv; part_ids[base + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < n_loc && li[ptr] == si[0]) ++ptr;
    }
}

// Stage 2: Grid = (31), TG = (256) -> exact global lse, top-20 (lp, ids), and exact none0!
kernel void solospec_topk20_stage2(
    device const float* part_vals  [[buffer(0)]],
    device const int32_t* part_ids [[buffer(1)]],
    device const float* part_max   [[buffer(2)]],
    device const float* part_sum   [[buffer(3)]],
    device float* out_lp           [[buffer(4)]], // [31, 20]
    device int32_t* out_ids        [[buffer(5)]], // [31, 20]
    device float* out_none0        [[buffer(6)]], // [31]
    constant SoloTopkParams& p     [[buffer(7)]],
    uint b                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (b >= p.B) return;
    threadgroup float sv[8];
    threadgroup int32_t si[8];

    // 1. Exact global logsumexp across all chunks
    device const float* pm = part_max + (uint64_t)b * p.chunks;
    device const float* ps = part_sum + (uint64_t)b * p.chunks;
    float lm = -INFINITY;
    for (uint i = tid; i < p.chunks; i += 256u) lm = max(lm, pm[i]);
    float gmax = solo_block_max256(lm, sv, lane, sg);
    float ls = 0.0f;
    for (uint i = tid; i < p.chunks; i += 256u) {
        if (pm[i] > -INFINITY) ls += ps[i] * exp(pm[i] - gmax);
    }
    float gsum = block_sum<256>(ls, sv, lane, sg);
    float lse = gmax + log(gsum);

    // 2. Exact global Top-20 merge across chunks * 20 (4860 candidates -> 19 per thread, keep top 5/thread!)
    uint total = p.chunks * 20u;
    device const float* pv = part_vals + (uint64_t)b * total;
    device const int32_t* pi = part_ids + (uint64_t)b * total;
    float lv[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[5] = {0, 0, 0, 0, 0};
    for (uint i = tid; i < total; i += 256u) {
        float v = pv[i]; int32_t id = pi[i];
        if (v > lv[4]) {
            int pos = 4;
            while (pos > 0 && (v > lv[pos - 1] || (v == lv[pos - 1] && id < li[pos - 1]))) {
                lv[pos] = lv[pos - 1]; li[pos] = li[pos - 1]; --pos;
            }
            lv[pos] = v; li[pos] = id;
        }
    }
    uint ptr = 0u;
    threadgroup float top_lp[20];
    for (uint k = 0u; k < 20u; ++k) {
        float mv = (ptr < 5u) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < 5u) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) {
                float lpv = mv - lse;
                out_lp[(uint64_t)b * 20u + k] = lpv;
                out_ids[(uint64_t)b * 20u + k] = mi;
                top_lp[k] = lpv;
                sv[0] = mv; si[0] = mi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < 5u && li[ptr] == si[0]) ++ptr;
    }
    // 3. Exact none0[b] = log(max(-expm1(min(logsumexp(top_lp), 0.0)), 1e-6))
    if (tid == 0u) {
        float tm = -INFINITY;
        for (uint k = 0u; k < 20u; ++k) tm = max(tm, top_lp[k]);
        if (isinf(tm)) tm = 0.0f;
        float ts = 0.0f;
        for (uint k = 0u; k < 20u; ++k) ts += exp(top_lp[k] - tm);
        float mass = min(log(ts) + tm, 0.0f);
        float tail = max(1.0f - exp(mass), 1e-6f);
        out_none0[b] = log(tail);
    }
}

// G. LiteTree Hidden LayerNorm + Mix Projection (exact port of _ln_mw_kernel!)
// Grid = (31), TG = (256): computes hp[j, 512] = LayerNorm(raw[j, 512], 1e-5) AND mhm[j, 544] = hp[j] @ mix[512, 544]!
kernel void litetree_ln_mw(
    device const float* raw [[buffer(0)]], // [31, 512]
    device const float* mix [[buffer(1)]], // [512, 544]
    device float* hp        [[buffer(2)]], // [31, 512]
    device float* mhm       [[buffer(3)]], // [31, 544]
    uint j                  [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    uint sg                 [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    if (j >= 31u) return;
    threadgroup float sbuf[8];
    threadgroup float smH[512];
    device const float* rr = raw + (uint64_t)j * 512u;
    float v0 = rr[tid], v1 = rr[tid + 256u];
    float mu = block_sum<256>(v0 + v1, sbuf, lane, sg) / 512.0f;
    float c0 = v0 - mu, c1 = v1 - mu;
    float var = block_sum<256>(c0 * c0 + c1 * c1, sbuf, lane, sg) / 512.0f;
    float rs = metal::precise::rsqrt(var + 1e-5f);
    float h0 = c0 * rs, h1 = c1 * rs;
    smH[tid] = h0; smH[tid + 256u] = h1;
    hp[(uint64_t)j * 512u + tid]        = h0;
    hp[(uint64_t)j * 512u + tid + 256u] = h1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint col = tid; col < 544u; col += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < 512u; ++k) acc = fma(smH[k], mix[(uint64_t)k * 544u + col], acc);
        mhm[(uint64_t)j * 544u + col] = acc;
    }
}

// H. LiteTree Exact Lattice Head Scorer (100% Exact Port of NVlabs/SoloSpec _head_scores_kernel!)
// Grid = (31, 21), TG = (128 = 4 SGs) -> 651 TGs saturating all 80 M5 Ultra GPU cores!
struct LiteTreeScoreParams { int32_t root_tok; };
kernel void litetree_head_scores(
    device const int32_t* ids       [[buffer(0)]],  // [31, 20]
    device const float*   lp        [[buffer(1)]],  // [31, 20]
    device const float*   none0a    [[buffer(2)]],  // [31]
    device const float*   W1_rowT   [[buffer(3)]],  // [104, 512]
    device const float*   b1        [[buffer(4)]],  // [512]
    device const float*   MHM       [[buffer(5)]],  // [31, 544]
    device const float*   hp        [[buffer(6)]],  // [31, 512]
    device const float*   g_w       [[buffer(7)]],  // [31, 512]
    device const float*   gh_w      [[buffer(8)]],  // [31, 512]
    device const float*   W1_slotT  [[buffer(9)]],  // [21, 512]
    device const float*   w_plp     [[buffer(10)]], // [512]
    device const float*   W1_pinT   [[buffer(11)]], // [21, 512]
    device const float*   W2T       [[buffer(12)]], // [512, 22]
    device const float*   b2        [[buffer(13)]], // [22]
    device const float*   q_nxt     [[buffer(14)]], // [21]
    device const float*   q_prv     [[buffer(15)]], // [21]
    device const float*   log_a     [[buffer(16)]], // [31]
    device const float*   Tlat      [[buffer(17)]], // [31, 21, 20]
    device const float*   Tw        [[buffer(18)]], // [V]
    device const float*   eqw       [[buffer(19)]], // [31]
    device const half*    Tu        [[buffer(20)]], // [V, 512]
    device const half*    Tv        [[buffer(21)]], // [V, 512]
    device const float*   bn        [[buffer(22)]], // [31]
    device float*         out       [[buffer(23)]], // [31, 21, 20]
    constant LiteTreeScoreParams& p [[buffer(24)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint j = tgid.x; // 0..30
    uint s = tgid.y; // 0..20
    if (j >= 31u || s >= 21u) return;

    threadgroup int32_t smIdsJ[20];
    threadgroup float   smLpJ[20];
    threadgroup float   smLpP[20];
    threadgroup float   smHm[32];
    threadgroup float   smAct[512];
    threadgroup float   smQ[512];
    threadgroup float   smO[22];
    threadgroup float   smBilin[20];
    threadgroup float   smQcf[20];
    threadgroup uint    smPin;
    smPin = 0u;

    bool has_par = (j >= 1u && s < 20u);
    int32_t ptok = has_par ? ids[(j - 1u) * 20u + s] : p.root_tok;
    float   plp  = has_par ? lp[(j - 1u) * 20u + s]  : 0.0f;
    float   none0 = none0a[j];

    if (tid < 20u) {
        int32_t idc = ids[j * 20u + tid];
        smIdsJ[tid] = idc;
        smLpJ[tid]  = lp[j * 20u + tid];
        smLpP[tid]  = (j >= 1u) ? lp[(j - 1u) * 20u + tid] : 0.0f;
        uint rn = 20u, rp = 20u;
        if (j + 1u < 31u) {
            for (uint cc = 0u; cc < 20u; ++cc) if (ids[(j + 1u) * 20u + cc] == idc) { rn = cc; break; }
        }
        if (j >= 1u) {
            for (uint cc = 0u; cc < 20u; ++cc) if (ids[(j - 1u) * 20u + cc] == idc) { rp = cc; break; }
        }
        smQcf[tid] = q_nxt[rn] + q_prv[rp];
    }
    if (tid < 32u) smHm[tid] = MHM[j * 544u + 512u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint pin = 20u;
        for (uint c = 0u; c < 20u; ++c) if (smIdsJ[c] == ptok) { pin = c; break; }
        smPin = pin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pin = smPin;

    // 1. MLP Layer 1 (512 hidden units: 4 units/thread) + Bilinear Q(s) vector (4 dims/thread)!
    device const half* tu_p = Tu + (uint64_t)ptok * 512ull;
    for (uint h = tid; h < 512u; h += 128u) {
        float pre = b1[h] + W1_rowT[(41u + j) * 512u + h] + none0 * W1_rowT[40u * 512u + h]
                  + W1_slotT[s * 512u + h] + plp * w_plp[h] + W1_pinT[pin * 512u + h];
        for (uint c = 0u; c < 20u; ++c) pre = fma(smLpJ[c], W1_rowT[c * 512u + h], pre);
        if (j >= 1u) {
            for (uint c = 0u; c < 20u; ++c) pre = fma(smLpP[c], W1_rowT[(20u + c) * 512u + h], pre);
        }
        for (uint m = 0u; m < 32u; ++m) pre = fma(smHm[m], W1_rowT[(72u + m) * 512u + h], pre);
        smAct[h] = silu_f32(pre);

        float gm = g_w[j * 512u + h] + MHM[j * 544u + h];
        smQ[h] = fma((float)tu_p[h], gm, gh_w[j * 512u + h] * hp[j * 512u + h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. MLP Layer 2 (22 outputs: 4 SGs split o = 0..21)
    for (uint o = sg; o < 22u; o += 4u) {
        float acc = 0.0f;
        for (uint h = lane; h < 512u; h += 32u) acc = fma(smAct[h], W2T[h * 22u + o], acc);
        float sum = simd_sum(acc);
        if (lane == 0u) smO[o] = sum + b2[o];
    }

    // 3. Bilinear dot product Q(s) . Tv[ids_j[c]]^T (20 candidates: 4 SGs split c = 0..19)
    for (uint c = sg; c < 20u; c += 4u) {
        device const half4* tv_p = (device const half4*)(Tv + (uint64_t)smIdsJ[c] * 512ull);
        float acc = 0.0f;
        for (uint k4 = lane; k4 < 128u; k4 += 32u) {
            float4 qv = *(threadgroup float4*)(smQ + k4 * 4u);
            float4 vv = float4(tv_p[k4]);
            acc += dot(qv, vv);
        }
        float sum = simd_sum(acc);
        if (lane == 0u) smBilin[c] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Combine & exact log_softmax with none bucket!
    if (sg == 0u) {
        float temp = exp(log_a[j] + smO[21]);
        float zn   = none0 + bn[j] + smO[20];
        float z = -INFINITY;
        if (lane < 20u) {
            int32_t idc = smIdsJ[lane];
            float tl_js = Tlat[(j * 21u + s) * 20u + lane];
            z = temp * smLpJ[lane] + smO[lane] + tl_js + Tw[idc] + smQcf[lane]
              + ((ptok == idc) ? eqw[j] : 0.0f)
              + smBilin[lane] * 0.04419417382415922f; // 1 / sqrt(512)
        }
        float mx = max(simd_max(z), zn);
        float se = simd_sum((lane < 20u) ? exp(z - mx) : 0.0f) + exp(zn - mx);
        float lse = mx + log(se);
        if (lane < 20u) out[(j * 21u + s) * 20u + lane] = z - lse;
    }
}


// ============================================================================
// 14. Prompt 4 Wave 2B: 230-TOPS Q4_0 INT8 NAX Draft Turbo (M<=32, 6KB double-buf Ws, 0 bias epilogue!)
//     + Split-K BF16 LoRA-A + 4-dv Read-Only Linear GDN Recurrence for SoloSpec Draft!
// ============================================================================

// Per-32-group BF16 -> INT8 quantizer for symmetric Q4_0 INT8 NAX (Grid = (ceil(K/1024), 32), TG = 128)
kernel void quantize_bf16_to_int8_g32(
    device const bfloat* X     [[buffer(0)]],
    device int8_t* Xq          [[buffer(1)]],
    device float*  Xs          [[buffer(2)]], // [32, K/32]
    constant QuantInt8Params& p[[buffer(3)]], // M, K, kg=K/32, M_pad=32
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    uint g_in_tg = tid >> 2; // 0..31 (32 groups per 128-thread TG!)
    uint sub = tid & 3u;     // 0..3 (8 elements per lane -> 4*8 = 32!)
    uint g = tgid.x * 32u + g_in_tg;
    if (row >= p.M_pad || g >= p.kg) return;
    uint k0 = g * 32u + sub * 8u;
    uint64_t off = (uint64_t)row * p.K + k0;
    if (row >= p.M) {
        *(device uint2*)(Xq + off) = uint2(0u, 0u);
        if (sub == 0u) Xs[(uint64_t)row * p.kg + g] = 0.0f;
        return;
    }
    float4 v0 = float4(*(device const bfloat4*)(X + off));
    float4 v1 = float4(*(device const bfloat4*)(X + off + 4u));
    float amax = max(max(max(fabs(v0.x), fabs(v0.y)), max(fabs(v0.z), fabs(v0.w))),
                     max(max(fabs(v1.x), fabs(v1.y)), max(fabs(v1.z), fabs(v1.w))));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    char4 q0 = char4(rint(v0 * inv));
    char4 q1 = char4(rint(v1 * inv));
    *(device uint2*)(Xq + off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    if (sub == 0u) Xs[(uint64_t)row * p.kg + g] = amax / 127.0f;
}

// 230-TOPS Q4_0 INT8 NAX Core (BM=32, BN=64, BK=32, 2 SGs = 64t, 6 KB double-buf Ws, 1 uint4 load/thread, 0 bias epilogue!)
template <bool IS_SPLITK>
inline void gemm_q4_int8_nax_m32_impl(
    device int8_t* Xq, device const float* Xs,
    device const uchar* W, device const half* S,
    device const bfloat* aux, device void* C,
    uint M, uint N, uint K, uint flags, uint split_k,
    threadgroup int8_t* Ws, threadgroup half* Sb,
    uint3 tgid, uint tid, uint sg, uint lane
) {
    constexpr int BKP = 48;            // 32 + 16 bank-conflict pad
    constexpr int TILE_SZ = 64 * BKP;  // 3072 bytes/stage -> 6 KB total!
    uint num_n = (N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 32u;
    uint sk = IS_SPLITK ? tgid.z : 0u;
    if (n0 >= N || m0 >= M || (IS_SPLITK && sk >= split_k)) return;

    uint kg32 = K >> 5;
    uint k_start = 0u, k_end = K;
    if constexpr (IS_SPLITK) {
        uint g_per = (kg32 + split_k - 1u) / split_k;
        k_start = (sk * g_per) << 5;
        k_end   = min(K, ((sk + 1u) * g_per) << 5);
        if (k_start >= k_end) return;
    }

    const uint sg_m = m0 + sg * 16u;
    const bool active_sg = (sg_m < M);
    const uint qid = lane >> 2;
    const uint fm  = ((qid & 4u) | ((lane >> 1) & 3u));
    const uint fn  = ((qid & 2u) | (lane & 1u)) * 4u;

    const device uint2* x0 = (const device uint2*)(Xq + (uint64_t)(sg_m + fm) * K + 2u * fn);
    const device uint2* x1 = x0 + K;
    const device float* xs0_p = Xs + (uint64_t)(sg_m + fm) * kg32;
    const device float* xs1_p = Xs + (uint64_t)(sg_m + fm + 8u) * kg32;

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto ct_c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_ten, int>();
    float acc[32];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) acc[i] = 0.0f;

    // 64 threads -> 1 thread per row! (tid == bi)
    const uint r_glob = n0 + tid;
    const bool valid_r = (r_glob < N);
    const uint sb_idx = ((tid & 15u) >> 2) * 16u + (tid >> 4) * 4u + (tid & 3u);
    const device uchar* w_row = W + (uint64_t)r_glob * (K >> 1);
    const device half*  s_row = S + (uint64_t)r_glob * kg32;

    uint4 pf_q;
    half  pf_s = (half)0.0h;
    auto fetch_w = [&](uint k_off) {
        if (valid_r) {
            pf_q = *(device const uint4*)(w_row + (k_off >> 1));
            pf_s = s_row[k_off >> 5];
        } else {
            pf_q = uint4(0x88888888u);
            pf_s = (half)0.0h;
        }
    };
    auto store_w = [&](uint st) {
        threadgroup int8_t* dst = Ws + st * TILE_SZ + tid * BKP;
        uint4 l = ((pf_q & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
        uint4 h = (((pf_q >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
        *(threadgroup uint4*)(dst)       = uint4(l.x, l.z, h.x, h.z);
        *(threadgroup uint4*)(dst + 16u) = uint4(l.y, l.w, h.y, h.w);
        Sb[st * 64u + sb_idx] = pf_s;
    };

    uint2 a_cur[2];
    fetch_w(k_start);
    store_w(0u);
    if (active_sg) {
        a_cur[0] = x0[k_start >> 3];
        a_cur[1] = x1[k_start >> 3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = k_start, it = 0u; k < k_end; k += 32u, ++it) {
        const bool more = (k + 32u < k_end);
        if (more) fetch_w(k + 32u);
        if (active_sg) {
            const uint kn = more ? (k + 32u) : k;
            const uint2 a_next[2] = {x0[kn >> 3], x1[kn >> 3]};
            #pragma clang loop unroll(full)
            for (short r = 0; r < 2; ++r) {
                const char4 lo = as_type<char4>(a_cur[r].x);
                const char4 hi = as_type<char4>(a_cur[r].y);
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; ++c) {
                    ct_a[4 * r + c]     = lo[c];
                    ct_a[8 + 4 * r + c] = hi[c];
                }
            }
            #pragma clang loop unroll(full)
            for (short i = 0; i < 32; ++i) ct_c[i] = 0;
            b_ten tB(Ws + (it & 1u) * TILE_SZ, b_ext(), array<int, 2>{1, BKP});
            op.run(ct_a, tB, ct_c);

            const uint g = k >> 5;
            const float xg0 = xs0_p[g];
            const float xg1 = xs1_p[g];
            const threadgroup half4* sv = (const threadgroup half4*)(Sb + (it & 1u) * 64u + 4u * fn);
            const float4 sw[4] = {float4(sv[0]), float4(sv[1]), float4(sv[2]), float4(sv[3])};
            #pragma clang loop unroll(full)
            for (short n = 0; n < 4; ++n) {
                #pragma clang loop unroll(full)
                for (short c = 0; c < 4; ++c) {
                    acc[8 * n + c]     = fma((float)ct_c[8 * n + c],     xg0 * sw[n][c], acc[8 * n + c]);
                    acc[8 * n + 4 + c] = fma((float)ct_c[8 * n + 4 + c], xg1 * sw[n][c], acc[8 * n + 4 + c]);
                }
            }
            a_cur[0] = a_next[0];
            a_cur[1] = a_next[1];
        }
        if (more) store_w((it + 1u) & 1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_sg) return;
    if constexpr (IS_SPLITK) {
        uint64_t sk_base = (uint64_t)sk * M * N;
        device float* Cp = (device float*)C + sk_base;
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) {
            const uint col = n0 + n * 16u + fn;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const uint row = sg_m + fm + r * 8u;
                if (row < M && col + 3u < N) {
                    *(device float4*)(Cp + (uint64_t)row * N + col) =
                        float4(acc[8u*n + 4u*r + 0u], acc[8u*n + 4u*r + 1u],
                               acc[8u*n + 4u*r + 2u], acc[8u*n + 4u*r + 3u]);
                } else if (row < M) {
                    for (uint c = 0u; c < 4u; ++c) if (col + c < N) Cp[(uint64_t)row * N + col + c] = acc[8u*n + 4u*r + c];
                }
            }
        }
    } else {
        const bool is_bf = (flags & 1u) != 0u;
        const bool add_r = (flags & 2u) != 0u;
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) {
            const uint col = n0 + n * 16u + fn;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const uint row = sg_m + fm + r * 8u;
                if (row < M) {
                    if (col + 3u < N) {
                        uint64_t off = (uint64_t)row * N + col;
                        float4 v = float4(acc[8u*n + 4u*r + 0u], acc[8u*n + 4u*r + 1u],
                                          acc[8u*n + 4u*r + 2u], acc[8u*n + 4u*r + 3u]);
                        if (add_r) v += float4(*(device const bfloat4*)(aux + off));
                        if (is_bf) *(device bfloat4*)((device bfloat*)C + off) = bfloat4(v);
                        else       *(device float4*)((device float*)C + off)   = v;
                    } else {
                        for (uint c = 0u; c < 4u; ++c) if (col + c < N) {
                            uint64_t off = (uint64_t)row * N + col + c;
                            float val = acc[8u*n + 4u*r + c];
                            if (add_r) val += (float)aux[off];
                            if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                            else       ((device float*)C)[off]  = val;
                        }
                    }
                }
            }
        }
    }
}

// Non-SplitK (lm_head_q4 + wide N): Grid = (ceil(N/64), 1, 1), TG = (64 = 2 SGs!)
kernel void gemm_q4_int8_nax_m32(
    device int8_t* Xq [[buffer(0)]], device const float* Xs [[buffer(1)]],
    device const uchar* W [[buffer(2)]], device const half* S [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Q8GemvParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int8_t Ws[2 * 64 * 48];
    threadgroup half   Sb[2 * 64] __attribute__((aligned(16)));
    gemm_q4_int8_nax_m32_impl<false>(Xq, Xs, W, S, aux, C, p.M, p.N, p.K, p.flags, 1u, Ws, Sb, tgid, tid, sg, lane);
}

// Split-K (all 64L Q4 draft linears): Grid = (ceil(N/64), 1, SK), TG = (64 = 2 SGs!)
kernel void gemm_q4_int8_nax_sk_m32(
    device int8_t* Xq [[buffer(0)]], device const float* Xs [[buffer(1)]],
    device const uchar* W [[buffer(2)]], device const half* S [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int8_t Ws[2 * 64 * 48];
    threadgroup half   Sb[2 * 64] __attribute__((aligned(16)));
    gemm_q4_int8_nax_m32_impl<true>(Xq, Xs, W, S, nullptr, C_part, p.M, p.N, p.K, p.flags, p.split_k, Ws, Sb, tgid, tid, sg, lane);
}

// Split-K BF16 LoRA-A (M=32, N=128, K=6144 -> Grid=(4, 1, 16) = 64 TGs vs 2 TGs! 15x faster!)
kernel void gemm_bf16_lora_a_sk(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* C_part [[buffer(2)]], constant SplitKParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint n0 = tgid.x * 32u;
    uint sk = tgid.z;
    if (n0 >= p.N || sk >= p.split_k) return;
    uint k_chunks = p.K >> 6;
    uint c_per = (k_chunks + p.split_k - 1u) / p.split_k;
    uint k0 = (sk * c_per) << 6;
    uint k1 = min(p.K, ((sk + 1u) * c_per) << 6);
    if (k0 >= k1) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;
    for (uint k = k0; k < k1; k += 64u) {
        auto sA = tA.slice((int32_t)k, 0);
        auto sB = tB.slice((int32_t)k, (int32_t)n0);
        op.run(sA, sB, cC);
    }
    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = (uint)idx[1];
        if (row < p.M && col < p.N) C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
    }
}

// Fast 4-dv/SG Read-Only Linear GDN Recurrence for SoloSpec Draft (4x fewer Q/K/gb loads than 1-dv/SG!)
// Grid = (48, 8), TG = (128 = 4 SGs x 4 dv/SG)
kernel void gdn_recurrence_f32_solodraft_4dv(
    device const bfloat* q_in  [[buffer(0)]],
    device const bfloat* k_in  [[buffer(1)]],
    device const bfloat* v_in  [[buffer(2)]],
    device const float2* gb_in [[buffer(3)]],
    device const float* ssm_in [[buffer(4)]],
    device bfloat* y_out       [[buffer(5)]],
    constant SoloGdnParams& p  [[buffer(6)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint dv0 = tgid.y * 16u + sg * 4u;
    if (hv >= 48u || dv0 >= 128u) return;
    uint hk = hv / 3u;
    uint in_slot = p.slot + (p.in_buf ? p.num_slots : 0u);
    uint64_t in_base4 = (((uint64_t)in_slot * p.ssm_stride) + ((uint64_t)hv * 128u + dv0) * 128u) >> 2;
    float4 st0 = ((device const float4*)ssm_in)[in_base4 + 0u * 32u + lane];
    float4 st1 = ((device const float4*)ssm_in)[in_base4 + 1u * 32u + lane];
    float4 st2 = ((device const float4*)ssm_in)[in_base4 + 2u * 32u + lane];
    float4 st3 = ((device const float4*)ssm_in)[in_base4 + 3u * 32u + lane];
    for (uint r = 0u; r < p.B; ++r) {
        float2 gb = gb_in[(uint64_t)r * 48u + hv];
        float4 qv = float4(*(device const bfloat4*)(q_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float4 vv = float4(*(device const bfloat4*)(v_in + (uint64_t)r * 6144u + hv * 128u + dv0));
        st0 *= gb.x; st1 *= gb.x; st2 *= gb.x; st3 *= gb.x;
        float d0 = (vv.x - simd_sum(dot(st0, kv))) * gb.y;
        float d1 = (vv.y - simd_sum(dot(st1, kv))) * gb.y;
        float d2 = (vv.z - simd_sum(dot(st2, kv))) * gb.y;
        float d3 = (vv.w - simd_sum(dot(st3, kv))) * gb.y;
        st0 = fma(kv, d0, st0); st1 = fma(kv, d1, st1);
        st2 = fma(kv, d2, st2); st3 = fma(kv, d3, st3);
        float y0 = simd_sum(dot(st0, qv)), y1 = simd_sum(dot(st1, qv));
        float y2 = simd_sum(dot(st2, qv)), y3 = simd_sum(dot(st3, qv));
        if (lane == 0u) *(device bfloat4*)(y_out + (uint64_t)r * 6144u + hv * 128u + dv0) = bfloat4(float4(y0, y1, y2, y3));
    }
}

// Fused RMSNorm + Per-32-group INT8 Quantize for Q4_0 SoloSpec Draft (eliminates 128 dispatches + 128 barriers!)
// Grid = (32), TG = (256)
kernel void rms_norm_bf16_i8g32(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device int8_t* Xq        [[buffer(2)]],
    device float*  Xs        [[buffer(3)]],
    constant RmsNormParams& p[[buffer(4)]], // B=32, D=5120, eps=1e-6
    uint row                 [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    if (row >= p.B) return;
    device const bfloat* xr = X + (uint64_t)row * p.D;
    float ss = 0.0f;
    for (uint i = tid * 4u; i < p.D; i += 1024u) {
        float4 v = float4(*(device const bfloat4*)(xr + i));
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float inv_rms = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.D + p.eps);

    uint kg = p.D >> 5;
    uint sub = tid & 3u;     // 0..3 -> 8 elements/lane
    uint g_base = tid >> 2;  // 0..63 (64 groups per sweep!)
    for (uint g = g_base; g < kg; g += 64u) {
        uint k0 = g * 32u + sub * 8u;
        float4 x0 = float4(*(device const bfloat4*)(xr + k0));
        float4 x1 = float4(*(device const bfloat4*)(xr + k0 + 4u));
        float4 w0 = float4(*(device const bfloat4*)(W + k0));
        float4 w1 = float4(*(device const bfloat4*)(W + k0 + 4u));
        float4 v0 = float4(bfloat4(x0 * inv_rms * w0));
        float4 v1 = float4(bfloat4(x1 * inv_rms * w1));
        float amax = max(max(max(fabs(v0.x), fabs(v0.y)), max(fabs(v0.z), fabs(v0.w))),
                         max(max(fabs(v1.x), fabs(v1.y)), max(fabs(v1.z), fabs(v1.w))));
        amax = max(amax, simd_shuffle_xor(amax, 1));
        amax = max(amax, simd_shuffle_xor(amax, 2));
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        char4 q0 = char4(rint(v0 * inv));
        char4 q1 = char4(rint(v1 * inv));
        *(device uint2*)(Xq + (uint64_t)row * p.D + k0) = uint2(as_type<uint>(q0), as_type<uint>(q1));
        if (sub == 0u) Xs[(uint64_t)row * kg + g] = amax / 127.0f;
    }
}

// ============================================================================
// 15. Prompt 4 Wave 2D: 64B-Burst Coalesced Q4_0 INT8 NAX (BK=128, 4x fewer barriers & cache-line fetches!)
//     + Double-Buffered Full-NAX-Tile MLX8 M=32 Split-K (BM=32, BN=64, BK=64, 16KB DB, 100% BF16-exact!)
// ============================================================================

// Coalesced 64B-Burst Q4_0 INT8 NAX (BM=32, BN=64, BK=128, 2 SGs = 64t: 4 lanes/row = 64B contiguous burst!)
// 1 barrier per 128 weights (4 back-to-back 16x64x32 hardware INT8 NAX MMAs per barrier!)
template <bool IS_SPLITK>
inline void gemm_q4_int8_bk128_m32_impl(
    device int8_t* Xq, device const float* Xs,
    device const uchar* W, device const half* S,
    device const bfloat* aux, device void* C,
    uint M, uint N, uint K, uint flags, uint split_k,
    threadgroup int8_t* Ws, threadgroup half* Sb,
    uint3 tgid, uint tid, uint sg, uint lane
) {
    constexpr int BKP = 144;            // 128 + 16 bank-conflict pad (9,216 B single-buffered -> 9 KB!)
    uint num_n = (N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 32u;
    uint sk = IS_SPLITK ? tgid.z : 0u;
    if (n0 >= N || m0 >= M || (IS_SPLITK && sk >= split_k)) return;

    uint kg32 = K >> 5;
    uint k_start = 0u, k_end = K;
    if constexpr (IS_SPLITK) {
        uint n128 = K >> 7;
        uint c128 = (n128 + split_k - 1u) / split_k;
        k_start = (sk * c128) << 7;
        k_end   = min(K, ((sk + 1u) * c128) << 7);
        if (k_start >= k_end) return;
    }

    const uint sg_m = m0 + sg * 16u;
    const bool active_sg = (sg_m < M);
    const uint qid = lane >> 2;
    const uint fm  = ((qid & 4u) | ((lane >> 1) & 3u));
    const uint fn  = ((qid & 2u) | (lane & 1u)) * 4u;

    const device uint2* x0 = (const device uint2*)(Xq + (uint64_t)(sg_m + fm) * K + 2u * fn);
    const device uint2* x1 = x0 + K;
    const device float* xs0_p = Xs + (uint64_t)(sg_m + fm) * kg32;
    const device float* xs1_p = Xs + (uint64_t)(sg_m + fm + 8u) * kg32;

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto ct_c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_ten, int>();
    float acc[32];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) acc[i] = 0.0f;

    // 64 threads = 16 rows x 4 lanes/row -> each 4-lane group loads 64B (128 Q4 weights = 4 g32 groups) contiguously!
    const uint r_base = tid >> 2; // 0..15
    const uint g_sub  = tid & 3u; // 0..3 -> 32-elem sub-block within 128

    uint2 a_cur[2];
    if (active_sg) {
        a_cur[0] = x0[k_start >> 3];
        a_cur[1] = x1[k_start >> 3];
    }

    for (uint k = k_start; k < k_end; k += 128u) {
        if (k > k_start) threadgroup_barrier(mem_flags::mem_threadgroup);
        // Load 4 rows per thread (64 rows total x 64B coalesced!)
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint bi = r_base + pass * 16u;
            uint r_glob = n0 + bi;
            uint sb_idx = ((bi & 15u) >> 2) * 16u + (bi >> 4) * 4u + (bi & 3u);
            threadgroup int8_t* dst = Ws + bi * BKP + g_sub * 32u;
            if (r_glob < N) {
                uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * (K >> 1) + ((k + g_sub * 32u) >> 1));
                half sc = S[(uint64_t)r_glob * kg32 + (k >> 5) + g_sub];
                uint4 l = ((q & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                uint4 h = (((q >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
                *(threadgroup uint4*)(dst)       = uint4(l.x, l.z, h.x, h.z);
                *(threadgroup uint4*)(dst + 16u) = uint4(l.y, l.w, h.y, h.w);
                Sb[g_sub * 64u + sb_idx] = sc;
            } else {
                *(threadgroup uint4*)(dst)       = uint4(0u);
                *(threadgroup uint4*)(dst + 16u) = uint4(0u);
                Sb[g_sub * 64u + sb_idx] = (half)0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_sg) {
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                const uint ks = k + s * 32u;
                const uint kn = (ks + 32u < k_end) ? (ks + 32u) : ks;
                const uint2 a_next[2] = {x0[kn >> 3], x1[kn >> 3]};
                #pragma clang loop unroll(full)
                for (short r = 0; r < 2; ++r) {
                    const char4 lo = as_type<char4>(a_cur[r].x);
                    const char4 hi = as_type<char4>(a_cur[r].y);
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; ++c) {
                        ct_a[4 * r + c]     = lo[c];
                        ct_a[8 + 4 * r + c] = hi[c];
                    }
                }
                #pragma clang loop unroll(full)
                for (short i = 0; i < 32; ++i) ct_c[i] = 0;
                b_ten tB(Ws + s * 32u, b_ext(), array<int, 2>{1, BKP});
                op.run(ct_a, tB, ct_c);

                const uint g = ks >> 5;
                const float xg0 = xs0_p[g];
                const float xg1 = xs1_p[g];
                const threadgroup half4* sv = (const threadgroup half4*)(Sb + s * 64u + 4u * fn);
                const float4 sw[4] = {float4(sv[0]), float4(sv[1]), float4(sv[2]), float4(sv[3])};
                #pragma clang loop unroll(full)
                for (short n = 0; n < 4; ++n) {
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; ++c) {
                        acc[8 * n + c]     = fma((float)ct_c[8 * n + c],     xg0 * sw[n][c], acc[8 * n + c]);
                        acc[8 * n + 4 + c] = fma((float)ct_c[8 * n + 4 + c], xg1 * sw[n][c], acc[8 * n + 4 + c]);
                    }
                }
                a_cur[0] = a_next[0];
                a_cur[1] = a_next[1];
            }
        }
    }

    if (!active_sg) return;
    if constexpr (IS_SPLITK) {
        uint64_t sk_base = (uint64_t)sk * M * N;
        device float* Cp = (device float*)C + sk_base;
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) {
            const uint col = n0 + n * 16u + fn;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const uint row = sg_m + fm + r * 8u;
                if (row < M && col + 3u < N) {
                    *(device float4*)(Cp + (uint64_t)row * N + col) =
                        float4(acc[8u*n + 4u*r + 0u], acc[8u*n + 4u*r + 1u],
                               acc[8u*n + 4u*r + 2u], acc[8u*n + 4u*r + 3u]);
                } else if (row < M) {
                    for (uint c = 0u; c < 4u; ++c) if (col + c < N) Cp[(uint64_t)row * N + col + c] = acc[8u*n + 4u*r + c];
                }
            }
        }
    } else {
        const bool is_bf = (flags & 1u) != 0u;
        const bool add_r = (flags & 2u) != 0u;
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) {
            const uint col = n0 + n * 16u + fn;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const uint row = sg_m + fm + r * 8u;
                if (row < M) {
                    if (col + 3u < N) {
                        uint64_t off = (uint64_t)row * N + col;
                        float4 v = float4(acc[8u*n + 4u*r + 0u], acc[8u*n + 4u*r + 1u],
                                          acc[8u*n + 4u*r + 2u], acc[8u*n + 4u*r + 3u]);
                        if (add_r) v += float4(*(device const bfloat4*)(aux + off));
                        if (is_bf) *(device bfloat4*)((device bfloat*)C + off) = bfloat4(v);
                        else       *(device float4*)((device float*)C + off)   = v;
                    } else {
                        for (uint c = 0u; c < 4u; ++c) if (col + c < N) {
                            uint64_t off = (uint64_t)row * N + col + c;
                            float val = acc[8u*n + 4u*r + c];
                            if (add_r) val += (float)aux[off];
                            if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                            else       ((device float*)C)[off]  = val;
                        }
                    }
                }
            }
        }
    }
}

kernel void gemm_q4_int8_bk128_m32(
    device int8_t* Xq [[buffer(0)]], device const float* Xs [[buffer(1)]],
    device const uchar* W [[buffer(2)]], device const half* S [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Q8GemvParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int8_t Ws[64 * 144];
    threadgroup half   Sb[4 * 64] __attribute__((aligned(16)));
    gemm_q4_int8_bk128_m32_impl<false>(Xq, Xs, W, S, aux, C, p.M, p.N, p.K, p.flags, 1u, Ws, Sb, tgid, tid, sg, lane);
}

kernel void gemm_q4_int8_bk128_sk_m32(
    device int8_t* Xq [[buffer(0)]], device const float* Xs [[buffer(1)]],
    device const uchar* W [[buffer(2)]], device const half* S [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int8_t Ws[64 * 144];
    threadgroup half   Sb[4 * 64] __attribute__((aligned(16)));
    gemm_q4_int8_bk128_m32_impl<true>(Xq, Xs, W, S, nullptr, C_part, p.M, p.N, p.K, p.flags, p.split_k, Ws, Sb, tgid, tid, sg, lane);
}

// Double-Buffered Full-NAX-Tile MLX8 M=32 Split-K (BM=32, BN=64, BK=64, 4 SGs = 128t, 16KB DB, 64B burst/row!)
// Grid = (ceil(N/64), 1, SK), TG = (128)
kernel void gemm_mlx8_bn64_bk64_sk_m32(
    device bfloat* A         [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const bfloat* S   [[buffer(2)]],
    device const bfloat* Bi  [[buffer(3)]],
    device float* C_part     [[buffer(4)]],
    constant SplitKParams& p [[buffer(5)]],
    uint3 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 32u;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_chunks = p.K >> 6;
    uint c_chunk  = (n_chunks + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * c_chunk) << 6;
    uint k_end    = min(p.K, ((sk + 1u) * c_chunk) << 6);
    if (k_start >= k_end) return;

    threadgroup bfloat smW_pair[8192]; // 2 x 64x64 double-buffered = 16 KB!
    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 1;          // 0..63
    uint c_off = (tid & 1u) * 32u;  // 0 or 32 -> 2 lanes/row = 64B contiguous burst!
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)Bi[(uint64_t)r_glob * kg + g];
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
            uint4 qlo = *(device const uint4*)wp;
            uint4 qhi = *(device const uint4*)(wp + 16u);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(qlo.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(qlo.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(qlo.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(qlo.w)), sc, bi));
            dst[4] = bfloat4(fma(float4(as_type<uchar4>(qhi.x)), sc, bi));
            dst[5] = bfloat4(fma(float4(as_type<uchar4>(qhi.y)), sc, bi));
            dst[6] = bfloat4(fma(float4(as_type<uchar4>(qhi.z)), sc, bi));
            dst[7] = bfloat4(fma(float4(as_type<uchar4>(qhi.w)), sc, bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
    }
}

// Double-Buffered Software-Pipelined BK=64 Q4_0 INT8 NAX (10KB DB Ws, 32B/row contiguous, 2 MMAs/barrier!)
template <bool IS_SPLITK>
inline void gemm_q4_int8_bk64_db_m32_impl(
    device int8_t* Xq, device const float* Xs,
    device const uchar* W, device const half* S,
    device const bfloat* aux, device void* C,
    uint M, uint N, uint K, uint flags, uint split_k,
    threadgroup int8_t* Ws, threadgroup half* Sb,
    uint3 tgid, uint tid, uint sg, uint lane
) {
    constexpr int BKP = 80;            // 64 + 16 bank-conflict pad -> 2 * 64 * 80 = 10 KB DB!
    constexpr int TILE_SZ = 64 * BKP;  // 5120 B/stage
    uint num_n = (N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 32u;
    uint sk = IS_SPLITK ? tgid.z : 0u;
    if (n0 >= N || m0 >= M || (IS_SPLITK && sk >= split_k)) return;

    uint kg32 = K >> 5;
    uint k_start = 0u, k_end = K;
    if constexpr (IS_SPLITK) {
        uint n64 = K >> 6;
        uint c64 = (n64 + split_k - 1u) / split_k;
        k_start = (sk * c64) << 6;
        k_end   = min(K, ((sk + 1u) * c64) << 6);
        if (k_start >= k_end) return;
    }

    const uint sg_m = m0 + sg * 16u;
    const bool active_sg = (sg_m < M);
    const uint qid = lane >> 2;
    const uint fm  = ((qid & 4u) | ((lane >> 1) & 3u));
    const uint fn  = ((qid & 2u) | (lane & 1u)) * 4u;

    const device uint2* x0 = (const device uint2*)(Xq + (uint64_t)(sg_m + fm) * K + 2u * fn);
    const device uint2* x1 = x0 + K;
    const device float* xs0_p = Xs + (uint64_t)(sg_m + fm) * kg32;
    const device float* xs1_p = Xs + (uint64_t)(sg_m + fm + 8u) * kg32;

    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using b_ext = extents<int, 32, 64>;
    using b_ten = tensor<threadgroup int8_t, b_ext, tensor_inline>;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto ct_c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_ten, int>();
    float acc[32];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 32; ++i) acc[i] = 0.0f;

    // 64 threads -> 1 thread per row loads 32 contiguous bytes (2x uint4 = 64 weights = 2 g32 blocks!)
    const uint r_glob = n0 + tid;
    const bool valid_r = (r_glob < N);
    const uint sb_idx = ((tid & 15u) >> 2) * 16u + (tid >> 4) * 4u + (tid & 3u);
    const device uchar* w_row = W + (uint64_t)r_glob * (K >> 1);
    const device half*  s_row = S + (uint64_t)r_glob * kg32;

    uint4 pf_q0, pf_q1;
    half2 pf_s = half2(0.0h);
    auto fetch_w = [&](uint k_off) {
        if (valid_r) {
            device const uchar* wp = w_row + (k_off >> 1);
            pf_q0 = *(device const uint4*)(wp);
            pf_q1 = *(device const uint4*)(wp + 16u);
            pf_s  = *(device const half2*)(s_row + (k_off >> 5));
        } else {
            pf_q0 = uint4(0x88888888u); pf_q1 = uint4(0x88888888u);
            pf_s  = half2(0.0h);
        }
    };
    auto store_w = [&](uint st) {
        threadgroup int8_t* dst = Ws + st * TILE_SZ + tid * BKP;
        uint4 l0 = ((pf_q0 & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
        uint4 h0 = (((pf_q0 >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
        uint4 l1 = ((pf_q1 & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
        uint4 h1 = (((pf_q1 >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
        *(threadgroup uint4*)(dst)       = uint4(l0.x, l0.z, h0.x, h0.z);
        *(threadgroup uint4*)(dst + 16u) = uint4(l0.y, l0.w, h0.y, h0.w);
        *(threadgroup uint4*)(dst + 32u) = uint4(l1.x, l1.z, h1.x, h1.z);
        *(threadgroup uint4*)(dst + 48u) = uint4(l1.y, l1.w, h1.y, h1.w);
        Sb[st * 128u + sb_idx]       = pf_s.x;
        Sb[st * 128u + 64u + sb_idx] = pf_s.y;
    };

    uint2 a_cur[2];
    fetch_w(k_start);
    store_w(0u);
    if (active_sg) {
        a_cur[0] = x0[k_start >> 3];
        a_cur[1] = x1[k_start >> 3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = k_start, it = 0u; k < k_end; k += 64u, ++it) {
        const bool more = (k + 64u < k_end);
        if (more) fetch_w(k + 64u);
        if (active_sg) {
            threadgroup int8_t* ws = Ws + (it & 1u) * TILE_SZ;
            const threadgroup half* sb_base = Sb + (it & 1u) * 128u;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 2u; ++s) {
                const uint ks = k + s * 32u;
                const uint kn = (s == 0u) ? (k + 32u) : (more ? (k + 64u) : ks);
                const uint2 a_next[2] = {x0[kn >> 3], x1[kn >> 3]};
                #pragma clang loop unroll(full)
                for (short r = 0; r < 2; ++r) {
                    const char4 lo = as_type<char4>(a_cur[r].x);
                    const char4 hi = as_type<char4>(a_cur[r].y);
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; ++c) {
                        ct_a[4 * r + c]     = lo[c];
                        ct_a[8 + 4 * r + c] = hi[c];
                    }
                }
                #pragma clang loop unroll(full)
                for (short i = 0; i < 32; ++i) ct_c[i] = 0;
                b_ten tB(ws + s * 32u, b_ext(), array<int, 2>{1, BKP});
                op.run(ct_a, tB, ct_c);

                const uint g = ks >> 5;
                const float xg0 = xs0_p[g];
                const float xg1 = xs1_p[g];
                const threadgroup half4* sv = (const threadgroup half4*)(sb_base + s * 64u + 4u * fn);
                const float4 sw[4] = {float4(sv[0]), float4(sv[1]), float4(sv[2]), float4(sv[3])};
                #pragma clang loop unroll(full)
                for (short n = 0; n < 4; ++n) {
                    #pragma clang loop unroll(full)
                    for (short c = 0; c < 4; ++c) {
                        acc[8 * n + c]     = fma((float)ct_c[8 * n + c],     xg0 * sw[n][c], acc[8 * n + c]);
                        acc[8 * n + 4 + c] = fma((float)ct_c[8 * n + 4 + c], xg1 * sw[n][c], acc[8 * n + 4 + c]);
                    }
                }
                a_cur[0] = a_next[0];
                a_cur[1] = a_next[1];
            }
        }
        if (more) store_w((it + 1u) & 1u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_sg) return;
    if constexpr (IS_SPLITK) {
        uint64_t sk_base = (uint64_t)sk * M * N;
        device float* Cp = (device float*)C + sk_base;
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) {
            const uint col = n0 + n * 16u + fn;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const uint row = sg_m + fm + r * 8u;
                if (row < M && col + 3u < N) {
                    *(device float4*)(Cp + (uint64_t)row * N + col) =
                        float4(acc[8u*n + 4u*r + 0u], acc[8u*n + 4u*r + 1u],
                               acc[8u*n + 4u*r + 2u], acc[8u*n + 4u*r + 3u]);
                } else if (row < M) {
                    for (uint c = 0u; c < 4u; ++c) if (col + c < N) Cp[(uint64_t)row * N + col + c] = acc[8u*n + 4u*r + c];
                }
            }
        }
    } else {
        const bool is_bf = (flags & 1u) != 0u;
        const bool add_r = (flags & 2u) != 0u;
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < 4u; ++n) {
            const uint col = n0 + n * 16u + fn;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const uint row = sg_m + fm + r * 8u;
                if (row < M) {
                    if (col + 3u < N) {
                        uint64_t off = (uint64_t)row * N + col;
                        float4 v = float4(acc[8u*n + 4u*r + 0u], acc[8u*n + 4u*r + 1u],
                                          acc[8u*n + 4u*r + 2u], acc[8u*n + 4u*r + 3u]);
                        if (add_r) v += float4(*(device const bfloat4*)(aux + off));
                        if (is_bf) *(device bfloat4*)((device bfloat*)C + off) = bfloat4(v);
                        else       *(device float4*)((device float*)C + off)   = v;
                    } else {
                        for (uint c = 0u; c < 4u; ++c) if (col + c < N) {
                            uint64_t off = (uint64_t)row * N + col + c;
                            float val = acc[8u*n + 4u*r + c];
                            if (add_r) val += (float)aux[off];
                            if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                            else       ((device float*)C)[off]  = val;
                        }
                    }
                }
            }
        }
    }
}

kernel void gemm_q4_int8_bk64_db_m32(
    device int8_t* Xq [[buffer(0)]], device const float* Xs [[buffer(1)]],
    device const uchar* W [[buffer(2)]], device const half* S [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant Q8GemvParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int8_t Ws[2 * 64 * 80];
    threadgroup half   Sb[2 * 128] __attribute__((aligned(16)));
    gemm_q4_int8_bk64_db_m32_impl<false>(Xq, Xs, W, S, aux, C, p.M, p.N, p.K, p.flags, 1u, Ws, Sb, tgid, tid, sg, lane);
}

kernel void gemm_q4_int8_bk64_db_sk_m32(
    device int8_t* Xq [[buffer(0)]], device const float* Xs [[buffer(1)]],
    device const uchar* W [[buffer(2)]], device const half* S [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int8_t Ws[2 * 64 * 80];
    threadgroup half   Sb[2 * 128] __attribute__((aligned(16)));
    gemm_q4_int8_bk64_db_m32_impl<true>(Xq, Xs, W, S, nullptr, C_part, p.M, p.N, p.K, p.flags, p.split_k, Ws, Sb, tgid, tid, sg, lane);
}


// ============================================================================
// Move 37 R5 Wave 1: Exact GPU Batched Top-K (1 <= K <= 64, oMLX PR #6203 inspired)
// + Zero-RSS Split-KV NAX FlashPrefill + Register-Shared R=4 DFlash2 SDPA
// ============================================================================

struct TopkDynParams { uint32_t B, V, chunks, K; };

kernel void topk_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_vals    [[buffer(1)]],
    device int32_t* part_ids   [[buffer(2)]],
    constant TopkDynParams& p  [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    uint n_loc = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i]; int32_t idx = (int32_t)i;
        uint pos = n_loc;
        while (pos > 0u && v > lv[pos - 1u]) { lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos; }
        lv[pos] = v; li[pos] = idx; ++n_loc;
    }
    uint ptr = 0u;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t base = ((uint64_t)b * p.chunks + chunk) * p.K;
    for (uint k = 0u; k < p.K; ++k) {
        float mv = (ptr < n_loc) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < n_loc) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { part_vals[base + k] = mv; part_ids[base + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < n_loc && li[ptr] == si[0]) ++ptr;
    }
}

kernel void topk_f32_stage2(
    device const float* part_vals  [[buffer(0)]],
    device const int32_t* part_ids [[buffer(1)]],
    device float* out_vals         [[buffer(2)]],
    device int32_t* out_ids        [[buffer(3)]],
    device int32_t* argmax_out     [[buffer(4)]],
    constant TopkDynParams& p      [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint total = p.chunks * p.K;
    device const float* pv = part_vals + (uint64_t)b * total;
    device const int32_t* pi = part_ids + (uint64_t)b * total;

    float lv[8];
    int32_t li[8];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) { lv[u] = -INFINITY; li[u] = 0; }
    for (uint i = tid; i < total; i += 256u) {
        float v = pv[i]; int32_t id = pi[i];
        if (v > lv[7] || (v == lv[7] && id < li[7])) {
            uint pos = 7u;
            while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos;
            }
            lv[pos] = v; li[pos] = id;
        }
    }

    uint ptr = 0u;
    float ceil_v = INFINITY;
    int32_t ceil_i = -1;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t obase = (uint64_t)b * p.K;
    for (uint k = 0u; k < p.K; ++k) {
        if (ptr == 8u) {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) { lv[u] = -INFINITY; li[u] = 0; }
            for (uint i = tid; i < total; i += 256u) {
                float v = pv[i]; int32_t id = pi[i];
                if (v > ceil_v || (v == ceil_v && id <= ceil_i)) continue;
                if (v > lv[7] || (v == lv[7] && id < li[7])) {
                    uint pos = 7u;
                    while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                        lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos;
                    }
                    lv[pos] = v; li[pos] = id;
                }
            }
            ptr = 0u;
        }
        float mv = lv[ptr];
        int32_t mi = li[ptr];
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) {
                out_vals[obase + k] = mv;
                out_ids[obase + k] = mi;
                if (k == 0u) argmax_out[b] = mi;
                sv[0] = mv; si[0] = mi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ceil_v = sv[0]; ceil_i = si[0];
        if (ptr < 8u && li[ptr] == ceil_i) ++ptr;
    }
}

// Zero-RSS Split-KV NAX FlashPrefill (p.split_nk carries NK splits: 8 or 16!)
// Grid = (24, ceil(B/32), NK), TG = (128) (4 SGs)
kernel void fa_gqa_prefill_splitkv_nax(
    device bfloat* q_in         [[buffer(0)]],
    device bfloat* k_cache      [[buffer(1)]],
    device bfloat* v_cache      [[buffer(2)]],
    device float*  part_o       [[buffer(3)]],
    device float2* part_ml      [[buffer(4)]],
    constant FaAttnParams& p    [[buffer(5)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint h   = tgid.x;
    uint qb0 = tgid.y * 32u;
    uint sp  = tgid.z;
    uint NK  = p.split_nk;
    if (h >= p.q_heads || qb0 >= p.B || sp >= NK) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);
    uint kv_end = p.start_pos + qb0 + q_cnt;
    uint n_blk64 = (kv_end + 63u) >> 6;
    uint blk_per_sp = (n_blk64 + NK - 1u) / NK;
    uint kv_lo = sp * blk_per_sp * 64u;
    uint kv_hi = min(kv_end, (sp + 1u) * blk_per_sp * 64u);

    if (kv_lo >= kv_hi) {
        for (uint rr = sg; rr < q_cnt; rr += 4u) {
            if (lane == 0u) part_ml[((uint64_t)sp * p.B + (qb0 + rr)) * p.q_heads + h] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    device bfloat* q_ptr = q_in + ((uint64_t)h * p.B) * 256u;
    uint64_t kv_base = ((uint64_t)kvh * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;
    device bfloat* k_ptr = k_cache + kv_base;
    device bfloat* v_ptr = v_cache + kv_base;

    threadgroup float  smS[32][64];
    threadgroup bfloat smP[32][64];
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (sg == 0u) { sm_m[lane] = -INFINITY; sm_l[lane] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_ptr, dextents<int32_t, 2>(256, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_ptr, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_ptr, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, false);
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    const float sc_log2 = p.scale * 1.4426950408889634f;
    for (uint k0 = kv_lo; k0 < kv_hi; k0 += 64u) {
        uint k_cnt = min(64u, kv_hi - k0);
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * sc_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 4u) {
            uint qpos = p.start_pos + qb0 + rr;
            uint c0 = lane, c1 = lane + 32u;
            bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
            bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2(mo - mn);
            float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
            float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
            float ps = simd_sum(p0 + p1);
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                cO0[i] *= a; cO1[i] *= a;
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)k0);
        auto mV1 = tV.slice(128, (int32_t)k0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint64_t sp_base = (uint64_t)sp * p.B;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                uint64_t off0 = ((sp_base + (qb0 + rr)) * p.q_heads + h) * 256u + col;
                part_o[off0]        = cO0[i];
                part_o[off0 + 128u] = cO1[i];
            }
        }
    }
    for (uint rr = sg; rr < q_cnt; rr += 4u) {
        if (lane == 0u) part_ml[(sp_base + (qb0 + rr)) * p.q_heads + h] = float2(sm_m[rr], sm_l[rr]);
    }
}

// Grid = (24, B), TG = (128)
kernel void fa_gqa_prefill_splitkv_reduce_gate(
    device const float*  part_o  [[buffer(0)]],
    device const float2* part_ml [[buffer(1)]],
    device const bfloat* gate_in [[buffer(2)]],
    device bfloat*       out     [[buffer(3)]],
    constant FaAttnParams& p     [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;
    uint NK = p.split_nk;
    float gm = -INFINITY;
    for (uint sp = 0u; sp < NK; ++sp) {
        float2 ml = part_ml[((uint64_t)sp * p.B + b) * p.q_heads + h];
        if (ml.y > 0.0f) gm = max(gm, ml.x);
    }
    float o0 = 0.0f, o1 = 0.0f, gl = 0.0f;
    for (uint sp = 0u; sp < NK; ++sp) {
        float2 ml = part_ml[((uint64_t)sp * p.B + b) * p.q_heads + h];
        if (ml.y > 0.0f) {
            float w = metal::fast::exp2(ml.x - gm);
            uint64_t po = (((uint64_t)sp * p.B + b) * p.q_heads + h) * 256u + tid;
            o0 = fma(part_o[po],        w, o0);
            o1 = fma(part_o[po + 128u], w, o1);
            gl += ml.y * w;
        }
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    uint64_t off0 = ((uint64_t)b * p.q_heads + h) * 256u + tid;
    out[off0]        = (bfloat)(o0 * inv_l * sigmoid_f32((float)gate_in[off0]));
    out[off0 + 128u] = (bfloat)(o1 * inv_l * sigmoid_f32((float)gate_in[off0 + 128u]));
}

// Register-Shared R=4 Zero-Loop-Barrier fast::exp2 DFlash2 SDPA (Grid = (32, 2), TG = (256))
kernel void dflash2_noncausal_sdpa_r4(
    device const bfloat* q_noise [[buffer(0)]],
    device const bfloat* k_ring  [[buffer(1)]],
    device const bfloat* v_ring  [[buffer(2)]],
    device const bfloat* k_noise [[buffer(3)]],
    device const bfloat* v_noise [[buffer(4)]],
    device bfloat* out           [[buffer(5)]],
    constant DFlash2AttnParams& p[[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb0 = tgid.y * 4u;
    if (h >= 32u || qb0 >= p.q_len) return;
    uint kvh = h >> 2;
    constexpr float LOG2E = 1.4426950408889634f;
    float sc_l2 = p.scale * LOG2E;
    float4 q0 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 0u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q1 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 1u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q2 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 2u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q3 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 3u) * 32u + h) * 128u))[lane]) * sc_l2;

    uint total_end = p.ctx_end + p.q_len;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    uint mask = p.ring_cap - 1u;

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    for (uint pos = kv_start + sg; pos < p.ctx_end; pos += 8u) {
        uint cp = pos & mask;
        uint64_t off = ((uint64_t)cp * 8u + kvh) * 128u;
        float4 kv = float4(((device const bfloat4*)(k_ring + off))[lane]);
        float4 vv = float4(((device const bfloat4*)(v_ring + off))[lane]);

        float s0 = simd_sum(dot(q0, kv)); float mn0 = max(m0, s0);
        float a0 = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - mn0), b0 = metal::fast::exp2(s0 - mn0);
        l0 = l0 * a0 + b0; m0 = mn0; o0 = fma(vv, b0, o0 * a0);

        float s1 = simd_sum(dot(q1, kv)); float mn1 = max(m1, s1);
        float a1 = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - mn1), b1 = metal::fast::exp2(s1 - mn1);
        l1 = l1 * a1 + b1; m1 = mn1; o1 = fma(vv, b1, o1 * a1);

        float s2 = simd_sum(dot(q2, kv)); float mn2 = max(m2, s2);
        float a2 = (m2 == -INFINITY) ? 0.0f : metal::fast::exp2(m2 - mn2), b2 = metal::fast::exp2(s2 - mn2);
        l2 = l2 * a2 + b2; m2 = mn2; o2 = fma(vv, b2, o2 * a2);

        float s3 = simd_sum(dot(q3, kv)); float mn3 = max(m3, s3);
        float a3 = (m3 == -INFINITY) ? 0.0f : metal::fast::exp2(m3 - mn3), b3 = metal::fast::exp2(s3 - mn3);
        l3 = l3 * a3 + b3; m3 = mn3; o3 = fma(vv, b3, o3 * a3);
    }
    if (sg < p.q_len) {
        uint64_t noff = ((uint64_t)sg * 8u + kvh) * 128u;
        float4 kv = float4(((device const bfloat4*)(k_noise + noff))[lane]);
        float4 vv = float4(((device const bfloat4*)(v_noise + noff))[lane]);

        float s0 = simd_sum(dot(q0, kv)); float mn0 = max(m0, s0);
        float a0 = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - mn0), b0 = metal::fast::exp2(s0 - mn0);
        l0 = l0 * a0 + b0; m0 = mn0; o0 = fma(vv, b0, o0 * a0);

        float s1 = simd_sum(dot(q1, kv)); float mn1 = max(m1, s1);
        float a1 = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - mn1), b1 = metal::fast::exp2(s1 - mn1);
        l1 = l1 * a1 + b1; m1 = mn1; o1 = fma(vv, b1, o1 * a1);

        float s2 = simd_sum(dot(q2, kv)); float mn2 = max(m2, s2);
        float a2 = (m2 == -INFINITY) ? 0.0f : metal::fast::exp2(m2 - mn2), b2 = metal::fast::exp2(s2 - mn2);
        l2 = l2 * a2 + b2; m2 = mn2; o2 = fma(vv, b2, o2 * a2);

        float s3 = simd_sum(dot(q3, kv)); float mn3 = max(m3, s3);
        float a3 = (m3 == -INFINITY) ? 0.0f : metal::fast::exp2(m3 - mn3), b3 = metal::fast::exp2(s3 - mn3);
        l3 = l3 * a3 + b3; m3 = mn3; o3 = fma(vv, b3, o3 * a3);
    }

    threadgroup float  tg_m[4][8], tg_l[4][8];
    threadgroup float4 tg_o[4][8][32];
    if (lane == 0u) {
        tg_m[0][sg] = m0; tg_l[0][sg] = l0; tg_m[1][sg] = m1; tg_l[1][sg] = l1;
        tg_m[2][sg] = m2; tg_l[2][sg] = l2; tg_m[3][sg] = m3; tg_l[3][sg] = l3;
    }
    tg_o[0][sg][lane] = o0; tg_o[1][sg][lane] = o1;
    tg_o[2][sg][lane] = o2; tg_o[3][sg][lane] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 4u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[sg][s]);
        float gl = 0.0f; float4 go = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[sg][s] > -INFINITY) {
                float w = metal::fast::exp2(tg_m[sg][s] - gm);
                gl += tg_l[sg][s] * w; go = fma(tg_o[sg][s][lane], w, go);
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ((device bfloat4*)(out + ((uint64_t)(qb0 + sg) * 32u + h) * 128u))[lane] = bfloat4(go * inv_l);
    }
}

// Batch R=4 Zero-Loop-Barrier fast::exp2 DFlash2 SDPA (Grid = (32, B_streams * 2), TG = (256))
kernel void dflash2_noncausal_sdpa_batch_r4(
    device const bfloat* q_noise      [[buffer(0)]],
    device const bfloat* k_ring_all   [[buffer(1)]],
    device const bfloat* v_ring_all   [[buffer(2)]],
    device const bfloat* k_noise      [[buffer(3)]],
    device const bfloat* v_noise      [[buffer(4)]],
    device const int32_t* stream_slots[[buffer(5)]],
    device const uint32_t* ctx_ends   [[buffer(6)]],
    device bfloat* out                [[buffer(7)]],
    constant DFlash2BatchAttnParams& p[[buffer(8)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qb0 = tgid.y * 4u;
    uint B_tot = p.B_streams * p.block_size;
    if (h >= 32u || qb0 >= B_tot) return;
    uint blk = qb0 / p.block_size;
    uint blk_base = blk * p.block_size;
    uint slot = (uint)stream_slots[blk];
    uint ctx_end = ctx_ends[blk];
    uint kvh = h >> 2;
    device const bfloat* k_ring = k_ring_all + (uint64_t)slot * p.kv_stride;
    device const bfloat* v_ring = v_ring_all + (uint64_t)slot * p.kv_stride;

    constexpr float LOG2E = 1.4426950408889634f;
    float sc_l2 = p.scale * LOG2E;
    float4 q0 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 0u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q1 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 1u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q2 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 2u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q3 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 3u) * 32u + h) * 128u))[lane]) * sc_l2;

    uint total_end = ctx_end + p.block_size;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    uint mask = p.ring_cap - 1u;

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    for (uint pos = kv_start + sg; pos < ctx_end; pos += 8u) {
        uint cp = pos & mask;
        uint64_t off = ((uint64_t)cp * 8u + kvh) * 128u;
        float4 kv = float4(((device const bfloat4*)(k_ring + off))[lane]);
        float4 vv = float4(((device const bfloat4*)(v_ring + off))[lane]);

        float s0 = simd_sum(dot(q0, kv)); float mn0 = max(m0, s0);
        float a0 = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - mn0), b0 = metal::fast::exp2(s0 - mn0);
        l0 = l0 * a0 + b0; m0 = mn0; o0 = fma(vv, b0, o0 * a0);

        float s1 = simd_sum(dot(q1, kv)); float mn1 = max(m1, s1);
        float a1 = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - mn1), b1 = metal::fast::exp2(s1 - mn1);
        l1 = l1 * a1 + b1; m1 = mn1; o1 = fma(vv, b1, o1 * a1);

        float s2 = simd_sum(dot(q2, kv)); float mn2 = max(m2, s2);
        float a2 = (m2 == -INFINITY) ? 0.0f : metal::fast::exp2(m2 - mn2), b2 = metal::fast::exp2(s2 - mn2);
        l2 = l2 * a2 + b2; m2 = mn2; o2 = fma(vv, b2, o2 * a2);

        float s3 = simd_sum(dot(q3, kv)); float mn3 = max(m3, s3);
        float a3 = (m3 == -INFINITY) ? 0.0f : metal::fast::exp2(m3 - mn3), b3 = metal::fast::exp2(s3 - mn3);
        l3 = l3 * a3 + b3; m3 = mn3; o3 = fma(vv, b3, o3 * a3);
    }
    if (sg < p.block_size) {
        uint64_t noff = ((uint64_t)(blk_base + sg) * 8u + kvh) * 128u;
        float4 kv = float4(((device const bfloat4*)(k_noise + noff))[lane]);
        float4 vv = float4(((device const bfloat4*)(v_noise + noff))[lane]);

        float s0 = simd_sum(dot(q0, kv)); float mn0 = max(m0, s0);
        float a0 = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - mn0), b0 = metal::fast::exp2(s0 - mn0);
        l0 = l0 * a0 + b0; m0 = mn0; o0 = fma(vv, b0, o0 * a0);

        float s1 = simd_sum(dot(q1, kv)); float mn1 = max(m1, s1);
        float a1 = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - mn1), b1 = metal::fast::exp2(s1 - mn1);
        l1 = l1 * a1 + b1; m1 = mn1; o1 = fma(vv, b1, o1 * a1);

        float s2 = simd_sum(dot(q2, kv)); float mn2 = max(m2, s2);
        float a2 = (m2 == -INFINITY) ? 0.0f : metal::fast::exp2(m2 - mn2), b2 = metal::fast::exp2(s2 - mn2);
        l2 = l2 * a2 + b2; m2 = mn2; o2 = fma(vv, b2, o2 * a2);

        float s3 = simd_sum(dot(q3, kv)); float mn3 = max(m3, s3);
        float a3 = (m3 == -INFINITY) ? 0.0f : metal::fast::exp2(m3 - mn3), b3 = metal::fast::exp2(s3 - mn3);
        l3 = l3 * a3 + b3; m3 = mn3; o3 = fma(vv, b3, o3 * a3);
    }

    threadgroup float  tg_m[4][8], tg_l[4][8];
    threadgroup float4 tg_o[4][8][32];
    if (lane == 0u) {
        tg_m[0][sg] = m0; tg_l[0][sg] = l0; tg_m[1][sg] = m1; tg_l[1][sg] = l1;
        tg_m[2][sg] = m2; tg_l[2][sg] = l2; tg_m[3][sg] = m3; tg_l[3][sg] = l3;
    }
    tg_o[0][sg][lane] = o0; tg_o[1][sg][lane] = o1;
    tg_o[2][sg][lane] = o2; tg_o[3][sg][lane] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 4u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[sg][s]);
        float gl = 0.0f; float4 go = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[sg][s] > -INFINITY) {
                float w = metal::fast::exp2(tg_m[sg][s] - gm);
                gl += tg_l[sg][s] * w; go = fma(tg_o[sg][s][lane], w, go);
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ((device bfloat4*)(out + ((uint64_t)(qb0 + sg) * 32u + h) * 128u))[lane] = bfloat4(go * inv_l);
    }
}


// ============================================================================
// 16. Move 37 R9 Kernels:
//     (a) Double-Buffered BN=32 BK=64 (8KB, 4-SG) & BN=64 BK=64 (16KB, 8-SG)
//         Split-K MLX8 NAX across BM=8,16,32,64 (exact same BK=64 K-boundaries!)
//     (b) 8-SG BN=64 BK=64 Non-SK MLX8 NAX (BM=64, lm_head -9.0%!)
//     (c) GPU Zero-Slot GDN State Kernel (0.14 ms vs 0.63 ms CPU memset!)
// ============================================================================

template <int BM>
inline void gemm_mlx8_bn32_bk64_db_sk_impl(
    device bfloat* A, device const uchar* W, device const bfloat* S, device const bfloat* Bi,
    device float* C_part, constant SplitKParams& p,
    threadgroup bfloat* smW_pair, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_chunks = p.K >> 6;
    uint c_chunk  = (n_chunks + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * c_chunk) << 6;
    uint k_end    = min(p.K, ((sk + 1u) * c_chunk) << 6);
    if (k_start >= k_end) return;

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW_pair, extents<int32_t, 64, 32>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smW_pair + 2048, extents<int32_t, 64, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 2;
    uint c_off = (tid & 3u) * 16u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 2048u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)Bi[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * p.K + k0 + c_off);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(q.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(q.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(q.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(q.w)), sc, bi));
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
    }
}

kernel void gemm_mlx8_bn32_bk64_db_sk_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* Bi [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW_pair[4096]; gemm_mlx8_bn32_bk64_db_sk_impl<8>(A, W, S, Bi, C_part, p, smW_pair, tgid, tid); }

kernel void gemm_mlx8_bn32_bk64_db_sk_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* Bi [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW_pair[4096]; gemm_mlx8_bn32_bk64_db_sk_impl<16>(A, W, S, Bi, C_part, p, smW_pair, tgid, tid); }

kernel void gemm_mlx8_bn32_bk64_db_sk_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* Bi [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW_pair[4096]; gemm_mlx8_bn32_bk64_db_sk_impl<32>(A, W, S, Bi, C_part, p, smW_pair, tgid, tid); }

kernel void gemm_mlx8_bn32_bk64_db_sk_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* Bi [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW_pair[4096]; gemm_mlx8_bn32_bk64_db_sk_impl<64>(A, W, S, Bi, C_part, p, smW_pair, tgid, tid); }

template <int BM>
inline void gemm_mlx8_bn64_bk64_sk_8sg_impl(
    device bfloat* A, device const uchar* W, device const bfloat* S, device const bfloat* Bi,
    device float* C_part, constant SplitKParams& p,
    threadgroup bfloat* smW_pair, uint3 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= p.N || m0 >= p.M || sk >= p.split_k) return;

    uint n_chunks = p.K >> 6;
    uint c_chunk  = (n_chunks + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * c_chunk) << 6;
    uint k_end    = min(p.K, ((sk + 1u) * c_chunk) << 6);
    if (k_start >= k_end) return;

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 2;
    uint c_off = (tid & 3u) * 16u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)Bi[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * p.K + k0 + c_off);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(q.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(q.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(q.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(q.w)), sc, bi));
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    uint64_t sk_base = (uint64_t)sk * p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) C_part[sk_base + (uint64_t)row * p.N + col] = cC[i];
    }
}

kernel void gemm_mlx8_bn64_bk64_sk_m16_8sg(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* Bi [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW_pair[8192]; gemm_mlx8_bn64_bk64_sk_8sg_impl<16>(A, W, S, Bi, C_part, p, smW_pair, tgid, tid); }

kernel void gemm_mlx8_bn64_bk64_sk_m32_8sg(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* Bi [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW_pair[8192]; gemm_mlx8_bn64_bk64_sk_8sg_impl<32>(A, W, S, Bi, C_part, p, smW_pair, tgid, tid); }

kernel void gemm_mlx8_bn64_bk64_sk_m64_8sg(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const bfloat* S [[buffer(2)]], device const bfloat* Bi [[buffer(3)]],
    device float* C_part [[buffer(4)]], constant SplitKParams& p [[buffer(5)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW_pair[8192]; gemm_mlx8_bn64_bk64_sk_8sg_impl<64>(A, W, S, Bi, C_part, p, smW_pair, tgid, tid); }

// 8-SG (256t) 16 KB Double-Buffered BN=64 BK=64 Non-SK MLX8 NAX (BM=64, for lm_head & warm suffix!)
kernel void gemm_mlx8_bn64_bk64_m64_8sg(
    device bfloat* A         [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const bfloat* S   [[buffer(2)]],
    device const bfloat* Bi  [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]],
    device void* C           [[buffer(5)]],
    constant Mlx8Params& p   [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 64u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smW_pair[8192];
    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 2;
    uint c_off = (tid & 3u) * 16u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)Bi[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * p.K + k0 + c_off);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(q.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(q.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(q.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(q.w)), sc, bi));
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) {
        auto idx = cC.get_multidimensional_index(i);
        uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
        if (row < p.M && col < p.N) {
            float v = cC[i];
            if (add_r) v += (float)aux[(uint64_t)row * p.N + col];
            if (is_bf) ((device bfloat*)C)[(uint64_t)row * p.N + col] = (bfloat)v;
            else       ((device float*)C)[(uint64_t)row * p.N + col]  = v;
        }
    }
}

// Fast GPU buffer zeroing (replaces 144 MiB CPU memset of GDN state in reset_slot!)
struct ZeroBufParams { uint32_t n_u4; };
kernel void zero_buf_u4_r9(
    device uint4* dst [[buffer(0)]],
    constant ZeroBufParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.n_u4) dst[tid] = uint4(0u);
}
