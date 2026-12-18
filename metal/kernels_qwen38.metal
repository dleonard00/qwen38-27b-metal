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
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint ch = tgid.x * 128u + tid;
    if (ch >= p.conv_dim) return;
    uint r_start = p.row_off + tgid.y * p.toks_per_slot;
    uint r_end   = r_start + p.toks_per_slot;
    uint slot = (p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start];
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
    if (((p.out_buf_mask & 0x80000000u) == 0u) || (tgid.y == 0u)) {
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

// Grid = (B), TG = (64) (48 active threads)
kernel void gdn_precompute_gb(
    device const bfloat* qkvzba [[buffer(0)]], // [B, 16480] (b at +16384, a at +16432)
    device const float* A_log   [[buffer(1)]], // [48] F32
    device const bfloat* dt_bias[[buffer(2)]], // [48] BF16
    device float2* gb_out       [[buffer(3)]], // [B, 48] = (g, beta)
    constant GdnParams& p       [[buffer(4)]],
    uint r                      [[threadgroup_position_in_grid]],
    uint hv                     [[thread_index_in_threadgroup]]
) {
    if (r >= p.B || hv >= 48u) return;
    float neg_exp_A = -metal::precise::exp(A_log[hv]);
    float dtb = (float)dt_bias[hv];
    float b_val = (float)qkvzba[(uint64_t)r * p.stride_all + 16384u + hv];
    float a_val = (float)qkvzba[(uint64_t)r * p.stride_all + 16432u + hv];
    float g = metal::precise::exp(neg_exp_A * softplus_f32(a_val + dtb));
    float beta = sigmoid_f32(b_val);
    gb_out[(uint64_t)r * 48u + hv] = float2(g, beta);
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
    uint r_start = p.row_off + tgid.z * p.toks_per_slot;
    uint r_end   = r_start + p.toks_per_slot;
    uint slot = (p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start];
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
        st += kv * delta;
        float y = simd_sum(dot(st, qv));
        if (lane == 0u && y_out != nullptr) {
            y_out[(uint64_t)r * 6144u + hv * 128u + dv] = (bfloat)y;
        }
    }
    if (((p.out_buf_mask & 0x80000000u) == 0u) || (tgid.z == 0u)) {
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
    uint r_start = p.row_off + tgid.z * p.toks_per_slot;
    uint r_end   = r_start + p.toks_per_slot;
    uint slot = (p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start];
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
    if (((p.out_buf_mask & 0x80000000u) == 0u) || (tgid.z == 0u)) {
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
    uint r_start = p.row_off + tgid.z * p.toks_per_slot;
    uint r_end   = r_start + p.toks_per_slot;
    uint slot = (p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start];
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

// RMSNormGated(y, z, norm_w_f32, silu) -> out [B, 6144]
// Grid = (48, B), TG = (128)
kernel void gdn_norm_gate(
    device const bfloat* y_in   [[buffer(0)]], // [B, 48, 128]
    device const bfloat* qkvzba [[buffer(1)]], // [B, 16480] (z at +10240)
    device const float* norm_w  [[buffer(2)]], // [128] F32 (1-centered!)
    device bfloat* out          [[buffer(3)]], // [B, 6144]
    constant GdnParams& p       [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x, r = tgid.y;
    if (hv >= 48u || r >= p.B) return;
    uint off = hv * 128u + tid;
    float yv = (float)y_in[(uint64_t)r * 6144u + off];
    float zv = (float)qkvzba[(uint64_t)r * p.stride_all + 10240u + off];
    threadgroup float sbuf[4];
    float ss = block_sum<128>(yv * yv, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    float res = (yv * inv * norm_w[tid]) * silu_f32(zv);
    out[(uint64_t)r * 6144u + off] = (bfloat)res;
}

// ============================================================================
// 6. Full Attention (24 Q heads, 4 KV heads, HD=256, output gate=sigmoid, RoPE 64)
//    Head-major KV cache: [MAX_SLOTS, 4, max_ctx, 256] for direct-device NAX FA2!
// ============================================================================

struct FaPrepParams {
    uint32_t B, q_heads, kv_heads, head_dim, qkv_dim, max_ctx, q_head_major;
    uint32_t slot_stride; // 4 * max_ctx * 256
    float rope_theta, eps;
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
    device bfloat* k_cache         [[buffer(7)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device bfloat* v_cache         [[buffer(8)]], // [MAX_SLOTS, 4, max_ctx, 256]
    constant FaPrepParams& p       [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint hb = tgid.x, b = tgid.y;
    if (b >= p.B || hb >= p.q_heads + p.kv_heads) return;
    uint pos = pos_ids[b];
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
            float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 64.0f);
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        uint64_t qrow = p.q_head_major ? ((uint64_t)hb * p.B + b) : ((uint64_t)b * p.q_heads + hb);
        q_out[qrow * 256u + tid] = (bfloat)ov;
    } else {
        uint kvh = hb - p.q_heads;
        uint slot = (uint)slot_ids[b];
        device const bfloat* kp = qkv + (uint64_t)b * p.qkv_dim + 12288u + kvh * 256u;
        device const bfloat* vp = qkv + (uint64_t)b * p.qkv_dim + 13312u + kvh * 256u;
        uint64_t kv_off = (uint64_t)slot * p.slot_stride + ((uint64_t)kvh * p.max_ctx + pos) * 256u;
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
            float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 64.0f);
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        k_cache[kv_off + tid] = (bfloat)ov;
    }
}

struct FaAttnParams {
    uint32_t B, start_pos, slot, q_heads, kv_heads, max_ctx, slot_stride;
    float scale; // 1 / sqrt(256) = 0.0625
};

// High-occupancy Decode / Verify SDPA + fused * sigmoid(gate): 8 SGs (256t), 8 dims/lane!
// Grid = (24, B), TG = (256)
kernel void fa_gqa_decode_sdpa_gate(
    device const bfloat* q_in      [[buffer(0)]], // [B, 24, 256]
    device const bfloat* gate_in   [[buffer(1)]], // [B, 24, 256]
    device const bfloat* k_cache   [[buffer(2)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device const bfloat* v_cache   [[buffer(3)]], // [MAX_SLOTS, 4, max_ctx, 256]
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

    device const bfloat* kb = k_cache + (uint64_t)slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;
    device const bfloat* vb = v_cache + (uint64_t)slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;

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
    uint pos = pos_ids[b];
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
            float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 64.0f);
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
            float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 64.0f);
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        if (br == 0u) {
            uint slot = (uint)slot_ids[b];
            uint64_t kv_off = (uint64_t)slot * p.slot_stride + ((uint64_t)kvh * p.max_ctx + pos) * 256u;
            v_cache[kv_off + tid] = vp[tid];
            k_cache[kv_off + tid] = (bfloat)ov;
        } else {
            uint64_t toff = (((uint64_t)(br - 1u) * p.kv_heads + kvh) * 8u + k_in_br) * 256u;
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
    uint kv_end = p.start_pos;

    device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)b * p.q_heads + h) * 256u);
    float4 q0 = float4(qp[lane * 2u + 0u]) * p.scale;
    float4 q1 = float4(qp[lane * 2u + 1u]) * p.scale;

    device const bfloat* kb = k_cache + (uint64_t)slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;
    device const bfloat* vb = v_cache + (uint64_t)slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;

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
    if (sg <= k_in_br) {
        device const bfloat4* kp;
        device const bfloat4* vp;
        if (br == 0u) {
            uint pos = p.start_pos + sg;
            kp = (device const bfloat4*)(kb + (uint64_t)pos * 256u);
            vp = (device const bfloat4*)(vb + (uint64_t)pos * 256u);
        } else {
            uint64_t toff = (((uint64_t)(br - 1u) * p.kv_heads + kvh) * 8u + sg) * 256u;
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
    device bfloat* k_base = k_cache + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;
    device bfloat* v_base = v_cache + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;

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

    for (uint k0 = 0u; k0 < kv_end; k0 += 64u) {
        uint k_cnt = min(64u, kv_end - k0);
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * p.scale;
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
            float alpha = (mo == -INFINITY) ? 0.0f : exp(mo - mn);
            float p0 = v0 ? exp(s0 - mn) : 0.0f;
            float p1 = v1 ? exp(s1 - mn) : 0.0f;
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
struct GatherPredParams { uint32_t B_streams, H; };
kernel void dflash2_gather_pred_rows(
    device const bfloat* src       [[buffer(0)]], // [B_streams * 8, H]
    device bfloat* dst             [[buffer(1)]], // [B_streams * 7, H]
    constant GatherPredParams& p   [[buffer(2)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint total = p.B_streams * 7u;
    if (tgid >= total) return;
    uint blk = tgid / 7u;
    uint k   = tgid % 7u;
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

// Fused MLX8 Gate + Up + SiLU (B=1..8): uses precomputed x_hsum!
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
        uint4 gq0 = *(device const uint4*)(gw + k);
        uint4 gq1 = *(device const uint4*)(gw + k + 16u);
        uint4 uq0 = *(device const uint4*)(uw + k);
        uint4 uq1 = *(device const uint4*)(uw + k + 16u);
        float4 g0 = float4(as_type<uchar4>(gq0.x)), g1 = float4(as_type<uchar4>(gq0.y)),
               g2 = float4(as_type<uchar4>(gq0.z)), g3 = float4(as_type<uchar4>(gq0.w)),
               g4 = float4(as_type<uchar4>(gq1.x)), g5 = float4(as_type<uchar4>(gq1.y)),
               g6 = float4(as_type<uchar4>(gq1.z)), g7 = float4(as_type<uchar4>(gq1.w));
        float4 u0 = float4(as_type<uchar4>(uq0.x)), u1 = float4(as_type<uchar4>(uq0.y)),
               u2 = float4(as_type<uchar4>(uq0.z)), u3 = float4(as_type<uchar4>(uq0.w)),
               u4 = float4(as_type<uchar4>(uq1.x)), u5 = float4(as_type<uchar4>(uq1.y)),
               u6 = float4(as_type<uchar4>(uq1.z)), u7 = float4(as_type<uchar4>(uq1.w));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1], x45 = xp[2], x67 = xp[3];
            float4 fx0 = float4(as_type<bfloat4>(x01.x)), fx1 = float4(as_type<bfloat4>(x01.y));
            float4 fx2 = float4(as_type<bfloat4>(x23.x)), fx3 = float4(as_type<bfloat4>(x23.y));
            float4 fx4 = float4(as_type<bfloat4>(x45.x)), fx5 = float4(as_type<bfloat4>(x45.y));
            float4 fx6 = float4(as_type<bfloat4>(x67.x)), fx7 = float4(as_type<bfloat4>(x67.y));
            float sx = x_hsum[(uint64_t)(b0 + i) * K32 + hg];
            float tg = dot(g0,fx0)+dot(g1,fx1)+dot(g2,fx2)+dot(g3,fx3)+dot(g4,fx4)+dot(g5,fx5)+dot(g6,fx6)+dot(g7,fx7);
            float tu = dot(u0,fx0)+dot(u1,fx1)+dot(u2,fx2)+dot(u3,fx3)+dot(u4,fx4)+dot(u5,fx5)+dot(u6,fx6)+dot(u7,fx7);
            ag[i] = fma(tg, gsc, fma(sx, gbi, ag[i]));
            au[i] = fma(tu, usc, fma(sx, ubi, au[i]));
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
