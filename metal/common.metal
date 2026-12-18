#ifndef MIMO_METAL_COMMON_H
#define MIMO_METAL_COMMON_H

#include <metal_stdlib>
using namespace metal;

// Exact OCP MXFP4 E2M1 pair LUT: 256 packed bytes -> half2(lo_nibble, hi_nibble) (1 KiB L0 const cache)
#define FP4_PAIR_ROW(H) \
    half2( 0.0h, H), half2( 0.5h, H), half2( 1.0h, H), half2( 1.5h, H), \
    half2( 2.0h, H), half2( 3.0h, H), half2( 4.0h, H), half2( 6.0h, H), \
    half2(-0.0h, H), half2(-0.5h, H), half2(-1.0h, H), half2(-1.5h, H), \
    half2(-2.0h, H), half2(-3.0h, H), half2(-4.0h, H), half2(-6.0h, H)

constant constexpr half2 FP4_PAIR_H[256] = {
    FP4_PAIR_ROW( 0.0h), FP4_PAIR_ROW( 0.5h), FP4_PAIR_ROW( 1.0h), FP4_PAIR_ROW( 1.5h),
    FP4_PAIR_ROW( 2.0h), FP4_PAIR_ROW( 3.0h), FP4_PAIR_ROW( 4.0h), FP4_PAIR_ROW( 6.0h),
    FP4_PAIR_ROW(-0.0h), FP4_PAIR_ROW(-0.5h), FP4_PAIR_ROW(-1.0h), FP4_PAIR_ROW(-1.5h),
    FP4_PAIR_ROW(-2.0h), FP4_PAIR_ROW(-3.0h), FP4_PAIR_ROW(-4.0h), FP4_PAIR_ROW(-6.0h)
};

// Exact OCP FP8 E4M3FN LUT: 256 bytes -> half (512 B L0 const cache, 100% bit-exact!)
constant constexpr half FP8_E4M3_H[256] = {
              0.0h,   0.001953125h,    0.00390625h,   0.005859375h,     0.0078125h,   0.009765625h,    0.01171875h,   0.013671875h,
         0.015625h,   0.017578125h,    0.01953125h,   0.021484375h,     0.0234375h,   0.025390625h,    0.02734375h,   0.029296875h,
          0.03125h,    0.03515625h,     0.0390625h,    0.04296875h,      0.046875h,    0.05078125h,     0.0546875h,    0.05859375h,
           0.0625h,     0.0703125h,      0.078125h,     0.0859375h,       0.09375h,     0.1015625h,      0.109375h,     0.1171875h,
            0.125h,      0.140625h,       0.15625h,      0.171875h,        0.1875h,      0.203125h,       0.21875h,      0.234375h,
             0.25h,       0.28125h,        0.3125h,       0.34375h,         0.375h,       0.40625h,        0.4375h,       0.46875h,
              0.5h,        0.5625h,         0.625h,        0.6875h,          0.75h,        0.8125h,         0.875h,        0.9375h,
              1.0h,         1.125h,          1.25h,         1.375h,           1.5h,         1.625h,          1.75h,         1.875h,
              2.0h,          2.25h,           2.5h,          2.75h,           3.0h,          3.25h,           3.5h,          3.75h,
              4.0h,           4.5h,           5.0h,           5.5h,           6.0h,           6.5h,           7.0h,           7.5h,
              8.0h,           9.0h,          10.0h,          11.0h,          12.0h,          13.0h,          14.0h,          15.0h,
             16.0h,          18.0h,          20.0h,          22.0h,          24.0h,          26.0h,          28.0h,          30.0h,
             32.0h,          36.0h,          40.0h,          44.0h,          48.0h,          52.0h,          56.0h,          60.0h,
             64.0h,          72.0h,          80.0h,          88.0h,          96.0h,         104.0h,         112.0h,         120.0h,
            128.0h,         144.0h,         160.0h,         176.0h,         192.0h,         208.0h,         224.0h,         240.0h,
            256.0h,         288.0h,         320.0h,         352.0h,         384.0h,         416.0h,         448.0h,           0.0h,
             -0.0h,  -0.001953125h,   -0.00390625h,  -0.005859375h,    -0.0078125h,  -0.009765625h,   -0.01171875h,  -0.013671875h,
        -0.015625h,  -0.017578125h,   -0.01953125h,  -0.021484375h,    -0.0234375h,  -0.025390625h,   -0.02734375h,  -0.029296875h,
         -0.03125h,   -0.03515625h,    -0.0390625h,   -0.04296875h,     -0.046875h,   -0.05078125h,    -0.0546875h,   -0.05859375h,
          -0.0625h,    -0.0703125h,     -0.078125h,    -0.0859375h,      -0.09375h,    -0.1015625h,     -0.109375h,    -0.1171875h,
           -0.125h,     -0.140625h,      -0.15625h,     -0.171875h,       -0.1875h,     -0.203125h,      -0.21875h,     -0.234375h,
            -0.25h,      -0.28125h,       -0.3125h,      -0.34375h,        -0.375h,      -0.40625h,       -0.4375h,      -0.46875h,
             -0.5h,       -0.5625h,        -0.625h,       -0.6875h,         -0.75h,       -0.8125h,        -0.875h,       -0.9375h,
             -1.0h,        -1.125h,         -1.25h,        -1.375h,          -1.5h,        -1.625h,         -1.75h,        -1.875h,
             -2.0h,         -2.25h,          -2.5h,         -2.75h,          -3.0h,         -3.25h,          -3.5h,         -3.75h,
             -4.0h,          -4.5h,          -5.0h,          -5.5h,          -6.0h,          -6.5h,          -7.0h,          -7.5h,
             -8.0h,          -9.0h,         -10.0h,         -11.0h,         -12.0h,         -13.0h,         -14.0h,         -15.0h,
            -16.0h,         -18.0h,         -20.0h,         -22.0h,         -24.0h,         -26.0h,         -28.0h,         -30.0h,
            -32.0h,         -36.0h,         -40.0h,         -44.0h,         -48.0h,         -52.0h,         -56.0h,         -60.0h,
            -64.0h,         -72.0h,         -80.0h,         -88.0h,         -96.0h,        -104.0h,        -112.0h,        -120.0h,
           -128.0h,        -144.0h,        -160.0h,        -176.0h,        -192.0h,        -208.0h,        -224.0h,        -240.0h,
           -256.0h,        -288.0h,        -320.0h,        -352.0h,        -384.0h,        -416.0h,        -448.0h,           0.0h,
};

// Fast half4 FP8 E4M3FN unpack via 512B L0 constant cache LUT
inline half4 fp8_unpack4_h(uint w32) {
    uchar4 b = as_type<uchar4>(w32);
    return half4(FP8_E4M3_H[b.x], FP8_E4M3_H[b.y], FP8_E4M3_H[b.z], FP8_E4M3_H[b.w]);
}

// Fast native half4 dot product of 8 FP4 nibbles with 8 halfs (2x ALU throughput on Apple Silicon!)
inline float fp4_dot8_h4(uint p32, half4 x0, half4 x1) {
    uchar4 b = as_type<uchar4>(p32);
    half4 w0 = half4(FP4_PAIR_H[b.x], FP4_PAIR_H[b.y]);
    half4 w1 = half4(FP4_PAIR_H[b.z], FP4_PAIR_H[b.w]);
    return (float)dot(w0, x0) + (float)dot(w1, x1);
}

// Exact Q4_0 signed [-8..7] pair LUT: 256 packed bytes -> half2(lo - 8, hi - 8) (1 KiB L0 const cache)
#define Q4_PAIR_ROW(H) \
    half2(-8.0h, H), half2(-7.0h, H), half2(-6.0h, H), half2(-5.0h, H), \
    half2(-4.0h, H), half2(-3.0h, H), half2(-2.0h, H), half2(-1.0h, H), \
    half2( 0.0h, H), half2( 1.0h, H), half2( 2.0h, H), half2( 3.0h, H), \
    half2( 4.0h, H), half2( 5.0h, H), half2( 6.0h, H), half2( 7.0h, H)

constant constexpr half2 Q4_PAIR_H[256] = {
    Q4_PAIR_ROW(-8.0h), Q4_PAIR_ROW(-7.0h), Q4_PAIR_ROW(-6.0h), Q4_PAIR_ROW(-5.0h),
    Q4_PAIR_ROW(-4.0h), Q4_PAIR_ROW(-3.0h), Q4_PAIR_ROW(-2.0h), Q4_PAIR_ROW(-1.0h),
    Q4_PAIR_ROW( 0.0h), Q4_PAIR_ROW( 1.0h), Q4_PAIR_ROW( 2.0h), Q4_PAIR_ROW( 3.0h),
    Q4_PAIR_ROW( 4.0h), Q4_PAIR_ROW( 5.0h), Q4_PAIR_ROW( 6.0h), Q4_PAIR_ROW( 7.0h)
};

inline float q4_dot8_f4(uint p32, float4 x0, float4 x1) {
    uchar4 b = as_type<uchar4>(p32);
    float4 w0 = float4(half4(Q4_PAIR_H[b.x], Q4_PAIR_H[b.y]));
    float4 w1 = float4(half4(Q4_PAIR_H[b.z], Q4_PAIR_H[b.w]));
    return dot(w0, x0) + dot(w1, x1);
}

// Exact OCP MXFP4 UE8M0 scale decode: 2^(e8m0 - 127)
inline float ue8m0_to_float(uchar e8m0) {
    if (e8m0 == 0u) return 5.87747175e-39f;
    if (e8m0 == 255u) return 0.0f;
    return as_type<float>((uint)e8m0 << 23);
}

// Dot product of 8 FP4 nibbles (packed uint32) with 8 floats (1 KiB half2 LUT!)
inline float fp4_dot8_f4(uint p32, float4 x0, float4 x1) {
    uchar4 b = as_type<uchar4>(p32);
    float4 w0 = float4(half4(FP4_PAIR_H[b.x], FP4_PAIR_H[b.y]));
    float4 w1 = float4(half4(FP4_PAIR_H[b.z], FP4_PAIR_H[b.w]));
    return dot(w0, x0) + dot(w1, x1);
}

// Zero-LUT exact bitwise OCP FP8 E4M3FN unpack: 4 bytes -> float4 (100% bit-exact for all 254 finite values!)
inline float4 fp8_unpack4(uint w32) {
    ushort4 b = ushort4(w32 & 0xFFu, (w32 >> 8) & 0xFFu, (w32 >> 16) & 0xFFu, w32 >> 24);
    ushort4 s = (b & 0x80u) << 8;
    ushort4 em = b & 0x7Fu;
    half4 norm = as_type<half4>(ushort4(s | ((em << 7) + 0x2000u)));
    half4 sub  = as_type<half4>(ushort4(s | (0x2400u | (em << 7)))) - as_type<half4>(ushort4(s | 0x2400u));
    return float4(select(norm, sub, em < 8u));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float silu_f32(float x) {
    return x / (1.0f + metal::precise::exp(-x));
}

// Apple M5 Ultra UltraFusion dual-die memory-controller striping bijection (32 bands)
inline uint stripe_tile_id(uint tgid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tgid;
    uint q = num_tiles / S;
    uint r = num_tiles - q * S;
    uint col = tgid % S;
    uint row = tgid / S;
    return col * q + min(col, r) + row;
}

template <int TG>
inline float block_sum(float v, threadgroup float* buf, uint lane, uint sg) {
    v = simd_sum(v);
    if (TG > 32) {
        if (lane == 0u) buf[sg] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = simd_sum(lane < (uint)(TG / 32) ? buf[lane] : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return v;
}

#endif // MIMO_METAL_COMMON_H
