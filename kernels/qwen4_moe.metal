#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define QWEN4_HAS_MPP_NAX 1
#else
#define QWEN4_HAS_MPP_NAX 0
#endif

static inline float bf16_to_f32(ushort bits) {
    return as_type<float>((uint)bits << 16);
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float fast_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline float simd_reduce_sum_xor(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// Deterministic +/-1 column sign hash matching `photon_int8.metal` & `int8_kernels.zig` bit-for-bit!
static inline float hadamard_sign_f32(uint col, uint seed) {
    uint h = (col ^ seed) * 0x9E3779B1u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return ((h & 1u) != 0u) ? -1.0f : 1.0f;
}

// 100% in-register normalized 256-point Walsh-Hadamard transform (H_256 / 16):
// 32 lanes x 8 elements/lane (zero TG memory, zero spills).
static inline void fwht256_in_register(thread float (&v)[8], uint simd_lane) {
    // Stage 1: stride 1
    {
        float a0 = v[0], b0 = v[1]; v[0] = a0 + b0; v[1] = a0 - b0;
        float a1 = v[2], b1 = v[3]; v[2] = a1 + b1; v[3] = a1 - b1;
        float a2 = v[4], b2 = v[5]; v[4] = a2 + b2; v[5] = a2 - b2;
        float a3 = v[6], b3 = v[7]; v[6] = a3 + b3; v[7] = a3 - b3;
    }
    // Stage 2: stride 2
    {
        float a0 = v[0], b0 = v[2]; v[0] = a0 + b0; v[2] = a0 - b0;
        float a1 = v[1], b1 = v[3]; v[1] = a1 + b1; v[3] = a1 - b1;
        float a2 = v[4], b2 = v[6]; v[4] = a2 + b2; v[6] = a2 - b2;
        float a3 = v[5], b3 = v[7]; v[5] = a3 + b3; v[7] = a3 - b3;
    }
    // Stage 3: stride 4
    {
        float a0 = v[0], b0 = v[4]; v[0] = a0 + b0; v[4] = a0 - b0;
        float a1 = v[1], b1 = v[5]; v[1] = a1 + b1; v[5] = a1 - b1;
        float a2 = v[2], b2 = v[6]; v[2] = a2 + b2; v[6] = a2 - b2;
        float a3 = v[3], b3 = v[7]; v[3] = a3 + b3; v[7] = a3 - b3;
    }
    // Stages 4..8: inter-lane butterflies across simd_lane (masks 1, 2, 4, 8, 16)
    #pragma clang loop unroll(full)
    for (uint shift = 0u; shift < 5u; ++shift) {
        const ushort mask = (ushort)(1u << shift);
        const bool upper = ((simd_lane & mask) != 0u);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            const float x = v[i];
            const float p = simd_shuffle_xor(x, mask);
            v[i] = upper ? (p - x) : (x + p);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        v[i] *= 0.0625f;
    }
}

// Fast 16-element dot product: 4 x float4 against 16 packed signed int8 weights in uint4.
static inline float dot_f32x16_u4(float4 xv0, float4 xv1, float4 xv2, float4 xv3, uint4 w4) {
    const float4 w0 = float4(as_type<char4>(w4.x));
    const float4 w1 = float4(as_type<char4>(w4.y));
    const float4 w2 = float4(as_type<char4>(w4.z));
    const float4 w3 = float4(as_type<char4>(w4.w));
    return (dot(xv0, w0) + dot(xv1, w1)) + (dot(xv2, w2) + dot(xv3, w3));
}

// Canonical HINT4L (`NF4_I8` B256) 16-entry symmetric Gaussian codebook in `constant` address space
// (NEVER thread-local, avoiding AGX stack spills on runtime nibble indexing!).
constant float HINT4L_NF4_F32[16] = {
    -127.0f, -96.0f, -74.0f, -56.0f, -41.0f, -28.0f, -16.0f, -5.0f,
       5.0f,  16.0f,  28.0f,  41.0f,  56.0f,  74.0f,  96.0f, 127.0f
};

constant int8_t HINT4L_NF4_I8[16] = {
    -127, -96, -74, -56, -41, -28, -16, -5,
       5,  16,  28,  41,  56,  74,  96, 127
};

// Exact 4-step midpoint search matching CPU `quantizeNf4Nibble` bit-for-bit.
static inline uchar nf4_quantize_nibble(float v) {
    if (v > 0.0f) {
        if (v > 48.5f) {
            return (v > 85.0f) ? ((v > 111.5f) ? 15u : 14u) : ((v > 65.0f) ? 13u : 12u);
        } else {
            return (v > 22.0f) ? ((v > 34.5f) ? 11u : 10u) : ((v > 10.5f) ? 9u : 8u);
        }
    } else {
        if (v > -48.5f) {
            return (v > -22.0f) ? ((v > -10.5f) ? 7u : 6u) : ((v > -34.5f) ? 5u : 4u);
        } else {
            return (v > -85.0f) ? ((v > -65.0f) ? 3u : 2u) : ((v > -111.5f) ? 1u : 0u);
        }
    }
}

// Fast 8-element dot product: 2 x float4 against 8 packed NF4 nibbles in 1 uint (4 bytes).
static inline float dot_f32x8_nf4_u32(float4 xv0, float4 xv1, uint w) {
    const float4 w0 = float4(
        HINT4L_NF4_F32[ w        & 0xFu],
        HINT4L_NF4_F32[(w >>  4) & 0xFu],
        HINT4L_NF4_F32[(w >>  8) & 0xFu],
        HINT4L_NF4_F32[(w >> 12) & 0xFu]);
    const float4 w1 = float4(
        HINT4L_NF4_F32[(w >> 16) & 0xFu],
        HINT4L_NF4_F32[(w >> 20) & 0xFu],
        HINT4L_NF4_F32[(w >> 24) & 0xFu],
        HINT4L_NF4_F32[(w >> 28) & 0xFu]);
    return dot(xv0, w0) + dot(xv1, w1);
}

// Fast 32-element dot product: streams 8 x float4 from `x4 + x_off` against 32 NF4 nibbles in `uint4 w4` (16 bytes).
static inline float dot_f32x32_nf4_u4(device const float4* x4, uint x_off, uint4 w4) {
    float acc = dot_f32x8_nf4_u32(x4[x_off + 0u], x4[x_off + 1u], w4.x);
    acc += dot_f32x8_nf4_u32(x4[x_off + 2u], x4[x_off + 3u], w4.y);
    acc += dot_f32x8_nf4_u32(x4[x_off + 4u], x4[x_off + 5u], w4.z);
    acc += dot_f32x8_nf4_u32(x4[x_off + 6u], x4[x_off + 7u], w4.w);
    return acc;
}

// Unpacks 32 NF4 nibbles from `uint4 w4` (16 bytes) into 32 contiguous `int8_t`s in threadgroup memory.
static inline void unpack_nf4_u4_to_tg_i8(uint4 w4, threadgroup int8_t* dst) {
    const char4 c0 = char4(
        HINT4L_NF4_I8[ w4.x        & 0xFu], HINT4L_NF4_I8[(w4.x >>  4) & 0xFu],
        HINT4L_NF4_I8[(w4.x >>  8) & 0xFu], HINT4L_NF4_I8[(w4.x >> 12) & 0xFu]);
    const char4 c1 = char4(
        HINT4L_NF4_I8[(w4.x >> 16) & 0xFu], HINT4L_NF4_I8[(w4.x >> 20) & 0xFu],
        HINT4L_NF4_I8[(w4.x >> 24) & 0xFu], HINT4L_NF4_I8[(w4.x >> 28) & 0xFu]);
    const char4 c2 = char4(
        HINT4L_NF4_I8[ w4.y        & 0xFu], HINT4L_NF4_I8[(w4.y >>  4) & 0xFu],
        HINT4L_NF4_I8[(w4.y >>  8) & 0xFu], HINT4L_NF4_I8[(w4.y >> 12) & 0xFu]);
    const char4 c3 = char4(
        HINT4L_NF4_I8[(w4.y >> 16) & 0xFu], HINT4L_NF4_I8[(w4.y >> 20) & 0xFu],
        HINT4L_NF4_I8[(w4.y >> 24) & 0xFu], HINT4L_NF4_I8[(w4.y >> 28) & 0xFu]);
    *reinterpret_cast<threadgroup uint4*>(dst) = uint4(
        as_type<uint>(c0), as_type<uint>(c1), as_type<uint>(c2), as_type<uint>(c3));

    const char4 c4 = char4(
        HINT4L_NF4_I8[ w4.z        & 0xFu], HINT4L_NF4_I8[(w4.z >>  4) & 0xFu],
        HINT4L_NF4_I8[(w4.z >>  8) & 0xFu], HINT4L_NF4_I8[(w4.z >> 12) & 0xFu]);
    const char4 c5 = char4(
        HINT4L_NF4_I8[(w4.z >> 16) & 0xFu], HINT4L_NF4_I8[(w4.z >> 20) & 0xFu],
        HINT4L_NF4_I8[(w4.z >> 24) & 0xFu], HINT4L_NF4_I8[(w4.z >> 28) & 0xFu]);
    const char4 c6 = char4(
        HINT4L_NF4_I8[ w4.w        & 0xFu], HINT4L_NF4_I8[(w4.w >>  4) & 0xFu],
        HINT4L_NF4_I8[(w4.w >>  8) & 0xFu], HINT4L_NF4_I8[(w4.w >> 12) & 0xFu]);
    const char4 c7 = char4(
        HINT4L_NF4_I8[(w4.w >> 16) & 0xFu], HINT4L_NF4_I8[(w4.w >> 20) & 0xFu],
        HINT4L_NF4_I8[(w4.w >> 24) & 0xFu], HINT4L_NF4_I8[(w4.w >> 28) & 0xFu]);
    *reinterpret_cast<threadgroup uint4*>(dst + 16) = uint4(
        as_type<uint>(c4), as_type<uint>(c5), as_type<uint>(c6), as_type<uint>(c7));
}

// ============================================================================
// 1. GPU Streaming Weight Converters (MLX Affine-U8-G64 & BF16 -> HINT8-B256)
// ============================================================================

struct ConvertHint8Params {
    uint num_experts;
    uint rows_per_expert;
    uint cols;
    uint num_blocks; // cols / 256
    uint groups;     // cols / 64
    uint seed;
    uint _pad0;
    uint _pad1;
};

// Converts MLX Affine-U8-G64 `[num_experts * rows_per_expert, cols]` into
// HINT8-B256 `i8 [total_rows, cols]` + per-expert block-major `f32 [num_experts, num_blocks, rows_per_expert]`.
// Grid: (num_blocks, ceil(total_rows / 4), 1), TG: (128, 1, 1) -> 1 SG per (row, 256-block).
kernel void qwen4_a8g64_to_hint8_b256(
    device const uchar* src_w         [[buffer(0)]],
    device const ushort* src_s        [[buffer(1)]],
    device const ushort* src_b        [[buffer(2)]],
    device char* dst_w                [[buffer(3)]],
    device float* dst_s               [[buffer(4)]],
    constant ConvertHint8Params& p    [[buffer(5)]],
    uint2 tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint g = tg_id.x;
    const uint abs_row = tg_id.y * 4u + simd_id;
    const uint total_rows = p.num_experts * p.rows_per_expert;
    if (g >= p.num_blocks || abs_row >= total_rows) return;

    const uint e = abs_row / p.rows_per_expert;
    const uint r = abs_row - e * p.rows_per_expert;
    const uint col_base = g * 256u + simd_lane * 8u;
    const uint affine_g = g * 4u + (simd_lane >> 3); // 8 lanes per 64-elem affine group

    const ulong w_off = (ulong)abs_row * (ulong)p.cols + (ulong)col_base;
    const ulong sb_off = (ulong)abs_row * (ulong)p.groups + (ulong)affine_g;
    const float sc = bf16_to_f32(src_s[sb_off]);
    const float bi = bf16_to_f32(src_b[sb_off]);

    const uchar4 u0 = *reinterpret_cast<device const uchar4*>(src_w + w_off);
    const uchar4 u1 = *reinterpret_cast<device const uchar4*>(src_w + w_off + 4u);
    const float4 f0 = fma(float4(u0), sc, bi);
    const float4 f1 = fma(float4(u1), sc, bi);

    float v[8] = {
        f0.x * hadamard_sign_f32(col_base + 0u, p.seed),
        f0.y * hadamard_sign_f32(col_base + 1u, p.seed),
        f0.z * hadamard_sign_f32(col_base + 2u, p.seed),
        f0.w * hadamard_sign_f32(col_base + 3u, p.seed),
        f1.x * hadamard_sign_f32(col_base + 4u, p.seed),
        f1.y * hadamard_sign_f32(col_base + 5u, p.seed),
        f1.z * hadamard_sign_f32(col_base + 6u, p.seed),
        f1.w * hadamard_sign_f32(col_base + 7u, p.seed),
    };
    fwht256_in_register(v, simd_lane);

    float amax = max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))),
                     max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7]))));
    amax = simd_max(amax);
    const float scale = amax / 127.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    char4 q0 = char4(
        (char)clamp(rint(v[0] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[1] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[2] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[3] * inv_scale), -127.0f, 127.0f));
    char4 q1 = char4(
        (char)clamp(rint(v[4] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[5] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[6] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[7] * inv_scale), -127.0f, 127.0f));
    *reinterpret_cast<device char4*>(dst_w + w_off) = q0;
    *reinterpret_cast<device char4*>(dst_w + w_off + 4u) = q1;

    if (simd_lane == 0u) {
        const ulong s_off = ((ulong)e * (ulong)p.num_blocks + (ulong)g) * (ulong)p.rows_per_expert + (ulong)r;
        dst_s[s_off] = scale;
    }
}

// Converts BF16 `[num_experts * rows_per_expert, cols]` into HINT8-B256.
kernel void qwen4_bf16_to_hint8_b256(
    device const ushort* src_bf16     [[buffer(0)]],
    device char* dst_w                [[buffer(1)]],
    device float* dst_s               [[buffer(2)]],
    constant ConvertHint8Params& p    [[buffer(3)]],
    uint2 tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint g = tg_id.x;
    const uint abs_row = tg_id.y * 4u + simd_id;
    const uint total_rows = p.num_experts * p.rows_per_expert;
    if (g >= p.num_blocks || abs_row >= total_rows) return;

    const uint e = abs_row / p.rows_per_expert;
    const uint r = abs_row - e * p.rows_per_expert;
    const uint col_base = g * 256u + simd_lane * 8u;
    const ulong off = (ulong)abs_row * (ulong)p.cols + (ulong)col_base;

    const ushort4 b0 = *reinterpret_cast<device const ushort4*>(src_bf16 + off);
    const ushort4 b1 = *reinterpret_cast<device const ushort4*>(src_bf16 + off + 4u);

    float v[8] = {
        bf16_to_f32(b0.x) * hadamard_sign_f32(col_base + 0u, p.seed),
        bf16_to_f32(b0.y) * hadamard_sign_f32(col_base + 1u, p.seed),
        bf16_to_f32(b0.z) * hadamard_sign_f32(col_base + 2u, p.seed),
        bf16_to_f32(b0.w) * hadamard_sign_f32(col_base + 3u, p.seed),
        bf16_to_f32(b1.x) * hadamard_sign_f32(col_base + 4u, p.seed),
        bf16_to_f32(b1.y) * hadamard_sign_f32(col_base + 5u, p.seed),
        bf16_to_f32(b1.z) * hadamard_sign_f32(col_base + 6u, p.seed),
        bf16_to_f32(b1.w) * hadamard_sign_f32(col_base + 7u, p.seed),
    };
    fwht256_in_register(v, simd_lane);

    float amax = max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))),
                     max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7]))));
    amax = simd_max(amax);
    const float scale = amax / 127.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    char4 q0 = char4(
        (char)clamp(rint(v[0] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[1] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[2] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[3] * inv_scale), -127.0f, 127.0f));
    char4 q1 = char4(
        (char)clamp(rint(v[4] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[5] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[6] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[7] * inv_scale), -127.0f, 127.0f));
    *reinterpret_cast<device char4*>(dst_w + off) = q0;
    *reinterpret_cast<device char4*>(dst_w + off + 4u) = q1;

    if (simd_lane == 0u) {
        const ulong s_off = ((ulong)e * (ulong)p.num_blocks + (ulong)g) * (ulong)p.rows_per_expert + (ulong)r;
        dst_s[s_off] = scale;
    }
}

// Converts MLX Affine-U8-G64 `[num_experts * rows_per_expert, cols]` into
// HINT4L (`NF4_I8` B256) packed `uchar [total_rows, cols / 2]` + per-expert block-major `f32 [num_experts, num_blocks, rows_per_expert]`.
// Grid: (num_blocks, ceil(total_rows / 4), 1), TG: (128, 1, 1) -> 1 SG per (row, 256-block).
kernel void qwen4_a8g64_to_hint4l_b256(
    device const uchar* src_w         [[buffer(0)]],
    device const ushort* src_s        [[buffer(1)]],
    device const ushort* src_b        [[buffer(2)]],
    device uchar* dst_w               [[buffer(3)]],
    device float* dst_s               [[buffer(4)]],
    constant ConvertHint8Params& p    [[buffer(5)]],
    uint2 tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint g = tg_id.x;
    const uint abs_row = tg_id.y * 4u + simd_id;
    const uint total_rows = p.num_experts * p.rows_per_expert;
    if (g >= p.num_blocks || abs_row >= total_rows) return;

    const uint e = abs_row / p.rows_per_expert;
    const uint r = abs_row - e * p.rows_per_expert;
    const uint col_base = g * 256u + simd_lane * 8u;
    const uint affine_g = g * 4u + (simd_lane >> 3);

    const ulong w_off = (ulong)abs_row * (ulong)p.cols + (ulong)col_base;
    const ulong sb_off = (ulong)abs_row * (ulong)p.groups + (ulong)affine_g;
    const float sc = bf16_to_f32(src_s[sb_off]);
    const float bi = bf16_to_f32(src_b[sb_off]);

    const uchar4 u0 = *reinterpret_cast<device const uchar4*>(src_w + w_off);
    const uchar4 u1 = *reinterpret_cast<device const uchar4*>(src_w + w_off + 4u);
    const float4 f0 = fma(float4(u0), sc, bi);
    const float4 f1 = fma(float4(u1), sc, bi);

    float v[8] = {
        f0.x * hadamard_sign_f32(col_base + 0u, p.seed),
        f0.y * hadamard_sign_f32(col_base + 1u, p.seed),
        f0.z * hadamard_sign_f32(col_base + 2u, p.seed),
        f0.w * hadamard_sign_f32(col_base + 3u, p.seed),
        f1.x * hadamard_sign_f32(col_base + 4u, p.seed),
        f1.y * hadamard_sign_f32(col_base + 5u, p.seed),
        f1.z * hadamard_sign_f32(col_base + 6u, p.seed),
        f1.w * hadamard_sign_f32(col_base + 7u, p.seed),
    };
    fwht256_in_register(v, simd_lane);

    float amax = max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))),
                     max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7]))));
    amax = simd_max(amax);
    const float scale = amax / 127.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const uchar n0 = nf4_quantize_nibble(v[0] * inv_scale);
    const uchar n1 = nf4_quantize_nibble(v[1] * inv_scale);
    const uchar n2 = nf4_quantize_nibble(v[2] * inv_scale);
    const uchar n3 = nf4_quantize_nibble(v[3] * inv_scale);
    const uchar n4 = nf4_quantize_nibble(v[4] * inv_scale);
    const uchar n5 = nf4_quantize_nibble(v[5] * inv_scale);
    const uchar n6 = nf4_quantize_nibble(v[6] * inv_scale);
    const uchar n7 = nf4_quantize_nibble(v[7] * inv_scale);

    const uchar4 packed = uchar4(
        (uchar)(n0 | (n1 << 4)),
        (uchar)(n2 | (n3 << 4)),
        (uchar)(n4 | (n5 << 4)),
        (uchar)(n6 | (n7 << 4)));
    const ulong dst_w_off = (ulong)abs_row * (ulong)(p.cols >> 1) + (ulong)(col_base >> 1);
    *reinterpret_cast<device uchar4*>(dst_w + dst_w_off) = packed;

    if (simd_lane == 0u) {
        const ulong s_off = ((ulong)e * (ulong)p.num_blocks + (ulong)g) * (ulong)p.rows_per_expert + (ulong)r;
        dst_s[s_off] = scale;
    }
}

// Converts BF16 `[num_experts * rows_per_expert, cols]` into HINT4L (`NF4_I8` B256).
kernel void qwen4_bf16_to_hint4l_b256(
    device const ushort* src_bf16     [[buffer(0)]],
    device uchar* dst_w               [[buffer(1)]],
    device float* dst_s               [[buffer(2)]],
    constant ConvertHint8Params& p    [[buffer(3)]],
    uint2 tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint g = tg_id.x;
    const uint abs_row = tg_id.y * 4u + simd_id;
    const uint total_rows = p.num_experts * p.rows_per_expert;
    if (g >= p.num_blocks || abs_row >= total_rows) return;

    const uint e = abs_row / p.rows_per_expert;
    const uint r = abs_row - e * p.rows_per_expert;
    const uint col_base = g * 256u + simd_lane * 8u;
    const ulong off = (ulong)abs_row * (ulong)p.cols + (ulong)col_base;

    const ushort4 b0 = *reinterpret_cast<device const ushort4*>(src_bf16 + off);
    const ushort4 b1 = *reinterpret_cast<device const ushort4*>(src_bf16 + off + 4u);

    float v[8] = {
        bf16_to_f32(b0.x) * hadamard_sign_f32(col_base + 0u, p.seed),
        bf16_to_f32(b0.y) * hadamard_sign_f32(col_base + 1u, p.seed),
        bf16_to_f32(b0.z) * hadamard_sign_f32(col_base + 2u, p.seed),
        bf16_to_f32(b0.w) * hadamard_sign_f32(col_base + 3u, p.seed),
        bf16_to_f32(b1.x) * hadamard_sign_f32(col_base + 4u, p.seed),
        bf16_to_f32(b1.y) * hadamard_sign_f32(col_base + 5u, p.seed),
        bf16_to_f32(b1.z) * hadamard_sign_f32(col_base + 6u, p.seed),
        bf16_to_f32(b1.w) * hadamard_sign_f32(col_base + 7u, p.seed),
    };
    fwht256_in_register(v, simd_lane);

    float amax = max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))),
                     max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7]))));
    amax = simd_max(amax);
    const float scale = amax / 127.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const uchar n0 = nf4_quantize_nibble(v[0] * inv_scale);
    const uchar n1 = nf4_quantize_nibble(v[1] * inv_scale);
    const uchar n2 = nf4_quantize_nibble(v[2] * inv_scale);
    const uchar n3 = nf4_quantize_nibble(v[3] * inv_scale);
    const uchar n4 = nf4_quantize_nibble(v[4] * inv_scale);
    const uchar n5 = nf4_quantize_nibble(v[5] * inv_scale);
    const uchar n6 = nf4_quantize_nibble(v[6] * inv_scale);
    const uchar n7 = nf4_quantize_nibble(v[7] * inv_scale);

    const uchar4 packed = uchar4(
        (uchar)(n0 | (n1 << 4)),
        (uchar)(n2 | (n3 << 4)),
        (uchar)(n4 | (n5 << 4)),
        (uchar)(n6 | (n7 << 4)));
    const ulong dst_w_off = (ulong)abs_row * (ulong)(p.cols >> 1) + (ulong)(col_base >> 1);
    *reinterpret_cast<device uchar4*>(dst_w + dst_w_off) = packed;

    if (simd_lane == 0u) {
        const ulong s_off = ((ulong)e * (ulong)p.num_blocks + (ulong)g) * (ulong)p.rows_per_expert + (ulong)r;
        dst_s[s_off] = scale;
    }
}

// ============================================================================
// 2. Embedding Lookup & Multimodal Visual Embedding Injection
// ============================================================================

struct EmbedTileParams {
    uint seq_len;
    uint d;
    uint groups;
    uint hc_count;
};

kernel void qwen4_embed_tile_a8g64(
    device const uint* tokens     [[buffer(0)]],
    device const uchar* w         [[buffer(1)]],
    device const ushort* scales   [[buffer(2)]],
    device const ushort* biases   [[buffer(3)]],
    device float* out             [[buffer(4)]],
    constant EmbedTileParams& p   [[buffer(5)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;
    const uint tok = tokens[m];
    const uint g = col >> 6;
    const float wv = (float)w[(ulong)tok * (ulong)p.d + (ulong)col];
    const float s = bf16_to_f32(scales[(ulong)tok * (ulong)p.groups + (ulong)g]);
    const float b = bf16_to_f32(biases[(ulong)tok * (ulong)p.groups + (ulong)g]);
    const float val = wv * s + b;
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    for (uint c = 0u; c < p.hc_count; ++c) {
        out[base + (ulong)c * (ulong)p.d + (ulong)col] = val;
    }
}

// Multimodal embedding tile: if `img_slots[m] >= 0`, pulls FP32 visual embedding `img_embeds[slot, col]`,
// otherwise dequantizes text `embed_tokens[tokens[m], col]`, and tiles across all `hc_count` streams!
kernel void qwen4_embed_tile_multimodal_a8g64(
    device const uint* tokens     [[buffer(0)]],
    device const int* img_slots   [[buffer(1)]], // [seq_len]: -1 for text, >= 0 index into img_embeds
    device const float* img_embeds [[buffer(2)]], // [total_img_tokens, D]
    device const uchar* w         [[buffer(3)]],
    device const ushort* scales   [[buffer(4)]],
    device const ushort* biases   [[buffer(5)]],
    device float* out             [[buffer(6)]],
    constant EmbedTileParams& p   [[buffer(7)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;

    const int slot = img_slots[m];
    float val;
    if (slot >= 0) {
        val = img_embeds[(ulong)(uint)slot * (ulong)p.d + (ulong)col];
    } else {
        const uint tok = tokens[m];
        const uint g = col >> 6;
        const float wv = (float)w[(ulong)tok * (ulong)p.d + (ulong)col];
        const float s = bf16_to_f32(scales[(ulong)tok * (ulong)p.groups + (ulong)g]);
        const float b = bf16_to_f32(biases[(ulong)tok * (ulong)p.groups + (ulong)g]);
        val = wv * s + b;
    }
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    for (uint c = 0u; c < p.hc_count; ++c) {
        out[base + (ulong)c * (ulong)p.d + (ulong)col] = val;
    }
}

// ============================================================================
// 3. Hyper-Connections, Fused Group RMSNorm + FWHT-256 & Fused OutProj + Inject
// ============================================================================

struct GroupRmsNormParams {
    uint seq_len;
    uint groups;     // hc_count (4) or 1
    uint group_size; // D (2048, multiple of 256)
    float eps;
    uint seed;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void qwen4_group_rmsnorm_bf16(
    device const float* x          [[buffer(0)]],
    device const ushort* weight    [[buffer(1)]],
    device float* out              [[buffer(2)]],
    constant GroupRmsNormParams& p [[buffer(3)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint2 tg_size2                 [[threads_per_threadgroup]])
{
    const uint tg_size = tg_size2.x;
    const uint grp = tg_id.x;
    const uint m = tg_id.y;
    if (grp >= p.groups || m >= p.seq_len) return;

    const ulong w_base = (ulong)grp * (ulong)p.group_size;
    const ulong x_base = (ulong)m * (ulong)(p.groups * p.group_size) + w_base;
    const uint gs4 = p.group_size >> 2;

    float local_sq = 0.0f;
    for (uint i = tid; i < gs4; i += tg_size) {
        const float4 v = *reinterpret_cast<device const float4*>(x + x_base + (ulong)(i << 2));
        local_sq += dot(v, v);
    }
    local_sq = simd_sum(local_sq);
    threadgroup float sg_sums[8];
    if (simd_lane == 0u) sg_sums[simd_id] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint num_sgs = (tg_size + 31u) >> 5;
    float total_sq = 0.0f;
    for (uint s = 0u; s < num_sgs; ++s) total_sq += sg_sums[s];
    const float inv_rms = rsqrt(total_sq / (float)p.group_size + p.eps);

    for (uint i = tid; i < gs4; i += tg_size) {
        const ulong off = (ulong)(i << 2);
        const float4 v = *reinterpret_cast<device const float4*>(x + x_base + off);
        const ushort4 wb = *reinterpret_cast<device const ushort4*>(weight + w_base + off);
        const float4 wf = float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w));
        *reinterpret_cast<device float4*>(out + x_base + off) = v * (inv_rms * wf);
    }
}

// Fused Group RMSNorm (BF16 weights) + Signed FWHT-256 rotation!
// Writes BOTH `out_normed` (for `hc_up_mix`) AND `out_rot` (pre-rotated for HINT8 `hc.down`) in 1 dispatch!
// Grid: (groups, seq_len, 1), TG: (min(256, (group_size/256)*32), 1, 1) -> each SG handles 256-blocks.
kernel void qwen4_group_rmsnorm_rotate_h8_bf16(
    device const float* x          [[buffer(0)]],
    device const ushort* weight    [[buffer(1)]],
    device float* out_normed       [[buffer(2)]],
    device float* out_rot          [[buffer(3)]],
    constant GroupRmsNormParams& p [[buffer(4)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint simd_groups               [[simdgroups_per_threadgroup]])
{
    const uint grp = tg_id.x;
    const uint m = tg_id.y;
    if (grp >= p.groups || m >= p.seq_len) return;

    const uint tg_size = simd_groups * 32u;
    const uint hc_dim = p.groups * p.group_size;
    const ulong w_base = (ulong)grp * (ulong)p.group_size;
    const ulong x_base = (ulong)m * (ulong)hc_dim + w_base;
    const uint gs4 = p.group_size >> 2;

    const uint blocks_in_grp = p.group_size >> 8;
    const uint grp_col_base = grp * p.group_size;

    // Fast single-read path (e.g. D=2048, 8 SGs -> each thread owns exactly 8 floats, reads `x` ONCE!)
    if (blocks_in_grp == simd_groups) {
        const uint local_col = simd_id * 256u + simd_lane * 8u;
        const uint global_col = grp_col_base + local_col;
        const ulong off = x_base + (ulong)local_col;
        const ulong woff = w_base + (ulong)local_col;

        const float4 xa = *reinterpret_cast<device const float4*>(x + off);
        const float4 xb = *reinterpret_cast<device const float4*>(x + off + 4u);
        const ushort4 wa = *reinterpret_cast<device const ushort4*>(weight + woff);
        const ushort4 wb = *reinterpret_cast<device const ushort4*>(weight + woff + 4u);

        const float local_sq = simd_sum(dot(xa, xa) + dot(xb, xb));
        threadgroup float sg_sums[8];
        if (simd_lane == 0u) sg_sums[simd_id] = local_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float total_sq = 0.0f;
        for (uint s = 0u; s < simd_groups; ++s) total_sq += sg_sums[s];
        const float inv_rms = rsqrt(total_sq / (float)p.group_size + p.eps);

        const float4 na = xa * (inv_rms * float4(bf16_to_f32(wa.x), bf16_to_f32(wa.y), bf16_to_f32(wa.z), bf16_to_f32(wa.w)));
        const float4 nb = xb * (inv_rms * float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w)));
        *reinterpret_cast<device float4*>(out_normed + off) = na;
        *reinterpret_cast<device float4*>(out_normed + off + 4u) = nb;

        float v[8] = {
            na.x * hadamard_sign_f32(global_col + 0u, p.seed),
            na.y * hadamard_sign_f32(global_col + 1u, p.seed),
            na.z * hadamard_sign_f32(global_col + 2u, p.seed),
            na.w * hadamard_sign_f32(global_col + 3u, p.seed),
            nb.x * hadamard_sign_f32(global_col + 4u, p.seed),
            nb.y * hadamard_sign_f32(global_col + 5u, p.seed),
            nb.z * hadamard_sign_f32(global_col + 6u, p.seed),
            nb.w * hadamard_sign_f32(global_col + 7u, p.seed),
        };
        fwht256_in_register(v, simd_lane);
        *reinterpret_cast<device float4*>(out_rot + off) = float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<device float4*>(out_rot + off + 4u) = float4(v[4], v[5], v[6], v[7]);
        return;
    }

    float local_sq = 0.0f;
    for (uint i = tid; i < gs4; i += tg_size) {
        const float4 v = *reinterpret_cast<device const float4*>(x + x_base + (ulong)(i << 2));
        local_sq += dot(v, v);
    }
    local_sq = simd_sum(local_sq);
    threadgroup float sg_sums[8];
    if (simd_lane == 0u) sg_sums[simd_id] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    for (uint s = 0u; s < simd_groups; ++s) total_sq += sg_sums[s];
    const float inv_rms = rsqrt(total_sq / (float)p.group_size + p.eps);

    for (uint b = simd_id; b < blocks_in_grp; b += simd_groups) {
        const uint local_col = b * 256u + simd_lane * 8u;
        const uint global_col = grp_col_base + local_col;
        const ulong off = x_base + (ulong)local_col;
        const ulong woff = w_base + (ulong)local_col;

        const float4 xa = *reinterpret_cast<device const float4*>(x + off);
        const float4 xb = *reinterpret_cast<device const float4*>(x + off + 4u);
        const ushort4 wa = *reinterpret_cast<device const ushort4*>(weight + woff);
        const ushort4 wb = *reinterpret_cast<device const ushort4*>(weight + woff + 4u);

        const float4 na = xa * (inv_rms * float4(bf16_to_f32(wa.x), bf16_to_f32(wa.y), bf16_to_f32(wa.z), bf16_to_f32(wa.w)));
        const float4 nb = xb * (inv_rms * float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w)));
        *reinterpret_cast<device float4*>(out_normed + off) = na;
        *reinterpret_cast<device float4*>(out_normed + off + 4u) = nb;

        float v[8] = {
            na.x * hadamard_sign_f32(global_col + 0u, p.seed),
            na.y * hadamard_sign_f32(global_col + 1u, p.seed),
            na.z * hadamard_sign_f32(global_col + 2u, p.seed),
            na.w * hadamard_sign_f32(global_col + 3u, p.seed),
            nb.x * hadamard_sign_f32(global_col + 4u, p.seed),
            nb.y * hadamard_sign_f32(global_col + 5u, p.seed),
            nb.z * hadamard_sign_f32(global_col + 6u, p.seed),
            nb.w * hadamard_sign_f32(global_col + 7u, p.seed),
        };
        fwht256_in_register(v, simd_lane);
        *reinterpret_cast<device float4*>(out_rot + off) = float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<device float4*>(out_rot + off + 4u) = float4(v[4], v[5], v[6], v[7]);
    }
}

// Prefill fused Group RMSNorm (BF16) + Signed FWHT-256 + Symmetric INT8 Quantization!
// Writes `out_normed [M, hc_dim]`, `out_i8 [M, hc_dim]`, `out_scales [hc_dim/256, M]`.
kernel void qwen4_group_rmsnorm_fwht_i8_bf16(
    device const float* x          [[buffer(0)]],
    device const ushort* weight    [[buffer(1)]],
    device float* out_normed       [[buffer(2)]],
    device char* out_i8            [[buffer(3)]],
    device float* out_scales       [[buffer(4)]],
    constant GroupRmsNormParams& p [[buffer(5)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint simd_groups               [[simdgroups_per_threadgroup]])
{
    const uint grp = tg_id.x;
    const uint m = tg_id.y;
    if (grp >= p.groups || m >= p.seq_len) return;

    const uint tg_size = simd_groups * 32u;
    const uint hc_dim = p.groups * p.group_size;
    const ulong w_base = (ulong)grp * (ulong)p.group_size;
    const ulong x_base = (ulong)m * (ulong)hc_dim + w_base;
    const uint gs4 = p.group_size >> 2;

    const uint blocks_in_grp = p.group_size >> 8;
    const uint grp_col_base = grp * p.group_size;

    // Fast single-read path (e.g. D=2048, 8 SGs -> each thread owns exactly 8 floats, reads `x` ONCE!)
    if (blocks_in_grp == simd_groups) {
        const uint local_col = simd_id * 256u + simd_lane * 8u;
        const uint global_col = grp_col_base + local_col;
        const ulong off = x_base + (ulong)local_col;
        const ulong woff = w_base + (ulong)local_col;

        const float4 xa = *reinterpret_cast<device const float4*>(x + off);
        const float4 xb = *reinterpret_cast<device const float4*>(x + off + 4u);
        const ushort4 wa = *reinterpret_cast<device const ushort4*>(weight + woff);
        const ushort4 wb = *reinterpret_cast<device const ushort4*>(weight + woff + 4u);

        const float local_sq = simd_sum(dot(xa, xa) + dot(xb, xb));
        threadgroup float sg_sums[8];
        if (simd_lane == 0u) sg_sums[simd_id] = local_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float total_sq = 0.0f;
        for (uint s = 0u; s < simd_groups; ++s) total_sq += sg_sums[s];
        const float inv_rms = rsqrt(total_sq / (float)p.group_size + p.eps);

        const float4 na = xa * (inv_rms * float4(bf16_to_f32(wa.x), bf16_to_f32(wa.y), bf16_to_f32(wa.z), bf16_to_f32(wa.w)));
        const float4 nb = xb * (inv_rms * float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w)));
        *reinterpret_cast<device float4*>(out_normed + off) = na;
        *reinterpret_cast<device float4*>(out_normed + off + 4u) = nb;

        float v[8] = {
            na.x * hadamard_sign_f32(global_col + 0u, p.seed),
            na.y * hadamard_sign_f32(global_col + 1u, p.seed),
            na.z * hadamard_sign_f32(global_col + 2u, p.seed),
            na.w * hadamard_sign_f32(global_col + 3u, p.seed),
            nb.x * hadamard_sign_f32(global_col + 4u, p.seed),
            nb.y * hadamard_sign_f32(global_col + 5u, p.seed),
            nb.z * hadamard_sign_f32(global_col + 6u, p.seed),
            nb.w * hadamard_sign_f32(global_col + 7u, p.seed),
        };
        fwht256_in_register(v, simd_lane);
        float amax = max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))),
                         max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7]))));
        amax = simd_max(amax);
        const float scale = amax / 127.0f;
        const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        *reinterpret_cast<device char4*>(out_i8 + off) = char4(
            (char)clamp(rint(v[0] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[1] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[2] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[3] * inv_scale), -127.0f, 127.0f));
        *reinterpret_cast<device char4*>(out_i8 + off + 4u) = char4(
            (char)clamp(rint(v[4] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[5] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[6] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[7] * inv_scale), -127.0f, 127.0f));
        if (simd_lane == 0u) {
            const uint global_blk = grp * blocks_in_grp + simd_id;
            out_scales[(ulong)global_blk * (ulong)p.seq_len + (ulong)m] = scale;
        }
        return;
    }

    float local_sq = 0.0f;
    for (uint i = tid; i < gs4; i += tg_size) {
        const float4 v = *reinterpret_cast<device const float4*>(x + x_base + (ulong)(i << 2));
        local_sq += dot(v, v);
    }
    local_sq = simd_sum(local_sq);
    threadgroup float sg_sums[8];
    if (simd_lane == 0u) sg_sums[simd_id] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    for (uint s = 0u; s < simd_groups; ++s) total_sq += sg_sums[s];
    const float inv_rms = rsqrt(total_sq / (float)p.group_size + p.eps);

    for (uint b = simd_id; b < blocks_in_grp; b += simd_groups) {
        const uint global_blk = grp * blocks_in_grp + b;
        const uint local_col = b * 256u + simd_lane * 8u;
        const uint global_col = grp_col_base + local_col;
        const ulong off = x_base + (ulong)local_col;
        const ulong woff = w_base + (ulong)local_col;

        const float4 xa = *reinterpret_cast<device const float4*>(x + off);
        const float4 xb = *reinterpret_cast<device const float4*>(x + off + 4u);
        const ushort4 wa = *reinterpret_cast<device const ushort4*>(weight + woff);
        const ushort4 wb = *reinterpret_cast<device const ushort4*>(weight + woff + 4u);

        const float4 na = xa * (inv_rms * float4(bf16_to_f32(wa.x), bf16_to_f32(wa.y), bf16_to_f32(wa.z), bf16_to_f32(wa.w)));
        const float4 nb = xb * (inv_rms * float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w)));
        *reinterpret_cast<device float4*>(out_normed + off) = na;
        *reinterpret_cast<device float4*>(out_normed + off + 4u) = nb;

        float v[8] = {
            na.x * hadamard_sign_f32(global_col + 0u, p.seed),
            na.y * hadamard_sign_f32(global_col + 1u, p.seed),
            na.z * hadamard_sign_f32(global_col + 2u, p.seed),
            na.w * hadamard_sign_f32(global_col + 3u, p.seed),
            nb.x * hadamard_sign_f32(global_col + 4u, p.seed),
            nb.y * hadamard_sign_f32(global_col + 5u, p.seed),
            nb.z * hadamard_sign_f32(global_col + 6u, p.seed),
            nb.w * hadamard_sign_f32(global_col + 7u, p.seed),
        };
        fwht256_in_register(v, simd_lane);

        float amax = max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))),
                         max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7]))));
        amax = simd_max(amax);
        const float scale = amax / 127.0f;
        const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        *reinterpret_cast<device char4*>(out_i8 + off) = char4(
            (char)clamp(rint(v[0] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[1] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[2] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[3] * inv_scale), -127.0f, 127.0f));
        *reinterpret_cast<device char4*>(out_i8 + off + 4u) = char4(
            (char)clamp(rint(v[4] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[5] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[6] * inv_scale), -127.0f, 127.0f),
            (char)clamp(rint(v[7] * inv_scale), -127.0f, 127.0f));
        if (simd_lane == 0u) {
            out_scales[(ulong)global_blk * (ulong)p.seq_len + (ulong)m] = scale;
        }
    }
}

struct HcDownMvParams {
    uint down_rows;    // logical rows: lowrank + (use_combine ? hc_count : 0)
    uint hc_dim;       // hc_count * D
    uint num_blocks;   // hc_dim / 256
    uint lowrank;      // 256
    uint hc_count;     // 4
    uint use_combine;
    uint m;
    uint scale_stride; // padded down rows stride in `scales` (>= down_rows)
};

// High-occupancy M = 1 HINT8 `hc.down` + activation: 2 rows/TG with 4-SG Split-K over K!
// Grid: (ceil(down_rows / 2), 1, 1) (= 130 TGs = 520 SGs across 40 cores, 2x x_rot reuse!), TG: (128, 1, 1).
kernel void qwen4_hc_down_act_h8_mv_f32(
    device const float* normed_rot [[buffer(0)]],
    device const char* w           [[buffer(1)]],
    device const float* scales     [[buffer(2)]], // [num_blocks, scale_stride]
    device float* low_out          [[buffer(3)]],
    device float* inject_out       [[buffer(4)]],
    constant HcDownMvParams& p     [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 2u;
    if (r0 >= p.down_rows) return;
    const bool has_r1 = (r0 + 1u < p.down_rows);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const float4* x4 = reinterpret_cast<device const float4*>(normed_rot);
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r0 * (ulong)p.hc_dim);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r1 * (ulong)p.hc_dim);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g = simd_id * 2u; g < p.num_blocks; g += 8u) {
        const uint bg = g + blk_half;
        if (bg < p.num_blocks) {
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
            const uint w_idx = (bg << 4) + lane_in_blk;
            const ulong s_off = (ulong)bg * (ulong)p.scale_stride;
            const uint4 wv0 = w0_u4[w_idx];
            const float sc0 = scales[s_off + r0];
            const uint4 wv1 = has_r1 ? w1_u4[w_idx] : wv0;
            const float sc1 = has_r1 ? scales[s_off + r1] : 0.0f;
            const float4 xv0 = x4[x_off + 0u];
            const float4 xv1 = x4[x_off + 1u];
            const float4 xv2 = x4[x_off + 2u];
            const float4 xv3 = x4[x_off + 3u];
            acc0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), sc0, acc0);
            if (has_r1) {
                acc1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), sc1, acc1);
            }
        }
    }

    const float s0 = simd_reduce_sum_xor(acc0);
    const float s1 = has_r1 ? simd_reduce_sum_xor(acc1) : 0.0f;
    threadgroup float sg_s0[4];
    threadgroup float sg_s1[4];
    if (simd_lane == 0u) {
        sg_s0[simd_id] = s0;
        sg_s1[simd_id] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        const float inv_hc = 1.0f / (float)p.hc_count;
        const float v0 = (sg_s0[0] + sg_s0[1] + sg_s0[2] + sg_s0[3]) * inv_hc;
        if (r0 < p.lowrank) low_out[r0] = fast_silu(v0);
        else if (p.use_combine) inject_out[r0 - p.lowrank] = 2.0f * fast_sigmoid(v0);
        if (has_r1) {
            const float v1 = (sg_s1[0] + sg_s1[1] + sg_s1[2] + sg_s1[3]) * inv_hc;
            if (r1 < p.lowrank) low_out[r1] = fast_silu(v1);
            else if (p.use_combine) inject_out[r1 - p.lowrank] = 2.0f * fast_sigmoid(v1);
        }
    }
}

// High-occupancy Small-M (M = 2..8) HINT8 `hc.down` + activation: 2 rows/TG with 4-SG Split-K!
// Grid: (ceil(down_rows / 2), 1, 1) (= 130 TGs = 520 SGs), TG: (128, 1, 1).
kernel void qwen4_hc_down_act_h8_smallm_f32(
    device const float* normed_rot [[buffer(0)]],
    device const char* w           [[buffer(1)]],
    device const float* scales     [[buffer(2)]],
    device float* low_out          [[buffer(3)]],
    device float* inject_out       [[buffer(4)]],
    constant HcDownMvParams& p     [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 2u;
    if (r0 >= p.down_rows) return;
    const bool has_r1 = (r0 + 1u < p.down_rows);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint M = p.m;
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r0 * (ulong)p.hc_dim);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r1 * (ulong)p.hc_dim);

    if (M == 2u) {
        float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
        device const float4* x0 = reinterpret_cast<device const float4*>(normed_rot);
        device const float4* x1 = reinterpret_cast<device const float4*>(normed_rot + (ulong)p.hc_dim);
        for (uint g = simd_id * 2u; g < p.num_blocks; g += 8u) {
            const uint bg = g + blk_half;
            if (bg < p.num_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const ulong s_off = (ulong)bg * (ulong)p.scale_stride;
                const uint4 wv0 = w0_u4[w_idx];
                const float sc0 = scales[s_off + r0];
                const uint4 wv1 = has_r1 ? w1_u4[w_idx] : wv0;
                const float sc1 = has_r1 ? scales[s_off + r1] : 0.0f;
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                {
                    const float4 xv0 = x0[x_off], xv1 = x0[x_off + 1u], xv2 = x0[x_off + 2u], xv3 = x0[x_off + 3u];
                    a0_0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), sc0, a0_0);
                    if (has_r1) a1_0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), sc1, a1_0);
                }
                {
                    const float4 xv0 = x1[x_off], xv1 = x1[x_off + 1u], xv2 = x1[x_off + 2u], xv3 = x1[x_off + 3u];
                    a0_1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), sc0, a0_1);
                    if (has_r1) a1_1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), sc1, a1_1);
                }
            }
        }
        threadgroup float sg_s[4][4];
        const float r0m0 = simd_reduce_sum_xor(a0_0);
        const float r0m1 = simd_reduce_sum_xor(a0_1);
        const float r1m0 = has_r1 ? simd_reduce_sum_xor(a1_0) : 0.0f;
        const float r1m1 = has_r1 ? simd_reduce_sum_xor(a1_1) : 0.0f;
        if (simd_lane == 0u) {
            sg_s[0][simd_id] = r0m0;
            sg_s[1][simd_id] = r0m1;
            sg_s[2][simd_id] = r1m0;
            sg_s[3][simd_id] = r1m1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u && simd_lane == 0u) {
            const float inv_hc = 1.0f / (float)p.hc_count;
            const float v0_0 = (sg_s[0][0] + sg_s[0][1] + sg_s[0][2] + sg_s[0][3]) * inv_hc;
            const float v0_1 = (sg_s[1][0] + sg_s[1][1] + sg_s[1][2] + sg_s[1][3]) * inv_hc;
            if (r0 < p.lowrank) {
                low_out[r0] = fast_silu(v0_0);
                low_out[(ulong)p.lowrank + (ulong)r0] = fast_silu(v0_1);
            } else if (p.use_combine) {
                const uint ic = r0 - p.lowrank;
                inject_out[ic] = 2.0f * fast_sigmoid(v0_0);
                inject_out[(ulong)p.hc_count + (ulong)ic] = 2.0f * fast_sigmoid(v0_1);
            }
            if (has_r1) {
                const float v1_0 = (sg_s[2][0] + sg_s[2][1] + sg_s[2][2] + sg_s[2][3]) * inv_hc;
                const float v1_1 = (sg_s[3][0] + sg_s[3][1] + sg_s[3][2] + sg_s[3][3]) * inv_hc;
                if (r1 < p.lowrank) {
                    low_out[r1] = fast_silu(v1_0);
                    low_out[(ulong)p.lowrank + (ulong)r1] = fast_silu(v1_1);
                } else if (p.use_combine) {
                    const uint ic = r1 - p.lowrank;
                    inject_out[ic] = 2.0f * fast_sigmoid(v1_0);
                    inject_out[(ulong)p.hc_count + (ulong)ic] = 2.0f * fast_sigmoid(v1_1);
                }
            }
        }
        return;
    }

    if (M <= 4u) {
        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
        for (uint g = simd_id * 2u; g < p.num_blocks; g += 8u) {
            const uint bg = g + blk_half;
            if (bg < p.num_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const ulong s_off = (ulong)bg * (ulong)p.scale_stride;
                const uint4 wv0 = w0_u4[w_idx];
                const float sc0 = scales[s_off + r0];
                const uint4 wv1 = has_r1 ? w1_u4[w_idx] : wv0;
                const float sc1 = has_r1 ? scales[s_off + r1] : 0.0f;
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define HCD_SM(COND, MI, AV0, AV1) \
                if (COND) { \
                    device const float4* xm = reinterpret_cast<device const float4*>(normed_rot + (ulong)(MI) * (ulong)p.hc_dim); \
                    const float4 xv0 = xm[x_off], xv1 = xm[x_off + 1u], xv2 = xm[x_off + 2u], xv3 = xm[x_off + 3u]; \
                    AV0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), sc0, AV0); \
                    if (has_r1) AV1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), sc1, AV1); \
                }
                HCD_SM(true, 0u, a0_0, a1_0);
                HCD_SM(M > 1u, 1u, a0_1, a1_1);
                HCD_SM(M > 2u, 2u, a0_2, a1_2);
                HCD_SM(M > 3u, 3u, a0_3, a1_3);
#undef HCD_SM
            }
        }

        threadgroup float sg_s[8][4];
        const float r0m0 = simd_reduce_sum_xor(a0_0);
        const float r0m1 = (M > 1u) ? simd_reduce_sum_xor(a0_1) : 0.0f;
        const float r0m2 = (M > 2u) ? simd_reduce_sum_xor(a0_2) : 0.0f;
        const float r0m3 = (M > 3u) ? simd_reduce_sum_xor(a0_3) : 0.0f;
        const float r1m0 = has_r1 ? simd_reduce_sum_xor(a1_0) : 0.0f;
        const float r1m1 = (has_r1 && M > 1u) ? simd_reduce_sum_xor(a1_1) : 0.0f;
        const float r1m2 = (has_r1 && M > 2u) ? simd_reduce_sum_xor(a1_2) : 0.0f;
        const float r1m3 = (has_r1 && M > 3u) ? simd_reduce_sum_xor(a1_3) : 0.0f;
        if (simd_lane == 0u) {
            sg_s[0][simd_id] = r0m0; sg_s[1][simd_id] = r0m1; sg_s[2][simd_id] = r0m2; sg_s[3][simd_id] = r0m3;
            sg_s[4][simd_id] = r1m0; sg_s[5][simd_id] = r1m1; sg_s[6][simd_id] = r1m2; sg_s[7][simd_id] = r1m3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u && simd_lane == 0u) {
            const float inv_hc = 1.0f / (float)p.hc_count;
#define HCD_WR(COND, MI, ROW, BASE) \
            if (COND) { \
                const float V = (sg_s[(BASE) + (MI)][0] + sg_s[(BASE) + (MI)][1] + sg_s[(BASE) + (MI)][2] + sg_s[(BASE) + (MI)][3]) * inv_hc; \
                if ((ROW) < p.lowrank) low_out[(ulong)(MI) * (ulong)p.lowrank + (ulong)(ROW)] = fast_silu(V); \
                else if (p.use_combine) inject_out[(ulong)(MI) * (ulong)p.hc_count + (ulong)((ROW) - p.lowrank)] = 2.0f * fast_sigmoid(V); \
            }
            HCD_WR(true,   0u, r0, 0u); HCD_WR(M > 1u, 1u, r0, 0u); HCD_WR(M > 2u, 2u, r0, 0u); HCD_WR(M > 3u, 3u, r0, 0u);
            if (has_r1) {
                HCD_WR(true,   0u, r1, 4u); HCD_WR(M > 1u, 1u, r1, 4u); HCD_WR(M > 2u, 2u, r1, 4u); HCD_WR(M > 3u, 3u, r1, 4u);
            }
#undef HCD_WR
        }
        return;
    }

    // Single-read batched M = 5..8 path (non-NAX fallback): 1 row at a time -> 8 scalar regs, ZERO stack spills!
    threadgroup float sg_s8[8][4];
    const float inv_hc = 1.0f / (float)p.hc_count;
    for (uint ri = 0u; ri < (has_r1 ? 2u : 1u); ++ri) {
        const uint row = (ri == 0u) ? r0 : r1;
        device const uint4* w_u4 = (ri == 0u) ? w0_u4 : w1_u4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint g = simd_id * 2u; g < p.num_blocks; g += 8u) {
            const uint bg = g + blk_half;
            if (bg < p.num_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint4 wv = w_u4[w_idx];
                const float sc = scales[(ulong)bg * (ulong)p.scale_stride + (ulong)row];
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define HCD_SM8(COND, MI, AV) \
                if (COND) { \
                    device const float4* xm = reinterpret_cast<device const float4*>(normed_rot + (ulong)(MI) * (ulong)p.hc_dim); \
                    AV = fma(dot_f32x16_u4(xm[x_off], xm[x_off + 1u], xm[x_off + 2u], xm[x_off + 3u], wv), sc, AV); \
                }
                HCD_SM8(true,   0u, a0); HCD_SM8(M > 1u, 1u, a1); HCD_SM8(M > 2u, 2u, a2); HCD_SM8(M > 3u, 3u, a3);
                HCD_SM8(M > 4u, 4u, a4); HCD_SM8(M > 5u, 5u, a5); HCD_SM8(M > 6u, 6u, a6); HCD_SM8(M > 7u, 7u, a7);
#undef HCD_SM8
            }
        }
        const float v0 = simd_reduce_sum_xor(a0);
        const float v1 = (M > 1u) ? simd_reduce_sum_xor(a1) : 0.0f;
        const float v2 = (M > 2u) ? simd_reduce_sum_xor(a2) : 0.0f;
        const float v3 = (M > 3u) ? simd_reduce_sum_xor(a3) : 0.0f;
        const float v4 = (M > 4u) ? simd_reduce_sum_xor(a4) : 0.0f;
        const float v5 = (M > 5u) ? simd_reduce_sum_xor(a5) : 0.0f;
        const float v6 = (M > 6u) ? simd_reduce_sum_xor(a6) : 0.0f;
        const float v7 = (M > 7u) ? simd_reduce_sum_xor(a7) : 0.0f;
        if (simd_lane == 0u) {
            sg_s8[0][simd_id] = v0; sg_s8[1][simd_id] = v1; sg_s8[2][simd_id] = v2; sg_s8[3][simd_id] = v3;
            sg_s8[4][simd_id] = v4; sg_s8[5][simd_id] = v5; sg_s8[6][simd_id] = v6; sg_s8[7][simd_id] = v7;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u && simd_lane < M) {
            const float val = (sg_s8[simd_lane][0] + sg_s8[simd_lane][1] + sg_s8[simd_lane][2] + sg_s8[simd_lane][3]) * inv_hc;
            if (row < p.lowrank) low_out[(ulong)simd_lane * (ulong)p.lowrank + (ulong)row] = fast_silu(val);
            else if (p.use_combine) inject_out[(ulong)simd_lane * (ulong)p.hc_count + (ulong)(row - p.lowrank)] = 2.0f * fast_sigmoid(val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct HcUpMixMvParams {
    uint d;
    uint lowrank;    // 256 (multiple of 256)
    uint num_blocks; // lowrank / 256
    uint hc_count;
    uint m;
    uint seed;
    uint _pad0;
    uint _pad1;
};

static inline float simd_reduce_sum_xor16(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// Fused M = 1 HINT8 `hc.up` (inline TG FWHT-256 + 4 cols/SG uint4 16B/lane loads!) + `sigmoid * normed` + reduce!
// Grid: (ceil(D / 16), 1, 1) (= 128 TGs: 4x less redundant FWHT/barrier overhead + 4x low_rot reuse!), TG: (128, 1, 1).
kernel void qwen4_hc_up_mix_h8_mv_f32(
    device const float* hc_low     [[buffer(0)]], // [lowrank] (unrotated when lowrank==256!)
    device const char* w_up        [[buffer(1)]], // [hc_count * D, lowrank]
    device const float* s_up       [[buffer(2)]], // [num_blocks, hc_count * D]
    device const float* normed     [[buffer(3)]], // [hc_count, D]
    device float* mixed_out        [[buffer(4)]], // [D]
    constant HcUpMixMvParams& p    [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint col_base = (tg_id * 4u + simd_id) * 4u;
    const uint hc_dim = p.hc_count * p.d;

    threadgroup float low_rot[256];
    if (p.lowrank == 256u) {
        if (simd_id == 0u) {
            const uint base = simd_lane * 8u;
            const float4 a4 = *reinterpret_cast<device const float4*>(hc_low + base);
            const float4 b4 = *reinterpret_cast<device const float4*>(hc_low + base + 4u);
            float v[8] = {
                a4.x * hadamard_sign_f32(base + 0u, p.seed),
                a4.y * hadamard_sign_f32(base + 1u, p.seed),
                a4.z * hadamard_sign_f32(base + 2u, p.seed),
                a4.w * hadamard_sign_f32(base + 3u, p.seed),
                b4.x * hadamard_sign_f32(base + 4u, p.seed),
                b4.y * hadamard_sign_f32(base + 5u, p.seed),
                b4.z * hadamard_sign_f32(base + 6u, p.seed),
                b4.w * hadamard_sign_f32(base + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            *reinterpret_cast<threadgroup float4*>(&low_rot[base]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&low_rot[base + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col_base >= p.d) return;

    if (p.lowrank == 256u && p.hc_count == 4u && (col_base + 3u < p.d)) {
        // Stream-outer contiguous 1 KB bursts per stream c (col..col+3 sequential in w_up, s_up, normed!)
        const uint lane_in_blk = simd_lane & 15u;
        const uint blk_half = simd_lane >> 4;
        const uint x_off = lane_in_blk << 4;
        const float4 xv0 = *reinterpret_cast<threadgroup const float4*>(&low_rot[x_off + 0u]);
        const float4 xv1 = *reinterpret_cast<threadgroup const float4*>(&low_rot[x_off + 4u]);
        const float4 xv2 = *reinterpret_cast<threadgroup const float4*>(&low_rot[x_off + 8u]);
        const float4 xv3 = *reinterpret_cast<threadgroup const float4*>(&low_rot[x_off + 12u]);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint c_pair = 0u; c_pair < 4u; c_pair += 2u) {
            const uint r_base = (c_pair + blk_half) * p.d + col_base;
            device const uint4* wb = reinterpret_cast<device const uint4*>(w_up + (ulong)r_base * 256ul);
            const uint4 w0 = wb[0u * 16u + lane_in_blk];
            const uint4 w1 = wb[1u * 16u + lane_in_blk];
            const uint4 w2 = wb[2u * 16u + lane_in_blk];
            const uint4 w3 = wb[3u * 16u + lane_in_blk];
            const float4 sc = *reinterpret_cast<device const float4*>(s_up + r_base);
            const float4 nv = *reinterpret_cast<device const float4*>(normed + r_base);

            acc0 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(xv0, xv1, xv2, xv3, w0) * sc.x)) * nv.x;
            acc1 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(xv0, xv1, xv2, xv3, w1) * sc.y)) * nv.y;
            acc2 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(xv0, xv1, xv2, xv3, w2) * sc.z)) * nv.z;
            acc3 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(xv0, xv1, xv2, xv3, w3) * sc.w)) * nv.w;
        }
        const float m0 = (acc0 + simd_shuffle_xor(acc0, 16u)) * 0.25f;
        const float m1 = (acc1 + simd_shuffle_xor(acc1, 16u)) * 0.25f;
        const float m2 = (acc2 + simd_shuffle_xor(acc2, 16u)) * 0.25f;
        const float m3 = (acc3 + simd_shuffle_xor(acc3, 16u)) * 0.25f;
        if (simd_lane == 0u) {
            *reinterpret_cast<device float4*>(mixed_out + col_base) = float4(m0, m1, m2, m3);
        }
        return;
    }

    const float inv_hc = 1.0f / (float)p.hc_count;
    for (uint ci = 0u; ci < 4u; ++ci) {
        const uint col = col_base + ci;
        if (col >= p.d) break;
        float mixed_acc = 0.0f;
        if (p.lowrank == 256u) {
            const uint off8 = simd_lane * 8u;
            const float4 x0 = *reinterpret_cast<threadgroup const float4*>(&low_rot[off8]);
            const float4 x1 = *reinterpret_cast<threadgroup const float4*>(&low_rot[off8 + 4u]);
            for (uint c = 0u; c < p.hc_count; ++c) {
                const uint up_row = c * p.d + col;
                device const char* wp = w_up + (ulong)up_row * 256ul + (ulong)off8;
                const float4 w0 = float4(*reinterpret_cast<device const char4*>(wp));
                const float4 w1 = float4(*reinterpret_cast<device const char4*>(wp + 4u));
                const float up_val = simd_reduce_sum_xor((dot(x0, w0) + dot(x1, w1)) * s_up[up_row]);
                if (simd_lane == 0u) mixed_acc += fast_sigmoid(up_val) * normed[up_row];
            }
        } else {
            const uint lane_in_blk = simd_lane & 15u;
            const uint blk_half = simd_lane >> 4;
            device const float4* x4 = reinterpret_cast<device const float4*>(hc_low);
            for (uint c = 0u; c < p.hc_count; ++c) {
                const uint up_row = c * p.d + col;
                device const uint4* w_u4 = reinterpret_cast<device const uint4*>(w_up + (ulong)up_row * (ulong)p.lowrank);
                float acc = 0.0f;
                for (uint g = 0u; g < p.num_blocks; g += 2u) {
                    const uint bg = g + blk_half;
                    if (bg < p.num_blocks) {
                        const uint x_off = (bg << 6) + (lane_in_blk << 2);
                        acc = fma(dot_f32x16_u4(x4[x_off], x4[x_off + 1u], x4[x_off + 2u], x4[x_off + 3u],
                                                w_u4[(bg << 4) + lane_in_blk]),
                                  s_up[(ulong)bg * (ulong)hc_dim + (ulong)up_row], acc);
                    }
                }
                const float up_val = simd_reduce_sum_xor(acc);
                if (simd_lane == 0u) mixed_acc += fast_sigmoid(up_val) * normed[up_row];
            }
        }
        if (simd_lane == 0u) mixed_out[col] = mixed_acc * inv_hc;
    }
}

// Fused Small-M (M = 2..8) HINT8 `hc.up` (inline TG FWHT-256 + 4 cols/SG uint4 16B/lane + tight M=2 path)!
// Grid: (ceil(D / 16), 1, 1) (= 128 TGs), TG: (128, 1, 1).
kernel void qwen4_hc_up_mix_h8_smallm_f32(
    device const float* hc_low     [[buffer(0)]], // [M, lowrank]
    device const char* w_up        [[buffer(1)]], // [hc_count * D, lowrank]
    device const float* s_up       [[buffer(2)]], // [num_blocks, hc_count * D]
    device const float* normed     [[buffer(3)]], // [M, hc_count, D]
    device float* mixed_out        [[buffer(4)]], // [M, D]
    constant HcUpMixMvParams& p    [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.m;
    const uint col_base = (tg_id * 4u + simd_id) * 4u;
    const uint hc_dim = p.hc_count * p.d;

    threadgroup float low_rot[8][256];
    if (p.lowrank == 256u) {
        for (uint mi = simd_id; mi < M; mi += 4u) {
            const uint base = simd_lane * 8u;
            device const float* src = hc_low + (ulong)mi * 256ul + (ulong)base;
            const float4 a4 = *reinterpret_cast<device const float4*>(src);
            const float4 b4 = *reinterpret_cast<device const float4*>(src + 4u);
            float v[8] = {
                a4.x * hadamard_sign_f32(base + 0u, p.seed),
                a4.y * hadamard_sign_f32(base + 1u, p.seed),
                a4.z * hadamard_sign_f32(base + 2u, p.seed),
                a4.w * hadamard_sign_f32(base + 3u, p.seed),
                b4.x * hadamard_sign_f32(base + 4u, p.seed),
                b4.y * hadamard_sign_f32(base + 5u, p.seed),
                b4.z * hadamard_sign_f32(base + 6u, p.seed),
                b4.w * hadamard_sign_f32(base + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            *reinterpret_cast<threadgroup float4*>(&low_rot[mi][base]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&low_rot[mi][base + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col_base >= p.d) return;

    if (p.lowrank == 256u && p.hc_count == 4u && M == 2u && (col_base + 3u < p.d)) {
        // Stream-outer contiguous 1 KB bursts per stream c for M = 2!
        const uint lane_in_blk = simd_lane & 15u;
        const uint blk_half = simd_lane >> 4;
        const uint x_off = lane_in_blk << 4;
        const float4 x0_0 = *reinterpret_cast<threadgroup const float4*>(&low_rot[0][x_off + 0u]);
        const float4 x0_1 = *reinterpret_cast<threadgroup const float4*>(&low_rot[0][x_off + 4u]);
        const float4 x0_2 = *reinterpret_cast<threadgroup const float4*>(&low_rot[0][x_off + 8u]);
        const float4 x0_3 = *reinterpret_cast<threadgroup const float4*>(&low_rot[0][x_off + 12u]);
        const float4 x1_0 = *reinterpret_cast<threadgroup const float4*>(&low_rot[1][x_off + 0u]);
        const float4 x1_1 = *reinterpret_cast<threadgroup const float4*>(&low_rot[1][x_off + 4u]);
        const float4 x1_2 = *reinterpret_cast<threadgroup const float4*>(&low_rot[1][x_off + 8u]);
        const float4 x1_3 = *reinterpret_cast<threadgroup const float4*>(&low_rot[1][x_off + 12u]);

        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint c_pair = 0u; c_pair < 4u; c_pair += 2u) {
            const uint r_base = (c_pair + blk_half) * p.d + col_base;
            device const uint4* wb = reinterpret_cast<device const uint4*>(w_up + (ulong)r_base * 256ul);
            const uint4 w0 = wb[0u * 16u + lane_in_blk];
            const uint4 w1 = wb[1u * 16u + lane_in_blk];
            const uint4 w2 = wb[2u * 16u + lane_in_blk];
            const uint4 w3 = wb[3u * 16u + lane_in_blk];
            const float4 sc = *reinterpret_cast<device const float4*>(s_up + r_base);
            const float4 n0 = *reinterpret_cast<device const float4*>(normed + r_base);
            const float4 n1 = *reinterpret_cast<device const float4*>(normed + (ulong)hc_dim + (ulong)r_base);

            a0_0 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(x0_0, x0_1, x0_2, x0_3, w0) * sc.x)) * n0.x;
            a1_0 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(x1_0, x1_1, x1_2, x1_3, w0) * sc.x)) * n1.x;
            a0_1 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(x0_0, x0_1, x0_2, x0_3, w1) * sc.y)) * n0.y;
            a1_1 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(x1_0, x1_1, x1_2, x1_3, w1) * sc.y)) * n1.y;
            a0_2 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(x0_0, x0_1, x0_2, x0_3, w2) * sc.z)) * n0.z;
            a1_2 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(x1_0, x1_1, x1_2, x1_3, w2) * sc.z)) * n1.z;
            a0_3 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(x0_0, x0_1, x0_2, x0_3, w3) * sc.w)) * n0.w;
            a1_3 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(x1_0, x1_1, x1_2, x1_3, w3) * sc.w)) * n1.w;
        }
        const float m0_0 = (a0_0 + simd_shuffle_xor(a0_0, 16u)) * 0.25f;
        const float m0_1 = (a0_1 + simd_shuffle_xor(a0_1, 16u)) * 0.25f;
        const float m0_2 = (a0_2 + simd_shuffle_xor(a0_2, 16u)) * 0.25f;
        const float m0_3 = (a0_3 + simd_shuffle_xor(a0_3, 16u)) * 0.25f;
        const float m1_0 = (a1_0 + simd_shuffle_xor(a1_0, 16u)) * 0.25f;
        const float m1_1 = (a1_1 + simd_shuffle_xor(a1_1, 16u)) * 0.25f;
        const float m1_2 = (a1_2 + simd_shuffle_xor(a1_2, 16u)) * 0.25f;
        const float m1_3 = (a1_3 + simd_shuffle_xor(a1_3, 16u)) * 0.25f;
        if (simd_lane == 0u) {
            *reinterpret_cast<device float4*>(mixed_out + col_base) = float4(m0_0, m0_1, m0_2, m0_3);
            *reinterpret_cast<device float4*>(mixed_out + (ulong)p.d + (ulong)col_base) = float4(m1_0, m1_1, m1_2, m1_3);
        }
        return;
    }

    // Vectorized uint4 stream-outer 4-cols/SG path for M = 3..4 (ZERO scalar char4 loads, ZERO spills!)
    if (p.lowrank == 256u && p.hc_count == 4u && M <= 4u && (col_base + 3u < p.d)) {
        const uint lane_in_blk = simd_lane & 15u;
        const uint blk_half = simd_lane >> 4;
        const uint x_off = lane_in_blk << 4;

        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
        float a2_0 = 0.0f, a2_1 = 0.0f, a2_2 = 0.0f, a2_3 = 0.0f;
        float a3_0 = 0.0f, a3_1 = 0.0f, a3_2 = 0.0f, a3_3 = 0.0f;

        #pragma clang loop unroll(full)
        for (uint c_pair = 0u; c_pair < 4u; c_pair += 2u) {
            const uint r_base = (c_pair + blk_half) * p.d + col_base;
            device const uint4* wb = reinterpret_cast<device const uint4*>(w_up + (ulong)r_base * 256ul);
            const uint4 w0 = wb[0u * 16u + lane_in_blk];
            const uint4 w1 = wb[1u * 16u + lane_in_blk];
            const uint4 w2 = wb[2u * 16u + lane_in_blk];
            const uint4 w3 = wb[3u * 16u + lane_in_blk];
            const float4 sc = *reinterpret_cast<device const float4*>(s_up + r_base);

#define HCUP_SM4(COND, MI, A0, A1, A2, A3) \
            if (COND) { \
                const float4 xm0 = *reinterpret_cast<threadgroup const float4*>(&low_rot[(MI)][x_off + 0u]); \
                const float4 xm1 = *reinterpret_cast<threadgroup const float4*>(&low_rot[(MI)][x_off + 4u]); \
                const float4 xm2 = *reinterpret_cast<threadgroup const float4*>(&low_rot[(MI)][x_off + 8u]); \
                const float4 xm3 = *reinterpret_cast<threadgroup const float4*>(&low_rot[(MI)][x_off + 12u]); \
                const float4 nm = *reinterpret_cast<device const float4*>(normed + (ulong)(MI) * (ulong)hc_dim + (ulong)r_base); \
                A0 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(xm0, xm1, xm2, xm3, w0) * sc.x)) * nm.x; \
                A1 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(xm0, xm1, xm2, xm3, w1) * sc.y)) * nm.y; \
                A2 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(xm0, xm1, xm2, xm3, w2) * sc.z)) * nm.z; \
                A3 += fast_sigmoid(simd_reduce_sum_xor16(dot_f32x16_u4(xm0, xm1, xm2, xm3, w3) * sc.w)) * nm.w; \
            }
            HCUP_SM4(true,   0u, a0_0, a0_1, a0_2, a0_3);
            HCUP_SM4(M > 1u, 1u, a1_0, a1_1, a1_2, a1_3);
            HCUP_SM4(M > 2u, 2u, a2_0, a2_1, a2_2, a2_3);
            HCUP_SM4(M > 3u, 3u, a3_0, a3_1, a3_2, a3_3);
#undef HCUP_SM4
        }

#define HCUP_SM4_WR(COND, MI, A0, A1, A2, A3) \
        if (COND) { \
            const float m0 = (A0 + simd_shuffle_xor(A0, 16u)) * 0.25f; \
            const float m1 = (A1 + simd_shuffle_xor(A1, 16u)) * 0.25f; \
            const float m2 = (A2 + simd_shuffle_xor(A2, 16u)) * 0.25f; \
            const float m3 = (A3 + simd_shuffle_xor(A3, 16u)) * 0.25f; \
            if (simd_lane == 0u) { \
                *reinterpret_cast<device float4*>(mixed_out + (ulong)(MI) * (ulong)p.d + (ulong)col_base) = float4(m0, m1, m2, m3); \
            } \
        }
        HCUP_SM4_WR(true,   0u, a0_0, a0_1, a0_2, a0_3);
        HCUP_SM4_WR(M > 1u, 1u, a1_0, a1_1, a1_2, a1_3);
        HCUP_SM4_WR(M > 2u, 2u, a2_0, a2_1, a2_2, a2_3);
        HCUP_SM4_WR(M > 3u, 3u, a3_0, a3_1, a3_2, a3_3);
#undef HCUP_SM4_WR
        return;
    }

    // Spill-free uint4 vectorized general Small-M path (handles M = 5..8 fallback and any hc_count / tail cols)
    const float inv_hc = 1.0f / (float)p.hc_count;
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    const uint x_off = lane_in_blk << 4;

    for (uint ci = 0u; ci < 4u; ++ci) {
        const uint col = col_base + ci;
        if (col >= p.d) break;
        float ma0 = 0.0f, ma1 = 0.0f, ma2 = 0.0f, ma3 = 0.0f;
        float ma4 = 0.0f, ma5 = 0.0f, ma6 = 0.0f, ma7 = 0.0f;
        if (p.lowrank == 256u) {
            for (uint c_pair = 0u; c_pair < p.hc_count; c_pair += 2u) {
                const uint c = c_pair + blk_half;
                const bool valid_c = (c < p.hc_count);
                const uint up_row = valid_c ? (c * p.d + col) : col;
                device const uint4* wb = reinterpret_cast<device const uint4*>(w_up + (ulong)up_row * 256ul);
                const uint4 wv = valid_c ? wb[lane_in_blk] : uint4(0u);
                const float sc = valid_c ? s_up[up_row] : 0.0f;
#define HCUP_SM8(COND, MI, MA) \
                if (COND) { \
                    const float4 xm0 = *reinterpret_cast<threadgroup const float4*>(&low_rot[(MI)][x_off + 0u]); \
                    const float4 xm1 = *reinterpret_cast<threadgroup const float4*>(&low_rot[(MI)][x_off + 4u]); \
                    const float4 xm2 = *reinterpret_cast<threadgroup const float4*>(&low_rot[(MI)][x_off + 8u]); \
                    const float4 xm3 = *reinterpret_cast<threadgroup const float4*>(&low_rot[(MI)][x_off + 12u]); \
                    const float um = simd_reduce_sum_xor16(dot_f32x16_u4(xm0, xm1, xm2, xm3, wv) * sc); \
                    if (valid_c) MA += fast_sigmoid(um) * normed[(ulong)(MI) * (ulong)hc_dim + (ulong)up_row]; \
                }
                HCUP_SM8(true,   0u, ma0); HCUP_SM8(M > 1u, 1u, ma1); HCUP_SM8(M > 2u, 2u, ma2); HCUP_SM8(M > 3u, 3u, ma3);
                HCUP_SM8(M > 4u, 4u, ma4); HCUP_SM8(M > 5u, 5u, ma5); HCUP_SM8(M > 6u, 6u, ma6); HCUP_SM8(M > 7u, 7u, ma7);
#undef HCUP_SM8
            }
        }
#define HCUP_SM8_WR(COND, MI, MA) \
        if (COND) { \
            const float mv = (MA + simd_shuffle_xor(MA, 16u)) * inv_hc; \
            if (simd_lane == 0u) mixed_out[(ulong)(MI) * (ulong)p.d + (ulong)col] = mv; \
        }
        HCUP_SM8_WR(true,   0u, ma0); HCUP_SM8_WR(M > 1u, 1u, ma1); HCUP_SM8_WR(M > 2u, 2u, ma2); HCUP_SM8_WR(M > 3u, 3u, ma3);
        HCUP_SM8_WR(M > 4u, 4u, ma4); HCUP_SM8_WR(M > 5u, 5u, ma5); HCUP_SM8_WR(M > 6u, 6u, ma6); HCUP_SM8_WR(M > 7u, 7u, ma7);
#undef HCUP_SM8_WR
    }
}

struct HcDownActParams {
    uint seq_len;
    uint lowrank;
    uint hc_count;
    uint use_combine;
    uint down_stride; // padded row stride of `down_in` (>= lowrank + (use_combine ? hc_count : 0))
    uint _pad;
};

kernel void qwen4_hc_down_act(
    device const float* down_in [[buffer(0)]],
    device float* low_out       [[buffer(1)]],
    device float* inject_out    [[buffer(2)]],
    constant HcDownActParams& p [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    const uint down_dim = p.lowrank + (p.use_combine ? p.hc_count : 0u);
    if (col >= down_dim || m >= p.seq_len) return;

    const float inv_hc = 1.0f / (float)p.hc_count;
    const float v = down_in[(ulong)m * (ulong)p.down_stride + (ulong)col] * inv_hc;
    if (col < p.lowrank) {
        low_out[(ulong)m * (ulong)p.lowrank + (ulong)col] = fast_silu(v);
    } else if (p.use_combine) {
        inject_out[(ulong)m * (ulong)p.hc_count + (ulong)(col - p.lowrank)] = 2.0f * fast_sigmoid(v);
    }
}

// Prefill & Small-M Fused `hc_down_act` + Signed FWHT-256 + Symmetric INT8 Quantize for `lowrank == 256`!
// Eliminates `hc_low` R+W + 82 `fwht_quantize_i8_b256` dispatches + 82 global barriers!
// Grid: (seq_len, 1, 1), TG: (32, 1, 1) (1 SG per token).
kernel void qwen4_hc_down_act_fwht_i8_b256(
    device const float* down_in [[buffer(0)]],
    device char* out_i8         [[buffer(1)]],
    device float* out_scales    [[buffer(2)]],
    device float* inject_out    [[buffer(3)]],
    constant HcDownActParams& p [[buffer(4)]],
    uint m                      [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]])
{
    if (m >= p.seq_len) return;
    const float inv_hc = 1.0f / (float)p.hc_count;
    const ulong row_base = (ulong)m * (ulong)p.down_stride;
    const uint base = simd_lane * 8u;
    const uint seed = p._pad; // pass HINT8_SEED in `_pad`

    const float4 a4 = *reinterpret_cast<device const float4*>(down_in + row_base + base) * inv_hc;
    const float4 b4 = *reinterpret_cast<device const float4*>(down_in + row_base + base + 4u) * inv_hc;

    float v[8] = {
        fast_silu(a4.x) * hadamard_sign_f32(base + 0u, seed),
        fast_silu(a4.y) * hadamard_sign_f32(base + 1u, seed),
        fast_silu(a4.z) * hadamard_sign_f32(base + 2u, seed),
        fast_silu(a4.w) * hadamard_sign_f32(base + 3u, seed),
        fast_silu(b4.x) * hadamard_sign_f32(base + 4u, seed),
        fast_silu(b4.y) * hadamard_sign_f32(base + 5u, seed),
        fast_silu(b4.z) * hadamard_sign_f32(base + 6u, seed),
        fast_silu(b4.w) * hadamard_sign_f32(base + 7u, seed),
    };
    fwht256_in_register(v, simd_lane);

    float amax = max(max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3]))),
                     max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7]))));
    amax = simd_max(amax);
    const float scale = amax / 127.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const ulong dst_off = (ulong)m * 256ul + (ulong)base;
    *reinterpret_cast<device char4*>(out_i8 + dst_off) = char4(
        (char)clamp(rint(v[0] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[1] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[2] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[3] * inv_scale), -127.0f, 127.0f));
    *reinterpret_cast<device char4*>(out_i8 + dst_off + 4u) = char4(
        (char)clamp(rint(v[4] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[5] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[6] * inv_scale), -127.0f, 127.0f),
        (char)clamp(rint(v[7] * inv_scale), -127.0f, 127.0f));
    if (simd_lane == 0u) out_scales[m] = scale;

    if (p.use_combine != 0u && simd_lane < p.hc_count) {
        const float iv = down_in[row_base + 256ul + (ulong)simd_lane] * inv_hc;
        inject_out[(ulong)m * (ulong)p.hc_count + (ulong)simd_lane] = 2.0f * fast_sigmoid(iv);
    }
}

struct HcMixParams {
    uint seq_len;
    uint d;
    uint hc_count;
    uint _pad;
};

#if QWEN4_HAS_MPP_NAX
// Prefill Fused `hc.up` W8A8 NAX (K=256 = 1 block!) + `sigmoid(up) * hc_normed` + reduce -> `mixed`!
// Eliminates `hc_up` 67 MB/block R+W (-11 GB/2048-chunk!) + 82 dispatches + 82 global barriers!
// Requires: M >= 64, (M % 32) == 0 (or handles boundary with padded x_i8), (D % 64) == 0, lowrank == 256.
// Grid: (ceil(D / 128), ceil(M / 64), 1), TG: (128, 1, 1) (4 independent 32x64 per-SG NAX tiles).
kernel void qwen4_hc_up_mix_w8a8_nax(
    device const int8_t* x_i8    [[buffer(0)]], // [M_padded, 256]
    device const float* x_scales [[buffer(1)]], // [M]
    device const int8_t* w_up    [[buffer(2)]], // [hc_count * D, 256]
    device const float* s_up     [[buffer(3)]], // [hc_count * D]
    device const float* normed   [[buffer(4)]], // [M, hc_count * D]
    device float* mixed          [[buffer(5)]], // [M, D]
    constant HcMixParams& p      [[buffer(6)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;
    constexpr int BLOCK_K = 256;
    constexpr uint16_t MAX_COOP_CAP = 64u;

    const int block_m = (int)(tg_id.y * 64u + (simd_id >> 1) * 32u);
    const int block_d = (int)(tg_id.x * 128u + (simd_id & 1u) * 64u);
    const int M = (int)p.seq_len;
    const int D = (int)p.d;
    if (block_m >= M || block_d >= D) return;

    const int hc_dim = (int)(p.hc_count * p.d);
    const int M_pad = ((M + 31) / 32) * 32;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(BLOCK_K, M_pad));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_up), dextents<int32_t, 2>(BLOCK_K, hc_dim));

    auto sA = tA.template slice<BLOCK_K, SG_M>(0, block_m);
    auto sB0 = tB.template slice<BLOCK_K, SG_N>(0, block_d);
    auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB0), int32_t>();
    const uint16_t cap = min(cT.get_capacity(), MAX_COOP_CAP);

    float acc[MAX_COOP_CAP];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < MAX_COOP_CAP; ++i) acc[i] = 0.0f;

    const uint lane_m = (uint)block_m + simd_lane;
    const float xs_lane = (lane_m < p.seq_len) ? x_scales[lane_m] : 0.0f;

    for (uint c = 0u; c < p.hc_count; ++c) {
        const uint row_off = c * p.d + (uint)block_d;
        const float ws_lo = s_up[row_off + simd_lane];
        const float ws_hi = s_up[row_off + simd_lane + 32u];

        auto sB = tB.template slice<BLOCK_K, SG_N>(0, (int)row_off);
        op.run(sA, sB, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cT.is_valid_element(i);
            auto idx = cT.get_multidimensional_index(i);
            const ushort r = valid ? (ushort)idx[1] : 0u;
            const ushort col = valid ? (ushort)idx[0] : 0u;
            const float xs_v = simd_shuffle(xs_lane, r);
            const float ws_v0 = simd_shuffle(ws_lo, col & 31u);
            const float ws_v1 = simd_shuffle(ws_hi, col & 31u);
            const float ws_v = (col < 32u) ? ws_v0 : ws_v1;
            if (valid) {
                const uint gm = (uint)block_m + (uint)r;
                if (gm < p.seq_len) {
                    const float up_val = float(cT[i]) * (xs_v * ws_v);
                    const float nv = normed[(ulong)gm * (ulong)hc_dim + (ulong)(row_off + (uint)col)];
                    acc[i] = fma(fast_sigmoid(up_val), nv, acc[i]);
                }
            }
        }
    }

    const float inv_hc = 1.0f / (float)p.hc_count;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint gm = (uint)block_m + (uint)idx[1];
            const uint gd = (uint)block_d + (uint)idx[0];
            if (gm < p.seq_len && gd < p.d) {
                mixed[(ulong)gm * (ulong)p.d + (ulong)gd] = acc[i] * inv_hc;
            }
        }
    }
}

// Narrow (M = 2..63) Fused `hc.up` W8A8 NAX (16x32x256, 8 KB TG SRAM!) + `sigmoid(up) * hc_normed` + reduce -> `mixed`!
// 4 SGs/TG process streams `c = simd_id, simd_id + 4, ...` in parallel for the same `16x32` tile ->
// 64 TGs x 4 SGs = 256 SGs at D=2048, ZERO `hc_up` DRAM R+W, ZERO `hc_mix_reduce` dispatch!
// Grid: (ceil(D / 32), ceil(M / 16), 1), TG: (128, 1, 1).
kernel void qwen4_hc_up_mix_w8a8_nax_narrow(
    device const int8_t* x_i8    [[buffer(0)]], // [M_padded, 256]
    device const float* x_scales [[buffer(1)]], // [M]
    device const int8_t* w_up    [[buffer(2)]], // [hc_count * D, 256]
    device const float* s_up     [[buffer(3)]], // [hc_count * D]
    device const float* normed   [[buffer(4)]], // [M, hc_count * D]
    device float* mixed          [[buffer(5)]], // [M, D]
    constant HcMixParams& p      [[buffer(6)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    constexpr int SG_M = 16;
    constexpr int SG_N = 32;
    constexpr int BLOCK_K = 256;
    constexpr uint16_t MAX_COOP_CAP = 32u;

    const int block_m = (int)(tg_id.y * 16u);
    const int block_d = (int)(tg_id.x * 32u);
    const int M = (int)p.seq_len;
    const int D = (int)p.d;
    if (block_m >= M || block_d >= D) return;

    const int hc_dim = (int)(p.hc_count * p.d);
    const int M_pad = ((M + 15) / 16) * 16;

    threadgroup float tg_acc[4][16 * 32];

    if (simd_id < p.hc_count) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            SG_M, SG_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

        auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(BLOCK_K, M_pad));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_up), dextents<int32_t, 2>(BLOCK_K, hc_dim));

        auto sA = tA.template slice<BLOCK_K, SG_M>(0, block_m);
        auto sB0 = tB.template slice<BLOCK_K, SG_N>(0, block_d);
        auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB0), int32_t>();
        const uint16_t cap = min(cT.get_capacity(), MAX_COOP_CAP);

        const uint lane_m = (uint)block_m + simd_lane;
        const float xs_lane = (simd_lane < 16u && lane_m < p.seq_len) ? x_scales[lane_m] : 0.0f;

        for (uint c = simd_id; c < p.hc_count; c += 4u) {
            const uint row_off = c * p.d + (uint)block_d;
            const float ws_lane = s_up[row_off + simd_lane];

            auto sB = tB.template slice<BLOCK_K, SG_N>(0, (int)row_off);
            op.run(sA, sB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? (ushort)idx[1] : 0u;
                const ushort col = valid ? (ushort)idx[0] : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v = simd_shuffle(ws_lane, col);
                if (valid) {
                    const uint gm = (uint)block_m + (uint)r;
                    if (gm < p.seq_len) {
                        const float up_val = float(cT[i]) * (xs_v * ws_v);
                        const float nv = normed[(ulong)gm * (ulong)hc_dim + (ulong)(row_off + (uint)col)];
                        const float contrib = fast_sigmoid(up_val) * nv;
                        if (c == simd_id) {
                            tg_acc[simd_id][(uint)r * 32u + (uint)col] = contrib;
                        } else {
                            tg_acc[simd_id][(uint)r * 32u + (uint)col] += contrib;
                        }
                    }
                }
            }
        }
    } else {
        for (uint e = simd_lane; e < 512u; e += 32u) {
            tg_acc[simd_id][e] = 0.0f;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_hc = 1.0f / (float)p.hc_count;
    for (uint e = tid; e < 512u; e += 128u) {
        const uint r = e >> 5;
        const uint col = e & 31u;
        const uint gm = (uint)block_m + r;
        const uint gd = (uint)block_d + col;
        if (gm < p.seq_len && gd < p.d) {
            const float sum = (tg_acc[0][e] + tg_acc[1][e]) + (tg_acc[2][e] + tg_acc[3][e]);
            mixed[(ulong)gm * (ulong)p.d + (ulong)gd] = sum * inv_hc;
        }
    }
}
#endif

kernel void qwen4_hc_mix_reduce(
    device const float* normed [[buffer(0)]],
    device const float* up_out [[buffer(1)]],
    device float* mixed        [[buffer(2)]],
    constant HcMixParams& p    [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;

    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    float acc = 0.0f;
    for (uint c = 0u; c < p.hc_count; ++c) {
        const ulong idx = base + (ulong)c * (ulong)p.d + (ulong)col;
        acc += fast_sigmoid(up_out[idx]) * normed[idx];
    }
    mixed[(ulong)m * (ulong)p.d + (ulong)col] = acc / (float)p.hc_count;
}

kernel void qwen4_hc_inject(
    device float* hyper        [[buffer(0)]],
    device const float* sub    [[buffer(1)]],
    device const float* inject [[buffer(2)]],
    constant HcMixParams& p    [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;

    const float sv = sub[(ulong)m * (ulong)p.d + (ulong)col];
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    const ulong ibase = (ulong)m * (ulong)p.hc_count;
    for (uint c = 0u; c < p.hc_count; ++c) {
        hyper[base + (ulong)c * (ulong)p.d + (ulong)col] += inject[ibase + c] * sv;
    }
}

struct InlineStackedHint8Params {
    uint m;
    uint k;
    uint num_blocks;
    uint num_slices;
    uint slice_rows[4];
    uint scale_offsets[4];
    uint seed;
    uint _pad0;
};

// Inline TG-SRAM FWHT-256 Stacked HINT8 GEMV for M = 1 (`K <= 2048` = 8 KiB TG SRAM)!
// Eliminates 40 `rotate_hint8_b256` dispatches + 40 global barriers across GDN & QSA!
kernel void qwen4_gemv_hint8_inline_stacked_m1_f32(
    device const float* x          [[buffer(0)]],
    device const char* w_stacked   [[buffer(1)]],
    device const float* s_stacked  [[buffer(2)]],
    device float* out0             [[buffer(3)]],
    device float* out1             [[buffer(4)]],
    device float* out2             [[buffer(5)]],
    device float* out3             [[buffer(6)]],
    constant InlineStackedHint8Params& p [[buffer(7)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint n0_lim = p.slice_rows[0];
    const uint n1_lim = n0_lim + ((p.num_slices > 1u) ? p.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((p.num_slices > 2u) ? p.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((p.num_slices > 3u) ? p.slice_rows[3] : 0u);

    const uint r0 = (tg_id * 4u + simd_id) * 2u;
    const bool valid_r0 = (r0 < total_n);
    const uint r0_safe = valid_r0 ? r0 : 0u;
    const uint r1 = r0 + 1u;
    const bool has_r1 = (r1 < total_n);

    uint s_idx0 = 0u, lr0 = r0_safe;
    if (r0_safe < n0_lim)      { s_idx0 = 0u; lr0 = r0_safe; }
    else if (r0_safe < n1_lim) { s_idx0 = 1u; lr0 = r0_safe - n0_lim; }
    else if (r0_safe < n2_lim) { s_idx0 = 2u; lr0 = r0_safe - n1_lim; }
    else                       { s_idx0 = 3u; lr0 = r0_safe - n2_lim; }

    uint s_idx1 = s_idx0, lr1 = lr0;
    if (has_r1) {
        if (r1 < n0_lim)      { s_idx1 = 0u; lr1 = r1; }
        else if (r1 < n1_lim) { s_idx1 = 1u; lr1 = r1 - n0_lim; }
        else if (r1 < n2_lim) { s_idx1 = 2u; lr1 = r1 - n1_lim; }
        else                  { s_idx1 = 3u; lr1 = r1 - n2_lim; }
    }

    const uint ss0 = p.slice_rows[s_idx0];
    const uint ss1 = p.slice_rows[s_idx1];
    device const float* sb0 = s_stacked + (ulong)p.scale_offsets[s_idx0] + (ulong)lr0;
    device const float* sb1 = s_stacked + (ulong)p.scale_offsets[s_idx1] + (ulong)lr1;
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w_stacked + (ulong)r0_safe * (ulong)p.k);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w_stacked + (ulong)(has_r1 ? r1 : r0_safe) * (ulong)p.k);

    threadgroup float x_tile[4][256]; // 4 blocks = 4 KiB TG SRAM (8 TGs/core!)
    threadgroup const float4* x4 = reinterpret_cast<threadgroup const float4*>(&x_tile[0][0]);

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint g = 0u; g < p.num_blocks; g += 4u) {
        const uint bg_rot = g + simd_id;
        if (bg_rot < p.num_blocks) {
            const uint base = bg_rot * 256u + simd_lane * 8u;
            const float4 a4 = *reinterpret_cast<device const float4*>(x + base);
            const float4 b4 = *reinterpret_cast<device const float4*>(x + base + 4u);
            float v[8] = {
                a4.x * hadamard_sign_f32(base + 0u, p.seed),
                a4.y * hadamard_sign_f32(base + 1u, p.seed),
                a4.z * hadamard_sign_f32(base + 2u, p.seed),
                a4.w * hadamard_sign_f32(base + 3u, p.seed),
                b4.x * hadamard_sign_f32(base + 4u, p.seed),
                b4.y * hadamard_sign_f32(base + 5u, p.seed),
                b4.z * hadamard_sign_f32(base + 6u, p.seed),
                b4.w * hadamard_sign_f32(base + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            const uint dst = simd_lane * 8u;
            *reinterpret_cast<threadgroup float4*>(&x_tile[simd_id][dst]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&x_tile[simd_id][dst + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r0) {
            {
                const uint bg = g + blk_half;
                if (bg < p.num_blocks) {
                    const uint x_off = (blk_half << 6) + (lane_in_blk << 2);
                    const float4 xv0 = x4[x_off], xv1 = x4[x_off + 1u], xv2 = x4[x_off + 2u], xv3 = x4[x_off + 3u];
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    acc0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_u4[w_idx]), sb0[(ulong)bg * (ulong)ss0], acc0);
                    if (has_r1) acc1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_u4[w_idx]), sb1[(ulong)bg * (ulong)ss1], acc1);
                }
            }
            {
                const uint bg = g + 2u + blk_half;
                if (bg < p.num_blocks) {
                    const uint x_off = ((2u + blk_half) << 6) + (lane_in_blk << 2);
                    const float4 xv0 = x4[x_off], xv1 = x4[x_off + 1u], xv2 = x4[x_off + 2u], xv3 = x4[x_off + 3u];
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    acc0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_u4[w_idx]), sb0[(ulong)bg * (ulong)ss0], acc0);
                    if (has_r1) acc1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_u4[w_idx]), sb1[(ulong)bg * (ulong)ss1], acc1);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!valid_r0) return;
    const float t0 = simd_reduce_sum_xor(acc0);
    if (simd_lane == 0u) {
        device float* dst0 = (s_idx0 == 0u) ? out0 : ((s_idx0 == 1u) ? out1 : ((s_idx0 == 2u) ? out2 : out3));
        dst0[lr0] = t0;
    }
    if (has_r1) {
        const float t1 = simd_reduce_sum_xor(acc1);
        if (simd_lane == 0u) {
            device float* dst1 = (s_idx1 == 0u) ? out0 : ((s_idx1 == 1u) ? out1 : ((s_idx1 == 2u) ? out2 : out3));
            dst1[lr1] = t1;
        }
    }
}

// Tiled Inline TG-SRAM FWHT-256 Stacked HINT8 GEMV for M = 2 (4 KiB TG SRAM, any K!)
kernel void qwen4_gemv_hint8_inline_stacked_m2_f32(
    device const float* x          [[buffer(0)]],
    device const char* w_stacked   [[buffer(1)]],
    device const float* s_stacked  [[buffer(2)]],
    device float* out0             [[buffer(3)]],
    device float* out1             [[buffer(4)]],
    device float* out2             [[buffer(5)]],
    device float* out3             [[buffer(6)]],
    constant InlineStackedHint8Params& p [[buffer(7)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint n0_lim = p.slice_rows[0];
    const uint n1_lim = n0_lim + ((p.num_slices > 1u) ? p.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((p.num_slices > 2u) ? p.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((p.num_slices > 3u) ? p.slice_rows[3] : 0u);

    const uint r0 = (tg_id * 4u + simd_id) * 2u;
    const bool valid_r0 = (r0 < total_n);
    const uint r0_safe = valid_r0 ? r0 : 0u;
    const uint r1 = r0 + 1u;
    const bool has_r1 = (r1 < total_n);

    uint s_idx0 = 0u, lr0 = r0_safe;
    if (r0_safe < n0_lim)      { s_idx0 = 0u; lr0 = r0_safe; }
    else if (r0_safe < n1_lim) { s_idx0 = 1u; lr0 = r0_safe - n0_lim; }
    else if (r0_safe < n2_lim) { s_idx0 = 2u; lr0 = r0_safe - n1_lim; }
    else                       { s_idx0 = 3u; lr0 = r0_safe - n2_lim; }

    uint s_idx1 = s_idx0, lr1 = lr0;
    if (has_r1) {
        if (r1 < n0_lim)      { s_idx1 = 0u; lr1 = r1; }
        else if (r1 < n1_lim) { s_idx1 = 1u; lr1 = r1 - n0_lim; }
        else if (r1 < n2_lim) { s_idx1 = 2u; lr1 = r1 - n1_lim; }
        else                  { s_idx1 = 3u; lr1 = r1 - n2_lim; }
    }

    const uint ss0 = p.slice_rows[s_idx0];
    const uint ss1 = p.slice_rows[s_idx1];
    device const float* sb0 = s_stacked + (ulong)p.scale_offsets[s_idx0] + (ulong)lr0;
    device const float* sb1 = s_stacked + (ulong)p.scale_offsets[s_idx1] + (ulong)lr1;
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w_stacked + (ulong)r0_safe * (ulong)p.k);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w_stacked + (ulong)(has_r1 ? r1 : r0_safe) * (ulong)p.k);

    threadgroup float x_tile[2][512]; // 2 tokens x 2 blocks = 4 KiB TG SRAM!
    threadgroup const float4* x0_4 = reinterpret_cast<threadgroup const float4*>(x_tile[0]);
    threadgroup const float4* x1_4 = reinterpret_cast<threadgroup const float4*>(x_tile[1]);

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;

    for (uint g = 0u; g < p.num_blocks; g += 2u) {
        const uint mi = simd_id >> 1;
        const uint lb = simd_id & 1u;
        const uint bg_rot = g + lb;
        if (bg_rot < p.num_blocks) {
            const uint base = bg_rot * 256u + simd_lane * 8u;
            device const float* src = x + (ulong)mi * (ulong)p.k + (ulong)base;
            const float4 a4 = *reinterpret_cast<device const float4*>(src);
            const float4 b4 = *reinterpret_cast<device const float4*>(src + 4u);
            float v[8] = {
                a4.x * hadamard_sign_f32(base + 0u, p.seed),
                a4.y * hadamard_sign_f32(base + 1u, p.seed),
                a4.z * hadamard_sign_f32(base + 2u, p.seed),
                a4.w * hadamard_sign_f32(base + 3u, p.seed),
                b4.x * hadamard_sign_f32(base + 4u, p.seed),
                b4.y * hadamard_sign_f32(base + 5u, p.seed),
                b4.z * hadamard_sign_f32(base + 6u, p.seed),
                b4.w * hadamard_sign_f32(base + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            const uint dst = lb * 256u + simd_lane * 8u;
            *reinterpret_cast<threadgroup float4*>(&x_tile[mi][dst]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&x_tile[mi][dst + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bg = g + blk_half;
        if (valid_r0 && bg < p.num_blocks) {
            const uint w_idx = (bg << 4) + lane_in_blk;
            const uint4 wv0 = w0_u4[w_idx];
            const float sc0 = sb0[(ulong)bg * (ulong)ss0];
            const uint4 wv1 = has_r1 ? w1_u4[w_idx] : wv0;
            const float sc1 = has_r1 ? sb1[(ulong)bg * (ulong)ss1] : 0.0f;
            const uint x_off = (blk_half << 6) + (lane_in_blk << 2);
            {
                const float4 xv0 = x0_4[x_off], xv1 = x0_4[x_off + 1u], xv2 = x0_4[x_off + 2u], xv3 = x0_4[x_off + 3u];
                a0_0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), sc0, a0_0);
                if (has_r1) a1_0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), sc1, a1_0);
            }
            {
                const float4 xv0 = x1_4[x_off], xv1 = x1_4[x_off + 1u], xv2 = x1_4[x_off + 2u], xv3 = x1_4[x_off + 3u];
                a0_1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), sc0, a0_1);
                if (has_r1) a1_1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), sc1, a1_1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!valid_r0) return;
    const float t0_0 = simd_reduce_sum_xor(a0_0);
    const float t0_1 = simd_reduce_sum_xor(a0_1);
    if (simd_lane == 0u) {
        device float* dst0 = (s_idx0 == 0u) ? out0 : ((s_idx0 == 1u) ? out1 : ((s_idx0 == 2u) ? out2 : out3));
        dst0[lr0] = t0_0;
        dst0[(ulong)ss0 + (ulong)lr0] = t0_1;
    }
    if (has_r1) {
        const float t1_0 = simd_reduce_sum_xor(a1_0);
        const float t1_1 = simd_reduce_sum_xor(a1_1);
        if (simd_lane == 0u) {
            device float* dst1 = (s_idx1 == 0u) ? out0 : ((s_idx1 == 1u) ? out1 : ((s_idx1 == 2u) ? out2 : out3));
            dst1[lr1] = t1_0;
            dst1[(ulong)ss1 + (ulong)lr1] = t1_1;
        }
    }
}

struct MvHcInjectParams {
    uint n;
    uint k;
    uint num_blocks;
    uint hc_count;
    uint m;
    uint seed;
};

// Fused M = 1 Tiled Inline TG-SRAM FWHT-256 `out_proj` / `o_proj` (2 rows/SG, 4 KiB TG SRAM, any K!) + HC inject!
kernel void qwen4_h8_mv_hc_inject_inline_f32(
    device const float* x_in      [[buffer(0)]],
    device const char* w          [[buffer(1)]],
    device const float* scales    [[buffer(2)]],
    device const float* hc_inject [[buffer(3)]],
    device float* hyper           [[buffer(4)]],
    constant MvHcInjectParams& p  [[buffer(5)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    const bool valid_r0 = (r0 < p.n);
    const uint r0_safe = valid_r0 ? r0 : 0u;
    const bool has_r1 = (r0 + 1u < p.n);
    const uint r1 = has_r1 ? (r0 + 1u) : r0_safe;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r0_safe * (ulong)p.k);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r1 * (ulong)p.k);

    threadgroup float x_tile[4][256]; // 4 blocks = 4 KiB TG SRAM!
    threadgroup const float4* x4 = reinterpret_cast<threadgroup const float4*>(&x_tile[0][0]);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g = 0u; g < p.num_blocks; g += 4u) {
        const uint bg_rot = g + simd_id;
        if (bg_rot < p.num_blocks) {
            const uint base = bg_rot * 256u + simd_lane * 8u;
            const float4 a4 = *reinterpret_cast<device const float4*>(x_in + base);
            const float4 b4 = *reinterpret_cast<device const float4*>(x_in + base + 4u);
            float v[8] = {
                a4.x * hadamard_sign_f32(base + 0u, p.seed),
                a4.y * hadamard_sign_f32(base + 1u, p.seed),
                a4.z * hadamard_sign_f32(base + 2u, p.seed),
                a4.w * hadamard_sign_f32(base + 3u, p.seed),
                b4.x * hadamard_sign_f32(base + 4u, p.seed),
                b4.y * hadamard_sign_f32(base + 5u, p.seed),
                b4.z * hadamard_sign_f32(base + 6u, p.seed),
                b4.w * hadamard_sign_f32(base + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            const uint dst = simd_lane * 8u;
            *reinterpret_cast<threadgroup float4*>(&x_tile[simd_id][dst]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&x_tile[simd_id][dst + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r0) {
            {
                const uint bg = g + blk_half;
                if (bg < p.num_blocks) {
                    const uint x_off = (blk_half << 6) + (lane_in_blk << 2);
                    const float4 xv0 = x4[x_off], xv1 = x4[x_off + 1u], xv2 = x4[x_off + 2u], xv3 = x4[x_off + 3u];
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    const ulong s_off = (ulong)bg * (ulong)p.n;
                    acc0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_u4[w_idx]), scales[s_off + r0_safe], acc0);
                    if (has_r1) acc1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_u4[w_idx]), scales[s_off + r1], acc1);
                }
            }
            {
                const uint bg = g + 2u + blk_half;
                if (bg < p.num_blocks) {
                    const uint x_off = ((2u + blk_half) << 6) + (lane_in_blk << 2);
                    const float4 xv0 = x4[x_off], xv1 = x4[x_off + 1u], xv2 = x4[x_off + 2u], xv3 = x4[x_off + 3u];
                    const uint w_idx = (bg << 4) + lane_in_blk;
                    const ulong s_off = (ulong)bg * (ulong)p.n;
                    acc0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_u4[w_idx]), scales[s_off + r0_safe], acc0);
                    if (has_r1) acc1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_u4[w_idx]), scales[s_off + r1], acc1);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!valid_r0) return;
    const float v0 = simd_reduce_sum_xor(acc0);
    const float v1 = has_r1 ? simd_reduce_sum_xor(acc1) : 0.0f;
    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv = hc_inject[c];
            hyper[(ulong)c * (ulong)p.n + (ulong)r0] += iv * v0;
            if (has_r1) hyper[(ulong)c * (ulong)p.n + (ulong)r1] += iv * v1;
        }
    }
}

// Fused M = 2 Tiled Inline TG-SRAM FWHT-256 `out_proj` / `o_proj` (2 rows/SG, any K!) + HC inject!
// Rotates 2 blocks (= 512 floats) per pass for BOTH tokens in 4 KiB TG SRAM (zero global rotate dispatch!).
kernel void qwen4_h8_m2_hc_inject_inline_f32(
    device const float* x_in      [[buffer(0)]],
    device const char* w          [[buffer(1)]],
    device const float* scales    [[buffer(2)]],
    device const float* hc_inject [[buffer(3)]],
    device float* hyper           [[buffer(4)]],
    constant MvHcInjectParams& p  [[buffer(5)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    const bool valid_r0 = (r0 < p.n);
    const bool has_r1 = (r0 + 1u < p.n);
    const uint r1 = has_r1 ? (r0 + 1u) : (valid_r0 ? r0 : 0u);
    const uint r0_safe = valid_r0 ? r0 : 0u;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r0_safe * (ulong)p.k);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r1 * (ulong)p.k);

    threadgroup float x_tile[2][512]; // 2 tokens x 2 blocks of 256 = 4 KiB!
    threadgroup const float4* x0_4 = reinterpret_cast<threadgroup const float4*>(x_tile[0]);
    threadgroup const float4* x1_4 = reinterpret_cast<threadgroup const float4*>(x_tile[1]);

    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;

    for (uint g = 0u; g < p.num_blocks; g += 2u) {
        // 4 SGs rotate (mi = simd_id >> 1, local_b = simd_id & 1) in 10 cycles!
        const uint mi = simd_id >> 1;
        const uint lb = simd_id & 1u;
        const uint bg_rot = g + lb;
        if (bg_rot < p.num_blocks) {
            const uint base = bg_rot * 256u + simd_lane * 8u;
            device const float* src = x_in + (ulong)mi * (ulong)p.k + (ulong)base;
            const float4 a4 = *reinterpret_cast<device const float4*>(src);
            const float4 b4 = *reinterpret_cast<device const float4*>(src + 4u);
            float v[8] = {
                a4.x * hadamard_sign_f32(base + 0u, p.seed),
                a4.y * hadamard_sign_f32(base + 1u, p.seed),
                a4.z * hadamard_sign_f32(base + 2u, p.seed),
                a4.w * hadamard_sign_f32(base + 3u, p.seed),
                b4.x * hadamard_sign_f32(base + 4u, p.seed),
                b4.y * hadamard_sign_f32(base + 5u, p.seed),
                b4.z * hadamard_sign_f32(base + 6u, p.seed),
                b4.w * hadamard_sign_f32(base + 7u, p.seed),
            };
            fwht256_in_register(v, simd_lane);
            const uint dst_base = lb * 256u + simd_lane * 8u;
            *reinterpret_cast<threadgroup float4*>(&x_tile[mi][dst_base]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&x_tile[mi][dst_base + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bg = g + blk_half;
        if (valid_r0 && bg < p.num_blocks) {
            const uint w_idx = (bg << 4) + lane_in_blk;
            const ulong s_off = (ulong)bg * (ulong)p.n;
            const uint4 wv0 = w0_u4[w_idx];
            const float sc0 = scales[s_off + r0_safe];
            const uint4 wv1 = has_r1 ? w1_u4[w_idx] : wv0;
            const float sc1 = has_r1 ? scales[s_off + r1] : 0.0f;
            const uint x_off = (blk_half << 6) + (lane_in_blk << 2);
            {
                const float4 xv0 = x0_4[x_off], xv1 = x0_4[x_off + 1u], xv2 = x0_4[x_off + 2u], xv3 = x0_4[x_off + 3u];
                a0_0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), sc0, a0_0);
                if (has_r1) a1_0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), sc1, a1_0);
            }
            {
                const float4 xv0 = x1_4[x_off], xv1 = x1_4[x_off + 1u], xv2 = x1_4[x_off + 2u], xv3 = x1_4[x_off + 3u];
                a0_1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), sc0, a0_1);
                if (has_r1) a1_1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), sc1, a1_1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!valid_r0) return;
    const float v0_0 = simd_reduce_sum_xor(a0_0), v0_1 = simd_reduce_sum_xor(a0_1);
    const float v1_0 = has_r1 ? simd_reduce_sum_xor(a1_0) : 0.0f;
    const float v1_1 = has_r1 ? simd_reduce_sum_xor(a1_1) : 0.0f;
    if (simd_lane == 0u) {
        const uint hc_dim = p.hc_count * p.n;
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv0 = hc_inject[c];
            const float iv1 = hc_inject[p.hc_count + c];
            hyper[(ulong)c * (ulong)p.n + (ulong)r0] += iv0 * v0_0;
            hyper[(ulong)hc_dim + (ulong)c * (ulong)p.n + (ulong)r0] += iv1 * v0_1;
            if (has_r1) {
                hyper[(ulong)c * (ulong)p.n + (ulong)r1] += iv0 * v1_0;
                hyper[(ulong)hc_dim + (ulong)c * (ulong)p.n + (ulong)r1] += iv1 * v1_1;
            }
        }
    }
}

// Fused M = 1 HINT8 pre-rotated `out_proj` / `o_proj` (2 rows/SG) + HyperConnection residual inject!
kernel void qwen4_h8_mv_hc_inject_f32(
    device const float* x_rot     [[buffer(0)]],
    device const char* w          [[buffer(1)]],
    device const float* scales    [[buffer(2)]],
    device const float* hc_inject [[buffer(3)]],
    device float* hyper           [[buffer(4)]],
    constant MvHcInjectParams& p  [[buffer(5)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.n) return;
    const bool has_r1 = (r0 + 1u < p.n);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_rot);
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r0 * (ulong)p.k);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r1 * (ulong)p.k);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g = 0u; g < p.num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < p.num_blocks) {
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
            const uint w_idx = (bg << 4) + lane_in_blk;
            const ulong s_off = (ulong)bg * (ulong)p.n;
            const uint4 wv0 = w0_u4[w_idx];
            const float sc0 = scales[s_off + r0];
            const uint4 wv1 = has_r1 ? w1_u4[w_idx] : wv0;
            const float sc1 = has_r1 ? scales[s_off + r1] : 0.0f;
            const float4 xv0 = x4[x_off + 0u];
            const float4 xv1 = x4[x_off + 1u];
            const float4 xv2 = x4[x_off + 2u];
            const float4 xv3 = x4[x_off + 3u];
            acc0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), sc0, acc0);
            if (has_r1) {
                acc1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), sc1, acc1);
            }
        }
    }

    const float v0 = simd_reduce_sum_xor(acc0);
    const float v1 = has_r1 ? simd_reduce_sum_xor(acc1) : 0.0f;
    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv = hc_inject[c];
            hyper[(ulong)c * (ulong)p.n + (ulong)r0] += iv * v0;
            if (has_r1) hyper[(ulong)c * (ulong)p.n + (ulong)r1] += iv * v1;
        }
    }
}

// Fused M = 2 2-row/SG HINT8 pre-rotated `out_proj` / `o_proj` + HyperConnection residual inject!
// Halves x_rot reads and doubles uint4 ILP vs 1-row/SG small-M kernel across all 41 layers!
// Grid: (ceil(N / 8), 1, 1), TG: (128, 1, 1).
kernel void qwen4_h8_m2_hc_inject_f32(
    device const float* x_rot     [[buffer(0)]],
    device const char* w          [[buffer(1)]],
    device const float* scales    [[buffer(2)]],
    device const float* hc_inject [[buffer(3)]],
    device float* hyper           [[buffer(4)]],
    constant MvHcInjectParams& p  [[buffer(5)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.n) return;
    const bool has_r1 = (r0 + 1u < p.n);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const float4* x0 = reinterpret_cast<device const float4*>(x_rot);
    device const float4* x1 = reinterpret_cast<device const float4*>(x_rot + (ulong)p.k);
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r0 * (ulong)p.k);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w + (ulong)r1 * (ulong)p.k);

    float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
    for (uint g = 0u; g < p.num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < p.num_blocks) {
            const uint w_idx = (bg << 4) + lane_in_blk;
            const ulong s_off = (ulong)bg * (ulong)p.n;
            const uint4 wv0 = w0_u4[w_idx];
            const float sc0 = scales[s_off + r0];
            const uint4 wv1 = has_r1 ? w1_u4[w_idx] : wv0;
            const float sc1 = has_r1 ? scales[s_off + r1] : 0.0f;
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
            {
                const float4 xv0 = x0[x_off], xv1 = x0[x_off + 1u], xv2 = x0[x_off + 2u], xv3 = x0[x_off + 3u];
                a0_0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), sc0, a0_0);
                if (has_r1) a1_0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), sc1, a1_0);
            }
            {
                const float4 xv0 = x1[x_off], xv1 = x1[x_off + 1u], xv2 = x1[x_off + 2u], xv3 = x1[x_off + 3u];
                a0_1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), sc0, a0_1);
                if (has_r1) a1_1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), sc1, a1_1);
            }
        }
    }

    const float v0_0 = simd_reduce_sum_xor(a0_0), v0_1 = simd_reduce_sum_xor(a0_1);
    const float v1_0 = has_r1 ? simd_reduce_sum_xor(a1_0) : 0.0f;
    const float v1_1 = has_r1 ? simd_reduce_sum_xor(a1_1) : 0.0f;
    if (simd_lane == 0u) {
        const uint hc_dim = p.hc_count * p.n;
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv0 = hc_inject[c];
            const float iv1 = hc_inject[p.hc_count + c];
            hyper[(ulong)c * (ulong)p.n + (ulong)r0] += iv0 * v0_0;
            hyper[(ulong)hc_dim + (ulong)c * (ulong)p.n + (ulong)r0] += iv1 * v0_1;
            if (has_r1) {
                hyper[(ulong)c * (ulong)p.n + (ulong)r1] += iv0 * v1_0;
                hyper[(ulong)hc_dim + (ulong)c * (ulong)p.n + (ulong)r1] += iv1 * v1_1;
            }
        }
    }
}

// Fused Small-M (M = 2..8) HINT8 pre-rotated `out_proj` / `o_proj` + HyperConnection inject!
kernel void qwen4_h8_smallm_hc_inject_f32(
    device const float* x_rot     [[buffer(0)]],
    device const char* w          [[buffer(1)]],
    device const float* scales    [[buffer(2)]],
    device const float* hc_inject [[buffer(3)]],
    device float* hyper           [[buffer(4)]],
    constant MvHcInjectParams& p  [[buffer(5)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id * 4u + simd_id;
    if (row >= p.n) return;

    const uint M = p.m;
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const uint4* w_u4 = reinterpret_cast<device const uint4*>(w + (ulong)row * (ulong)p.k);

    if (M == 2u) {
        float a0 = 0.0f, a1 = 0.0f;
        device const float4* x0 = reinterpret_cast<device const float4*>(x_rot);
        device const float4* x1 = reinterpret_cast<device const float4*>(x_rot + (ulong)p.k);
        for (uint g = 0u; g < p.num_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.num_blocks) {
                const uint4 wv = w_u4[(bg << 4) + lane_in_blk];
                const float sc = scales[(ulong)bg * (ulong)p.n + (ulong)row];
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                a0 = fma(dot_f32x16_u4(x0[x_off], x0[x_off + 1u], x0[x_off + 2u], x0[x_off + 3u], wv), sc, a0);
                a1 = fma(dot_f32x16_u4(x1[x_off], x1[x_off + 1u], x1[x_off + 2u], x1[x_off + 3u], wv), sc, a1);
            }
        }
        const float v0 = simd_reduce_sum_xor(a0);
        const float v1 = simd_reduce_sum_xor(a1);
        if (simd_lane == 0u) {
            const uint hc_dim = p.hc_count * p.n;
            for (uint c = 0u; c < p.hc_count; ++c) {
                hyper[(ulong)c * (ulong)p.n + (ulong)row] += hc_inject[c] * v0;
                hyper[(ulong)hc_dim + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[p.hc_count + c] * v1;
            }
        }
        return;
    }

    if (M <= 4u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint g = 0u; g < p.num_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.num_blocks) {
                const uint4 wv = w_u4[(bg << 4) + lane_in_blk];
                const float sc = scales[(ulong)bg * (ulong)p.n + (ulong)row];
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define SM_INJ(COND, MI, AV) \
                if (COND) { \
                    device const float4* xm = reinterpret_cast<device const float4*>(x_rot + (ulong)(MI) * (ulong)p.k); \
                    AV = fma(dot_f32x16_u4(xm[x_off], xm[x_off + 1u], xm[x_off + 2u], xm[x_off + 3u], wv), sc, AV); \
                }
                SM_INJ(true, 0u, a0);
                SM_INJ(M > 1u, 1u, a1);
                SM_INJ(M > 2u, 2u, a2);
                SM_INJ(M > 3u, 3u, a3);
#undef SM_INJ
            }
        }

        const float v0 = simd_reduce_sum_xor(a0);
        const float v1 = (M > 1u) ? simd_reduce_sum_xor(a1) : 0.0f;
        const float v2 = (M > 2u) ? simd_reduce_sum_xor(a2) : 0.0f;
        const float v3 = (M > 3u) ? simd_reduce_sum_xor(a3) : 0.0f;
        if (simd_lane == 0u) {
            const uint hc_dim = p.hc_count * p.n;
            for (uint c = 0u; c < p.hc_count; ++c) {
                hyper[(ulong)c * (ulong)p.n + (ulong)row] += hc_inject[c] * v0;
                if (M > 1u) hyper[(ulong)hc_dim + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[p.hc_count + c] * v1;
                if (M > 2u) hyper[(ulong)(2u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[2u * p.hc_count + c] * v2;
                if (M > 3u) hyper[(ulong)(3u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[3u * p.hc_count + c] * v3;
            }
        }
        return;
    }

    // Single-read batched M = 5..8 path (non-NAX fallback): 8 scalar registers, ZERO stack spills!
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = 0u; g < p.num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < p.num_blocks) {
            const uint4 wv = w_u4[(bg << 4) + lane_in_blk];
            const float sc = scales[(ulong)bg * (ulong)p.n + (ulong)row];
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define SM_INJ8(COND, MI, AV) \
            if (COND) { \
                device const float4* xm = reinterpret_cast<device const float4*>(x_rot + (ulong)(MI) * (ulong)p.k); \
                AV = fma(dot_f32x16_u4(xm[x_off], xm[x_off + 1u], xm[x_off + 2u], xm[x_off + 3u], wv), sc, AV); \
            }
            SM_INJ8(true,   0u, a0); SM_INJ8(M > 1u, 1u, a1); SM_INJ8(M > 2u, 2u, a2); SM_INJ8(M > 3u, 3u, a3);
            SM_INJ8(M > 4u, 4u, a4); SM_INJ8(M > 5u, 5u, a5); SM_INJ8(M > 6u, 6u, a6); SM_INJ8(M > 7u, 7u, a7);
#undef SM_INJ8
        }
    }

    const float v0 = simd_reduce_sum_xor(a0);
    const float v1 = (M > 1u) ? simd_reduce_sum_xor(a1) : 0.0f;
    const float v2 = (M > 2u) ? simd_reduce_sum_xor(a2) : 0.0f;
    const float v3 = (M > 3u) ? simd_reduce_sum_xor(a3) : 0.0f;
    const float v4 = (M > 4u) ? simd_reduce_sum_xor(a4) : 0.0f;
    const float v5 = (M > 5u) ? simd_reduce_sum_xor(a5) : 0.0f;
    const float v6 = (M > 6u) ? simd_reduce_sum_xor(a6) : 0.0f;
    const float v7 = (M > 7u) ? simd_reduce_sum_xor(a7) : 0.0f;
    if (simd_lane == 0u) {
        const uint hc_dim = p.hc_count * p.n;
        for (uint c = 0u; c < p.hc_count; ++c) {
            hyper[(ulong)c * (ulong)p.n + (ulong)row] += hc_inject[c] * v0;
            if (M > 1u) hyper[(ulong)(1u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[1u * p.hc_count + c] * v1;
            if (M > 2u) hyper[(ulong)(2u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[2u * p.hc_count + c] * v2;
            if (M > 3u) hyper[(ulong)(3u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[3u * p.hc_count + c] * v3;
            if (M > 4u) hyper[(ulong)(4u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[4u * p.hc_count + c] * v4;
            if (M > 5u) hyper[(ulong)(5u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[5u * p.hc_count + c] * v5;
            if (M > 6u) hyper[(ulong)(6u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[6u * p.hc_count + c] * v6;
            if (M > 7u) hyper[(ulong)(7u * hc_dim) + (ulong)c * (ulong)p.n + (ulong)row] += hc_inject[7u * p.hc_count + c] * v7;
        }
    }
}

// ============================================================================
// 4. PLE / Engram Gating, Dilated Depthwise Conv1d, GDN Norm & Attn Gate
// ============================================================================

kernel void qwen4_ple_gate(
    device const float* key_norm   [[buffer(0)]],
    device const float* query_norm [[buffer(1)]],
    device const float* value      [[buffer(2)]],
    device float* gated_out        [[buffer(3)]],
    constant HcMixParams& p        [[buffer(4)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint2 tg_size2                 [[threads_per_threadgroup]])
{
    const uint tg_size = tg_size2.x;
    const uint c = tg_id.x;
    const uint m = tg_id.y;
    if (c >= p.hc_count || m >= p.seq_len) return;

    const ulong base = ((ulong)m * (ulong)p.hc_count + (ulong)c) * (ulong)p.d;
    const ulong vbase = (ulong)m * (ulong)p.d;

    float local_dot = 0.0f;
    for (uint i = tid; i < p.d; i += tg_size) {
        local_dot += key_norm[base + i] * query_norm[base + i];
    }
    local_dot = simd_sum(local_dot);
    threadgroup float sg_dots[8];
    if (simd_lane == 0u) sg_dots[simd_id] = local_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint num_sgs = (tg_size + 31u) >> 5;
    float dot_tot = 0.0f;
    for (uint s = 0u; s < num_sgs; ++s) dot_tot += sg_dots[s];

    const float raw_g = dot_tot * rsqrt((float)p.d);
    const float sign_g = (raw_g > 0.0f) ? 1.0f : ((raw_g < 0.0f) ? -1.0f : 0.0f);
    const float g_sig = fast_sigmoid(sqrt(max(fabs(raw_g), 1e-6f)) * sign_g);

    for (uint i = tid; i < p.d; i += tg_size) {
        gated_out[base + i] = g_sig * value[vbase + i];
    }
}

struct PleConvParams {
    uint seq_len;
    uint hc_dim;
    uint k_size;     // 4
    uint dilation;   // 3
    uint state_len;  // (k_size - 1) * dilation = 9
    uint _pad;
};

kernel void qwen4_ple_dilated_conv1d_add(
    device float* hyper            [[buffer(0)]],
    device const float* gated      [[buffer(1)]],
    device const float* conv_in    [[buffer(2)]],
    device const ushort* conv_w    [[buffer(3)]],
    device float* conv_state       [[buffer(4)]],
    constant PleConvParams& p      [[buffer(5)]],
    uint ch                        [[thread_position_in_grid]])
{
    if (ch >= p.hc_dim) return;

    const uint K = p.k_size;
    const uint D = p.dilation;
    const uint SL = p.state_len;
    const uint S = p.seq_len;

    float w[8];
    for (uint t = 0u; t < K; ++t) {
        w[t] = bf16_to_f32(conv_w[(ulong)ch * (ulong)K + (ulong)t]);
    }
    float st[16];
    for (uint i = 0u; i < SL; ++i) {
        st[i] = conv_state[(ulong)i * (ulong)p.hc_dim + (ulong)ch];
    }

    for (uint m = 0u; m < S; ++m) {
        const ulong idx = (ulong)m * (ulong)p.hc_dim + (ulong)ch;
        const float cur = conv_in[idx];
        float acc = 0.0f;
        for (uint t = 0u; t < K - 1u; ++t) {
            const uint tap = t * D;
            const float x_tap = (m >= SL - tap)
                ? conv_in[(ulong)(m - (SL - tap)) * (ulong)p.hc_dim + (ulong)ch]
                : st[tap + m];
            acc += x_tap * w[t];
        }
        acc += cur * w[K - 1u];
        hyper[idx] += gated[idx] + fast_silu(acc);
    }

    for (uint i = 0u; i < SL; ++i) {
        float v;
        if (S >= SL - i) {
            const uint src_m = S - (SL - i);
            v = conv_in[(ulong)src_m * (ulong)p.hc_dim + (ulong)ch];
        } else {
            v = st[i + S];
        }
        conv_state[(ulong)i * (ulong)p.hc_dim + (ulong)ch] = v;
    }
}

// Zero-blit M = 2 Ping-Pong PLE dilated conv1d + add:
// - Writes post-step-0 state into `conv_state_cur` (accepted_count == 1)
// - Writes post-step-1 state into `conv_state_alt` (accepted_count == 2)
kernel void qwen4_ple_dilated_conv1d_add_m2_pingpong(
    device float* hyper            [[buffer(0)]],
    device const float* gated      [[buffer(1)]],
    device const float* conv_in    [[buffer(2)]],
    device const ushort* conv_w    [[buffer(3)]],
    device float* conv_state_cur   [[buffer(4)]],
    device float* conv_state_alt   [[buffer(5)]],
    constant PleConvParams& p      [[buffer(6)]],
    uint ch                        [[thread_position_in_grid]])
{
    if (ch >= p.hc_dim) return;

    const uint K = p.k_size;
    const uint D = p.dilation;
    const uint SL = p.state_len;

    const float cur0 = conv_in[(ulong)ch];
    const float cur1 = conv_in[(ulong)p.hc_dim + (ulong)ch];

    float acc0 = cur0 * bf16_to_f32(conv_w[(ulong)ch * (ulong)K + (ulong)(K - 1u)]);
    float acc1 = cur1 * bf16_to_f32(conv_w[(ulong)ch * (ulong)K + (ulong)(K - 1u)]);
    for (uint t = 0u; t < K - 1u; ++t) {
        const float wt = bf16_to_f32(conv_w[(ulong)ch * (ulong)K + (ulong)t]);
        const uint tap = t * D;
        const float x0_tap = conv_state_cur[(ulong)tap * (ulong)p.hc_dim + (ulong)ch];
        const float x1_tap = (tap + 1u < SL)
            ? conv_state_cur[(ulong)(tap + 1u) * (ulong)p.hc_dim + (ulong)ch]
            : cur0;
        acc0 += x0_tap * wt;
        acc1 += x1_tap * wt;
    }

    hyper[(ulong)ch] += gated[(ulong)ch] + fast_silu(acc0);
    hyper[(ulong)p.hc_dim + (ulong)ch] += gated[(ulong)p.hc_dim + (ulong)ch] + fast_silu(acc1);

    // Update conv_state_cur (shift by 1, push cur0) and conv_state_alt (shift by 2, push cur0, cur1)
    for (uint i = 0u; i < SL; ++i) {
        const float v_cur = (i + 1u < SL) ? conv_state_cur[(ulong)(i + 1u) * (ulong)p.hc_dim + (ulong)ch] : cur0;
        const float v_alt = (i + 2u < SL) ? conv_state_cur[(ulong)(i + 2u) * (ulong)p.hc_dim + (ulong)ch]
                          : ((i + 1u < SL) ? cur0 : cur1);
        conv_state_cur[(ulong)i * (ulong)p.hc_dim + (ulong)ch] = v_cur;
        conv_state_alt[(ulong)i * (ulong)p.hc_dim + (ulong)ch] = v_alt;
    }
}

// Zero-blit M = 2..8 Ping-Pong PLE dilated conv1d + add:
// Reads `conv_state_base` READ-ONLY, writes post-step-S state into `conv_state_alt`,
// and saves `conv_in[0..S-1]` into `cap_conv_in` for O(1) accept or exact commit replay.
kernel void qwen4_ple_dilated_conv1d_add_pingpong(
    device float* hyper            [[buffer(0)]],
    device const float* gated      [[buffer(1)]],
    device const float* conv_in    [[buffer(2)]],
    device const ushort* conv_w    [[buffer(3)]],
    device const float* conv_base  [[buffer(4)]],
    device float* conv_alt         [[buffer(5)]],
    device float* cap_conv_in      [[buffer(6)]],
    constant PleConvParams& p      [[buffer(7)]],
    uint ch                        [[thread_position_in_grid]])
{
    if (ch >= p.hc_dim) return;

    const uint K = p.k_size;
    const uint D = p.dilation;
    const uint SL = p.state_len;
    const uint S = p.seq_len;

    float w[8];
    for (uint t = 0u; t < K; ++t) {
        w[t] = bf16_to_f32(conv_w[(ulong)ch * (ulong)K + (ulong)t]);
    }
    float st[16];
    for (uint i = 0u; i < SL; ++i) {
        st[i] = conv_base[(ulong)i * (ulong)p.hc_dim + (ulong)ch];
    }

    for (uint m = 0u; m < S; ++m) {
        const ulong idx = (ulong)m * (ulong)p.hc_dim + (ulong)ch;
        const float cur = conv_in[idx];
        cap_conv_in[idx] = cur;
        float acc = 0.0f;
        for (uint t = 0u; t < K - 1u; ++t) {
            const uint tap = t * D;
            const float x_tap = (m >= SL - tap)
                ? conv_in[(ulong)(m - (SL - tap)) * (ulong)p.hc_dim + (ulong)ch]
                : st[tap + m];
            acc += x_tap * w[t];
        }
        acc += cur * w[K - 1u];
        hyper[idx] += gated[idx] + fast_silu(acc);
    }

    for (uint i = 0u; i < SL; ++i) {
        float v;
        if (S >= SL - i) {
            const uint src_m = S - (SL - i);
            v = conv_in[(ulong)src_m * (ulong)p.hc_dim + (ulong)ch];
        } else {
            v = st[i + S];
        }
        conv_alt[(ulong)i * (ulong)p.hc_dim + (ulong)ch] = v;
    }
}

// Exact PLE conv state commit replay for `acc < M`: shifts `conv_base` by `acc` using `cap_conv_in` into `conv_alt`.
kernel void qwen4_ple_conv_commit_replay(
    device const float* cap_conv_in [[buffer(0)]],
    device const float* conv_base   [[buffer(1)]],
    device float* conv_alt          [[buffer(2)]],
    constant PleConvParams& p       [[buffer(3)]],
    uint ch                         [[thread_position_in_grid]])
{
    if (ch >= p.hc_dim) return;
    const uint SL = p.state_len;
    const uint S = p.seq_len;
    for (uint i = 0u; i < SL; ++i) {
        float v;
        if (S >= SL - i) {
            const uint src_m = S - (SL - i);
            v = cap_conv_in[(ulong)src_m * (ulong)p.hc_dim + (ulong)ch];
        } else {
            v = conv_base[(ulong)(i + S) * (ulong)p.hc_dim + (ulong)ch];
        }
        conv_alt[(ulong)i * (ulong)p.hc_dim + (ulong)ch] = v;
    }
}

struct GdnM2ConvParams {
    uint conv_dim;
    uint kernel_size;
    uint _pad0;
    uint _pad1;
};

// Zero-blit M = 2 Ping-Pong GDN Conv1d + SiLU:
// - Writes post-step-0 state into `conv_state_cur` (accepted_count == 1)
// - Writes post-step-1 state into `conv_state_alt` (accepted_count == 2)
kernel void qwen4_gdn_conv1d_silu_m2_pingpong_f32(
    device const float* qkv_in     [[buffer(0)]],
    device const float* conv_w     [[buffer(1)]],
    device float* conv_state_cur   [[buffer(2)]],
    device float* conv_state_alt   [[buffer(3)]],
    device float* qkv_out          [[buffer(4)]],
    constant GdnM2ConvParams& p    [[buffer(5)]],
    uint c                         [[thread_position_in_grid]])
{
    if (c >= p.conv_dim || p.kernel_size == 0u) return;

    const uint K = p.kernel_size;
    const uint base_w = c * K;
    if (K == 4u) {
        const float4 wv = *reinterpret_cast<device const float4*>(conv_w + base_w);
        const float h0 = conv_state_cur[base_w + 0u];
        const float h1 = conv_state_cur[base_w + 1u];
        const float h2 = conv_state_cur[base_w + 2u];
        const float x0 = qkv_in[c];
        const float x1 = qkv_in[(ulong)p.conv_dim + (ulong)c];

        const float acc0 = ((wv.x * h0 + wv.y * h1) + wv.z * h2) + wv.w * x0;
        const float acc1 = ((wv.x * h1 + wv.y * h2) + wv.z * x0) + wv.w * x1;
        qkv_out[c] = acc0 / (1.0f + exp(-acc0));
        qkv_out[(ulong)p.conv_dim + (ulong)c] = acc1 / (1.0f + exp(-acc1));

        conv_state_cur[base_w + 0u] = h1;
        conv_state_cur[base_w + 1u] = h2;
        conv_state_cur[base_w + 2u] = x0;

        conv_state_alt[base_w + 0u] = h2;
        conv_state_alt[base_w + 1u] = x0;
        conv_state_alt[base_w + 2u] = x1;
        return;
    }

    const uint hist_len = K - 1u;
    const float x0 = qkv_in[c];
    const float x1 = qkv_in[(ulong)p.conv_dim + (ulong)c];
    float acc0 = conv_w[base_w + hist_len] * x0;
    float acc1 = conv_w[base_w + hist_len] * x1;
    for (uint j = 0u; j < hist_len; ++j) {
        const float wj = conv_w[base_w + j];
        const float v0 = conv_state_cur[base_w + j];
        const float v1 = (j + 1u < hist_len) ? conv_state_cur[base_w + j + 1u] : x0;
        acc0 += wj * v0;
        acc1 += wj * v1;
    }
    qkv_out[c] = acc0 / (1.0f + exp(-acc0));
    qkv_out[(ulong)p.conv_dim + (ulong)c] = acc1 / (1.0f + exp(-acc1));

    for (uint j = 0u; j < hist_len; ++j) {
        const float s_cur = (j + 1u < hist_len) ? conv_state_cur[base_w + j + 1u] : x0;
        const float s_alt = (j + 2u < hist_len) ? conv_state_cur[base_w + j + 2u]
                          : ((j + 1u < hist_len) ? x0 : x1);
        conv_state_cur[base_w + j] = s_cur;
        conv_state_alt[base_w + j] = s_alt;
    }
}

struct GdnPrefillConvParams {
    uint conv_dim;
    uint seq_len;
    uint kernel_size;
    uint _pad;
};

// 2D Parallel GDN Conv1d + SiLU for prefill (`seq_len >= 16`):
// Grid: (ceil(conv_dim / 128), ceil(seq_len / 16), 1), TG: (128, 1, 1).
// Each thread processes 16 consecutive timesteps for 1 channel with sliding register window (zero race on `conv_state`!).
kernel void qwen4_gdn_conv1d_silu_prefill_f32(
    device const float* qkv_in     [[buffer(0)]],
    device const float* conv_w     [[buffer(1)]],
    device const float* conv_state [[buffer(2)]],
    device float* qkv_out          [[buffer(3)]],
    constant GdnPrefillConvParams& p [[buffer(4)]],
    uint2 gid                      [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint t0 = gid.y * 16u;
    if (c >= p.conv_dim || t0 >= p.seq_len || p.kernel_size == 0u) return;

    const uint K = p.kernel_size;
    const uint base_w = c * K;
    const uint t_end = min(p.seq_len, t0 + 16u);
    const ulong stride = (ulong)p.conv_dim;

    if (K == 4u) {
        const float4 wv = *reinterpret_cast<device const float4*>(conv_w + base_w);
        float h0 = (t0 >= 3u) ? qkv_in[(ulong)(t0 - 3u) * stride + c] : conv_state[base_w + t0];
        float h1 = (t0 >= 2u) ? qkv_in[(ulong)(t0 - 2u) * stride + c] : conv_state[base_w + t0 + 1u];
        float h2 = (t0 >= 1u) ? qkv_in[(ulong)(t0 - 1u) * stride + c] : conv_state[base_w + 2u];
        for (uint t = t0; t < t_end; ++t) {
            const ulong idx = (ulong)t * stride + c;
            const float x = qkv_in[idx];
            const float acc = ((wv.x * h0 + wv.y * h1) + wv.z * h2) + wv.w * x;
            qkv_out[idx] = acc / (1.0f + exp(-acc));
            h0 = h1;
            h1 = h2;
            h2 = x;
        }
        return;
    }

    const uint hist_len = K - 1u;
    for (uint t = t0; t < t_end; ++t) {
        const ulong idx = (ulong)t * stride + c;
        const float x = qkv_in[idx];
        float acc = conv_w[base_w + hist_len] * x;
        for (uint j = 0u; j < hist_len; ++j) {
            const uint offset = hist_len - j;
            const float v = (t >= offset)
                ? qkv_in[(ulong)(t - offset) * stride + c]
                : conv_state[base_w + j + t];
            acc += conv_w[base_w + j] * v;
        }
        qkv_out[idx] = acc / (1.0f + exp(-acc));
    }
}

// Updates `conv_state` after 2D parallel prefill conv1d (`seq_len >= K - 1`).
kernel void qwen4_gdn_conv1d_state_update_f32(
    device const float* qkv_in     [[buffer(0)]],
    device float* conv_state       [[buffer(1)]],
    constant GdnPrefillConvParams& p [[buffer(2)]],
    uint c                         [[thread_position_in_grid]])
{
    if (c >= p.conv_dim || p.kernel_size <= 1u) return;
    const uint K = p.kernel_size;
    const uint hist_len = K - 1u;
    const uint base_w = c * K;
    const ulong stride = (ulong)p.conv_dim;
    if (p.seq_len >= hist_len) {
        const uint start = p.seq_len - hist_len;
        for (uint j = 0u; j < hist_len; ++j) {
            conv_state[base_w + j] = qkv_in[(ulong)(start + j) * stride + c];
        }
    } else {
        for (uint j = 0u; j < hist_len; ++j) {
            const float v = (j + p.seq_len < hist_len)
                ? conv_state[base_w + j + p.seq_len]
                : qkv_in[(ulong)(j + p.seq_len - hist_len) * stride + c];
            conv_state[base_w + j] = v;
        }
    }
}

struct GdnM2StepParams {
    uint num_k_heads;
    uint num_v_heads;
    uint key_head_dim;
    uint val_head_dim;
    float eps;
    float norm_eps;
    float q_scale;
    uint gate_mode;
};

static inline float q4_stable_softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// Fused M = 1 Conv1d(K=4)+SiLU + GDN Step for d_k == d_v == 128!
// Race-free: reads `conv_state_in` READ-ONLY and writes `conv_state_out`.
// Kills 30 `gdn_conv1d_silu` dispatches + 30 global barriers on M = 1!
// Preserves exact `(S_col[i] * decay) * sk[i]` expression order!
kernel void qwen4_gdn_conv_step_m1_hd128_f32(
    device const float* qkv_in         [[buffer(0)]],
    device const float* conv_w         [[buffer(1)]],
    device const float* conv_state_in  [[buffer(2)]],
    device float* conv_state_out       [[buffer(3)]],
    device const float* z_in           [[buffer(4)]],
    device const float* a_in           [[buffer(5)]],
    device const float* b_in           [[buffer(6)]],
    device const float* a_log          [[buffer(7)]],
    device const float* dt_bias        [[buffer(8)]],
    device const float* norm_w         [[buffer(9)]],
    device float* state                [[buffer(10)]],
    device float* out                  [[buffer(11)]],
    constant GdnM2StepParams& p        [[buffer(12)]],
    uint h_v                           [[threadgroup_position_in_grid]],
    uint lid                           [[thread_position_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]])
{
    if (h_v >= p.num_v_heads) return;

    const uint key_dim = p.num_k_heads * 128u;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const bool owns_qk = ((h_v % gva_ratio) == 0u);

    const uint cq = h_k * 128u + lid;
    const uint ck = key_dim + h_k * 128u + lid;
    const uint cv = 2u * key_dim + h_v * 128u + lid;

    // Inline 4-tap conv1d + SiLU on q, k, v channels (race-free read from conv_state_in!)
    const float4 wq = *reinterpret_cast<device const float4*>(conv_w + cq * 4u);
    const float4 wk = *reinterpret_cast<device const float4*>(conv_w + ck * 4u);
    const float4 wv = *reinterpret_cast<device const float4*>(conv_w + cv * 4u);

    const float qh0 = conv_state_in[cq * 4u + 0u], qh1 = conv_state_in[cq * 4u + 1u], qh2 = conv_state_in[cq * 4u + 2u];
    const float kh0 = conv_state_in[ck * 4u + 0u], kh1 = conv_state_in[ck * 4u + 1u], kh2 = conv_state_in[ck * 4u + 2u];
    const float vh0 = conv_state_in[cv * 4u + 0u], vh1 = conv_state_in[cv * 4u + 1u], vh2 = conv_state_in[cv * 4u + 2u];

    const float q_raw = qkv_in[cq], k_raw = qkv_in[ck], v_raw = qkv_in[cv];
    const float qa = ((wq.x * qh0 + wq.y * qh1) + wq.z * qh2) + wq.w * q_raw;
    const float ka = ((wk.x * kh0 + wk.y * kh1) + wk.z * kh2) + wk.w * k_raw;
    const float va = ((wv.x * vh0 + wv.y * vh1) + wv.z * vh2) + wv.w * v_raw;

    const float qv = qa / (1.0f + exp(-qa));
    const float kv = ka / (1.0f + exp(-ka));
    const float vv = va / (1.0f + exp(-va));

    if (owns_qk) {
        conv_state_out[cq * 4u + 0u] = qh1; conv_state_out[cq * 4u + 1u] = qh2; conv_state_out[cq * 4u + 2u] = q_raw;
        conv_state_out[ck * 4u + 0u] = kh1; conv_state_out[ck * 4u + 1u] = kh2; conv_state_out[ck * 4u + 2u] = k_raw;
    }
    conv_state_out[cv * 4u + 0u] = vh1; conv_state_out[cv * 4u + 1u] = vh2; conv_state_out[cv * 4u + 2u] = v_raw;

    threadgroup float sq[128];
    threadgroup float sk[128];
    threadgroup float sg_q[4];
    threadgroup float sg_k[4];
    threadgroup float sg_o[4];

    const float rq = simd_sum(qv * qv);
    const float rk = simd_sum(kv * kv);
    if (simd_lane == 0u) { sg_q[simd_id] = rq; sg_k[simd_id] = rk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_q = rsqrt((sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3]) + p.eps) * p.q_scale;
    const float inv_k = rsqrt((sg_k[0] + sg_k[1] + sg_k[2] + sg_k[3]) + p.eps);
    sq[lid] = qv * inv_q;
    sk[lid] = kv * inv_k;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta = 1.0f / (1.0f + exp(-b_in[h_v]));
    const float g_val = -exp(a_log[h_v]) * q4_stable_softplus_f32(a_in[h_v] + dt_bias[h_v]);
    const float decay = exp(g_val);

    device float* S_col = state + (ulong)h_v * 16384ul + (ulong)lid;
    float kv_mem = 0.0f;
    for (uint i = 0u; i < 128u; i += 4u) {
        kv_mem += (S_col[(i + 0u) * 128u] * decay) * sk[i + 0u];
        kv_mem += (S_col[(i + 1u) * 128u] * decay) * sk[i + 1u];
        kv_mem += (S_col[(i + 2u) * 128u] * decay) * sk[i + 2u];
        kv_mem += (S_col[(i + 3u) * 128u] * decay) * sk[i + 3u];
    }
    const float delta_j = (vv - kv_mem) * beta;

    float o_j = 0.0f;
    for (uint i = 0u; i < 128u; i += 4u) {
        const float s0 = S_col[(i + 0u) * 128u] * decay + sk[i + 0u] * delta_j;
        const float s1 = S_col[(i + 1u) * 128u] * decay + sk[i + 1u] * delta_j;
        const float s2 = S_col[(i + 2u) * 128u] * decay + sk[i + 2u] * delta_j;
        const float s3 = S_col[(i + 3u) * 128u] * decay + sk[i + 3u] * delta_j;
        S_col[(i + 0u) * 128u] = s0;
        S_col[(i + 1u) * 128u] = s1;
        S_col[(i + 2u) * 128u] = s2;
        S_col[(i + 3u) * 128u] = s3;
        o_j += s0 * sq[i + 0u];
        o_j += s1 * sq[i + 1u];
        o_j += s2 * sq[i + 2u];
        o_j += s3 * sq[i + 3u];
    }

    const float ro = simd_sum(o_j * o_j);
    if (simd_lane == 0u) sg_o[simd_id] = ro;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = rsqrt((sg_o[0] + sg_o[1] + sg_o[2] + sg_o[3]) / 128.0f + p.norm_eps);
    const float z_j = z_in[h_v * 128u + lid];
    const float gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z_j))) : (z_j / (1.0f + exp(-z_j)));
    out[h_v * 128u + lid] = (o_j * inv_rms * norm_w[lid]) * gate_z;
}

// Fused M = 2 Ping-Pong Conv1d(K=4)+SiLU + 2-PASS `S_cur` GDN Step for d_k == d_v == 128!
// - Race-free: reads `conv_state_in` READ-ONLY, writes `conv_state_out0` (step 0) & `conv_state_out1` (step 1).
// - Algebraic 2-pass `S_cur`: cuts `S_cur` DRAM reads IN HALF (-120 MB across 30 layers!) while preserving exact
//   `(S * decay) * sk` expression order!
kernel void qwen4_gdn_conv_step_m2_pingpong_hd128_f32(
    device const float* qkv_in         [[buffer(0)]],
    device const float* conv_w         [[buffer(1)]],
    device const float* conv_state_in  [[buffer(2)]],
    device float* conv_state_out0      [[buffer(3)]],
    device float* conv_state_out1      [[buffer(4)]],
    device const float* z_in           [[buffer(5)]],
    device const float* a_in           [[buffer(6)]],
    device const float* b_in           [[buffer(7)]],
    device const float* a_log          [[buffer(8)]],
    device const float* dt_bias        [[buffer(9)]],
    device const float* norm_w         [[buffer(10)]],
    device float* state_cur            [[buffer(11)]],
    device float* state_alt            [[buffer(12)]],
    device float* out                  [[buffer(13)]],
    constant GdnM2StepParams& p        [[buffer(14)]],
    uint h_v                           [[threadgroup_position_in_grid]],
    uint lid                           [[thread_position_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]])
{
    if (h_v >= p.num_v_heads) return;

    const uint key_dim = p.num_k_heads * 128u;
    const uint val_dim = p.num_v_heads * 128u;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const bool owns_qk = ((h_v % gva_ratio) == 0u);

    const uint cq = h_k * 128u + lid;
    const uint ck = key_dim + h_k * 128u + lid;
    const uint cv = 2u * key_dim + h_v * 128u + lid;

    // Inline 4-tap conv1d + SiLU for BOTH step 0 and step 1!
    const float4 wq = *reinterpret_cast<device const float4*>(conv_w + cq * 4u);
    const float4 wk = *reinterpret_cast<device const float4*>(conv_w + ck * 4u);
    const float4 wv = *reinterpret_cast<device const float4*>(conv_w + cv * 4u);

    const float qh0 = conv_state_in[cq * 4u + 0u], qh1 = conv_state_in[cq * 4u + 1u], qh2 = conv_state_in[cq * 4u + 2u];
    const float kh0 = conv_state_in[ck * 4u + 0u], kh1 = conv_state_in[ck * 4u + 1u], kh2 = conv_state_in[ck * 4u + 2u];
    const float vh0 = conv_state_in[cv * 4u + 0u], vh1 = conv_state_in[cv * 4u + 1u], vh2 = conv_state_in[cv * 4u + 2u];

    const float qr0 = qkv_in[cq], qr1 = qkv_in[(ulong)conv_dim + cq];
    const float kr0 = qkv_in[ck], kr1 = qkv_in[(ulong)conv_dim + ck];
    const float vr0 = qkv_in[cv], vr1 = qkv_in[(ulong)conv_dim + cv];

    const float qa0 = ((wq.x * qh0 + wq.y * qh1) + wq.z * qh2) + wq.w * qr0;
    const float qa1 = ((wq.x * qh1 + wq.y * qh2) + wq.z * qr0) + wq.w * qr1;
    const float ka0 = ((wk.x * kh0 + wk.y * kh1) + wk.z * kh2) + wk.w * kr0;
    const float ka1 = ((wk.x * kh1 + wk.y * kh2) + wk.z * kr0) + wk.w * kr1;
    const float va0 = ((wv.x * vh0 + wv.y * vh1) + wv.z * vh2) + wv.w * vr0;
    const float va1 = ((wv.x * vh1 + wv.y * vh2) + wv.z * vr0) + wv.w * vr1;

    const float qv0 = qa0 / (1.0f + exp(-qa0)), qv1 = qa1 / (1.0f + exp(-qa1));
    const float kv0 = ka0 / (1.0f + exp(-ka0)), kv1 = ka1 / (1.0f + exp(-ka1));
    const float vv0 = va0 / (1.0f + exp(-va0)), vv1 = va1 / (1.0f + exp(-va1));

    if (owns_qk) {
        conv_state_out0[cq * 4u + 0u] = qh1; conv_state_out0[cq * 4u + 1u] = qh2; conv_state_out0[cq * 4u + 2u] = qr0;
        conv_state_out1[cq * 4u + 0u] = qh2; conv_state_out1[cq * 4u + 1u] = qr0; conv_state_out1[cq * 4u + 2u] = qr1;
        conv_state_out0[ck * 4u + 0u] = kh1; conv_state_out0[ck * 4u + 1u] = kh2; conv_state_out0[ck * 4u + 2u] = kr0;
        conv_state_out1[ck * 4u + 0u] = kh2; conv_state_out1[ck * 4u + 1u] = kr0; conv_state_out1[ck * 4u + 2u] = kr1;
    }
    conv_state_out0[cv * 4u + 0u] = vh1; conv_state_out0[cv * 4u + 1u] = vh2; conv_state_out0[cv * 4u + 2u] = vr0;
    conv_state_out1[cv * 4u + 0u] = vh2; conv_state_out1[cv * 4u + 1u] = vr0; conv_state_out1[cv * 4u + 2u] = vr1;

    threadgroup float sq0[128], sk0[128];
    threadgroup float sq1[128], sk1[128];
    threadgroup float sg_red[5][4];

    const float rq0 = simd_sum(qv0 * qv0), rk0 = simd_sum(kv0 * kv0);
    const float rq1 = simd_sum(qv1 * qv1), rk1 = simd_sum(kv1 * kv1);
    if (simd_lane == 0u) {
        sg_red[0][simd_id] = rq0; sg_red[1][simd_id] = rk0;
        sg_red[2][simd_id] = rq1; sg_red[3][simd_id] = rk1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_q0 = rsqrt((sg_red[0][0] + sg_red[0][1] + sg_red[0][2] + sg_red[0][3]) + p.eps) * p.q_scale;
    const float inv_k0 = rsqrt((sg_red[1][0] + sg_red[1][1] + sg_red[1][2] + sg_red[1][3]) + p.eps);
    const float inv_q1 = rsqrt((sg_red[2][0] + sg_red[2][1] + sg_red[2][2] + sg_red[2][3]) + p.eps) * p.q_scale;
    const float inv_k1 = rsqrt((sg_red[3][0] + sg_red[3][1] + sg_red[3][2] + sg_red[3][3]) + p.eps);

    const float k0_n = kv0 * inv_k0;
    const float k1_n = kv1 * inv_k1;
    sq0[lid] = qv0 * inv_q0;
    sk0[lid] = k0_n;
    sq1[lid] = qv1 * inv_q1;
    sk1[lid] = k1_n;

    const float alog_h = a_log[h_v];
    const float dtb_h = dt_bias[h_v];
    const float exp_alog = exp(alog_h);
    const float beta0 = 1.0f / (1.0f + exp(-b_in[h_v]));
    const float beta1 = 1.0f / (1.0f + exp(-b_in[p.num_v_heads + h_v]));
    const float decay0 = exp(-exp_alog * q4_stable_softplus_f32(a_in[h_v] + dtb_h));
    const float decay1 = exp(-exp_alog * q4_stable_softplus_f32(a_in[p.num_v_heads + h_v] + dtb_h));

    const float rk01 = simd_sum((k0_n * decay1) * k1_n);
    if (simd_lane == 0u) sg_red[4][simd_id] = rk01;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float dot_k0_k1 = sg_red[4][0] + sg_red[4][1] + sg_red[4][2] + sg_red[4][3];

    device float* S_cur_col = state_cur + (ulong)h_v * 16384ul + (ulong)lid;
    device float* S_alt_col = state_alt + (ulong)h_v * 16384ul + (ulong)lid;

    // PASS 1 (single read of S_cur): compute BOTH `kv_mem0` and `s0_k1` -> BOTH `delta0` and `delta1`!
    float kv_mem0 = 0.0f;
    float s0_k1 = 0.0f;
    for (uint i = 0u; i < 128u; i += 4u) {
        const float sc0 = S_cur_col[(i + 0u) * 128u] * decay0;
        const float sc1 = S_cur_col[(i + 1u) * 128u] * decay0;
        const float sc2 = S_cur_col[(i + 2u) * 128u] * decay0;
        const float sc3 = S_cur_col[(i + 3u) * 128u] * decay0;
        kv_mem0 += sc0 * sk0[i + 0u] + sc1 * sk0[i + 1u] + sc2 * sk0[i + 2u] + sc3 * sk0[i + 3u];
        s0_k1 += (sc0 * decay1) * sk1[i + 0u] + (sc1 * decay1) * sk1[i + 1u]
               + (sc2 * decay1) * sk1[i + 2u] + (sc3 * decay1) * sk1[i + 3u];
    }
    const float delta0 = (vv0 - kv_mem0) * beta0;
    const float kv_mem1 = s0_k1 + delta0 * dot_k0_k1;
    const float delta1 = (vv1 - kv_mem1) * beta1;

    // PASS 2 (single read of S_cur, writes S_cur & S_alt, accumulates BOTH o0 & o1!)
    float o0 = 0.0f, o1 = 0.0f;
    for (uint i = 0u; i < 128u; i += 4u) {
        const float s0_0 = S_cur_col[(i + 0u) * 128u] * decay0 + sk0[i + 0u] * delta0;
        const float s0_1 = S_cur_col[(i + 1u) * 128u] * decay0 + sk0[i + 1u] * delta0;
        const float s0_2 = S_cur_col[(i + 2u) * 128u] * decay0 + sk0[i + 2u] * delta0;
        const float s0_3 = S_cur_col[(i + 3u) * 128u] * decay0 + sk0[i + 3u] * delta0;

        const float s1_0 = s0_0 * decay1 + sk1[i + 0u] * delta1;
        const float s1_1 = s0_1 * decay1 + sk1[i + 1u] * delta1;
        const float s1_2 = s0_2 * decay1 + sk1[i + 2u] * delta1;
        const float s1_3 = s0_3 * decay1 + sk1[i + 3u] * delta1;

        S_cur_col[(i + 0u) * 128u] = s0_0;
        S_cur_col[(i + 1u) * 128u] = s0_1;
        S_cur_col[(i + 2u) * 128u] = s0_2;
        S_cur_col[(i + 3u) * 128u] = s0_3;

        S_alt_col[(i + 0u) * 128u] = s1_0;
        S_alt_col[(i + 1u) * 128u] = s1_1;
        S_alt_col[(i + 2u) * 128u] = s1_2;
        S_alt_col[(i + 3u) * 128u] = s1_3;

        o0 += s0_0 * sq0[i + 0u] + s0_1 * sq0[i + 1u] + s0_2 * sq0[i + 2u] + s0_3 * sq0[i + 3u];
        o1 += s1_0 * sq1[i + 0u] + s1_1 * sq1[i + 1u] + s1_2 * sq1[i + 2u] + s1_3 * sq1[i + 3u];
    }

    const float ro0 = simd_sum(o0 * o0);
    const float ro1 = simd_sum(o1 * o1);
    if (simd_lane == 0u) { sg_red[0][simd_id] = ro0; sg_red[1][simd_id] = ro1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms0 = rsqrt((sg_red[0][0] + sg_red[0][1] + sg_red[0][2] + sg_red[0][3]) / 128.0f + p.norm_eps);
    const float inv_rms1 = rsqrt((sg_red[1][0] + sg_red[1][1] + sg_red[1][2] + sg_red[1][3]) / 128.0f + p.norm_eps);
    const float nw = norm_w[lid];
    const float z0 = z_in[h_v * 128u + lid];
    const float z1 = z_in[val_dim + h_v * 128u + lid];
    const float g0 = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z0))) : (z0 / (1.0f + exp(-z0)));
    const float g1 = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z1))) : (z1 / (1.0f + exp(-z1)));
    out[h_v * 128u + lid] = (o0 * inv_rms0 * nw) * g0;
    out[val_dim + h_v * 128u + lid] = (o1 * inv_rms1 * nw) * g1;
}

// Zero-blit M = 2 Ping-Pong GDN Step for d_k == d_v == 128 (preserves exact `(s * decay) * sk` order!).
// Writes post-step-0 state to `state_cur` and post-step-1 state to `state_alt`.
kernel void qwen4_gdn_step_m2_pingpong_hd128_f32(
    device const float* qkv_conv [[buffer(0)]],
    device const float* z_in     [[buffer(1)]],
    device const float* a_in     [[buffer(2)]],
    device const float* b_in     [[buffer(3)]],
    device const float* a_log    [[buffer(4)]],
    device const float* dt_bias  [[buffer(5)]],
    device const float* norm_w   [[buffer(6)]],
    device float* state_cur      [[buffer(7)]],
    device float* state_alt      [[buffer(8)]],
    device float* out            [[buffer(9)]],
    constant GdnM2StepParams& p  [[buffer(10)]],
    uint h_v                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_position_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    if (h_v >= p.num_v_heads) return;

    const uint key_dim = p.num_k_heads * 128u;
    const uint val_dim = p.num_v_heads * 128u;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;

    device float* S_cur_col = state_cur + (ulong)h_v * 16384ul + (ulong)lid;
    device float* S_alt_col = state_alt + (ulong)h_v * 16384ul + (ulong)lid;

    threadgroup float sq[128];
    threadgroup float sk[128];
    threadgroup float sg_q[4];
    threadgroup float sg_k[4];
    threadgroup float sg_o[4];

    const float alog_h = a_log[h_v];
    const float dtb_h = dt_bias[h_v];
    const float nw_col = norm_w[lid];

    // Step t = 0: read S_cur -> write S_cur
    {
        const device float* q_ptr = qkv_conv + h_k * 128u;
        const device float* k_ptr = qkv_conv + key_dim + h_k * 128u;
        const device float* v_ptr = qkv_conv + 2u * key_dim + h_v * 128u;
        const device float* z_ptr = z_in + h_v * 128u;
        device float* out_h = out + h_v * 128u;

        const float qv = q_ptr[lid];
        const float kv = k_ptr[lid];
        const float rq = simd_sum(qv * qv);
        const float rk = simd_sum(kv * kv);
        if (simd_lane == 0u) { sg_q[simd_id] = rq; sg_k[simd_id] = rk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_q = rsqrt((sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3]) + p.eps) * p.q_scale;
        const float inv_k = rsqrt((sg_k[0] + sg_k[1] + sg_k[2] + sg_k[3]) + p.eps);
        sq[lid] = qv * inv_q;
        sk[lid] = kv * inv_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta = 1.0f / (1.0f + exp(-b_in[h_v]));
        const float g_val = -exp(alog_h) * q4_stable_softplus_f32(a_in[h_v] + dtb_h);
        const float decay = exp(g_val);

        float kv_mem = 0.0f;
        for (uint i = 0u; i < 128u; i += 4u) {
            kv_mem += (S_cur_col[(i + 0u) * 128u] * decay) * sk[i + 0u];
            kv_mem += (S_cur_col[(i + 1u) * 128u] * decay) * sk[i + 1u];
            kv_mem += (S_cur_col[(i + 2u) * 128u] * decay) * sk[i + 2u];
            kv_mem += (S_cur_col[(i + 3u) * 128u] * decay) * sk[i + 3u];
        }
        const float delta_j = (v_ptr[lid] - kv_mem) * beta;

        float o_j = 0.0f;
        for (uint i = 0u; i < 128u; i += 4u) {
            const float s0 = S_cur_col[(i + 0u) * 128u] * decay + sk[i + 0u] * delta_j;
            const float s1 = S_cur_col[(i + 1u) * 128u] * decay + sk[i + 1u] * delta_j;
            const float s2 = S_cur_col[(i + 2u) * 128u] * decay + sk[i + 2u] * delta_j;
            const float s3 = S_cur_col[(i + 3u) * 128u] * decay + sk[i + 3u] * delta_j;
            S_cur_col[(i + 0u) * 128u] = s0;
            S_cur_col[(i + 1u) * 128u] = s1;
            S_cur_col[(i + 2u) * 128u] = s2;
            S_cur_col[(i + 3u) * 128u] = s3;
            o_j += s0 * sq[i + 0u];
            o_j += s1 * sq[i + 1u];
            o_j += s2 * sq[i + 2u];
            o_j += s3 * sq[i + 3u];
        }

        const float ro = simd_sum(o_j * o_j);
        if (simd_lane == 0u) sg_o[simd_id] = ro;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = rsqrt((sg_o[0] + sg_o[1] + sg_o[2] + sg_o[3]) / 128.0f + p.norm_eps);
        const float z_j = z_ptr[lid];
        const float gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z_j))) : (z_j / (1.0f + exp(-z_j)));
        out_h[lid] = (o_j * inv_rms * nw_col) * gate_z;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step t = 1: read S_cur (hot in L1/L2!) -> write S_alt
    {
        const device float* qkv_t = qkv_conv + conv_dim;
        const device float* q_ptr = qkv_t + h_k * 128u;
        const device float* k_ptr = qkv_t + key_dim + h_k * 128u;
        const device float* v_ptr = qkv_t + 2u * key_dim + h_v * 128u;
        const device float* z_ptr = z_in + val_dim + h_v * 128u;
        device float* out_h = out + val_dim + h_v * 128u;

        const float qv = q_ptr[lid];
        const float kv = k_ptr[lid];
        const float rq = simd_sum(qv * qv);
        const float rk = simd_sum(kv * kv);
        if (simd_lane == 0u) { sg_q[simd_id] = rq; sg_k[simd_id] = rk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_q = rsqrt((sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3]) + p.eps) * p.q_scale;
        const float inv_k = rsqrt((sg_k[0] + sg_k[1] + sg_k[2] + sg_k[3]) + p.eps);
        sq[lid] = qv * inv_q;
        sk[lid] = kv * inv_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta = 1.0f / (1.0f + exp(-b_in[p.num_v_heads + h_v]));
        const float g_val = -exp(alog_h) * q4_stable_softplus_f32(a_in[p.num_v_heads + h_v] + dtb_h);
        const float decay = exp(g_val);

        float kv_mem = 0.0f;
        for (uint i = 0u; i < 128u; i += 4u) {
            kv_mem += (S_cur_col[(i + 0u) * 128u] * decay) * sk[i + 0u];
            kv_mem += (S_cur_col[(i + 1u) * 128u] * decay) * sk[i + 1u];
            kv_mem += (S_cur_col[(i + 2u) * 128u] * decay) * sk[i + 2u];
            kv_mem += (S_cur_col[(i + 3u) * 128u] * decay) * sk[i + 3u];
        }
        const float delta_j = (v_ptr[lid] - kv_mem) * beta;

        float o_j = 0.0f;
        for (uint i = 0u; i < 128u; i += 4u) {
            const float s0 = S_cur_col[(i + 0u) * 128u] * decay + sk[i + 0u] * delta_j;
            const float s1 = S_cur_col[(i + 1u) * 128u] * decay + sk[i + 1u] * delta_j;
            const float s2 = S_cur_col[(i + 2u) * 128u] * decay + sk[i + 2u] * delta_j;
            const float s3 = S_cur_col[(i + 3u) * 128u] * decay + sk[i + 3u] * delta_j;
            S_alt_col[(i + 0u) * 128u] = s0;
            S_alt_col[(i + 1u) * 128u] = s1;
            S_alt_col[(i + 2u) * 128u] = s2;
            S_alt_col[(i + 3u) * 128u] = s3;
            o_j += s0 * sq[i + 0u];
            o_j += s1 * sq[i + 1u];
            o_j += s2 * sq[i + 2u];
            o_j += s3 * sq[i + 3u];
        }

        const float ro = simd_sum(o_j * o_j);
        if (simd_lane == 0u) sg_o[simd_id] = ro;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = rsqrt((sg_o[0] + sg_o[1] + sg_o[2] + sg_o[3]) / 128.0f + p.norm_eps);
        const float z_j = z_ptr[lid];
        const float gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z_j))) : (z_j / (1.0f + exp(-z_j)));
        out_h[lid] = (o_j * inv_rms * nw_col) * gate_z;
    }
}

// Generic zero-blit M = 2 Ping-Pong GDN Step for arbitrary d_k, d_v <= 256 (used by tiny tests with dk=dv=64).
kernel void qwen4_gdn_step_m2_pingpong_f32(
    device const float* qkv_conv [[buffer(0)]],
    device const float* z_in     [[buffer(1)]],
    device const float* a_in     [[buffer(2)]],
    device const float* b_in     [[buffer(3)]],
    device const float* a_log    [[buffer(4)]],
    device const float* dt_bias  [[buffer(5)]],
    device const float* norm_w   [[buffer(6)]],
    device float* state_cur      [[buffer(7)]],
    device float* state_alt      [[buffer(8)]],
    device float* out            [[buffer(9)]],
    constant GdnM2StepParams& p  [[buffer(10)]],
    uint h_v                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_position_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    if (h_v >= p.num_v_heads) return;

    const uint d_k = p.key_head_dim;
    const uint d_v = p.val_head_dim;
    const uint key_dim = p.num_k_heads * d_k;
    const uint val_dim = p.num_v_heads * d_v;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const uint num_sg = (tg_size + 31u) >> 5;

    device float* S_cur = state_cur + (ulong)h_v * (ulong)d_k * (ulong)d_v;
    device float* S_alt = state_alt + (ulong)h_v * (ulong)d_k * (ulong)d_v;

    threadgroup float sq[256];
    threadgroup float sk[256];
    threadgroup float red_q[8];
    threadgroup float red_k[8];
    threadgroup float red_o[8];

    const float alog_h = a_log[h_v];
    const float dtb_h = dt_bias[h_v];

    for (uint step = 0u; step < 2u; ++step) {
        const device float* qkv_t = qkv_conv + (ulong)step * (ulong)conv_dim;
        const device float* q_ptr = qkv_t + h_k * d_k;
        const device float* k_ptr = qkv_t + key_dim + h_k * d_k;
        const device float* v_ptr = qkv_t + 2u * key_dim + h_v * d_v;
        const device float* z_ptr = z_in + (ulong)step * (ulong)val_dim + h_v * d_v;
        device float* out_h = out + (ulong)step * (ulong)val_dim + h_v * d_v;
        device float* S_dst = (step == 0u) ? S_cur : S_alt;

        float lq = 0.0f, lk = 0.0f;
        for (uint i = lid; i < d_k; i += tg_size) {
            const float qv = q_ptr[i];
            const float kv = k_ptr[i];
            sq[i] = qv;
            sk[i] = kv;
            lq += qv * qv;
            lk += kv * kv;
        }
        const float rq = simd_sum(lq);
        const float rk = simd_sum(lk);
        if (simd_lane == 0u) { red_q[simd_id] = rq; red_k[simd_id] = rk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tq = 0.0f, tk = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) { tq += red_q[s]; tk += red_k[s]; }
        const float inv_q = rsqrt(tq + p.eps) * p.q_scale;
        const float inv_k = rsqrt(tk + p.eps);
        for (uint i = lid; i < d_k; i += tg_size) {
            sq[i] *= inv_q;
            sk[i] *= inv_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta = 1.0f / (1.0f + exp(-b_in[step * p.num_v_heads + h_v]));
        const float g_val = -exp(alog_h) * q4_stable_softplus_f32(a_in[step * p.num_v_heads + h_v] + dtb_h);
        const float decay = exp(g_val);

        float lo = 0.0f;
        for (uint j = lid; j < d_v; j += tg_size) {
            float kv_mem = 0.0f;
            for (uint i = 0u; i < d_k; ++i) {
                kv_mem += (S_cur[i * d_v + j] * decay) * sk[i];
            }
            const float delta_j = (v_ptr[j] - kv_mem) * beta;
            float o_j = 0.0f;
            for (uint i = 0u; i < d_k; ++i) {
                const float s_new = S_cur[i * d_v + j] * decay + sk[i] * delta_j;
                S_dst[i * d_v + j] = s_new;
                o_j += s_new * sq[i];
            }
            out_h[j] = o_j;
            lo += o_j * o_j;
        }
        const float ro = simd_sum(lo);
        if (simd_lane == 0u) red_o[simd_id] = ro;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float to = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) to += red_o[s];
        const float inv_rms = rsqrt(to / (float)d_v + p.norm_eps);
        for (uint j = lid; j < d_v; j += tg_size) {
            const float z_j = z_ptr[j];
            const float gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z_j))) : (z_j / (1.0f + exp(-z_j)));
            out_h[j] = (out_h[j] * inv_rms * norm_w[j]) * gate_z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct GdnMultiStepParams {
    uint seq_len;
    uint num_k_heads;
    uint num_v_heads;
    uint key_head_dim;
    uint val_head_dim;
    float eps;
    float norm_eps;
    float q_scale;
    uint gate_mode;
    uint conv_kernel_size;
    uint _pad0;
    uint _pad1;
};

// Exact GDN Conv1d state commit replay for `acc in 1..8`:
// Reads `conv_base` READ-ONLY, shifts by `p.seq_len` using `cap_qkv_in`, writes `conv_alt`.
kernel void qwen4_gdn_conv_commit_replay_f32(
    device const float* cap_qkv_in   [[buffer(0)]],
    device const float* conv_base    [[buffer(1)]],
    device float* conv_alt           [[buffer(2)]],
    constant GdnPrefillConvParams& p [[buffer(3)]],
    uint c                           [[thread_position_in_grid]])
{
    if (c >= p.conv_dim || p.kernel_size <= 1u) return;
    const uint K = p.kernel_size;
    const uint hist_len = K - 1u;
    const uint base_w = c * K;
    const ulong stride = (ulong)p.conv_dim;
    if (p.seq_len >= hist_len) {
        const uint start = p.seq_len - hist_len;
        for (uint j = 0u; j < hist_len; ++j) {
            conv_alt[base_w + j] = cap_qkv_in[(ulong)(start + j) * stride + c];
        }
    } else {
        for (uint j = 0u; j < hist_len; ++j) {
            const float v = (j + p.seq_len < hist_len)
                ? conv_base[base_w + j + p.seq_len]
                : cap_qkv_in[(ulong)(j + p.seq_len - hist_len) * stride + c];
            conv_alt[base_w + j] = v;
        }
    }
}

// Generic M = 2..8 Ping-Pong GDN Conv1d + SiLU (used with non-hd128 fallback):
// Reads `conv_base` READ-ONLY, writes `conv_alt` (post-step-M), `qkv_out`, and `cap_qkv_in`.
kernel void qwen4_gdn_conv1d_silu_multi_pingpong_f32(
    device const float* qkv_in       [[buffer(0)]],
    device const float* conv_w       [[buffer(1)]],
    device const float* conv_base    [[buffer(2)]],
    device float* conv_alt           [[buffer(3)]],
    device float* qkv_out            [[buffer(4)]],
    device float* cap_qkv_in         [[buffer(5)]],
    constant GdnPrefillConvParams& p [[buffer(6)]],
    uint c                           [[thread_position_in_grid]])
{
    if (c >= p.conv_dim || p.kernel_size == 0u || p.seq_len == 0u || p.seq_len > 8u) return;
    const uint K = p.kernel_size;
    const uint hist_len = K - 1u;
    const uint base_w = c * K;
    const ulong stride = (ulong)p.conv_dim;

    float hist[8];
    for (uint j = 0u; j < hist_len; ++j) {
        hist[j] = conv_base[base_w + j];
    }
    float w[8];
    for (uint j = 0u; j < K; ++j) {
        w[j] = conv_w[base_w + j];
    }

    for (uint t = 0u; t < p.seq_len; ++t) {
        const ulong idx = (ulong)t * stride + c;
        const float x = qkv_in[idx];
        cap_qkv_in[idx] = x;
        float acc = 0.0f;
        for (uint j = 0u; j < hist_len; ++j) {
            acc += w[j] * hist[j];
        }
        acc += w[hist_len] * x;
        qkv_out[idx] = acc / (1.0f + exp(-acc));
        for (uint j = 0u; j + 1u < hist_len; ++j) {
            hist[j] = hist[j + 1u];
        }
        if (hist_len > 0u) hist[hist_len - 1u] = x;
    }

    for (uint j = 0u; j < hist_len; ++j) {
        conv_alt[base_w + j] = hist[j];
    }
}

// Single-Read Multi-Token (M = 2..8) Ping-Pong Fused Conv1d(K=4)+SiLU + GDN Step for d_k == d_v == 128!
// - Reads `state_base` (`S_base`) ONCE from DRAM (Pass 2 hits L1/L2), writes `state_alt` (`S_cur`) ONCE.
// - Reads `conv_base` READ-ONLY, writes post-step-M conv state into `conv_alt` + caches `cap_qkv_in`.
// - Caches `(cap_sk, cap_delta, cap_decay)` (~5.8 MB across 30L) so partial-accept rollback is a SINGLE
//   read-once/write-once replay pass with zero `kv_mem` recomputation and zero 63 MB blits!
kernel void qwen4_gdn_conv_step_multi_pingpong_hd128_f32(
    device const float* qkv_in        [[buffer(0)]],
    device const float* conv_w        [[buffer(1)]],
    device const float* conv_base     [[buffer(2)]],
    device float* conv_alt            [[buffer(3)]],
    device const float* z_in          [[buffer(4)]],
    device const float* a_in          [[buffer(5)]],
    device const float* b_in          [[buffer(6)]],
    device const float* a_log         [[buffer(7)]],
    device const float* dt_bias       [[buffer(8)]],
    device const float* norm_w        [[buffer(9)]],
    device const float* state_base    [[buffer(10)]],
    device float* state_alt           [[buffer(11)]],
    device float* out                 [[buffer(12)]],
    device float* cap_qkv_in          [[buffer(13)]],
    device float* cap_sk              [[buffer(14)]],
    device float* cap_delta           [[buffer(15)]],
    device float* cap_decay           [[buffer(16)]],
    constant GdnMultiStepParams& p    [[buffer(17)]],
    uint h_v                          [[threadgroup_position_in_grid]],
    uint lid                          [[thread_position_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.seq_len;
    if (h_v >= p.num_v_heads || M == 0u || M > 8u) return;

    const uint key_dim = p.num_k_heads * 128u;
    const uint val_dim = p.num_v_heads * 128u;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const bool owns_qk = ((h_v % gva_ratio) == 0u);

    const uint cq = h_k * 128u + lid;
    const uint ck = key_dim + h_k * 128u + lid;
    const uint cv = 2u * key_dim + h_v * 128u + lid;

    const float4 wq = *reinterpret_cast<device const float4*>(conv_w + cq * 4u);
    const float4 wk = *reinterpret_cast<device const float4*>(conv_w + ck * 4u);
    const float4 wv = *reinterpret_cast<device const float4*>(conv_w + cv * 4u);

    float qh0 = conv_base[cq * 4u + 0u], qh1 = conv_base[cq * 4u + 1u], qh2 = conv_base[cq * 4u + 2u];
    float kh0 = conv_base[ck * 4u + 0u], kh1 = conv_base[ck * 4u + 1u], kh2 = conv_base[ck * 4u + 2u];
    float vh0 = conv_base[cv * 4u + 0u], vh1 = conv_base[cv * 4u + 1u], vh2 = conv_base[cv * 4u + 2u];

    threadgroup float sq[8][128];
    threadgroup float sk[8][128];
    threadgroup float sg_red_qk[8][2][4];
    threadgroup float kk_sg[28][4];
    threadgroup float tg_decay[8];
    threadgroup float tg_beta[8];

    const float alog_h = a_log[h_v];
    const float dtb_h = dt_bias[h_v];
    const float exp_alog = exp(alog_h);

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;

    // Pass A: Conv1d + SiLU + per-SG L2-norm partial sums + decay/beta for ALL M tokens -> 1 barrier!
    for (uint t = 0u; t < M; ++t) {
        const ulong row_off = (ulong)t * (ulong)conv_dim;
        const float qr = qkv_in[row_off + cq];
        const float kr = qkv_in[row_off + ck];
        const float vr = qkv_in[row_off + cv];

        if (owns_qk) {
            cap_qkv_in[row_off + cq] = qr;
            cap_qkv_in[row_off + ck] = kr;
        }
        cap_qkv_in[row_off + cv] = vr;

        const float qa = ((wq.x * qh0 + wq.y * qh1) + wq.z * qh2) + wq.w * qr;
        const float ka = ((wk.x * kh0 + wk.y * kh1) + wk.z * kh2) + wk.w * kr;
        const float va = ((wv.x * vh0 + wv.y * vh1) + wv.z * vh2) + wv.w * vr;

        qh0 = qh1; qh1 = qh2; qh2 = qr;
        kh0 = kh1; kh1 = kh2; kh2 = kr;
        vh0 = vh1; vh1 = vh2; vh2 = vr;

        const float qv = qa / (1.0f + exp(-qa));
        const float kv = ka / (1.0f + exp(-ka));
        const float vt = va / (1.0f + exp(-va));
        if      (t == 0u) v0 = vt;
        else if (t == 1u) v1 = vt;
        else if (t == 2u) v2 = vt;
        else if (t == 3u) v3 = vt;
        else if (t == 4u) v4 = vt;
        else if (t == 5u) v5 = vt;
        else if (t == 6u) v6 = vt;
        else              v7 = vt;

        sq[t][lid] = qv;
        sk[t][lid] = kv;

        const float rq = simd_sum(qv * qv);
        const float rk = simd_sum(kv * kv);
        if (simd_lane == 0u) {
            sg_red_qk[t][0][simd_id] = rq;
            sg_red_qk[t][1][simd_id] = rk;
        }
        if (lid == 0u) {
            const float b_t = 1.0f / (1.0f + exp(-b_in[t * p.num_v_heads + h_v]));
            const float d_t = exp(-exp_alog * q4_stable_softplus_f32(a_in[t * p.num_v_heads + h_v] + dtb_h));
            tg_beta[t] = b_t;
            tg_decay[t] = d_t;
            cap_decay[(ulong)t * (ulong)p.num_v_heads + (ulong)h_v] = d_t;
        }
    }

    if (owns_qk) {
        conv_alt[cq * 4u + 0u] = qh0; conv_alt[cq * 4u + 1u] = qh1; conv_alt[cq * 4u + 2u] = qh2;
        conv_alt[ck * 4u + 0u] = kh0; conv_alt[ck * 4u + 1u] = kh1; conv_alt[ck * 4u + 2u] = kh2;
    }
    conv_alt[cv * 4u + 0u] = vh0; conv_alt[cv * 4u + 1u] = vh1; conv_alt[cv * 4u + 2u] = vh2;

    // BARRIER 1 (of 3 total!): makes sg_red_qk, tg_decay, tg_beta visible
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < M; ++t) {
        const float inv_q = rsqrt((sg_red_qk[t][0][0] + sg_red_qk[t][0][1] + sg_red_qk[t][0][2] + sg_red_qk[t][0][3]) + p.eps) * p.q_scale;
        const float inv_k = rsqrt((sg_red_qk[t][1][0] + sg_red_qk[t][1][1] + sg_red_qk[t][1][2] + sg_red_qk[t][1][3]) + p.eps);
        const float k_n = sk[t][lid] * inv_k;
        sq[t][lid] = sq[t][lid] * inv_q;
        sk[t][lid] = k_n;
        if (owns_qk) {
            cap_sk[((ulong)t * (ulong)p.num_k_heads + (ulong)h_k) * 128ul + (ulong)lid] = k_n;
        }
    }

    const float d0 = tg_decay[0];
    const float d1 = (M > 1u) ? tg_decay[1] : 0.0f;
    const float d2 = (M > 2u) ? tg_decay[2] : 0.0f;
    const float d3 = (M > 3u) ? tg_decay[3] : 0.0f;
    const float d4 = (M > 4u) ? tg_decay[4] : 0.0f;
    const float d5 = (M > 5u) ? tg_decay[5] : 0.0f;
    const float d6 = (M > 6u) ? tg_decay[6] : 0.0f;
    const float d7 = (M > 7u) ? tg_decay[7] : 0.0f;

    // Precompute ALL upper-triangular `kk_sg` partial sums (thread `lid` reads only its own `sk[*][lid]`) -> 1 barrier!
    {
        uint pair = 0u;
        for (uint u = 0u; u < M; ++u) {
            float g_ut = 1.0f;
            const float ku = sk[u][lid];
            for (uint t = u + 1u; t < M; ++t) {
                g_ut *= tg_decay[t];
                const float rkk = simd_sum((ku * g_ut) * sk[t][lid]);
                if (simd_lane == 0u) kk_sg[pair][simd_id] = rkk;
                pair += 1u;
            }
        }
    }

    // BARRIER 2 (of 3 total!): makes normalized sq, sk, AND all kk_sg visible to all threads!
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* S_base_col = state_base + (ulong)h_v * 16384ul + (ulong)lid;
    device float* S_alt_col = state_alt + (ulong)h_v * 16384ul + (ulong)lid;

    // PASS 1: Single coalesced read of `S_base` -> scalar register `bk0..bk7` (ZERO stack spills!)
    float bk0 = 0.0f, bk1 = 0.0f, bk2 = 0.0f, bk3 = 0.0f;
    float bk4 = 0.0f, bk5 = 0.0f, bk6 = 0.0f, bk7 = 0.0f;
    for (uint i = 0u; i < 128u; ++i) {
        float sc = S_base_col[i * 128u];
        sc *= d0; bk0 += sc * sk[0][i];
        if (M > 1u) { sc *= d1; bk1 += sc * sk[1][i]; }
        if (M > 2u) { sc *= d2; bk2 += sc * sk[2][i]; }
        if (M > 3u) { sc *= d3; bk3 += sc * sk[3][i]; }
        if (M > 4u) { sc *= d4; bk4 += sc * sk[4][i]; }
        if (M > 5u) { sc *= d5; bk5 += sc * sk[5][i]; }
        if (M > 6u) { sc *= d6; bk6 += sc * sk[6][i]; }
        if (M > 7u) { sc *= d7; bk7 += sc * sk[7][i]; }
    }

    // Solve `del0..del7` in scalar registers using upper-triangular `kk_sg` (bit-exact order!)
    // Pair index for `(u, t)` with `u < t`: `pair(u, t) = u * M - (u * (u + 1)) / 2 + (t - u - 1)`.
#define KK_VAL(U, T) ({ \
    const uint _p = (U) * M - (((U) * ((U) + 1u)) >> 1) + ((T) - (U) - 1u); \
    kk_sg[_p][0] + kk_sg[_p][1] + kk_sg[_p][2] + kk_sg[_p][3]; \
})
    const float del0 = (v0 - bk0) * tg_beta[0];
    cap_delta[(0ul * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)lid] = del0;

    float del1 = 0.0f, del2 = 0.0f, del3 = 0.0f, del4 = 0.0f, del5 = 0.0f, del6 = 0.0f, del7 = 0.0f;
    if (M > 1u) {
        float kv = bk1;
        kv += del0 * KK_VAL(0u, 1u);
        del1 = (v1 - kv) * tg_beta[1];
        cap_delta[(1ul * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)lid] = del1;
    }
    if (M > 2u) {
        float kv = bk2;
        kv += del0 * KK_VAL(0u, 2u);
        kv += del1 * KK_VAL(1u, 2u);
        del2 = (v2 - kv) * tg_beta[2];
        cap_delta[(2ul * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)lid] = del2;
    }
    if (M > 3u) {
        float kv = bk3;
        kv += del0 * KK_VAL(0u, 3u);
        kv += del1 * KK_VAL(1u, 3u);
        kv += del2 * KK_VAL(2u, 3u);
        del3 = (v3 - kv) * tg_beta[3];
        cap_delta[(3ul * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)lid] = del3;
    }
    if (M > 4u) {
        float kv = bk4;
        kv += del0 * KK_VAL(0u, 4u);
        kv += del1 * KK_VAL(1u, 4u);
        kv += del2 * KK_VAL(2u, 4u);
        kv += del3 * KK_VAL(3u, 4u);
        del4 = (v4 - kv) * tg_beta[4];
        cap_delta[(4ul * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)lid] = del4;
    }
    if (M > 5u) {
        float kv = bk5;
        kv += del0 * KK_VAL(0u, 5u);
        kv += del1 * KK_VAL(1u, 5u);
        kv += del2 * KK_VAL(2u, 5u);
        kv += del3 * KK_VAL(3u, 5u);
        kv += del4 * KK_VAL(4u, 5u);
        del5 = (v5 - kv) * tg_beta[5];
        cap_delta[(5ul * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)lid] = del5;
    }
    if (M > 6u) {
        float kv = bk6;
        kv += del0 * KK_VAL(0u, 6u);
        kv += del1 * KK_VAL(1u, 6u);
        kv += del2 * KK_VAL(2u, 6u);
        kv += del3 * KK_VAL(3u, 6u);
        kv += del4 * KK_VAL(4u, 6u);
        kv += del5 * KK_VAL(5u, 6u);
        del6 = (v6 - kv) * tg_beta[6];
        cap_delta[(6ul * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)lid] = del6;
    }
    if (M > 7u) {
        float kv = bk7;
        kv += del0 * KK_VAL(0u, 7u);
        kv += del1 * KK_VAL(1u, 7u);
        kv += del2 * KK_VAL(2u, 7u);
        kv += del3 * KK_VAL(3u, 7u);
        kv += del4 * KK_VAL(4u, 7u);
        kv += del5 * KK_VAL(5u, 7u);
        kv += del6 * KK_VAL(6u, 7u);
        del7 = (v7 - kv) * tg_beta[7];
        cap_delta[(7ul * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)lid] = del7;
    }
#undef KK_VAL

    // PASS 2: Read `S_base` (hot in L1/L2), step exact recurrence `t = 0..M-1`, write `S_alt` ONCE & accumulate `o0..o7`!
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    for (uint i = 0u; i < 128u; ++i) {
        float s = S_base_col[i * 128u];
        s = s * d0 + sk[0][i] * del0; o0 += s * sq[0][i];
        if (M > 1u) { s = s * d1 + sk[1][i] * del1; o1 += s * sq[1][i]; }
        if (M > 2u) { s = s * d2 + sk[2][i] * del2; o2 += s * sq[2][i]; }
        if (M > 3u) { s = s * d3 + sk[3][i] * del3; o3 += s * sq[3][i]; }
        if (M > 4u) { s = s * d4 + sk[4][i] * del4; o4 += s * sq[4][i]; }
        if (M > 5u) { s = s * d5 + sk[5][i] * del5; o5 += s * sq[5][i]; }
        if (M > 6u) { s = s * d6 + sk[6][i] * del6; o6 += s * sq[6][i]; }
        if (M > 7u) { s = s * d7 + sk[7][i] * del7; o7 += s * sq[7][i]; }
        S_alt_col[i * 128u] = s;
    }

    // Batched RMSNorm + gate across ALL M tokens -> 1 barrier (reuse sg_red_qk[t][0]!)
    {
        const float ro0 = simd_sum(o0 * o0);
        const float ro1 = (M > 1u) ? simd_sum(o1 * o1) : 0.0f;
        const float ro2 = (M > 2u) ? simd_sum(o2 * o2) : 0.0f;
        const float ro3 = (M > 3u) ? simd_sum(o3 * o3) : 0.0f;
        const float ro4 = (M > 4u) ? simd_sum(o4 * o4) : 0.0f;
        const float ro5 = (M > 5u) ? simd_sum(o5 * o5) : 0.0f;
        const float ro6 = (M > 6u) ? simd_sum(o6 * o6) : 0.0f;
        const float ro7 = (M > 7u) ? simd_sum(o7 * o7) : 0.0f;
        if (simd_lane == 0u) {
            sg_red_qk[0][0][simd_id] = ro0;
            sg_red_qk[1][0][simd_id] = ro1;
            sg_red_qk[2][0][simd_id] = ro2;
            sg_red_qk[3][0][simd_id] = ro3;
            sg_red_qk[4][0][simd_id] = ro4;
            sg_red_qk[5][0][simd_id] = ro5;
            sg_red_qk[6][0][simd_id] = ro6;
            sg_red_qk[7][0][simd_id] = ro7;
        }
    }
    // BARRIER 3 (of 3 total!)
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float nw = norm_w[lid];
#define GDN_OUT_WR(COND, T, OV) \
    if (COND) { \
        const float inv_rms = rsqrt((sg_red_qk[(T)][0][0] + sg_red_qk[(T)][0][1] + sg_red_qk[(T)][0][2] + sg_red_qk[(T)][0][3]) / 128.0f + p.norm_eps); \
        const ulong oidx = (ulong)(T) * (ulong)val_dim + (ulong)h_v * 128ul + (ulong)lid; \
        const float zt = z_in[oidx]; \
        const float gt = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-zt))) : (zt / (1.0f + exp(-zt))); \
        out[oidx] = ((OV) * inv_rms * nw) * gt; \
    }
    GDN_OUT_WR(true,   0u, o0);
    GDN_OUT_WR(M > 1u, 1u, o1);
    GDN_OUT_WR(M > 2u, 2u, o2);
    GDN_OUT_WR(M > 3u, 3u, o3);
    GDN_OUT_WR(M > 4u, 4u, o4);
    GDN_OUT_WR(M > 5u, 5u, o5);
    GDN_OUT_WR(M > 6u, 6u, o6);
    GDN_OUT_WR(M > 7u, 7u, o7);
#undef GDN_OUT_WR
}

// Single-pass exact GDN SSM commit replay for `acc in 1..8` (`d_k == d_v == 128`):
// Reads `S_base` ONCE, replays `t = 0..acc-1` from cached `(cap_sk, cap_delta, cap_decay)`, writes `S_alt` ONCE!
kernel void qwen4_gdn_commit_replay_hd128_f32(
    device const float* state_base [[buffer(0)]],
    device float* state_alt        [[buffer(1)]],
    device const float* cap_sk     [[buffer(2)]],
    device const float* cap_delta  [[buffer(3)]],
    device const float* cap_decay  [[buffer(4)]],
    constant GdnMultiStepParams& p [[buffer(5)]],
    uint h_v                       [[threadgroup_position_in_grid]],
    uint lid                       [[thread_position_in_threadgroup]])
{
    const uint acc = p.seq_len;
    if (h_v >= p.num_v_heads || acc == 0u || acc > 8u) return;

    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;

    threadgroup float sk[8][128];
    for (uint t = 0u; t < acc; ++t) {
        sk[t][lid] = cap_sk[((ulong)t * (ulong)p.num_k_heads + (ulong)h_k) * 128ul + (ulong)lid];
    }
    const float del0 = cap_delta[(0ul * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)lid];
    const float del1 = (acc > 1u) ? cap_delta[(1ul * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)lid] : 0.0f;
    const float del2 = (acc > 2u) ? cap_delta[(2ul * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)lid] : 0.0f;
    const float del3 = (acc > 3u) ? cap_delta[(3ul * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)lid] : 0.0f;
    const float del4 = (acc > 4u) ? cap_delta[(4ul * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)lid] : 0.0f;
    const float del5 = (acc > 5u) ? cap_delta[(5ul * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)lid] : 0.0f;
    const float del6 = (acc > 6u) ? cap_delta[(6ul * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)lid] : 0.0f;
    const float del7 = (acc > 7u) ? cap_delta[(7ul * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)lid] : 0.0f;

    const float d0 = cap_decay[0ul * (ulong)p.num_v_heads + (ulong)h_v];
    const float d1 = (acc > 1u) ? cap_decay[1ul * (ulong)p.num_v_heads + (ulong)h_v] : 0.0f;
    const float d2 = (acc > 2u) ? cap_decay[2ul * (ulong)p.num_v_heads + (ulong)h_v] : 0.0f;
    const float d3 = (acc > 3u) ? cap_decay[3ul * (ulong)p.num_v_heads + (ulong)h_v] : 0.0f;
    const float d4 = (acc > 4u) ? cap_decay[4ul * (ulong)p.num_v_heads + (ulong)h_v] : 0.0f;
    const float d5 = (acc > 5u) ? cap_decay[5ul * (ulong)p.num_v_heads + (ulong)h_v] : 0.0f;
    const float d6 = (acc > 6u) ? cap_decay[6ul * (ulong)p.num_v_heads + (ulong)h_v] : 0.0f;
    const float d7 = (acc > 7u) ? cap_decay[7ul * (ulong)p.num_v_heads + (ulong)h_v] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* S_base_col = state_base + (ulong)h_v * 16384ul + (ulong)lid;
    device float* S_alt_col = state_alt + (ulong)h_v * 16384ul + (ulong)lid;

    for (uint i = 0u; i < 128u; ++i) {
        float s = S_base_col[i * 128u];
        s = s * d0 + sk[0][i] * del0;
        if (acc > 1u) s = s * d1 + sk[1][i] * del1;
        if (acc > 2u) s = s * d2 + sk[2][i] * del2;
        if (acc > 3u) s = s * d3 + sk[3][i] * del3;
        if (acc > 4u) s = s * d4 + sk[4][i] * del4;
        if (acc > 5u) s = s * d5 + sk[5][i] * del5;
        if (acc > 6u) s = s * d6 + sk[6][i] * del6;
        if (acc > 7u) s = s * d7 + sk[7][i] * del7;
        S_alt_col[i * 128u] = s;
    }
}

// Generic M = 2..8 Ping-Pong GDN Step for arbitrary d_k, d_v <= 256 (used by synthetic tests with dk=dv=64).
kernel void qwen4_gdn_step_multi_pingpong_f32(
    device const float* qkv_conv   [[buffer(0)]],
    device const float* z_in       [[buffer(1)]],
    device const float* a_in       [[buffer(2)]],
    device const float* b_in       [[buffer(3)]],
    device const float* a_log      [[buffer(4)]],
    device const float* dt_bias    [[buffer(5)]],
    device const float* norm_w     [[buffer(6)]],
    device const float* state_base [[buffer(7)]],
    device float* state_alt        [[buffer(8)]],
    device float* out              [[buffer(9)]],
    device float* cap_sk           [[buffer(10)]],
    device float* cap_delta        [[buffer(11)]],
    device float* cap_decay        [[buffer(12)]],
    constant GdnMultiStepParams& p [[buffer(13)]],
    uint h_v                       [[threadgroup_position_in_grid]],
    uint lid                       [[thread_position_in_threadgroup]],
    uint tg_size                   [[threads_per_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint M = p.seq_len;
    if (h_v >= p.num_v_heads || M == 0u || M > 8u) return;

    const uint d_k = p.key_head_dim;
    const uint d_v = p.val_head_dim;
    const uint key_dim = p.num_k_heads * d_k;
    const uint val_dim = p.num_v_heads * d_v;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const bool owns_qk = ((h_v % gva_ratio) == 0u);
    const uint num_sg = (tg_size + 31u) >> 5;

    device const float* S_base = state_base + (ulong)h_v * (ulong)d_k * (ulong)d_v;
    device float* S_alt = state_alt + (ulong)h_v * (ulong)d_k * (ulong)d_v;

    threadgroup float sq[256];
    threadgroup float sk[256];
    threadgroup float red_q[8];
    threadgroup float red_k[8];
    threadgroup float red_o[8];

    const float alog_h = a_log[h_v];
    const float dtb_h = dt_bias[h_v];
    const float exp_alog = exp(alog_h);

    for (uint t = 0u; t < M; ++t) {
        device const float* qkv_t = qkv_conv + (ulong)t * (ulong)conv_dim;
        device const float* q_ptr = qkv_t + h_k * d_k;
        device const float* k_ptr = qkv_t + key_dim + h_k * d_k;
        device const float* v_ptr = qkv_t + 2u * key_dim + h_v * d_v;
        device const float* z_ptr = z_in + (ulong)t * (ulong)val_dim + h_v * d_v;
        device float* out_h = out + (ulong)t * (ulong)val_dim + h_v * d_v;
        device const float* S_src = (t == 0u) ? S_base : S_alt;

        float lq = 0.0f, lk = 0.0f;
        for (uint i = lid; i < d_k; i += tg_size) {
            const float qv = q_ptr[i];
            const float kv = k_ptr[i];
            sq[i] = qv;
            sk[i] = kv;
            lq += qv * qv;
            lk += kv * kv;
        }
        const float rq = simd_sum(lq);
        const float rk = simd_sum(lk);
        if (simd_lane == 0u) { red_q[simd_id] = rq; red_k[simd_id] = rk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tq = 0.0f, tk = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) { tq += red_q[s]; tk += red_k[s]; }
        const float inv_q = rsqrt(tq + p.eps) * p.q_scale;
        const float inv_k = rsqrt(tk + p.eps);
        for (uint i = lid; i < d_k; i += tg_size) {
            sq[i] *= inv_q;
            sk[i] *= inv_k;
            if (owns_qk) {
                cap_sk[((ulong)t * (ulong)p.num_k_heads + (ulong)h_k) * (ulong)d_k + (ulong)i] = sk[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta = 1.0f / (1.0f + exp(-b_in[t * p.num_v_heads + h_v]));
        const float decay = exp(-exp_alog * q4_stable_softplus_f32(a_in[t * p.num_v_heads + h_v] + dtb_h));
        if (lid == 0u) {
            cap_decay[(ulong)t * (ulong)p.num_v_heads + (ulong)h_v] = decay;
        }

        float lo = 0.0f;
        for (uint j = lid; j < d_v; j += tg_size) {
            float kv_mem = 0.0f;
            for (uint i = 0u; i < d_k; ++i) {
                kv_mem += (S_src[i * d_v + j] * decay) * sk[i];
            }
            const float delta_j = (v_ptr[j] - kv_mem) * beta;
            cap_delta[((ulong)t * (ulong)p.num_v_heads + (ulong)h_v) * (ulong)d_v + (ulong)j] = delta_j;
            float o_j = 0.0f;
            for (uint i = 0u; i < d_k; ++i) {
                const float s_new = S_src[i * d_v + j] * decay + sk[i] * delta_j;
                S_alt[i * d_v + j] = s_new;
                o_j += s_new * sq[i];
            }
            out_h[j] = o_j;
            lo += o_j * o_j;
        }
        const float ro = simd_sum(lo);
        if (simd_lane == 0u) red_o[simd_id] = ro;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float to = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) to += red_o[s];
        const float inv_rms = rsqrt(to / (float)d_v + p.norm_eps);
        for (uint j = lid; j < d_v; j += tg_size) {
            const float z_j = z_ptr[j];
            const float gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z_j))) : (z_j / (1.0f + exp(-z_j)));
            out_h[j] = (out_h[j] * inv_rms * norm_w[j]) * gate_z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Generic single-pass GDN SSM commit replay for arbitrary d_k, d_v <= 256 (`acc in 1..8`).
kernel void qwen4_gdn_commit_replay_f32(
    device const float* state_base [[buffer(0)]],
    device float* state_alt        [[buffer(1)]],
    device const float* cap_sk     [[buffer(2)]],
    device const float* cap_delta  [[buffer(3)]],
    device const float* cap_decay  [[buffer(4)]],
    constant GdnMultiStepParams& p [[buffer(5)]],
    uint h_v                       [[threadgroup_position_in_grid]],
    uint lid                       [[thread_position_in_threadgroup]],
    uint tg_size                   [[threads_per_threadgroup]])
{
    const uint acc = p.seq_len;
    if (h_v >= p.num_v_heads || acc == 0u || acc > 8u) return;

    const uint d_k = p.key_head_dim;
    const uint d_v = p.val_head_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;

    device const float* S_base = state_base + (ulong)h_v * (ulong)d_k * (ulong)d_v;
    device float* S_alt = state_alt + (ulong)h_v * (ulong)d_k * (ulong)d_v;

    for (uint j = lid; j < d_v; j += tg_size) {
        float delta[8];
        float decay[8];
        for (uint t = 0u; t < acc; ++t) {
            delta[t] = cap_delta[((ulong)t * (ulong)p.num_v_heads + (ulong)h_v) * (ulong)d_v + (ulong)j];
            decay[t] = cap_decay[(ulong)t * (ulong)p.num_v_heads + (ulong)h_v];
        }
        for (uint i = 0u; i < d_k; ++i) {
            float s = S_base[i * d_v + j];
            for (uint t = 0u; t < acc; ++t) {
                const float k_it = cap_sk[((ulong)t * (ulong)p.num_k_heads + (ulong)h_k) * (ulong)d_k + (ulong)i];
                s = s * decay[t] + k_it * delta[t];
            }
            S_alt[i * d_v + j] = s;
        }
    }
}

struct GdnGateNormParams {
    uint seq_len;
    uint n_v;
    uint dv;
    uint use_silu;
    float eps;
};

kernel void qwen4_gdn_rms_norm_gated_bf16(
    device float* x               [[buffer(0)]],
    device const float* z         [[buffer(1)]],
    device const ushort* weight   [[buffer(2)]],
    constant GdnGateNormParams& p [[buffer(3)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]])
{
    const uint hv = tg_id.x;
    const uint m = tg_id.y;
    if (hv >= p.n_v || m >= p.seq_len) return;

    const ulong base = ((ulong)m * (ulong)p.n_v + (ulong)hv) * (ulong)p.dv;
    float sq = 0.0f;
    for (uint i = simd_lane; i < p.dv; i += 32u) {
        const float v = x[base + i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    const float inv_rms = rsqrt(sq / (float)p.dv + p.eps);

    for (uint i = simd_lane; i < p.dv; i += 32u) {
        const float normed = x[base + i] * inv_rms * bf16_to_f32(weight[i]);
        const float gv = z[base + i];
        const float act = p.use_silu ? fast_silu(gv) : fast_sigmoid(gv);
        x[base + i] = normed * act;
    }
}

kernel void qwen4_attn_sigmoid_gate(
    device float* attn_out   [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    constant uint& count     [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]])
{
    if (gid >= count) return;
    attn_out[gid] *= fast_sigmoid(gate[gid]);
}

struct AttnGateRotateParams {
    uint seq_len;
    uint q_dim;
    uint num_blocks; // q_dim / 256
    uint seed;
};

// Fused `attn_out * fast_sigmoid(gate)` + Signed FWHT-256 -> `x_rot_out`!
// Eliminates 11 `rotate_hint8_b256` dispatches + 11 global barriers + 11 `attn_out` DRAM round-trips on QSA!
// Grid: (num_blocks, seq_len, 1), TG: (32, 1, 1).
kernel void qwen4_attn_sigmoid_gate_rotate_h8(
    device const float* attn_out    [[buffer(0)]],
    device const float* gate        [[buffer(1)]],
    device float* x_rot_out         [[buffer(2)]],
    constant AttnGateRotateParams& p [[buffer(3)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]])
{
    const uint blk = tg_id.x;
    const uint m = tg_id.y;
    if (blk >= p.num_blocks || m >= p.seq_len) return;

    const uint local_col = blk * 256u + simd_lane * 8u;
    const ulong off = (ulong)m * (ulong)p.q_dim + (ulong)local_col;

    const float4 a4 = *reinterpret_cast<device const float4*>(attn_out + off);
    const float4 b4 = *reinterpret_cast<device const float4*>(attn_out + off + 4u);
    const float4 ga = *reinterpret_cast<device const float4*>(gate + off);
    const float4 gb = *reinterpret_cast<device const float4*>(gate + off + 4u);

    float v[8] = {
        a4.x * fast_sigmoid(ga.x) * hadamard_sign_f32(local_col + 0u, p.seed),
        a4.y * fast_sigmoid(ga.y) * hadamard_sign_f32(local_col + 1u, p.seed),
        a4.z * fast_sigmoid(ga.z) * hadamard_sign_f32(local_col + 2u, p.seed),
        a4.w * fast_sigmoid(ga.w) * hadamard_sign_f32(local_col + 3u, p.seed),
        b4.x * fast_sigmoid(gb.x) * hadamard_sign_f32(local_col + 4u, p.seed),
        b4.y * fast_sigmoid(gb.y) * hadamard_sign_f32(local_col + 5u, p.seed),
        b4.z * fast_sigmoid(gb.z) * hadamard_sign_f32(local_col + 6u, p.seed),
        b4.w * fast_sigmoid(gb.w) * hadamard_sign_f32(local_col + 7u, p.seed),
    };
    fwht256_in_register(v, simd_lane);
    *reinterpret_cast<device float4*>(x_rot_out + off) = float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<device float4*>(x_rot_out + off + 4u) = float4(v[4], v[5], v[6], v[7]);
}

// ============================================================================
// 5. Sparse MoE Kernels (Router + HINT8 Decode, Dedup Verify & W8A8 NAX Prefill)
// ============================================================================

struct MoeRouterParams {
    uint m;
    uint d;
    uint num_experts;
    uint top_k;
};

kernel void qwen4_moe_router_proj_bf16(
    device const float* x            [[buffer(0)]],
    device const ushort* gate_w      [[buffer(1)]],
    device const ushort* sh_egate_w  [[buffer(2)]],
    device float* router_logits      [[buffer(3)]],
    device float* sh_gate_out        [[buffer(4)]],
    constant MoeRouterParams& p      [[buffer(5)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.x * 4u + simd_id;
    const uint m = tg_id.y;
    if (m >= p.m || row > p.num_experts) return;

    device const float* xm = x + (ulong)m * (ulong)p.d;
    device const ushort* gw = (row < p.num_experts) ? (gate_w + (ulong)row * (ulong)p.d) : sh_egate_w;

    float acc = 0.0f;
    for (uint j = simd_lane * 8u; j < p.d; j += 256u) {
        const ushort4 gb0 = *reinterpret_cast<device const ushort4*>(gw + j);
        const ushort4 gb1 = *reinterpret_cast<device const ushort4*>(gw + j + 4u);
        const float4 xv0 = *reinterpret_cast<device const float4*>(xm + j);
        const float4 xv1 = *reinterpret_cast<device const float4*>(xm + j + 4u);
        const float4 gf0 = float4(bf16_to_f32(gb0.x), bf16_to_f32(gb0.y), bf16_to_f32(gb0.z), bf16_to_f32(gb0.w));
        const float4 gf1 = float4(bf16_to_f32(gb1.x), bf16_to_f32(gb1.y), bf16_to_f32(gb1.z), bf16_to_f32(gb1.w));
        acc += dot(gf0, xv0) + dot(gf1, xv1);
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        if (row < p.num_experts) {
            router_logits[(ulong)m * (ulong)p.num_experts + (ulong)row] = acc;
        } else {
            sh_gate_out[m] = fast_sigmoid(acc);
        }
    }
}

// Small-M (M = 2..8) BF16 router projection: reads BF16 `gate_w` & `sh_egate_w` ONCE across all M tokens!
// Grid: (ceil((num_experts + 1) / 4), 1, 1), TG: (128, 1, 1).
kernel void qwen4_moe_router_proj_smallm_bf16(
    device const float* x            [[buffer(0)]],
    device const ushort* gate_w      [[buffer(1)]],
    device const ushort* sh_egate_w  [[buffer(2)]],
    device float* router_logits      [[buffer(3)]],
    device float* sh_gate_out        [[buffer(4)]],
    constant MoeRouterParams& p      [[buffer(5)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id * 4u + simd_id;
    if (row > p.num_experts) return;

    device const ushort* gw = (row < p.num_experts) ? (gate_w + (ulong)row * (ulong)p.d) : sh_egate_w;
    const uint M = p.m;

    if (M == 2u) {
        device const float* x0 = x;
        device const float* x1 = x + (ulong)p.d;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint j = simd_lane * 8u; j < p.d; j += 256u) {
            const ushort4 gb0 = *reinterpret_cast<device const ushort4*>(gw + j);
            const ushort4 gb1 = *reinterpret_cast<device const ushort4*>(gw + j + 4u);
            const float4 gf0 = float4(bf16_to_f32(gb0.x), bf16_to_f32(gb0.y), bf16_to_f32(gb0.z), bf16_to_f32(gb0.w));
            const float4 gf1 = float4(bf16_to_f32(gb1.x), bf16_to_f32(gb1.y), bf16_to_f32(gb1.z), bf16_to_f32(gb1.w));
            a0 += dot(gf0, *reinterpret_cast<device const float4*>(x0 + j)) + dot(gf1, *reinterpret_cast<device const float4*>(x0 + j + 4u));
            a1 += dot(gf0, *reinterpret_cast<device const float4*>(x1 + j)) + dot(gf1, *reinterpret_cast<device const float4*>(x1 + j + 4u));
        }
        const float s0 = simd_sum(a0);
        const float s1 = simd_sum(a1);
        if (simd_lane == 0u) {
            if (row < p.num_experts) {
                router_logits[row] = s0;
                router_logits[(ulong)p.num_experts + (ulong)row] = s1;
            } else {
                sh_gate_out[0] = fast_sigmoid(s0);
                sh_gate_out[1] = fast_sigmoid(s1);
            }
        }
        return;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint j = simd_lane * 4u; j < p.d; j += 128u) {
        const ushort4 gb = *reinterpret_cast<device const ushort4*>(gw + j);
        const float4 gf = float4(bf16_to_f32(gb.x), bf16_to_f32(gb.y), bf16_to_f32(gb.z), bf16_to_f32(gb.w));
        a0 += dot(gf, *reinterpret_cast<device const float4*>(x + j));
        if (M > 1u) a1 += dot(gf, *reinterpret_cast<device const float4*>(x + (ulong)(1u * p.d) + j));
        if (M > 2u) a2 += dot(gf, *reinterpret_cast<device const float4*>(x + (ulong)(2u * p.d) + j));
        if (M > 3u) a3 += dot(gf, *reinterpret_cast<device const float4*>(x + (ulong)(3u * p.d) + j));
        if (M > 4u) a4 += dot(gf, *reinterpret_cast<device const float4*>(x + (ulong)(4u * p.d) + j));
        if (M > 5u) a5 += dot(gf, *reinterpret_cast<device const float4*>(x + (ulong)(5u * p.d) + j));
        if (M > 6u) a6 += dot(gf, *reinterpret_cast<device const float4*>(x + (ulong)(6u * p.d) + j));
        if (M > 7u) a7 += dot(gf, *reinterpret_cast<device const float4*>(x + (ulong)(7u * p.d) + j));
    }
    const float s0 = simd_sum(a0);
    const float s1 = (M > 1u) ? simd_sum(a1) : 0.0f;
    const float s2 = (M > 2u) ? simd_sum(a2) : 0.0f;
    const float s3 = (M > 3u) ? simd_sum(a3) : 0.0f;
    const float s4 = (M > 4u) ? simd_sum(a4) : 0.0f;
    const float s5 = (M > 5u) ? simd_sum(a5) : 0.0f;
    const float s6 = (M > 6u) ? simd_sum(a6) : 0.0f;
    const float s7 = (M > 7u) ? simd_sum(a7) : 0.0f;
    if (simd_lane == 0u) {
        if (row < p.num_experts) {
            router_logits[row] = s0;
            if (M > 1u) router_logits[(ulong)(1u * p.num_experts) + (ulong)row] = s1;
            if (M > 2u) router_logits[(ulong)(2u * p.num_experts) + (ulong)row] = s2;
            if (M > 3u) router_logits[(ulong)(3u * p.num_experts) + (ulong)row] = s3;
            if (M > 4u) router_logits[(ulong)(4u * p.num_experts) + (ulong)row] = s4;
            if (M > 5u) router_logits[(ulong)(5u * p.num_experts) + (ulong)row] = s5;
            if (M > 6u) router_logits[(ulong)(6u * p.num_experts) + (ulong)row] = s6;
            if (M > 7u) router_logits[(ulong)(7u * p.num_experts) + (ulong)row] = s7;
        } else {
            sh_gate_out[0] = fast_sigmoid(s0);
            if (M > 1u) sh_gate_out[1] = fast_sigmoid(s1);
            if (M > 2u) sh_gate_out[2] = fast_sigmoid(s2);
            if (M > 3u) sh_gate_out[3] = fast_sigmoid(s3);
            if (M > 4u) sh_gate_out[4] = fast_sigmoid(s4);
            if (M > 5u) sh_gate_out[5] = fast_sigmoid(s5);
            if (M > 6u) sh_gate_out[6] = fast_sigmoid(s6);
            if (M > 7u) sh_gate_out[7] = fast_sigmoid(s7);
        }
    }
}

#if QWEN4_HAS_MPP_NAX
// Apple M5+ NAX FP16 Router Projection (`M >= 32`, `D % 64 == 0`):
// Computes `router_logits[M, E] = x[M, D] @ gate_w[E, D]^T` + `sh_gate_out[M] = sigmoid(x @ sh_egate_w)`
// using 32x64x64 FP16 NAX matmul2d tiles with FP32 accumulation!
// Grid: (ceil((num_experts + 1) / 64), ceil(M / 32), 1), TG: (128, 1, 1).
struct MoeRouterNaxShared {
    half x_tile[32][64];
    half w_tile[64][64];
};

kernel void qwen4_moe_router_proj_bf16_nax(
    device const float* x            [[buffer(0)]],
    device const ushort* gate_w      [[buffer(1)]],
    device const ushort* sh_egate_w  [[buffer(2)]],
    device float* router_logits      [[buffer(3)]],
    device float* sh_gate_out        [[buffer(4)]],
    constant MoeRouterParams& p      [[buffer(5)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint n_base = tg_id.x * 64u;
    const uint m_base = tg_id.y * 32u;
    const uint total_n = p.num_experts + 1u;
    if (n_base >= total_n || m_base >= p.m) return;

    threadgroup MoeRouterNaxShared sh;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tX = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.x_tile[0][0], dextents<int32_t, 2>(64, 32));
    auto tW = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.w_tile[0][0], dextents<int32_t, 2>(64, 64));
    const int sg_m = (int)((simd_id >> 1) * 16u);
    const int sg_n = (int)((simd_id & 1u) * 32u);
    auto sX = tX.template slice<64, 16>(0, sg_m);
    auto sW = tW.template slice<64, 32>(0, sg_n);
    auto cT = op.template get_destination_cooperative_tensor<decltype(sX), decltype(sW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const uint lane_k = simd_lane * 2u;
    for (uint k_base = 0u; k_base < p.d; k_base += 64u) {
        for (uint r = simd_id; r < 32u; r += 4u) {
            const uint gm = m_base + r;
            const uint kk = k_base + lane_k;
            if (gm < p.m && kk + 1u < p.d) {
                const float2 xv = *reinterpret_cast<device const float2*>(x + (ulong)gm * (ulong)p.d + (ulong)kk);
                sh.x_tile[r][lane_k + 0u] = half(xv.x);
                sh.x_tile[r][lane_k + 1u] = half(xv.y);
            } else {
                sh.x_tile[r][lane_k + 0u] = half(0.0h);
                sh.x_tile[r][lane_k + 1u] = half(0.0h);
            }
        }
        for (uint r = simd_id; r < 64u; r += 4u) {
            const uint gn = n_base + r;
            const uint kk = k_base + lane_k;
            if (gn < p.num_experts && kk + 1u < p.d) {
                const ushort2 gb = *reinterpret_cast<device const ushort2*>(gate_w + (ulong)gn * (ulong)p.d + (ulong)kk);
                sh.w_tile[r][lane_k + 0u] = half(bf16_to_f32(gb.x));
                sh.w_tile[r][lane_k + 1u] = half(bf16_to_f32(gb.y));
            } else if (gn == p.num_experts && kk + 1u < p.d) {
                const ushort2 gb = *reinterpret_cast<device const ushort2*>(sh_egate_w + (ulong)kk);
                sh.w_tile[r][lane_k + 0u] = half(bf16_to_f32(gb.x));
                sh.w_tile[r][lane_k + 1u] = half(bf16_to_f32(gb.y));
            } else {
                sh.w_tile[r][lane_k + 0u] = half(0.0h);
                sh.w_tile[r][lane_k + 1u] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(sX, sW, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint gm = m_base + (uint)sg_m + (uint)idx[1];
            const uint gn = n_base + (uint)sg_n + (uint)idx[0];
            if (gm < p.m) {
                if (gn < p.num_experts) {
                    router_logits[(ulong)gm * (ulong)p.num_experts + (ulong)gn] = cT[i];
                } else if (gn == p.num_experts) {
                    sh_gate_out[gm] = fast_sigmoid(cT[i]);
                }
            }
        }
    }
}
#endif

// Fused TopK selection + Small-M (M = 2..8, M * top_k <= 64) Deduplication in a SINGLE TG (m * 32 threads)!
// Uses 64-bit `ulong` masks so up to 64 routed slots (M=8, top_k=8) deduplicate in 1 pass.
kernel void qwen4_moe_router_topk_dedup_smallm(
    device const float* router_logits [[buffer(0)]],
    device uint* topk_idx             [[buffer(1)]],
    device float* topk_w              [[buffer(2)]],
    device uint* unique_meta          [[buffer(3)]],
    device ulong* unique_masks        [[buffer(4)]],
    constant MoeRouterParams& p       [[buffer(5)]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]])
{
    const uint m = simd_id;
    const uint E = p.num_experts;
    const uint K = p.top_k;
    threadgroup uint t_idx[64];

    if (m < p.m) {
        device const float* lg = router_logits + (ulong)m * (ulong)E;
        float v0 = (simd_lane +   0u < E) ? lg[simd_lane +   0u] : -FLT_MAX;
        float v1 = (simd_lane +  32u < E) ? lg[simd_lane +  32u] : -FLT_MAX;
        float v2 = (simd_lane +  64u < E) ? lg[simd_lane +  64u] : -FLT_MAX;
        float v3 = (simd_lane +  96u < E) ? lg[simd_lane +  96u] : -FLT_MAX;
        float v4 = (simd_lane + 128u < E) ? lg[simd_lane + 128u] : -FLT_MAX;
        float v5 = (simd_lane + 160u < E) ? lg[simd_lane + 160u] : -FLT_MAX;
        float v6 = (simd_lane + 192u < E) ? lg[simd_lane + 192u] : -FLT_MAX;
        float v7 = (simd_lane + 224u < E) ? lg[simd_lane + 224u] : -FLT_MAX;

        uint my_idx = 0u;
        float my_val = -FLT_MAX;
        for (uint k = 0u; k < K; ++k) {
            float bv = v0; uint be = simd_lane +   0u;
            if (v1 > bv) { bv = v1; be = simd_lane +  32u; }
            if (v2 > bv) { bv = v2; be = simd_lane +  64u; }
            if (v3 > bv) { bv = v3; be = simd_lane +  96u; }
            if (v4 > bv) { bv = v4; be = simd_lane + 128u; }
            if (v5 > bv) { bv = v5; be = simd_lane + 160u; }
            if (v6 > bv) { bv = v6; be = simd_lane + 192u; }
            if (v7 > bv) { bv = v7; be = simd_lane + 224u; }

            const float gmax = simd_max(bv);
            const uint win_e = simd_min((bv == gmax) ? be : 0xffffffffu);

            if (win_e == simd_lane +   0u) v0 = -FLT_MAX;
            if (win_e == simd_lane +  32u) v1 = -FLT_MAX;
            if (win_e == simd_lane +  64u) v2 = -FLT_MAX;
            if (win_e == simd_lane +  96u) v3 = -FLT_MAX;
            if (win_e == simd_lane + 128u) v4 = -FLT_MAX;
            if (win_e == simd_lane + 160u) v5 = -FLT_MAX;
            if (win_e == simd_lane + 192u) v6 = -FLT_MAX;
            if (win_e == simd_lane + 224u) v7 = -FLT_MAX;

            if (simd_lane == k) {
                my_idx = win_e;
                my_val = gmax;
            }
        }

        const float max_v = simd_broadcast(my_val, 0u);
        const float ex = (simd_lane < K) ? exp(my_val - max_v) : 0.0f;
        const float sum_e = simd_sum(ex);
        if (simd_lane < K) {
            const uint slot = m * K + simd_lane;
            topk_idx[slot] = my_idx;
            topk_w[slot] = ex / sum_e;
            t_idx[slot] = my_idx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        const uint total = p.m * K;
        threadgroup uint tg_e[64];
        threadgroup ulong tg_m[64];
        threadgroup uint tg_single_cnt[8];
        threadgroup uint tg_single_cur[8];
        threadgroup uint tg_multi_e[64];
        threadgroup ulong tg_multi_m[64];

        for (uint mi = 0u; mi < 8u; ++mi) tg_single_cnt[mi] = 0u;

        uint n_uniq = 0u;
        for (uint i = 0u; i < total; ++i) {
            const uint e = t_idx[i];
            uint found = n_uniq;
            for (uint u = 0u; u < n_uniq; ++u) {
                if (tg_e[u] == e) {
                    found = u;
                    break;
                }
            }
            if (found == n_uniq) {
                tg_e[n_uniq] = e;
                tg_m[n_uniq] = (1ul << i);
                n_uniq += 1u;
            } else {
                tg_m[found] |= (1ul << i);
            }
        }

        // Count single-slot experts per token `mi` and collect multi-slot experts
        uint n_multi = 0u;
        for (uint u = 0u; u < n_uniq; ++u) {
            const ulong msk = tg_m[u];
            if ((msk & (msk - 1ul)) == 0ul) {
                const uint sl = (uint)ctz(msk);
                const uint mi = sl / K;
                tg_single_cnt[mi] += 1u;
            } else {
                // Insertion-sort multi-slot experts by popcount descending so paired half-warps match closely
                const uint pop_u = (uint)popcount(msk);
                uint pos = n_multi;
                while (pos > 0u && (uint)popcount(tg_multi_m[pos - 1u]) < pop_u) {
                    tg_multi_e[pos] = tg_multi_e[pos - 1u];
                    tg_multi_m[pos] = tg_multi_m[pos - 1u];
                    pos -= 1u;
                }
                tg_multi_e[pos] = tg_e[u];
                tg_multi_m[pos] = msk;
                n_multi += 1u;
            }
        }

        // Prefix sums for token-grouped single-slot experts at unique_meta[65..65+M]
        uint run = 0u;
        for (uint mi = 0u; mi < p.m; ++mi) {
            unique_meta[65u + mi] = run;
            tg_single_cur[mi] = run;
            run += tg_single_cnt[mi];
        }
        unique_meta[65u + p.m] = run; // n_single

        // Emit single-slot experts grouped by token `mi`
        for (uint u = 0u; u < n_uniq; ++u) {
            const ulong msk = tg_m[u];
            if ((msk & (msk - 1ul)) == 0ul) {
                const uint sl = (uint)ctz(msk);
                const uint mi = sl / K;
                const uint dst = tg_single_cur[mi];
                tg_single_cur[mi] = dst + 1u;
                unique_meta[1u + dst] = tg_e[u];
                unique_masks[dst] = msk;
                unique_meta[74u + dst] = sl;
            }
        }

        // Emit multi-slot experts (popcount-descending) right after single-slot experts
        for (uint j = 0u; j < n_multi; ++j) {
            const uint dst = run + j;
            unique_meta[1u + dst] = tg_multi_e[j];
            unique_masks[dst] = tg_multi_m[j];
        }

        unique_meta[0] = n_uniq;
        unique_meta[139] = run; // n_single
        // Indirect MTLDispatchThreadgroupsIndirectArguments (all 16-byte aligned):
        // [140..142]: single-slot 2-row/SG { ceil(moe_ff/8), n_single, 1 }
        // [144..146]: multi-slot  1-row/SG { ceil(moe_ff/4), n_multi,  1 }
        // [148..150]: M==2 dedup  2-row/SG { ceil(moe_ff/8), n_uniq,   1 }
        const uint gx8 = (p.d + 7u) >> 3;
        const uint gx4 = (p.d + 3u) >> 2;
        unique_meta[140] = gx8;
        unique_meta[141] = run;
        unique_meta[142] = 1u;
        unique_meta[144] = gx4;
        unique_meta[145] = n_multi;
        unique_meta[146] = 1u;
        unique_meta[148] = gx8;
        unique_meta[149] = n_uniq;
        unique_meta[150] = 1u;
    }
}

kernel void qwen4_moe_router_topk_select(
    device const float* router_logits [[buffer(0)]],
    device uint* topk_idx             [[buffer(1)]],
    device float* topk_w              [[buffer(2)]],
    constant MoeRouterParams& p       [[buffer(3)]],
    uint m                            [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]])
{
    if (m >= p.m) return;

    const uint E = p.num_experts;
    const uint K = p.top_k;
    device const float* lg = router_logits + (ulong)m * (ulong)E;

    float v0 = (simd_lane +   0u < E) ? lg[simd_lane +   0u] : -FLT_MAX;
    float v1 = (simd_lane +  32u < E) ? lg[simd_lane +  32u] : -FLT_MAX;
    float v2 = (simd_lane +  64u < E) ? lg[simd_lane +  64u] : -FLT_MAX;
    float v3 = (simd_lane +  96u < E) ? lg[simd_lane +  96u] : -FLT_MAX;
    float v4 = (simd_lane + 128u < E) ? lg[simd_lane + 128u] : -FLT_MAX;
    float v5 = (simd_lane + 160u < E) ? lg[simd_lane + 160u] : -FLT_MAX;
    float v6 = (simd_lane + 192u < E) ? lg[simd_lane + 192u] : -FLT_MAX;
    float v7 = (simd_lane + 224u < E) ? lg[simd_lane + 224u] : -FLT_MAX;

    uint my_idx = 0u;
    float my_val = -FLT_MAX;

    for (uint k = 0u; k < K; ++k) {
        float bv = v0; uint be = simd_lane +   0u;
        if (v1 > bv) { bv = v1; be = simd_lane +  32u; }
        if (v2 > bv) { bv = v2; be = simd_lane +  64u; }
        if (v3 > bv) { bv = v3; be = simd_lane +  96u; }
        if (v4 > bv) { bv = v4; be = simd_lane + 128u; }
        if (v5 > bv) { bv = v5; be = simd_lane + 160u; }
        if (v6 > bv) { bv = v6; be = simd_lane + 192u; }
        if (v7 > bv) { bv = v7; be = simd_lane + 224u; }

        const float gmax = simd_max(bv);
        const uint win_e = simd_min((bv == gmax) ? be : 0xffffffffu);

        if (win_e == simd_lane +   0u) v0 = -FLT_MAX;
        if (win_e == simd_lane +  32u) v1 = -FLT_MAX;
        if (win_e == simd_lane +  64u) v2 = -FLT_MAX;
        if (win_e == simd_lane +  96u) v3 = -FLT_MAX;
        if (win_e == simd_lane + 128u) v4 = -FLT_MAX;
        if (win_e == simd_lane + 160u) v5 = -FLT_MAX;
        if (win_e == simd_lane + 192u) v6 = -FLT_MAX;
        if (win_e == simd_lane + 224u) v7 = -FLT_MAX;

        if (simd_lane == k) {
            my_idx = win_e;
            my_val = gmax;
        }
    }

    const float max_v = simd_broadcast(my_val, 0u);
    const float ex = (simd_lane < K) ? exp(my_val - max_v) : 0.0f;
    const float sum_e = simd_sum(ex);
    if (simd_lane < K) {
        topk_idx[(ulong)m * (ulong)K + (ulong)simd_lane] = my_idx;
        topk_w[(ulong)m * (ulong)K + (ulong)simd_lane] = ex / sum_e;
    }
}

struct MoeExpertParams {
    uint m;
    uint d;
    uint moe_ff;
    uint shared_ff;
    uint top_k;
    uint num_experts;
    uint d_blocks;     // d / 256
    uint ff_blocks;    // moe_ff / 256
    uint sh_ff_blocks; // shared_ff / 256
    uint hc_count;
    uint seed;
    uint _pad_e;
};

// M = 1 (or generic small-M) 2-row/SG HINT4L (`NF4_I8` B256) pre-rotated MoE gate + up + SiLU*up.
// Uses vectorized `uint4` loads (16 bytes = 32 nibbles/load) + `constant HINT4L_NF4_F32` lookup.
// Grid: (ceil(moe_ff / 8), top_k, M), TG: (128, 1, 1).
kernel void qwen4_moe_gate_up_silu_h4l(
    device const float* x_rot      [[buffer(0)]], // [M, D] pre-rotated
    device const uint* topk_idx    [[buffer(1)]], // [M, top_k]
    device const uchar* gate_w     [[buffer(2)]], // [E, moe_ff, D / 2] packed NF4
    device const float* gate_s     [[buffer(3)]], // [E, d_blocks, moe_ff]
    device const uchar* up_w       [[buffer(4)]], // [E, moe_ff, D / 2] packed NF4
    device const float* up_s       [[buffer(5)]], // [E, d_blocks, moe_ff]
    device float* act_out          [[buffer(6)]], // [M, top_k, moe_ff]
    constant MoeExpertParams& p    [[buffer(7)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id.x * 8u + simd_id * 2u;
    const uint k_slot = tg_id.y;
    const uint m = tg_id.z;
    if (r0 >= p.moe_ff || k_slot >= p.top_k || m >= p.m) return;
    const bool has_r1 = (r0 + 1u < p.moe_ff);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint e = topk_idx[(ulong)m * (ulong)p.top_k + (ulong)k_slot];
    const ulong packed_d = (ulong)(p.d >> 1);
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * packed_d;
    const ulong exp_s_base = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;

    device const float4* x4 = reinterpret_cast<device const float4*>(x_rot + (ulong)m * (ulong)p.d);
    device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * packed_d);
    device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * packed_d);
    device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * packed_d);
    device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * packed_d);

    const uint lane_in_blk = simd_lane & 7u;
    const uint blk_q = simd_lane >> 3;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;

    for (uint g = 0u; g < p.d_blocks; g += 4u) {
        const uint bg = g + blk_q;
        if (bg < p.d_blocks) {
            const uint w_idx = (bg << 3) + lane_in_blk;
            const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.moe_ff;
            const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
            const float sg0 = gate_s[s_off + r0], su0 = up_s[s_off + r0];
            const uint4 wg1 = has_r1 ? gw1[w_idx] : wg0;
            const uint4 wu1 = has_r1 ? uw1[w_idx] : wu0;
            const float sg1 = has_r1 ? gate_s[s_off + r1] : 0.0f;
            const float su1 = has_r1 ? up_s[s_off + r1] : 0.0f;
            const uint x_off = (bg << 6) + (lane_in_blk << 3);

            float dg0 = 0.0f, du0 = 0.0f, dg1 = 0.0f, du1 = 0.0f;
            {
                const float4 xv0 = x4[x_off + 0u], xv1 = x4[x_off + 1u];
                dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.x);
                du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.x);
                if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.x); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.x); }
            }
            {
                const float4 xv0 = x4[x_off + 2u], xv1 = x4[x_off + 3u];
                dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.y);
                du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.y);
                if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.y); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.y); }
            }
            {
                const float4 xv0 = x4[x_off + 4u], xv1 = x4[x_off + 5u];
                dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.z);
                du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.z);
                if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.z); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.z); }
            }
            {
                const float4 xv0 = x4[x_off + 6u], xv1 = x4[x_off + 7u];
                dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.w);
                du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.w);
                if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.w); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.w); }
            }
            g0 = fma(dg0, sg0, g0);
            u0 = fma(du0, su0, u0);
            if (has_r1) {
                g1 = fma(dg1, sg1, g1);
                u1 = fma(du1, su1, u1);
            }
        }
    }

    const float fg0 = simd_reduce_sum_xor(g0);
    const float fu0 = simd_reduce_sum_xor(u0);
    const float fg1 = has_r1 ? simd_reduce_sum_xor(g1) : 0.0f;
    const float fu1 = has_r1 ? simd_reduce_sum_xor(u1) : 0.0f;
    if (simd_lane == 0u) {
        const ulong base = ((ulong)m * (ulong)p.top_k + (ulong)k_slot) * (ulong)p.moe_ff;
        act_out[base + r0] = fast_silu(fg0) * fu0;
        if (has_r1) act_out[base + r1] = fast_silu(fg1) * fu1;
    }
}

// Fused M = 1 2-row/SG HINT4L routed MoE down + weighted reduce + HINT8 shared expert down + HC inject!
// When `ff_blocks == 2` (moe_ff=512), maps 2 experts across lanes 0..15 & 16..31 (100% 32-lane `uint4` loads!)
// and unrolls 4 experts per iteration when `top_k % 4 == 0` for 2x DRAM MLP!
// Grid: (ceil(D / 8), 1, 1), TG: (128, 1, 1).
kernel void qwen4_moe_down_inject_h4l(
    device const float* moe_act_rot [[buffer(0)]], // [top_k, moe_ff] pre-rotated
    device const uint* topk_idx     [[buffer(1)]], // [top_k]
    device const float* topk_w      [[buffer(2)]], // [top_k]
    device const uchar* down_w      [[buffer(3)]], // [E, D, moe_ff / 2] packed NF4
    device const float* down_s      [[buffer(4)]], // [E, ff_blocks, D]
    device const float* sh_act_rot  [[buffer(5)]], // [shared_ff] pre-rotated
    device const float* sh_gate     [[buffer(6)]], // [1]
    device const char* sh_down_w    [[buffer(7)]], // [D, shared_ff] HINT8
    device const float* sh_down_s   [[buffer(8)]], // [sh_ff_blocks, D]
    device const float* hc_inject   [[buffer(9)]], // [hc_count]
    device float* hyper             [[buffer(10)]],// [hc_count, D] in-place
    constant MoeExpertParams& p     [[buffer(11)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.d) return;
    const bool has_r1 = (r0 + 1u < p.d);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    float tot0 = 0.0f;
    float tot1 = 0.0f;

    if (p.ff_blocks == 2u && (p.top_k & 1u) == 0u) {
        const uint exp_half = simd_lane >> 4;
        const uint local_lane = simd_lane & 15u;
        const uint blk = local_lane >> 3;
        const uint lane_in_blk = local_lane & 7u;
        const uint w_idx = local_lane;
        const uint x_off = (blk << 6) + (lane_in_blk << 3);
        const ulong exp_w_stride = (ulong)p.d * 256ul;
        const ulong exp_s_stride = 2ul * (ulong)p.d;
        const ulong s_blk_off = (ulong)blk * (ulong)p.d;

        uint k_slot = 0u;
        while (k_slot + 3u < p.top_k) {
            const uint kA = k_slot + exp_half;
            const uint kB = k_slot + 2u + exp_half;
            const uint eA = topk_idx[kA];
            const uint eB = topk_idx[kB];
            const float wtA = topk_w[kA];
            const float wtB = topk_w[kB];

            const ulong ewA = (ulong)eA * exp_w_stride;
            const ulong ewB = (ulong)eB * exp_w_stride;
            const ulong esA = (ulong)eA * exp_s_stride + s_blk_off;
            const ulong esB = (ulong)eB * exp_s_stride + s_blk_off;

            const uint4 wA_r0 = reinterpret_cast<device const uint4*>(down_w + ewA + (ulong)r0 * 256ul)[w_idx];
            const uint4 wB_r0 = reinterpret_cast<device const uint4*>(down_w + ewB + (ulong)r0 * 256ul)[w_idx];
            const float scA_r0 = down_s[esA + r0];
            const float scB_r0 = down_s[esB + r0];
            const uint4 wA_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ewA + (ulong)r1 * 256ul)[w_idx] : wA_r0;
            const uint4 wB_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ewB + (ulong)r1 * 256ul)[w_idx] : wB_r0;
            const float scA_r1 = has_r1 ? down_s[esA + r1] : 0.0f;
            const float scB_r1 = has_r1 ? down_s[esB + r1] : 0.0f;

            {
                device const float4* a4 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)kA * 512ul);
                float d0 = 0.0f, d1 = 0.0f;
                { const float4 xv0 = a4[x_off + 0u], xv1 = a4[x_off + 1u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wA_r0.x); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wA_r1.x); }
                { const float4 xv0 = a4[x_off + 2u], xv1 = a4[x_off + 3u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wA_r0.y); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wA_r1.y); }
                { const float4 xv0 = a4[x_off + 4u], xv1 = a4[x_off + 5u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wA_r0.z); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wA_r1.z); }
                { const float4 xv0 = a4[x_off + 6u], xv1 = a4[x_off + 7u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wA_r0.w); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wA_r1.w); }
                tot0 = fma(wtA * scA_r0, d0, tot0);
                if (has_r1) tot1 = fma(wtA * scA_r1, d1, tot1);
            }
            {
                device const float4* a4 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)kB * 512ul);
                float d0 = 0.0f, d1 = 0.0f;
                { const float4 xv0 = a4[x_off + 0u], xv1 = a4[x_off + 1u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wB_r0.x); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wB_r1.x); }
                { const float4 xv0 = a4[x_off + 2u], xv1 = a4[x_off + 3u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wB_r0.y); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wB_r1.y); }
                { const float4 xv0 = a4[x_off + 4u], xv1 = a4[x_off + 5u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wB_r0.z); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wB_r1.z); }
                { const float4 xv0 = a4[x_off + 6u], xv1 = a4[x_off + 7u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wB_r0.w); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wB_r1.w); }
                tot0 = fma(wtB * scB_r0, d0, tot0);
                if (has_r1) tot1 = fma(wtB * scB_r1, d1, tot1);
            }
            k_slot += 4u;
        }
        while (k_slot < p.top_k) {
            const uint my_k = k_slot + exp_half;
            const uint my_e = topk_idx[my_k];
            const float wt = topk_w[my_k];
            const ulong ew = (ulong)my_e * exp_w_stride;
            const ulong es = (ulong)my_e * exp_s_stride + s_blk_off;
            const uint4 w_r0 = reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r0 * 256ul)[w_idx];
            const float sc_r0 = down_s[es + r0];
            const uint4 w_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r1 * 256ul)[w_idx] : w_r0;
            const float sc_r1 = has_r1 ? down_s[es + r1] : 0.0f;
            device const float4* a4 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)my_k * 512ul);
            float d0 = 0.0f, d1 = 0.0f;
            { const float4 xv0 = a4[x_off + 0u], xv1 = a4[x_off + 1u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, w_r0.x); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, w_r1.x); }
            { const float4 xv0 = a4[x_off + 2u], xv1 = a4[x_off + 3u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, w_r0.y); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, w_r1.y); }
            { const float4 xv0 = a4[x_off + 4u], xv1 = a4[x_off + 5u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, w_r0.z); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, w_r1.z); }
            { const float4 xv0 = a4[x_off + 6u], xv1 = a4[x_off + 7u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, w_r0.w); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, w_r1.w); }
            tot0 = fma(wt * sc_r0, d0, tot0);
            if (has_r1) tot1 = fma(wt * sc_r1, d1, tot1);
            k_slot += 2u;
        }
    } else {
        const uint lane_in_blk = simd_lane & 7u;
        const uint blk_q = simd_lane >> 3;
        const ulong packed_ff = (ulong)(p.moe_ff >> 1);
        for (uint k_slot = 0u; k_slot < p.top_k; ++k_slot) {
            const uint e = topk_idx[k_slot];
            const float wt = topk_w[k_slot];
            device const float4* a4 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)k_slot * (ulong)p.moe_ff);
            const ulong exp_w_base = (ulong)e * (ulong)p.d * packed_ff;
            const ulong exp_s_base = (ulong)e * (ulong)p.ff_blocks * (ulong)p.d;
            device const uint4* dw0 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r0 * packed_ff);
            device const uint4* dw1 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r1 * packed_ff);

            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint g = 0u; g < p.ff_blocks; g += 4u) {
                const uint bg = g + blk_q;
                if (bg < p.ff_blocks) {
                    const uint w_idx = (bg << 3) + lane_in_blk;
                    const uint x_off = (bg << 6) + (lane_in_blk << 3);
                    const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.d;
                    const uint4 wv0 = dw0[w_idx];
                    const uint4 wv1 = has_r1 ? dw1[w_idx] : wv0;
                    float d0 = 0.0f, d1 = 0.0f;
                    { const float4 xv0 = a4[x_off + 0u], xv1 = a4[x_off + 1u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.x); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.x); }
                    { const float4 xv0 = a4[x_off + 2u], xv1 = a4[x_off + 3u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.y); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.y); }
                    { const float4 xv0 = a4[x_off + 4u], xv1 = a4[x_off + 5u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.z); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.z); }
                    { const float4 xv0 = a4[x_off + 6u], xv1 = a4[x_off + 7u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.w); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.w); }
                    acc0 = fma(d0, down_s[s_off + r0], acc0);
                    if (has_r1) acc1 = fma(d1, down_s[s_off + r1], acc1);
                }
            }
            tot0 = fma(wt, acc0, tot0);
            tot1 = fma(wt, acc1, tot1);
        }
    }

    // Shared expert down (HINT8 — untouched!)
    {
        const uint lane_in_blk = simd_lane & 15u;
        const uint blk_half = simd_lane >> 4;
        device const float4* a4 = reinterpret_cast<device const float4*>(sh_act_rot);
        device const uint4* dw0 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r0 * (ulong)p.shared_ff);
        device const uint4* dw1 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r1 * (ulong)p.shared_ff);
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint g = 0u; g < p.sh_ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.sh_ff_blocks) {
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                const float4 xv0 = a4[x_off + 0u];
                const float4 xv1 = a4[x_off + 1u];
                const float4 xv2 = a4[x_off + 2u];
                const float4 xv3 = a4[x_off + 3u];
                const uint w_idx = (bg << 4) + lane_in_blk;
                const ulong s_off = (ulong)bg * (ulong)p.d;
                acc0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, dw0[w_idx]), sh_down_s[s_off + r0], acc0);
                if (has_r1) {
                    acc1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, dw1[w_idx]), sh_down_s[s_off + r1], acc1);
                }
            }
        }
        const float sg = sh_gate[0];
        tot0 = fma(sg, acc0, tot0);
        tot1 = fma(sg, acc1, tot1);
    }

    const float v0 = simd_reduce_sum_xor(tot0);
    const float v1 = has_r1 ? simd_reduce_sum_xor(tot1) : 0.0f;
    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv = hc_inject[c];
            hyper[(ulong)c * (ulong)p.d + (ulong)r0] += iv * v0;
            if (has_r1) hyper[(ulong)c * (ulong)p.d + (ulong)r1] += iv * v1;
        }
    }
}

// ============================================================================
// 5a. Small-M (M = 2..8) Deduplicated HINT4L MoE Speculative Verify Kernels
// ============================================================================

static inline uint fast_div_topk(uint sl, uint top_k) {
    return (top_k == 8u) ? (sl >> 3) : (sl / top_k);
}

// Ultra-lean Single-Slot (~80% of experts!) 2-row/SG HINT4L MoE gate + up + SiLU*up!
// Indirectly dispatched with exact `(ceil(moe_ff / 8), n_single, 1)` -> ZERO dead TGs, ONLY 4 FP32 accumulators,
// ~32 regs/thread for peak M5 Max occupancy!
kernel void qwen4_moe_gate_up_silu_single_h4l(
    device const float* x_rot        [[buffer(0)]], // [M, D] pre-rotated
    device const uint* unique_meta   [[buffer(1)]],
    device const uchar* gate_w       [[buffer(2)]], // [E, moe_ff, D / 2] packed NF4
    device const float* gate_s       [[buffer(3)]],
    device const uchar* up_w         [[buffer(4)]], // [E, moe_ff, D / 2] packed NF4
    device const float* up_s         [[buffer(5)]],
    device float* act_out            [[buffer(6)]], // [M * top_k, moe_ff]
    constant MoeExpertParams& p      [[buffer(7)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint u = tg_id.y;
    const uint n_single = unique_meta[139];
    if (u >= n_single) return;

    const uint r0 = tg_id.x * 8u + simd_id * 2u;
    if (r0 >= p.moe_ff) return;
    const bool has_r1 = (r0 + 1u < p.moe_ff);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint e = unique_meta[1u + u];
    const uint sl0 = unique_meta[74u + u];
    const uint m0 = fast_div_topk(sl0, p.top_k);

    const ulong packed_d = (ulong)(p.d >> 1);
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * packed_d;
    const ulong exp_s_base = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;
    device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * packed_d);
    device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * packed_d);
    device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * packed_d);
    device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * packed_d);
    device const float4* xm0 = reinterpret_cast<device const float4*>(x_rot + (ulong)m0 * (ulong)p.d);

    const uint lane_in_blk = simd_lane & 7u;
    const uint blk_q = simd_lane >> 3;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint g = 0u; g < p.d_blocks; g += 4u) {
        const uint bg = g + blk_q;
        if (bg < p.d_blocks) {
            const uint w_idx = (bg << 3) + lane_in_blk;
            const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.moe_ff;
            const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
            const float sg0 = gate_s[s_off + r0], su0 = up_s[s_off + r0];
            const uint4 wg1 = has_r1 ? gw1[w_idx] : wg0;
            const uint4 wu1 = has_r1 ? uw1[w_idx] : wu0;
            const float sg1 = has_r1 ? gate_s[s_off + r1] : 0.0f;
            const float su1 = has_r1 ? up_s[s_off + r1] : 0.0f;
            const uint x_off = (bg << 6) + (lane_in_blk << 3);

            float dg0 = 0.0f, du0 = 0.0f, dg1 = 0.0f, du1 = 0.0f;
            { const float4 xv0 = xm0[x_off + 0u], xv1 = xm0[x_off + 1u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.x); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.x); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.x); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.x); } }
            { const float4 xv0 = xm0[x_off + 2u], xv1 = xm0[x_off + 3u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.y); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.y); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.y); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.y); } }
            { const float4 xv0 = xm0[x_off + 4u], xv1 = xm0[x_off + 5u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.z); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.z); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.z); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.z); } }
            { const float4 xv0 = xm0[x_off + 6u], xv1 = xm0[x_off + 7u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.w); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.w); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.w); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.w); } }
            g0 = fma(dg0, sg0, g0); u0 = fma(du0, su0, u0);
            if (has_r1) { g1 = fma(dg1, sg1, g1); u1 = fma(du1, su1, u1); }
        }
    }

    const float fg0 = simd_reduce_sum_xor(g0), fu0 = simd_reduce_sum_xor(u0);
    const float fg1 = has_r1 ? simd_reduce_sum_xor(g1) : 0.0f;
    const float fu1 = has_r1 ? simd_reduce_sum_xor(u1) : 0.0f;
    if (simd_lane == 0u) {
        const ulong base = (ulong)sl0 * (ulong)p.moe_ff;
        act_out[base + r0] = fast_silu(fg0) * fu0;
        if (has_r1) act_out[base + r1] = fast_silu(fg1) * fu1;
    }
}

// Multi-Slot (~20% of experts!) 1-row/SG HINT4L MoE gate + up + SiLU*up (runs CONCURRENTLY with `single_h4l`!).
// Indirectly dispatched with exact `(ceil(moe_ff / 4), n_multi, 1)` -> ZERO dead TGs, <= 8 FP32 accumulators!
kernel void qwen4_moe_gate_up_silu_dedup_h4l(
    device const float* x_rot        [[buffer(0)]], // [M, D] pre-rotated
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const uchar* gate_w       [[buffer(3)]], // [E, moe_ff, D / 2] packed NF4
    device const float* gate_s       [[buffer(4)]],
    device const uchar* up_w         [[buffer(5)]], // [E, moe_ff, D / 2] packed NF4
    device const float* up_s         [[buffer(6)]],
    device float* act_out            [[buffer(7)]], // [M * top_k, moe_ff]
    constant MoeExpertParams& p      [[buffer(8)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint n_single = unique_meta[139];
    const uint u = n_single + tg_id.y;
    const uint n_uniq = unique_meta[0];
    if (u >= n_uniq) return;

    const uint row = tg_id.x * 4u + simd_id;
    if (row >= p.moe_ff) return;

    const uint e = unique_meta[1u + u];
    ulong rem = unique_masks[u];

    const ulong packed_d = (ulong)(p.d >> 1);
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * packed_d;
    const ulong exp_s_base = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;
    device const uint4* gw = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)row * packed_d);
    device const uint4* uw = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)row * packed_d);

    const uint lane_in_blk = simd_lane & 7u;
    const uint blk_q = simd_lane >> 3;

    // Process <= 4 active slots per pass -> max 8 FP32 accumulators (1 pass for 95% of multi-slot experts!)
    while (rem != 0ul) {
        const uint sl0 = (uint)ctz(rem); rem &= (rem - 1ul);
        const bool hs1 = (rem != 0ul); const uint sl1 = hs1 ? (uint)ctz(rem) : sl0; if (hs1) rem &= (rem - 1ul);
        const bool hs2 = (rem != 0ul); const uint sl2 = hs2 ? (uint)ctz(rem) : sl0; if (hs2) rem &= (rem - 1ul);
        const bool hs3 = (rem != 0ul); const uint sl3 = hs3 ? (uint)ctz(rem) : sl0; if (hs3) rem &= (rem - 1ul);

        const uint m0 = fast_div_topk(sl0, p.top_k);
        const uint m1 = fast_div_topk(sl1, p.top_k);
        const uint m2 = fast_div_topk(sl2, p.top_k);
        const uint m3 = fast_div_topk(sl3, p.top_k);

        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        float g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
        for (uint g = 0u; g < p.d_blocks; g += 4u) {
            const uint bg = g + blk_q;
            if (bg < p.d_blocks) {
                const uint w_idx = (bg << 3) + lane_in_blk;
                const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.moe_ff + (ulong)row;
                const uint4 wg = gw[w_idx];
                const uint4 wu = uw[w_idx];
                const float sg = gate_s[s_off];
                const float su = up_s[s_off];
                const uint x_off = (bg << 6) + (lane_in_blk << 3);

#define DEDUP_GU4_H4L(COND, MI, AG, AU) \
                if (COND) { \
                    device const float4* xm = reinterpret_cast<device const float4*>(x_rot + (ulong)(MI) * (ulong)p.d); \
                    float dg = 0.0f, du = 0.0f; \
                    { const float4 xv0 = xm[x_off + 0u], xv1 = xm[x_off + 1u]; dg += dot_f32x8_nf4_u32(xv0, xv1, wg.x); du += dot_f32x8_nf4_u32(xv0, xv1, wu.x); } \
                    { const float4 xv0 = xm[x_off + 2u], xv1 = xm[x_off + 3u]; dg += dot_f32x8_nf4_u32(xv0, xv1, wg.y); du += dot_f32x8_nf4_u32(xv0, xv1, wu.y); } \
                    { const float4 xv0 = xm[x_off + 4u], xv1 = xm[x_off + 5u]; dg += dot_f32x8_nf4_u32(xv0, xv1, wg.z); du += dot_f32x8_nf4_u32(xv0, xv1, wu.z); } \
                    { const float4 xv0 = xm[x_off + 6u], xv1 = xm[x_off + 7u]; dg += dot_f32x8_nf4_u32(xv0, xv1, wg.w); du += dot_f32x8_nf4_u32(xv0, xv1, wu.w); } \
                    AG = fma(dg, sg, AG); \
                    AU = fma(du, su, AU); \
                }
                DEDUP_GU4_H4L(true, m0, g0, u0);
                DEDUP_GU4_H4L(hs1,  m1, g1, u1);
                DEDUP_GU4_H4L(hs2,  m2, g2, u2);
                DEDUP_GU4_H4L(hs3,  m3, g3, u3);
#undef DEDUP_GU4_H4L
            }
        }
#define DEDUP_GU4_WR(COND, SL, AG, AU) \
        if (COND) { \
            const float fg = simd_reduce_sum_xor(AG); \
            const float fu = simd_reduce_sum_xor(AU); \
            if (simd_lane == 0u) act_out[(ulong)(SL) * (ulong)p.moe_ff + (ulong)row] = fast_silu(fg) * fu; \
        }
        DEDUP_GU4_WR(true, sl0, g0, u0);
        DEDUP_GU4_WR(hs1,  sl1, g1, u1);
        DEDUP_GU4_WR(hs2,  sl2, g2, u2);
        DEDUP_GU4_WR(hs3,  sl3, g3, u3);
#undef DEDUP_GU4_WR
    }
}

// Specialized M = 2 Deduplicated 2-row/SG HINT4L pre-rotated MoE gate + up + SiLU*up!
// Halves live accumulators (8 vs 16) and processes 2 rows/SG for peak MTP M=2 verify occupancy!
// Grid: (ceil(moe_ff / 8), 2 * top_k, 1), TG: (128, 1, 1).
kernel void qwen4_moe_gate_up_silu_dedup_m2_h4l(
    device const float* x_rot        [[buffer(0)]], // [2, D] pre-rotated
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const uchar* gate_w       [[buffer(3)]], // [E, moe_ff, D / 2] packed NF4
    device const float* gate_s       [[buffer(4)]],
    device const uchar* up_w         [[buffer(5)]], // [E, moe_ff, D / 2] packed NF4
    device const float* up_s         [[buffer(6)]],
    device float* act_out            [[buffer(7)]], // [2 * top_k, moe_ff]
    constant MoeExpertParams& p      [[buffer(8)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint u = tg_id.y;
    const uint n_uniq = unique_meta[0];
    if (u >= n_uniq) return;

    const uint r0 = tg_id.x * 8u + simd_id * 2u;
    if (r0 >= p.moe_ff) return;
    const bool has_r1 = (r0 + 1u < p.moe_ff);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint e = unique_meta[1u + u];
    ulong mask = unique_masks[u];
    const uint sl0 = (uint)ctz(mask); mask &= (mask - 1ul);
    const bool hs1 = (mask != 0ul);
    const uint sl1 = hs1 ? (uint)ctz(mask) : sl0;

    const uint m0 = sl0 / p.top_k;
    const uint m1 = sl1 / p.top_k;

    const ulong packed_d = (ulong)(p.d >> 1);
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * packed_d;
    const ulong exp_s_base = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;
    device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * packed_d);
    device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * packed_d);
    device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * packed_d);
    device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * packed_d);
    device const float4* xm0 = reinterpret_cast<device const float4*>(x_rot + (ulong)m0 * (ulong)p.d);
    device const float4* xm1 = reinterpret_cast<device const float4*>(x_rot + (ulong)m1 * (ulong)p.d);

    const uint lane_in_blk = simd_lane & 7u;
    const uint blk_q = simd_lane >> 3;

    float g0_0 = 0.0f, u0_0 = 0.0f, g1_0 = 0.0f, u1_0 = 0.0f;
    float g0_1 = 0.0f, u0_1 = 0.0f, g1_1 = 0.0f, u1_1 = 0.0f;

    for (uint g = 0u; g < p.d_blocks; g += 4u) {
        const uint bg = g + blk_q;
        if (bg < p.d_blocks) {
            const uint w_idx = (bg << 3) + lane_in_blk;
            const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.moe_ff;
            const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
            const float sg0 = gate_s[s_off + r0], su0 = up_s[s_off + r0];
            const uint4 wg1 = has_r1 ? gw1[w_idx] : wg0;
            const uint4 wu1 = has_r1 ? uw1[w_idx] : wu0;
            const float sg1 = has_r1 ? gate_s[s_off + r1] : 0.0f;
            const float su1 = has_r1 ? up_s[s_off + r1] : 0.0f;
            const uint x_off = (bg << 6) + (lane_in_blk << 3);

            {
                float dg0 = 0.0f, du0 = 0.0f, dg1 = 0.0f, du1 = 0.0f;
                { const float4 xv0 = xm0[x_off + 0u], xv1 = xm0[x_off + 1u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.x); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.x); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.x); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.x); } }
                { const float4 xv0 = xm0[x_off + 2u], xv1 = xm0[x_off + 3u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.y); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.y); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.y); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.y); } }
                { const float4 xv0 = xm0[x_off + 4u], xv1 = xm0[x_off + 5u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.z); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.z); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.z); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.z); } }
                { const float4 xv0 = xm0[x_off + 6u], xv1 = xm0[x_off + 7u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.w); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.w); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.w); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.w); } }
                g0_0 = fma(dg0, sg0, g0_0); u0_0 = fma(du0, su0, u0_0);
                if (has_r1) { g1_0 = fma(dg1, sg1, g1_0); u1_0 = fma(du1, su1, u1_0); }
            }
            if (hs1) {
                float dg0 = 0.0f, du0 = 0.0f, dg1 = 0.0f, du1 = 0.0f;
                { const float4 xv0 = xm1[x_off + 0u], xv1 = xm1[x_off + 1u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.x); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.x); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.x); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.x); } }
                { const float4 xv0 = xm1[x_off + 2u], xv1 = xm1[x_off + 3u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.y); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.y); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.y); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.y); } }
                { const float4 xv0 = xm1[x_off + 4u], xv1 = xm1[x_off + 5u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.z); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.z); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.z); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.z); } }
                { const float4 xv0 = xm1[x_off + 6u], xv1 = xm1[x_off + 7u]; dg0 += dot_f32x8_nf4_u32(xv0, xv1, wg0.w); du0 += dot_f32x8_nf4_u32(xv0, xv1, wu0.w); if (has_r1) { dg1 += dot_f32x8_nf4_u32(xv0, xv1, wg1.w); du1 += dot_f32x8_nf4_u32(xv0, xv1, wu1.w); } }
                g0_1 = fma(dg0, sg0, g0_1); u0_1 = fma(du0, su0, u0_1);
                if (has_r1) { g1_1 = fma(dg1, sg1, g1_1); u1_1 = fma(du1, su1, u1_1); }
            }
        }
    }

    {
        const float fg0 = simd_reduce_sum_xor(g0_0), fu0 = simd_reduce_sum_xor(u0_0);
        const float fg1 = has_r1 ? simd_reduce_sum_xor(g1_0) : 0.0f;
        const float fu1 = has_r1 ? simd_reduce_sum_xor(u1_0) : 0.0f;
        if (simd_lane == 0u) {
            const ulong base = (ulong)sl0 * (ulong)p.moe_ff;
            act_out[base + r0] = fast_silu(fg0) * fu0;
            if (has_r1) act_out[base + r1] = fast_silu(fg1) * fu1;
        }
    }
    if (hs1) {
        const float fg0 = simd_reduce_sum_xor(g0_1), fu0 = simd_reduce_sum_xor(u0_1);
        const float fg1 = has_r1 ? simd_reduce_sum_xor(g1_1) : 0.0f;
        const float fu1 = has_r1 ? simd_reduce_sum_xor(u1_1) : 0.0f;
        if (simd_lane == 0u) {
            const ulong base = (ulong)sl1 * (ulong)p.moe_ff;
            act_out[base + r0] = fast_silu(fg0) * fu0;
            if (has_r1) act_out[base + r1] = fast_silu(fg1) * fu1;
        }
    }
}

// Lean High-Occupancy 1-row/SG Small-M (M = 3..8) HINT4L MoE down + HINT8 shared down + HC inject!
// 512 TGs (2048 SGs), 0 B TG SRAM + flat 4-expert-MLP unroll across ALL single-slot AND popcount-sorted multi-slot
// experts + fast_div_topk + branchless predicated accumulation (ZERO `if/else` divergence, ZERO TG-SRAM RMW!)
// Grid: (ceil(D / 4), 1, 1), TG: (128, 1, 1).
kernel void qwen4_moe_down_inject_dedup_h4l(
    device const float* moe_act_rot  [[buffer(0)]], // [M * top_k, moe_ff] pre-rotated
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const float* topk_w       [[buffer(3)]], // [M * top_k]
    device const uchar* down_w       [[buffer(4)]], // [E, D, moe_ff / 2] packed NF4
    device const float* down_s       [[buffer(5)]], // [E, ff_blocks, D]
    device const float* sh_act_rot   [[buffer(6)]], // [M, shared_ff] pre-rotated
    device const float* sh_gate      [[buffer(7)]], // [M]
    device const char* sh_down_w     [[buffer(8)]], // [D, shared_ff] HINT8
    device const float* sh_down_s    [[buffer(9)]], // [sh_ff_blocks, D]
    device const float* hc_inject    [[buffer(10)]],// [M, hc_count]
    device float* hyper              [[buffer(11)]],// [M, hc_count, D] in-place
    constant MoeExpertParams& p      [[buffer(12)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id * 4u + simd_id;
    if (row >= p.d) return;

    const uint M = p.m;
    const uint hc_dim = p.hc_count * p.d;

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;

    // 1. Shared expert down (HINT8 — read ONCE across all M tokens!)
    {
        const uint lane_in_blk = simd_lane & 15u;
        const uint blk_half = simd_lane >> 4;
        device const uint4* dw = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)row * (ulong)p.shared_ff);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (uint g = 0u; g < p.sh_ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.sh_ff_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const uint4 wv = dw[w_idx];
                const float sc = sh_down_s[(ulong)bg * (ulong)p.d + (ulong)row];
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define SHD_H8_M8(COND, MI, ACC) \
                if (COND) { \
                    device const float4* am = reinterpret_cast<device const float4*>(sh_act_rot + (ulong)(MI) * (ulong)p.shared_ff); \
                    ACC = fma(dot_f32x16_u4(am[x_off], am[x_off + 1u], am[x_off + 2u], am[x_off + 3u], wv), sc, ACC); \
                }
                SHD_H8_M8(true,   0u, s0); SHD_H8_M8(M > 1u, 1u, s1); SHD_H8_M8(M > 2u, 2u, s2); SHD_H8_M8(M > 3u, 3u, s3);
                SHD_H8_M8(M > 4u, 4u, s4); SHD_H8_M8(M > 5u, 5u, s5); SHD_H8_M8(M > 6u, 6u, s6); SHD_H8_M8(M > 7u, 7u, s7);
#undef SHD_H8_M8
            }
        }
        t0 = sh_gate[0] * s0;
        if (M > 1u) t1 = sh_gate[1] * s1;
        if (M > 2u) t2 = sh_gate[2] * s2;
        if (M > 3u) t3 = sh_gate[3] * s3;
        if (M > 4u) t4 = sh_gate[4] * s4;
        if (M > 5u) t5 = sh_gate[5] * s5;
        if (M > 6u) t6 = sh_gate[6] * s6;
        if (M > 7u) t7 = sh_gate[7] * s7;
    }

    // 2. Deduplicated routed experts (HINT4L — flat 4-expert MLP unroll + branchless accumulation!)
    const uint n_uniq = unique_meta[0];
    const uint n_single = unique_meta[139];
    if (p.ff_blocks == 2u) {
        const uint exp_half = simd_lane >> 4;
        const uint local_lane = simd_lane & 15u;
        const uint blk = local_lane >> 3;
        const uint lane_in_blk = local_lane & 7u;
        const uint w_idx = local_lane;
        const uint x_off = (blk << 6) + (lane_in_blk << 3);
        const ulong exp_w_stride = (ulong)p.d * 256ul;
        const ulong exp_s_stride = 2ul * (ulong)p.d;
        const ulong s_blk_off = (ulong)blk * (ulong)p.d;

#define ACC_PRED(MI, VAL) \
        { \
            const float _v = (VAL); \
            t0 += ((MI) == 0u) ? _v : 0.0f; \
            t1 += ((MI) == 1u) ? _v : 0.0f; \
            t2 += ((MI) == 2u) ? _v : 0.0f; \
            t3 += ((MI) == 3u) ? _v : 0.0f; \
            if (M > 4u) { \
                t4 += ((MI) == 4u) ? _v : 0.0f; \
                t5 += ((MI) == 5u) ? _v : 0.0f; \
                t6 += ((MI) == 6u) ? _v : 0.0f; \
                t7 += ((MI) == 7u) ? _v : 0.0f; \
            } \
        }

        // 2a. Flat 4-expert MLP loop across ALL single-slot experts (~80% of all work, ZERO fragmentation!)
        uint u = 0u;
        while (u + 3u < n_single) {
            const uint uA = u + exp_half;
            const uint uB = u + 2u + exp_half;
            const uint eA = unique_meta[1u + uA];
            const uint eB = unique_meta[1u + uB];
            const uint slA = unique_meta[74u + uA];
            const uint slB = unique_meta[74u + uB];

            const uint4 wA = reinterpret_cast<device const uint4*>(down_w + (ulong)eA * exp_w_stride + (ulong)row * 256ul)[w_idx];
            const uint4 wB = reinterpret_cast<device const uint4*>(down_w + (ulong)eB * exp_w_stride + (ulong)row * 256ul)[w_idx];
            const float scA = down_s[(ulong)eA * exp_s_stride + s_blk_off + row];
            const float scB = down_s[(ulong)eB * exp_s_stride + s_blk_off + row];

            {
                const uint miA = fast_div_topk(slA, p.top_k);
                const float wt_sc = topk_w[slA] * scA;
                device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)slA * 512ul);
                ACC_PRED(miA, wt_sc * dot_f32x32_nf4_u4(am, x_off, wA));
            }
            {
                const uint miB = fast_div_topk(slB, p.top_k);
                const float wt_sc = topk_w[slB] * scB;
                device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)slB * 512ul);
                ACC_PRED(miB, wt_sc * dot_f32x32_nf4_u4(am, x_off, wB));
            }
            u += 4u;
        }
        while (u + 1u < n_single) {
            const uint my_u = u + exp_half;
            const uint e = unique_meta[1u + my_u];
            const uint sl = unique_meta[74u + my_u];
            const uint4 wv = reinterpret_cast<device const uint4*>(down_w + (ulong)e * exp_w_stride + (ulong)row * 256ul)[w_idx];
            const float sc = down_s[(ulong)e * exp_s_stride + s_blk_off + row];
            const uint mi = fast_div_topk(sl, p.top_k);
            const float wt_sc = topk_w[sl] * sc;
            device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl * 512ul);
            ACC_PRED(mi, wt_sc * dot_f32x32_nf4_u4(am, x_off, wv));
            u += 2u;
        }
        if (u < n_single && simd_lane < 16u) {
            const uint e = unique_meta[1u + u];
            const uint sl = unique_meta[74u + u];
            const uint4 wv = reinterpret_cast<device const uint4*>(down_w + (ulong)e * exp_w_stride + (ulong)row * 256ul)[w_idx];
            const float sc = down_s[(ulong)e * exp_s_stride + s_blk_off + row];
            const uint mi = fast_div_topk(sl, p.top_k);
            const float wt_sc = topk_w[sl] * sc;
            device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl * 512ul);
            ACC_PRED(mi, wt_sc * dot_f32x32_nf4_u4(am, x_off, wv));
        }

        // 2b. Popcount-sorted multi-slot experts (~20% of experts): 4-expert (2-pair) MLP + branchless accumulate!
        u = n_single;
        while (u + 3u < n_uniq) {
            const uint uA = u + exp_half;
            const uint uB = u + 2u + exp_half;
            const uint eA = unique_meta[1u + uA];
            const uint eB = unique_meta[1u + uB];
            const uint4 wA = reinterpret_cast<device const uint4*>(down_w + (ulong)eA * exp_w_stride + (ulong)row * 256ul)[w_idx];
            const uint4 wB = reinterpret_cast<device const uint4*>(down_w + (ulong)eB * exp_w_stride + (ulong)row * 256ul)[w_idx];
            const float scA = down_s[(ulong)eA * exp_s_stride + s_blk_off + row];
            const float scB = down_s[(ulong)eB * exp_s_stride + s_blk_off + row];

            ulong mA = unique_masks[uA];
            while (mA != 0ul) {
                const uint sl = (uint)ctz(mA); mA &= (mA - 1ul);
                const uint mi = fast_div_topk(sl, p.top_k);
                const float wt_sc = topk_w[sl] * scA;
                device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl * 512ul);
                ACC_PRED(mi, wt_sc * dot_f32x32_nf4_u4(am, x_off, wA));
            }
            ulong mB = unique_masks[uB];
            while (mB != 0ul) {
                const uint sl = (uint)ctz(mB); mB &= (mB - 1ul);
                const uint mi = fast_div_topk(sl, p.top_k);
                const float wt_sc = topk_w[sl] * scB;
                device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl * 512ul);
                ACC_PRED(mi, wt_sc * dot_f32x32_nf4_u4(am, x_off, wB));
            }
            u += 4u;
        }
        while (u + 1u < n_uniq) {
            const uint my_u = u + exp_half;
            const uint e = unique_meta[1u + my_u];
            const uint4 wv = reinterpret_cast<device const uint4*>(down_w + (ulong)e * exp_w_stride + (ulong)row * 256ul)[w_idx];
            const float sc = down_s[(ulong)e * exp_s_stride + s_blk_off + row];
            ulong msk = unique_masks[my_u];
            while (msk != 0ul) {
                const uint sl = (uint)ctz(msk); msk &= (msk - 1ul);
                const uint mi = fast_div_topk(sl, p.top_k);
                const float wt_sc = topk_w[sl] * sc;
                device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl * 512ul);
                ACC_PRED(mi, wt_sc * dot_f32x32_nf4_u4(am, x_off, wv));
            }
            u += 2u;
        }
        if (u < n_uniq && simd_lane < 16u) {
            const uint e = unique_meta[1u + u];
            const uint4 wv = reinterpret_cast<device const uint4*>(down_w + (ulong)e * exp_w_stride + (ulong)row * 256ul)[w_idx];
            const float sc = down_s[(ulong)e * exp_s_stride + s_blk_off + row];
            ulong msk = unique_masks[u];
            while (msk != 0ul) {
                const uint sl = (uint)ctz(msk); msk &= (msk - 1ul);
                const uint mi = fast_div_topk(sl, p.top_k);
                const float wt_sc = topk_w[sl] * sc;
                device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl * 512ul);
                ACC_PRED(mi, wt_sc * dot_f32x32_nf4_u4(am, x_off, wv));
            }
        }
#undef ACC_PRED
    } else {
        const uint lane_in_blk = simd_lane & 7u;
        const uint blk_q = simd_lane >> 3;
        const ulong packed_ff = (ulong)(p.moe_ff >> 1);
        for (uint u = 0u; u < n_uniq; ++u) {
            const uint e = unique_meta[1u + u];
            const ulong exp_w_base = (ulong)e * (ulong)p.d * packed_ff;
            const ulong exp_s_base = (ulong)e * (ulong)p.ff_blocks * (ulong)p.d;
            device const uint4* dw = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)row * packed_ff);
            for (uint g = 0u; g < p.ff_blocks; g += 4u) {
                const uint bg = g + blk_q;
                if (bg < p.ff_blocks) {
                    const uint w_idx = (bg << 3) + lane_in_blk;
                    const uint x_off = (bg << 6) + (lane_in_blk << 3);
                    const uint4 wv = dw[w_idx];
                    const float sc = down_s[exp_s_base + (ulong)bg * (ulong)p.d + (ulong)row];
                    ulong msk = unique_masks[u];
                    while (msk != 0ul) {
                        const uint sl = (uint)ctz(msk); msk &= (msk - 1ul);
                        const uint mi = fast_div_topk(sl, p.top_k);
                        const float wt_sc = topk_w[sl] * sc;
                        device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl * (ulong)p.moe_ff);
                        const float v = wt_sc * dot_f32x32_nf4_u4(am, x_off, wv);
                        t0 += (mi == 0u) ? v : 0.0f;
                        t1 += (mi == 1u) ? v : 0.0f;
                        t2 += (mi == 2u) ? v : 0.0f;
                        t3 += (mi == 3u) ? v : 0.0f;
                        if (M > 4u) {
                            t4 += (mi == 4u) ? v : 0.0f;
                            t5 += (mi == 5u) ? v : 0.0f;
                            t6 += (mi == 6u) ? v : 0.0f;
                            t7 += (mi == 7u) ? v : 0.0f;
                        }
                    }
                }
            }
        }
    }

    const float v0 = simd_reduce_sum_xor(t0);
    const float v1 = (M > 1u) ? simd_reduce_sum_xor(t1) : 0.0f;
    const float v2 = (M > 2u) ? simd_reduce_sum_xor(t2) : 0.0f;
    const float v3 = (M > 3u) ? simd_reduce_sum_xor(t3) : 0.0f;
    const float v4 = (M > 4u) ? simd_reduce_sum_xor(t4) : 0.0f;
    const float v5 = (M > 5u) ? simd_reduce_sum_xor(t5) : 0.0f;
    const float v6 = (M > 6u) ? simd_reduce_sum_xor(t6) : 0.0f;
    const float v7 = (M > 7u) ? simd_reduce_sum_xor(t7) : 0.0f;

    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            hyper[(ulong)c * (ulong)p.d + (ulong)row] += hc_inject[c] * v0;
            if (M > 1u) hyper[(ulong)(1u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[1u * p.hc_count + c] * v1;
            if (M > 2u) hyper[(ulong)(2u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[2u * p.hc_count + c] * v2;
            if (M > 3u) hyper[(ulong)(3u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[3u * p.hc_count + c] * v3;
            if (M > 4u) hyper[(ulong)(4u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[4u * p.hc_count + c] * v4;
            if (M > 5u) hyper[(ulong)(5u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[5u * p.hc_count + c] * v5;
            if (M > 6u) hyper[(ulong)(6u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[6u * p.hc_count + c] * v6;
            if (M > 7u) hyper[(ulong)(7u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)row] += hc_inject[7u * p.hc_count + c] * v7;
        }
    }
}

// Specialized M = 2 Deduplicated 2-row/SG HINT4L pre-rotated MoE down + HINT8 shared down + HC inject!
// Preserves Phase 1's 2-expert-unrolled MLP (4 experts/iter across 2 half-warps when `ff_blocks == 2`!).
// Grid: (ceil(D / 8), 1, 1), TG: (128, 1, 1).
kernel void qwen4_moe_down_inject_dedup_m2_h4l(
    device const float* moe_act_rot  [[buffer(0)]], // [2 * top_k, moe_ff] pre-rotated
    device const uint* unique_meta   [[buffer(1)]],
    device const ulong* unique_masks [[buffer(2)]],
    device const float* topk_w       [[buffer(3)]], // [2 * top_k]
    device const uchar* down_w       [[buffer(4)]], // [E, D, moe_ff / 2] packed NF4
    device const float* down_s       [[buffer(5)]], // [E, ff_blocks, D]
    device const float* sh_act_rot   [[buffer(6)]], // [2, shared_ff] pre-rotated
    device const float* sh_gate      [[buffer(7)]], // [2]
    device const char* sh_down_w     [[buffer(8)]], // [D, shared_ff] HINT8
    device const float* sh_down_s    [[buffer(9)]], // [sh_ff_blocks, D]
    device const float* hc_inject    [[buffer(10)]],// [2, hc_count]
    device float* hyper              [[buffer(11)]],// [2, hc_count, D] in-place
    constant MoeExpertParams& p      [[buffer(12)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.d) return;
    const bool has_r1 = (r0 + 1u < p.d);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint hc_dim = p.hc_count * p.d;
    float t0_0 = 0.0f, t0_1 = 0.0f;
    float t1_0 = 0.0f, t1_1 = 0.0f;

    // 1. Shared expert down (HINT8 — read ONCE across both tokens!)
    {
        const uint lane_in_blk = simd_lane & 15u;
        const uint blk_half = simd_lane >> 4;
        device const uint4* dw0 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r0 * (ulong)p.shared_ff);
        device const uint4* dw1 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r1 * (ulong)p.shared_ff);
        device const float4* am0 = reinterpret_cast<device const float4*>(sh_act_rot);
        device const float4* am1 = reinterpret_cast<device const float4*>(sh_act_rot + (ulong)p.shared_ff);
        float s0_0 = 0.0f, s0_1 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f;
        for (uint g = 0u; g < p.sh_ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.sh_ff_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const ulong s_off = (ulong)bg * (ulong)p.d;
                const uint4 wv0 = dw0[w_idx];
                const float sc0 = sh_down_s[s_off + r0];
                const uint4 wv1 = has_r1 ? dw1[w_idx] : wv0;
                const float sc1 = has_r1 ? sh_down_s[s_off + r1] : 0.0f;
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                {
                    const float4 xv0 = am0[x_off], xv1 = am0[x_off + 1u], xv2 = am0[x_off + 2u], xv3 = am0[x_off + 3u];
                    s0_0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), sc0, s0_0);
                    if (has_r1) s1_0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), sc1, s1_0);
                }
                {
                    const float4 xv0 = am1[x_off], xv1 = am1[x_off + 1u], xv2 = am1[x_off + 2u], xv3 = am1[x_off + 3u];
                    s0_1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), sc0, s0_1);
                    if (has_r1) s1_1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), sc1, s1_1);
                }
            }
        }
        const float sg0 = sh_gate[0], sg1 = sh_gate[1];
        t0_0 = sg0 * s0_0; t1_0 = sg0 * s1_0;
        t0_1 = sg1 * s0_1; t1_1 = sg1 * s1_1;
    }

    // 2. Deduplicated routed experts (HINT4L — at most 2 slots per unique expert for M = 2!)
    const uint n_uniq = unique_meta[0];
    if (p.ff_blocks == 2u) {
        const uint exp_half = simd_lane >> 4;
        const uint local_lane = simd_lane & 15u;
        const uint blk = local_lane >> 3;
        const uint lane_in_blk = local_lane & 7u;
        const uint w_idx = local_lane;
        const uint x_off = (blk << 6) + (lane_in_blk << 3);
        const ulong exp_w_stride = (ulong)p.d * 256ul;
        const ulong exp_s_stride = 2ul * (ulong)p.d;
        const ulong s_blk_off = (ulong)blk * (ulong)p.d;

        uint u = 0u;
        while (u + 3u < n_uniq) {
            const uint uA = u + exp_half;
            const uint uB = u + 2u + exp_half;
            const uint eA = unique_meta[1u + uA];
            const uint eB = unique_meta[1u + uB];
            const ulong ewA = (ulong)eA * exp_w_stride;
            const ulong ewB = (ulong)eB * exp_w_stride;
            const ulong esA = (ulong)eA * exp_s_stride + s_blk_off;
            const ulong esB = (ulong)eB * exp_s_stride + s_blk_off;

            // Issue 2 expert-pairs' (4 experts total!) DRAM weight loads concurrently for 2x MLP!
            const uint4 wA_r0 = reinterpret_cast<device const uint4*>(down_w + ewA + (ulong)r0 * 256ul)[w_idx];
            const uint4 wB_r0 = reinterpret_cast<device const uint4*>(down_w + ewB + (ulong)r0 * 256ul)[w_idx];
            const float scA_r0 = down_s[esA + r0];
            const float scB_r0 = down_s[esB + r0];
            const uint4 wA_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ewA + (ulong)r1 * 256ul)[w_idx] : wA_r0;
            const uint4 wB_r1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ewB + (ulong)r1 * 256ul)[w_idx] : wB_r0;
            const float scA_r1 = has_r1 ? down_s[esA + r1] : 0.0f;
            const float scB_r1 = has_r1 ? down_s[esB + r1] : 0.0f;

            {
                ulong mA = unique_masks[uA];
                const uint sl0 = (uint)ctz(mA); mA &= (mA - 1ul);
                const bool hs1 = (mA != 0ul);
                const uint sl1 = hs1 ? (uint)ctz(mA) : sl0;
                const float wt0 = topk_w[sl0];
                device const float4* am0 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl0 * 512ul);
                float d0 = 0.0f, d1 = 0.0f;
                { const float4 xv0 = am0[x_off + 0u], xv1 = am0[x_off + 1u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wA_r0.x); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wA_r1.x); }
                { const float4 xv0 = am0[x_off + 2u], xv1 = am0[x_off + 3u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wA_r0.y); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wA_r1.y); }
                { const float4 xv0 = am0[x_off + 4u], xv1 = am0[x_off + 5u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wA_r0.z); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wA_r1.z); }
                { const float4 xv0 = am0[x_off + 6u], xv1 = am0[x_off + 7u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wA_r0.w); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wA_r1.w); }
                const float v0 = (wt0 * scA_r0) * d0;
                const float v1 = has_r1 ? ((wt0 * scA_r1) * d1) : 0.0f;
                if (sl0 < p.top_k) { t0_0 += v0; t1_0 += v1; } else { t0_1 += v0; t1_1 += v1; }
                if (hs1) {
                    const float wt1 = topk_w[sl1];
                    device const float4* am1 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl1 * 512ul);
                    float e0 = 0.0f, e1 = 0.0f;
                    { const float4 xv0 = am1[x_off + 0u], xv1 = am1[x_off + 1u]; e0 += dot_f32x8_nf4_u32(xv0, xv1, wA_r0.x); if (has_r1) e1 += dot_f32x8_nf4_u32(xv0, xv1, wA_r1.x); }
                    { const float4 xv0 = am1[x_off + 2u], xv1 = am1[x_off + 3u]; e0 += dot_f32x8_nf4_u32(xv0, xv1, wA_r0.y); if (has_r1) e1 += dot_f32x8_nf4_u32(xv0, xv1, wA_r1.y); }
                    { const float4 xv0 = am1[x_off + 4u], xv1 = am1[x_off + 5u]; e0 += dot_f32x8_nf4_u32(xv0, xv1, wA_r0.z); if (has_r1) e1 += dot_f32x8_nf4_u32(xv0, xv1, wA_r1.z); }
                    { const float4 xv0 = am1[x_off + 6u], xv1 = am1[x_off + 7u]; e0 += dot_f32x8_nf4_u32(xv0, xv1, wA_r0.w); if (has_r1) e1 += dot_f32x8_nf4_u32(xv0, xv1, wA_r1.w); }
                    t0_1 = fma(wt1 * scA_r0, e0, t0_1);
                    if (has_r1) t1_1 = fma(wt1 * scA_r1, e1, t1_1);
                }
            }
            {
                ulong mB = unique_masks[uB];
                const uint sl0 = (uint)ctz(mB); mB &= (mB - 1ul);
                const bool hs1 = (mB != 0ul);
                const uint sl1 = hs1 ? (uint)ctz(mB) : sl0;
                const float wt0 = topk_w[sl0];
                device const float4* am0 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl0 * 512ul);
                float d0 = 0.0f, d1 = 0.0f;
                { const float4 xv0 = am0[x_off + 0u], xv1 = am0[x_off + 1u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wB_r0.x); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wB_r1.x); }
                { const float4 xv0 = am0[x_off + 2u], xv1 = am0[x_off + 3u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wB_r0.y); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wB_r1.y); }
                { const float4 xv0 = am0[x_off + 4u], xv1 = am0[x_off + 5u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wB_r0.z); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wB_r1.z); }
                { const float4 xv0 = am0[x_off + 6u], xv1 = am0[x_off + 7u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wB_r0.w); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wB_r1.w); }
                const float v0 = (wt0 * scB_r0) * d0;
                const float v1 = has_r1 ? ((wt0 * scB_r1) * d1) : 0.0f;
                if (sl0 < p.top_k) { t0_0 += v0; t1_0 += v1; } else { t0_1 += v0; t1_1 += v1; }
                if (hs1) {
                    const float wt1 = topk_w[sl1];
                    device const float4* am1 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl1 * 512ul);
                    float e0 = 0.0f, e1 = 0.0f;
                    { const float4 xv0 = am1[x_off + 0u], xv1 = am1[x_off + 1u]; e0 += dot_f32x8_nf4_u32(xv0, xv1, wB_r0.x); if (has_r1) e1 += dot_f32x8_nf4_u32(xv0, xv1, wB_r1.x); }
                    { const float4 xv0 = am1[x_off + 2u], xv1 = am1[x_off + 3u]; e0 += dot_f32x8_nf4_u32(xv0, xv1, wB_r0.y); if (has_r1) e1 += dot_f32x8_nf4_u32(xv0, xv1, wB_r1.y); }
                    { const float4 xv0 = am1[x_off + 4u], xv1 = am1[x_off + 5u]; e0 += dot_f32x8_nf4_u32(xv0, xv1, wB_r0.z); if (has_r1) e1 += dot_f32x8_nf4_u32(xv0, xv1, wB_r1.z); }
                    { const float4 xv0 = am1[x_off + 6u], xv1 = am1[x_off + 7u]; e0 += dot_f32x8_nf4_u32(xv0, xv1, wB_r0.w); if (has_r1) e1 += dot_f32x8_nf4_u32(xv0, xv1, wB_r1.w); }
                    t0_1 = fma(wt1 * scB_r0, e0, t0_1);
                    if (has_r1) t1_1 = fma(wt1 * scB_r1, e1, t1_1);
                }
            }
            u += 4u;
        }
        while (u + 1u < n_uniq) {
            const uint my_u = u + exp_half;
            const uint e = unique_meta[1u + my_u];
            ulong mask = unique_masks[my_u];
            const uint sl0 = (uint)ctz(mask); mask &= (mask - 1ul);
            const bool hs1 = (mask != 0ul);
            const uint sl1 = hs1 ? (uint)ctz(mask) : sl0;
            const ulong ew = (ulong)e * exp_w_stride;
            const ulong es = (ulong)e * exp_s_stride + s_blk_off;
            const uint4 wv0 = reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r0 * 256ul)[w_idx];
            const float sc0 = down_s[es + r0];
            const uint4 wv1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r1 * 256ul)[w_idx] : wv0;
            const float sc1 = has_r1 ? down_s[es + r1] : 0.0f;
            const float wt0 = topk_w[sl0];
            device const float4* am0 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl0 * 512ul);
            float d0 = 0.0f, d1 = 0.0f;
            { const float4 xv0 = am0[x_off + 0u], xv1 = am0[x_off + 1u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.x); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.x); }
            { const float4 xv0 = am0[x_off + 2u], xv1 = am0[x_off + 3u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.y); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.y); }
            { const float4 xv0 = am0[x_off + 4u], xv1 = am0[x_off + 5u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.z); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.z); }
            { const float4 xv0 = am0[x_off + 6u], xv1 = am0[x_off + 7u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.w); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.w); }
            const float v0 = (wt0 * sc0) * d0;
            const float v1 = has_r1 ? ((wt0 * sc1) * d1) : 0.0f;
            if (sl0 < p.top_k) { t0_0 += v0; t1_0 += v1; } else { t0_1 += v0; t1_1 += v1; }
            if (hs1) {
                const float wt1 = topk_w[sl1];
                device const float4* am1 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl1 * 512ul);
                float e0 = 0.0f, e1 = 0.0f;
                { const float4 xv0 = am1[x_off + 0u], xv1 = am1[x_off + 1u]; e0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.x); if (has_r1) e1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.x); }
                { const float4 xv0 = am1[x_off + 2u], xv1 = am1[x_off + 3u]; e0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.y); if (has_r1) e1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.y); }
                { const float4 xv0 = am1[x_off + 4u], xv1 = am1[x_off + 5u]; e0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.z); if (has_r1) e1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.z); }
                { const float4 xv0 = am1[x_off + 6u], xv1 = am1[x_off + 7u]; e0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.w); if (has_r1) e1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.w); }
                t0_1 = fma(wt1 * sc0, e0, t0_1);
                if (has_r1) t1_1 = fma(wt1 * sc1, e1, t1_1);
            }
            u += 2u;
        }
        if (u < n_uniq && simd_lane < 16u) {
            const uint e = unique_meta[1u + u];
            ulong mask = unique_masks[u];
            const uint sl0 = (uint)ctz(mask); mask &= (mask - 1ul);
            const bool hs1 = (mask != 0ul);
            const uint sl1 = hs1 ? (uint)ctz(mask) : sl0;
            const ulong ew = (ulong)e * exp_w_stride;
            const ulong es = (ulong)e * exp_s_stride + s_blk_off;
            const uint4 wv0 = reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r0 * 256ul)[w_idx];
            const float sc0 = down_s[es + r0];
            const uint4 wv1 = has_r1 ? reinterpret_cast<device const uint4*>(down_w + ew + (ulong)r1 * 256ul)[w_idx] : wv0;
            const float sc1 = has_r1 ? down_s[es + r1] : 0.0f;
            const float wt0 = topk_w[sl0];
            device const float4* am0 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl0 * 512ul);
            float d0 = 0.0f, d1 = 0.0f;
            { const float4 xv0 = am0[x_off + 0u], xv1 = am0[x_off + 1u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.x); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.x); }
            { const float4 xv0 = am0[x_off + 2u], xv1 = am0[x_off + 3u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.y); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.y); }
            { const float4 xv0 = am0[x_off + 4u], xv1 = am0[x_off + 5u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.z); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.z); }
            { const float4 xv0 = am0[x_off + 6u], xv1 = am0[x_off + 7u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.w); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.w); }
            const float v0 = (wt0 * sc0) * d0;
            const float v1 = has_r1 ? ((wt0 * sc1) * d1) : 0.0f;
            if (sl0 < p.top_k) { t0_0 += v0; t1_0 += v1; } else { t0_1 += v0; t1_1 += v1; }
            if (hs1) {
                const float wt1 = topk_w[sl1];
                device const float4* am1 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl1 * 512ul);
                float e0 = 0.0f, e1 = 0.0f;
                { const float4 xv0 = am1[x_off + 0u], xv1 = am1[x_off + 1u]; e0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.x); if (has_r1) e1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.x); }
                { const float4 xv0 = am1[x_off + 2u], xv1 = am1[x_off + 3u]; e0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.y); if (has_r1) e1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.y); }
                { const float4 xv0 = am1[x_off + 4u], xv1 = am1[x_off + 5u]; e0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.z); if (has_r1) e1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.z); }
                { const float4 xv0 = am1[x_off + 6u], xv1 = am1[x_off + 7u]; e0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.w); if (has_r1) e1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.w); }
                t0_1 = fma(wt1 * sc0, e0, t0_1);
                if (has_r1) t1_1 = fma(wt1 * sc1, e1, t1_1);
            }
        }
    } else {
        const uint lane_in_blk = simd_lane & 7u;
        const uint blk_q = simd_lane >> 3;
        const ulong packed_ff = (ulong)(p.moe_ff >> 1);
        for (uint u = 0u; u < n_uniq; ++u) {
            const uint e = unique_meta[1u + u];
            ulong mask = unique_masks[u];
            const uint sl0 = (uint)ctz(mask); mask &= (mask - 1ul);
            const bool hs1 = (mask != 0ul);
            const uint sl1 = hs1 ? (uint)ctz(mask) : sl0;

            const ulong exp_w_base = (ulong)e * (ulong)p.d * packed_ff;
            const ulong exp_s_base = (ulong)e * (ulong)p.ff_blocks * (ulong)p.d;
            device const uint4* dw0 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r0 * packed_ff);
            device const uint4* dw1 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r1 * packed_ff);
            device const float4* am0 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl0 * (ulong)p.moe_ff);
            device const float4* am1 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)sl1 * (ulong)p.moe_ff);

            float a0_0 = 0.0f, a1_0 = 0.0f;
            float a0_1 = 0.0f, a1_1 = 0.0f;
            for (uint g = 0u; g < p.ff_blocks; g += 4u) {
                const uint bg = g + blk_q;
                if (bg < p.ff_blocks) {
                    const uint w_idx = (bg << 3) + lane_in_blk;
                    const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.d;
                    const uint4 wv0 = dw0[w_idx];
                    const float sc0 = down_s[s_off + r0];
                    const uint4 wv1 = has_r1 ? dw1[w_idx] : wv0;
                    const float sc1 = has_r1 ? down_s[s_off + r1] : 0.0f;
                    const uint x_off = (bg << 6) + (lane_in_blk << 3);
                    {
                        float d0 = 0.0f, d1 = 0.0f;
                        { const float4 xv0 = am0[x_off + 0u], xv1 = am0[x_off + 1u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.x); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.x); }
                        { const float4 xv0 = am0[x_off + 2u], xv1 = am0[x_off + 3u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.y); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.y); }
                        { const float4 xv0 = am0[x_off + 4u], xv1 = am0[x_off + 5u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.z); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.z); }
                        { const float4 xv0 = am0[x_off + 6u], xv1 = am0[x_off + 7u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.w); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.w); }
                        a0_0 = fma(d0, sc0, a0_0);
                        if (has_r1) a1_0 = fma(d1, sc1, a1_0);
                    }
                    if (hs1) {
                        float d0 = 0.0f, d1 = 0.0f;
                        { const float4 xv0 = am1[x_off + 0u], xv1 = am1[x_off + 1u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.x); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.x); }
                        { const float4 xv0 = am1[x_off + 2u], xv1 = am1[x_off + 3u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.y); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.y); }
                        { const float4 xv0 = am1[x_off + 4u], xv1 = am1[x_off + 5u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.z); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.z); }
                        { const float4 xv0 = am1[x_off + 6u], xv1 = am1[x_off + 7u]; d0 += dot_f32x8_nf4_u32(xv0, xv1, wv0.w); if (has_r1) d1 += dot_f32x8_nf4_u32(xv0, xv1, wv1.w); }
                        a0_1 = fma(d0, sc0, a0_1);
                        if (has_r1) a1_1 = fma(d1, sc1, a1_1);
                    }
                }
            }

            const float wt0 = topk_w[sl0];
            if (sl0 < p.top_k) {
                t0_0 = fma(wt0, a0_0, t0_0);
                t1_0 = fma(wt0, a1_0, t1_0);
            } else {
                t0_1 = fma(wt0, a0_0, t0_1);
                t1_1 = fma(wt0, a1_0, t1_1);
            }
            if (hs1) {
                const float wt1 = topk_w[sl1];
                t0_1 = fma(wt1, a0_1, t0_1);
                t1_1 = fma(wt1, a1_1, t1_1);
            }
        }
    }

    const float v0_0 = simd_reduce_sum_xor(t0_0), v1_0 = has_r1 ? simd_reduce_sum_xor(t1_0) : 0.0f;
    const float v0_1 = simd_reduce_sum_xor(t0_1), v1_1 = has_r1 ? simd_reduce_sum_xor(t1_1) : 0.0f;

    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv0 = hc_inject[c];
            const float iv1 = hc_inject[p.hc_count + c];
            hyper[(ulong)c * (ulong)p.d + (ulong)r0] += iv0 * v0_0;
            hyper[(ulong)hc_dim + (ulong)c * (ulong)p.d + (ulong)r0] += iv1 * v0_1;
            if (has_r1) {
                hyper[(ulong)c * (ulong)p.d + (ulong)r1] += iv0 * v1_0;
                hyper[(ulong)hc_dim + (ulong)c * (ulong)p.d + (ulong)r1] += iv1 * v1_1;
            }
        }
    }
}

// ============================================================================
// 5b. Batched Prefill Grouped MoE — Native W4A8 INT8 NAX (HINT4L Unpack -> TG i8!)
// ============================================================================

kernel void qwen4_moe_bucket_sort(
    device const uint* topk_idx  [[buffer(0)]],
    device uint* exp_offsets     [[buffer(1)]],
    device uint* sorted_slots    [[buffer(2)]],
    device uint* slot_to_sorted  [[buffer(3)]],
    device uint2* worklist       [[buffer(4)]], // flattened (expert_id, tile_start) 32-tok tiles
    constant MoeRouterParams& p  [[buffer(5)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]])
{
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
    threadgroup uint tile_starts[512];
    const uint total = p.m * p.top_k;

    for (uint e = tid; e < p.num_experts; e += tg_size) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += tg_size) {
        atomic_fetch_add_explicit(&counts[topk_idx[i]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint running = 0u;
        uint running_tiles = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            exp_offsets[e] = running;
            atomic_store_explicit(&cursors[e], running, memory_order_relaxed);
            tile_starts[e] = running_tiles;
            running += c;
            running_tiles += (c + 31u) >> 5;
        }
        exp_offsets[p.num_experts] = running;
        exp_offsets[p.num_experts + 1u] = running_tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Build flattened (expert_id, tile_start) worklist in parallel across experts!
    for (uint e = tid; e < p.num_experts; e += tg_size) {
        const uint start = exp_offsets[e];
        const uint end = exp_offsets[e + 1u];
        uint t_out = tile_starts[e];
        for (uint pos = start; pos < end; pos += 32u) {
            worklist[t_out++] = uint2(e, pos);
        }
    }

    for (uint i = tid; i < total; i += tg_size) {
        const uint e = topk_idx[i];
        const uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_slots[dst] = i;
        slot_to_sorted[i] = dst;
    }
}

// Gathers `x_i8 [M, D]` and `x_scales [d_blocks, M]` into contiguous expert-sorted
// `sorted_x_i8 [M * top_k + 32, D]` and `sorted_x_scales [d_blocks, M * top_k]`.
// Grid: (ceil(D / 16), M * top_k, 1), TG: (128, 1, 1) (each thread copies uint4 = 16 bytes!).
kernel void qwen4_moe_gather_x_i8(
    device const int8_t* x_i8       [[buffer(0)]],
    device const float* x_scales    [[buffer(1)]],
    device const uint* sorted_slots [[buffer(2)]],
    device int8_t* sorted_x_i8      [[buffer(3)]],
    device float* sorted_x_scales   [[buffer(4)]],
    constant MoeExpertParams& p     [[buffer(5)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    const uint total_pairs = p.m * p.top_k;
    const uint s_pos = gid.y;
    const uint col16 = gid.x;
    const uint d16 = p.d >> 4;
    if (s_pos >= total_pairs || col16 >= d16) return;

    const uint tok = sorted_slots[s_pos] / p.top_k;
    device const uint4* src = reinterpret_cast<device const uint4*>(x_i8 + (ulong)tok * (ulong)p.d);
    device uint4* dst = reinterpret_cast<device uint4*>(sorted_x_i8 + (ulong)s_pos * (ulong)p.d);
    dst[col16] = src[col16];

    if (col16 < p.d_blocks) {
        sorted_x_scales[(ulong)col16 * (ulong)total_pairs + (ulong)s_pos] = x_scales[(ulong)col16 * (ulong)p.m + (ulong)tok];
    }
}

#if QWEN4_HAS_MPP_NAX
// Unpacks a 32x128 (`SG_N x SUB_K`) NF4 tile for one SIMDgroup into its private `b_tile[32][128]` slice.
// 32 lanes = 8 rows x 4 `uint4` chunks (64 consecutive packed bytes/row -> 128 unpacked int8s/row).
static inline void unpack_sg_nf4_32x128(
    device const uchar* w_packed,
    ulong exp_w_off,
    uint block_n,
    uint n_limit,
    uint packed_k,
    uint k_start,
    uint simd_lane,
    threadgroup int8_t (&b_tile)[32][128])
{
    const uint r_local = simd_lane >> 2;
    const uint c_chunk = simd_lane & 3u;
    const ulong k_byte = (ulong)(k_start >> 1) + (ulong)(c_chunk * 16u);
    #pragma clang loop unroll(full)
    for (uint r_base = 0u; r_base < 32u; r_base += 8u) {
        const uint r = r_base + r_local;
        const uint gr = block_n + r;
        const uint4 w4 = (gr < n_limit)
            ? *reinterpret_cast<device const uint4*>(w_packed + exp_w_off + (ulong)gr * (ulong)packed_k + k_byte)
            : uint4(0u);
        unpack_nf4_u4_to_tg_i8(w4, &b_tile[r][c_chunk * 32u]);
    }
}

// Native `int8_t x int8_t -> int32_t` W4A8 NAX Grouped MoE Gate + Up + SiLU*Up!
// Unpacks HINT4L nibbles via `constant int8_t HINT4L_NF4_I8[16]` into per-SG `threadgroup int8_t b_tile[4][32][128]`
// (16 KiB total, ZERO TG barriers — only `simdgroup_barrier`), reusing a SINGLE `cT` across gate then up!
// Grid: (ceil(moe_ff / 128), max_tiles, 1), TG: (128, 1, 1).
kernel void qwen4_moe_grouped_gate_up_silu_w4a8_nax(
    device const int8_t* sorted_x_i8    [[buffer(0)]], // [M * top_k + 32, D]
    device const float* sorted_x_scales [[buffer(1)]], // [d_blocks, M * top_k]
    device const uint* exp_offsets      [[buffer(2)]], // [E + 2] (exp_offsets[E+1] = num_tiles)
    device const uint2* worklist        [[buffer(3)]], // [num_tiles] (e, pos)
    device const uchar* gate_w          [[buffer(4)]], // [E, moe_ff, D / 2] packed NF4
    device const float* gate_s          [[buffer(5)]], // [E, d_blocks, moe_ff]
    device const uchar* up_w            [[buffer(6)]], // [E, moe_ff, D / 2] packed NF4
    device const float* up_s            [[buffer(7)]], // [E, d_blocks, moe_ff]
    device float* sorted_act            [[buffer(8)]], // [M * top_k, moe_ff]
    constant MoeExpertParams& p         [[buffer(9)]],
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]])
{
    constexpr int SG_M = 32;
    constexpr int SG_N = 32;
    constexpr int SUB_K = 128;
    constexpr uint16_t MAX_COOP_CAP = 32u;

    const uint tile_idx = tg_id.y;
    if (tile_idx >= exp_offsets[p.num_experts + 1u]) return;
    const uint block_n = tg_id.x * 128u + simd_id * 32u;
    if (block_n >= p.moe_ff) return;

    threadgroup int8_t b_tile[4][32][128];

    const uint2 item = worklist[tile_idx];
    const uint e = item.x;
    const uint pos = item.y;
    const uint end = exp_offsets[e + 1u];
    const uint cnt = min(32u, end - pos);

    const uint total_pairs = p.m * p.top_k;
    const int K = (int)p.d;
    const uint packed_k = p.d >> 1;
    const ulong exp_w_off = (ulong)e * (ulong)p.moe_ff * (ulong)packed_k;
    const ulong exp_s_off = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, SUB_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, SUB_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
    mpp::tensor_ops::matmul2d<desc_acc, execution_simdgroup> op_acc;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(sorted_x_i8), dextents<int32_t, 2>(K, (int)(total_pairs + 32u)));
    auto tB = tensor<threadgroup int8_t, extents<int32_t, SUB_K, SG_N>, tensor_inline>(
        &b_tile[simd_id][0][0], extents<int32_t, SUB_K, SG_N>());

    auto sA0 = tA.template slice<SUB_K, SG_M>(0, 0);
    auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB), int32_t>();
    const uint16_t cap = min(cT.get_capacity(), MAX_COOP_CAP);

    float acc_g[MAX_COOP_CAP];
    float acc_u[MAX_COOP_CAP];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < MAX_COOP_CAP; ++i) {
        acc_g[i] = 0.0f;
        acc_u[i] = 0.0f;
    }

    for (uint g = 0u; g < p.d_blocks; ++g) {
        const float xs_lane = (simd_lane < cnt)
            ? sorted_x_scales[(ulong)g * (ulong)total_pairs + (ulong)(pos + simd_lane)]
            : 0.0f;
        const ulong ws_base = exp_s_off + (ulong)g * (ulong)p.moe_ff + (ulong)block_n;
        const float wsg_lane = gate_s[ws_base + simd_lane];
        const float wsu_lane = up_s[ws_base + simd_lane];

        const uint k0 = g * 256u;
        const uint k1 = k0 + 128u;
        auto sAk0 = tA.template slice<SUB_K, SG_M>((int)k0, (int)pos);
        auto sAk1 = tA.template slice<SUB_K, SG_M>((int)k1, (int)pos);

        // Gate projection: two 128-K sub-tiles accumulate into single `cT`
        unpack_sg_nf4_32x128(gate_w, exp_w_off, block_n, p.moe_ff, packed_k, k0, simd_lane, b_tile[simd_id]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op_mul.run(sAk0, tB, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        unpack_sg_nf4_32x128(gate_w, exp_w_off, block_n, p.moe_ff, packed_k, k1, simd_lane, b_tile[simd_id]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op_acc.run(sAk1, tB, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cT.is_valid_element(i);
            auto idx = cT.get_multidimensional_index(i);
            const ushort r = valid ? (ushort)idx[1] : 0u;
            const ushort c = valid ? (ushort)idx[0] : 0u;
            const float xs_v  = simd_shuffle(xs_lane, r);
            const float wsg_v = simd_shuffle(wsg_lane, c);
            if (valid) acc_g[i] = fma(float(cT[i]), xs_v * wsg_v, acc_g[i]);
        }

        // Up projection: reuses single `cT` and `b_tile[simd_id]`
        unpack_sg_nf4_32x128(up_w, exp_w_off, block_n, p.moe_ff, packed_k, k0, simd_lane, b_tile[simd_id]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op_mul.run(sAk0, tB, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        unpack_sg_nf4_32x128(up_w, exp_w_off, block_n, p.moe_ff, packed_k, k1, simd_lane, b_tile[simd_id]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op_acc.run(sAk1, tB, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cT.is_valid_element(i);
            auto idx = cT.get_multidimensional_index(i);
            const ushort r = valid ? (ushort)idx[1] : 0u;
            const ushort c = valid ? (ushort)idx[0] : 0u;
            const float xs_v  = simd_shuffle(xs_lane, r);
            const float wsu_v = simd_shuffle(wsu_lane, c);
            if (valid) acc_u[i] = fma(float(cT[i]), xs_v * wsu_v, acc_u[i]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            const uint c = (uint)idx[0];
            if (r < cnt && block_n + c < p.moe_ff) {
                sorted_act[(ulong)(pos + r) * (ulong)p.moe_ff + (ulong)(block_n + c)] = fast_silu(acc_g[i]) * acc_u[i];
            }
        }
    }
}

// Native `int8_t x int8_t -> int32_t` W4A8 NAX Grouped MoE Down Projection!
// Unpacks HINT4L nibbles into per-SG `b_tile[4][32][128]` (zero TG barriers) + writes FP16 `sorted_down`.
// Grid: (ceil(D / 128), max_tiles, 1), TG: (128, 1, 1).
kernel void qwen4_moe_grouped_down_w4a8_nax(
    device const int8_t* sorted_act_i8     [[buffer(0)]], // [M * top_k + 32, moe_ff]
    device const float* sorted_act_scales  [[buffer(1)]], // [ff_blocks, M * top_k]
    device const uint* exp_offsets         [[buffer(2)]], // [E + 2]
    device const uint2* worklist           [[buffer(3)]], // [num_tiles]
    device const uchar* down_w             [[buffer(4)]], // [E, D, moe_ff / 2] packed NF4
    device const float* down_s             [[buffer(5)]], // [E, ff_blocks, D]
    device half* sorted_down               [[buffer(6)]], // [M * top_k, D] FP16!
    constant MoeExpertParams& p            [[buffer(7)]],
    uint2 tg_id                            [[threadgroup_position_in_grid]],
    uint simd_lane                         [[thread_index_in_simdgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]])
{
    constexpr int SG_M = 32;
    constexpr int SG_N = 32;
    constexpr int SUB_K = 128;
    constexpr uint16_t MAX_COOP_CAP = 32u;

    const uint tile_idx = tg_id.y;
    if (tile_idx >= exp_offsets[p.num_experts + 1u]) return;
    const uint block_n = tg_id.x * 128u + simd_id * 32u;
    if (block_n >= p.d) return;

    threadgroup int8_t b_tile[4][32][128];

    const uint2 item = worklist[tile_idx];
    const uint e = item.x;
    const uint pos = item.y;
    const uint end = exp_offsets[e + 1u];
    const uint cnt = min(32u, end - pos);

    const uint total_pairs = p.m * p.top_k;
    const int K = (int)p.moe_ff;
    const uint packed_k = p.moe_ff >> 1;
    const ulong exp_w_off = (ulong)e * (ulong)p.d * (ulong)packed_k;
    const ulong exp_s_off = (ulong)e * (ulong)p.ff_blocks * (ulong)p.d;

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, SUB_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, SUB_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
    mpp::tensor_ops::matmul2d<desc_acc, execution_simdgroup> op_acc;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(sorted_act_i8), dextents<int32_t, 2>(K, (int)(total_pairs + 32u)));
    auto tB = tensor<threadgroup int8_t, extents<int32_t, SUB_K, SG_N>, tensor_inline>(
        &b_tile[simd_id][0][0], extents<int32_t, SUB_K, SG_N>());

    auto sA0 = tA.template slice<SUB_K, SG_M>(0, 0);
    auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB), int32_t>();
    const uint16_t cap = min(cT.get_capacity(), MAX_COOP_CAP);

    float acc[MAX_COOP_CAP];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < MAX_COOP_CAP; ++i) acc[i] = 0.0f;

    for (uint g = 0u; g < p.ff_blocks; ++g) {
        const float xs_lane = (simd_lane < cnt)
            ? sorted_act_scales[(ulong)g * (ulong)total_pairs + (ulong)(pos + simd_lane)]
            : 0.0f;
        const float ws_lane = down_s[exp_s_off + (ulong)g * (ulong)p.d + (ulong)block_n + simd_lane];

        const uint k0 = g * 256u;
        const uint k1 = k0 + 128u;
        auto sAk0 = tA.template slice<SUB_K, SG_M>((int)k0, (int)pos);
        auto sAk1 = tA.template slice<SUB_K, SG_M>((int)k1, (int)pos);

        unpack_sg_nf4_32x128(down_w, exp_w_off, block_n, p.d, packed_k, k0, simd_lane, b_tile[simd_id]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op_mul.run(sAk0, tB, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        unpack_sg_nf4_32x128(down_w, exp_w_off, block_n, p.d, packed_k, k1, simd_lane, b_tile[simd_id]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op_acc.run(sAk1, tB, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cT.is_valid_element(i);
            auto idx = cT.get_multidimensional_index(i);
            const ushort r = valid ? (ushort)idx[1] : 0u;
            const ushort c = valid ? (ushort)idx[0] : 0u;
            const float xs_v = simd_shuffle(xs_lane, r);
            const float ws_v = simd_shuffle(ws_lane, c);
            if (valid) acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            const uint c = (uint)idx[0];
            if (r < cnt && block_n + c < p.d) {
                sorted_down[(ulong)(pos + r) * (ulong)p.d + (ulong)(block_n + c)] = half(acc[i]);
            }
        }
    }
}
#endif

// Baseline non-NAX Grouped MoE HINT4L gate+up+SiLU*up (for Apple7..Apple9 fallback).
kernel void qwen4_moe_grouped_gate_up_silu_h4l(
    device const float* x_rot       [[buffer(0)]],
    device const uint* exp_offsets  [[buffer(1)]],
    device const uint* sorted_slots [[buffer(2)]],
    device const uchar* gate_w      [[buffer(3)]],
    device const float* gate_s      [[buffer(4)]],
    device const uchar* up_w        [[buffer(5)]],
    device const float* up_s        [[buffer(6)]],
    device float* sorted_act        [[buffer(7)]],
    constant MoeExpertParams& p     [[buffer(8)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.x * 4u + simd_id;
    const uint e = tg_id.y;
    if (row >= p.moe_ff || e >= p.num_experts) return;

    const uint start = exp_offsets[e];
    const uint end = exp_offsets[e + 1u];
    if (start >= end) return;

    const ulong packed_d = (ulong)(p.d >> 1);
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * packed_d;
    const ulong exp_s_base = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;
    device const uint4* gw = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)row * packed_d);
    device const uint4* uw = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)row * packed_d);
    const uint lane_in_blk = simd_lane & 7u;
    const uint blk_q = simd_lane >> 3;

    for (uint pos = start; pos < end; ++pos) {
        const uint tok = sorted_slots[pos] / p.top_k;
        device const float4* xm = reinterpret_cast<device const float4*>(x_rot + (ulong)tok * (ulong)p.d);
        float ag = 0.0f, au = 0.0f;
        for (uint g = 0u; g < p.d_blocks; g += 4u) {
            const uint bg = g + blk_q;
            if (bg < p.d_blocks) {
                const uint w_idx = (bg << 3) + lane_in_blk;
                const uint x_off = (bg << 6) + (lane_in_blk << 3);
                const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.moe_ff + (ulong)row;
                const uint4 wg = gw[w_idx];
                const uint4 wu = uw[w_idx];
                float dg = 0.0f, du = 0.0f;
                { const float4 xv0 = xm[x_off + 0u], xv1 = xm[x_off + 1u]; dg += dot_f32x8_nf4_u32(xv0, xv1, wg.x); du += dot_f32x8_nf4_u32(xv0, xv1, wu.x); }
                { const float4 xv0 = xm[x_off + 2u], xv1 = xm[x_off + 3u]; dg += dot_f32x8_nf4_u32(xv0, xv1, wg.y); du += dot_f32x8_nf4_u32(xv0, xv1, wu.y); }
                { const float4 xv0 = xm[x_off + 4u], xv1 = xm[x_off + 5u]; dg += dot_f32x8_nf4_u32(xv0, xv1, wg.z); du += dot_f32x8_nf4_u32(xv0, xv1, wu.z); }
                { const float4 xv0 = xm[x_off + 6u], xv1 = xm[x_off + 7u]; dg += dot_f32x8_nf4_u32(xv0, xv1, wg.w); du += dot_f32x8_nf4_u32(xv0, xv1, wu.w); }
                ag = fma(dg, gate_s[s_off], ag);
                au = fma(du, up_s[s_off], au);
            }
        }
        const float fg = simd_reduce_sum_xor(ag);
        const float fu = simd_reduce_sum_xor(au);
        if (simd_lane == 0u) sorted_act[(ulong)pos * (ulong)p.moe_ff + (ulong)row] = fast_silu(fg) * fu;
    }
}

// Baseline non-NAX Grouped MoE HINT4L down projection (writes FP16 `sorted_down`).
kernel void qwen4_moe_grouped_down_h4l(
    device const float* sorted_act_rot [[buffer(0)]],
    device const uint* exp_offsets     [[buffer(1)]],
    device const uchar* down_w         [[buffer(2)]],
    device const float* down_s         [[buffer(3)]],
    device half* sorted_down           [[buffer(4)]],
    constant MoeExpertParams& p        [[buffer(5)]],
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.x * 4u + simd_id;
    const uint e = tg_id.y;
    if (row >= p.d || e >= p.num_experts) return;

    const uint start = exp_offsets[e];
    const uint end = exp_offsets[e + 1u];
    if (start >= end) return;

    const ulong packed_ff = (ulong)(p.moe_ff >> 1);
    const ulong exp_w_base = (ulong)e * (ulong)p.d * packed_ff;
    const ulong exp_s_base = (ulong)e * (ulong)p.ff_blocks * (ulong)p.d;
    device const uint4* dw = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)row * packed_ff);
    const uint lane_in_blk = simd_lane & 7u;
    const uint blk_q = simd_lane >> 3;

    for (uint pos = start; pos < end; ++pos) {
        device const float4* am = reinterpret_cast<device const float4*>(sorted_act_rot + (ulong)pos * (ulong)p.moe_ff);
        float acc = 0.0f;
        for (uint g = 0u; g < p.ff_blocks; g += 4u) {
            const uint bg = g + blk_q;
            if (bg < p.ff_blocks) {
                const uint w_idx = (bg << 3) + lane_in_blk;
                const uint x_off = (bg << 6) + (lane_in_blk << 3);
                acc = fma(dot_f32x32_nf4_u4(am, x_off, dw[w_idx]),
                          down_s[exp_s_base + (ulong)bg * (ulong)p.d + (ulong)row], acc);
            }
        }
        const float val = simd_reduce_sum_xor(acc);
        if (simd_lane == 0u) sorted_down[(ulong)pos * (ulong)p.d + (ulong)row] = half(val);
    }
}

// Fused MoE Gather-Reduce (FP16 `sorted_down`) + HyperConnection residual inject!
// Eliminates `sub_out` R+W traffic AND 41 dispatches + 41 barriers per prefill chunk!
kernel void qwen4_moe_gather_reduce_hc_inject_f16(
    device const half* sorted_down    [[buffer(0)]],
    device const uint* slot_to_sorted [[buffer(1)]],
    device const float* topk_w        [[buffer(2)]],
    device const float* sh_down_out   [[buffer(3)]],
    device const float* sh_gate       [[buffer(4)]],
    device const float* hc_inject     [[buffer(5)]],
    device float* hyper               [[buffer(6)]],
    constant MoeExpertParams& p       [[buffer(7)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.m) return;

    float acc = sh_gate[m] * sh_down_out[(ulong)m * (ulong)p.d + (ulong)col];
    for (uint k = 0u; k < p.top_k; ++k) {
        const uint slot = m * p.top_k + k;
        const uint s_pos = slot_to_sorted[slot];
        acc += topk_w[slot] * float(sorted_down[(ulong)s_pos * (ulong)p.d + (ulong)col]);
    }
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    const ulong ibase = (ulong)m * (ulong)p.hc_count;
    for (uint c = 0u; c < p.hc_count; ++c) {
        hyper[base + (ulong)c * (ulong)p.d + (ulong)col] += hc_inject[ibase + c] * acc;
    }
}

// ============================================================================
// 6. QSA (Qwen Sparse Attention) Prep with 3D Interleaved M-RoPE, Indexer & SDPA
// ============================================================================

static inline uint select_mrope_pos(
    uint pair_idx, uint half_rot, uint3 pos_thw,
    uint sec_t, uint sec_h, uint sec_w, uint mrope_interleaved)
{
    if (sec_t + sec_h + sec_w == half_rot) {
        if (mrope_interleaved != 0u) {
            const uint rem = pair_idx % 3u;
            if (rem == 1u && pair_idx < 3u * sec_h) return pos_thw.y;
            if (rem == 2u && pair_idx < 3u * sec_w) return pos_thw.z;
            return pos_thw.x;
        } else {
            if (pair_idx < sec_t) return pos_thw.x;
            if (pair_idx < sec_t + sec_h) return pos_thw.y;
            return pos_thw.z;
        }
    }
    return pos_thw.x;
}

struct QsaPrepParams {
    uint seq_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_offset;
    float rope_theta;
    float eps;
    uint use_mrope;
    uint mrope_interleaved;
    uint mrope_sec_t;
    uint mrope_sec_h;
    uint mrope_sec_w;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void qwen4_qsa_prep_q_bf16(
    device const float* q_gate  [[buffer(0)]],
    device const ushort* q_norm [[buffer(1)]],
    device float* q_out         [[buffer(2)]],
    device float* gate_out      [[buffer(3)]],
    device const uint* pos_thw  [[buffer(4)]], // [seq_len * 3] when use_mrope != 0
    constant QsaPrepParams& p   [[buffer(5)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]])
{
    const uint h = tg_id.x;
    const uint m = tg_id.y;
    if (h >= p.n_heads || m >= p.seq_len) return;

    const ulong src_base = ((ulong)m * (ulong)p.n_heads + (ulong)h) * (ulong)(2u * p.head_dim);
    const ulong dst_base = ((ulong)m * (ulong)p.n_heads + (ulong)h) * (ulong)p.head_dim;

    float sq = 0.0f;
    for (uint i = simd_lane; i < p.head_dim; i += 32u) {
        const float qv = q_gate[src_base + i];
        sq += qv * qv;
        gate_out[dst_base + i] = q_gate[src_base + p.head_dim + i];
    }
    sq = simd_sum(sq);
    const float inv_rms = rsqrt(sq / (float)p.head_dim + p.eps);

    const uint half_r = p.rotary_dim >> 1;
    const uint scalar_pos = p.pos_offset + m;
    const uint3 thw = (p.use_mrope != 0u)
        ? uint3(pos_thw[m * 3u + 0u], pos_thw[m * 3u + 1u], pos_thw[m * 3u + 2u])
        : uint3(scalar_pos, scalar_pos, scalar_pos);
    const float log_theta = log(p.rope_theta);
    const float inv_rdim = 1.0f / (float)p.rotary_dim;

    for (uint i = simd_lane; i < half_r; i += 32u) {
        const float x0 = q_gate[src_base + i] * inv_rms * bf16_to_f32(q_norm[i]);
        const float x1 = q_gate[src_base + half_r + i] * inv_rms * bf16_to_f32(q_norm[half_r + i]);
        const uint p_i = (p.use_mrope != 0u)
            ? select_mrope_pos(i, half_r, thw, p.mrope_sec_t, p.mrope_sec_h, p.mrope_sec_w, p.mrope_interleaved)
            : scalar_pos;
        const float freq = exp(-((float)(2u * i) * inv_rdim) * log_theta);
        const float ang = (float)p_i * freq;
        const float c = cos(ang);
        const float s = sin(ang);
        q_out[dst_base + i] = x0 * c - x1 * s;
        q_out[dst_base + half_r + i] = x0 * s + x1 * c;
    }
    for (uint i = p.rotary_dim + simd_lane; i < p.head_dim; i += 32u) {
        q_out[dst_base + i] = q_gate[src_base + i] * inv_rms * bf16_to_f32(q_norm[i]);
    }
}

kernel void qwen4_qsa_prep_k_bf16(
    device float* k             [[buffer(0)]],
    device const ushort* k_norm [[buffer(1)]],
    device const uint* pos_thw  [[buffer(2)]],
    constant QsaPrepParams& p   [[buffer(3)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]])
{
    const uint h = tg_id.x;
    const uint m = tg_id.y;
    if (h >= p.n_kv_heads || m >= p.seq_len) return;

    const ulong base = ((ulong)m * (ulong)p.n_kv_heads + (ulong)h) * (ulong)p.head_dim;
    float sq = 0.0f;
    for (uint i = simd_lane; i < p.head_dim; i += 32u) {
        const float kv = k[base + i];
        sq += kv * kv;
    }
    sq = simd_sum(sq);
    const float inv_rms = rsqrt(sq / (float)p.head_dim + p.eps);

    const uint half_r = p.rotary_dim >> 1;
    const uint scalar_pos = p.pos_offset + m;
    const uint3 thw = (p.use_mrope != 0u)
        ? uint3(pos_thw[m * 3u + 0u], pos_thw[m * 3u + 1u], pos_thw[m * 3u + 2u])
        : uint3(scalar_pos, scalar_pos, scalar_pos);
    const float log_theta = log(p.rope_theta);
    const float inv_rdim = 1.0f / (float)p.rotary_dim;

    for (uint i = simd_lane; i < half_r; i += 32u) {
        const float x0 = k[base + i] * inv_rms * bf16_to_f32(k_norm[i]);
        const float x1 = k[base + half_r + i] * inv_rms * bf16_to_f32(k_norm[half_r + i]);
        const uint p_i = (p.use_mrope != 0u)
            ? select_mrope_pos(i, half_r, thw, p.mrope_sec_t, p.mrope_sec_h, p.mrope_sec_w, p.mrope_interleaved)
            : scalar_pos;
        const float freq = exp(-((float)(2u * i) * inv_rdim) * log_theta);
        const float ang = (float)p_i * freq;
        const float c = cos(ang);
        const float s = sin(ang);
        k[base + i] = x0 * c - x1 * s;
        k[base + half_r + i] = x0 * s + x1 * c;
    }
    for (uint i = p.rotary_dim + simd_lane; i < p.head_dim; i += 32u) {
        k[base + i] = k[base + i] * inv_rms * bf16_to_f32(k_norm[i]);
    }
}

struct QsaIndexerParams {
    uint seq_len;
    uint idx_n_heads;
    uint idx_head_dim;
    uint rotary_dim;
    uint compress_ratio;
    uint block_topk;
    uint pos_offset;
    uint kv_len;
    uint first_blk;
    uint num_new_blks;
    float rope_theta;
    float eps;
    uint rope_pos_offset;
    uint use_mrope;
    uint mrope_interleaved;
    uint mrope_sec_t;
    uint mrope_sec_h;
    uint mrope_sec_w;
    uint _pad0;
    uint _pad1;
};

kernel void qwen4_qsa_indexer_prep(
    device const float* idx_qk   [[buffer(0)]],
    device const ushort* q_norm  [[buffer(1)]],
    device float* iq_out         [[buffer(2)]],
    device half* raw_k_cache     [[buffer(3)]],
    device const uint* pos_thw   [[buffer(4)]],
    constant QsaIndexerParams& p [[buffer(5)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]])
{
    const uint h = tg_id.x;
    const uint m = tg_id.y;
    if (h > p.idx_n_heads || m >= p.seq_len) return;

    const uint stride = (p.idx_n_heads + 1u) * p.idx_head_dim;
    const ulong src_base = (ulong)m * (ulong)stride + (ulong)h * (ulong)p.idx_head_dim;

    if (h == p.idx_n_heads) {
        const ulong dst_base = (ulong)(p.pos_offset + m) * (ulong)p.idx_head_dim;
        for (uint i = simd_lane; i < p.idx_head_dim; i += 32u) {
            raw_k_cache[dst_base + i] = half(idx_qk[src_base + i]);
        }
        return;
    }

    const ulong dst_base = ((ulong)m * (ulong)p.idx_n_heads + (ulong)h) * (ulong)p.idx_head_dim;
    float sq = 0.0f;
    for (uint i = simd_lane; i < p.idx_head_dim; i += 32u) {
        const float v = idx_qk[src_base + i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    const float inv_rms = rsqrt(sq / (float)p.idx_head_dim + p.eps);

    const uint half_r = p.rotary_dim >> 1;
    const uint scalar_pos = p.rope_pos_offset + m;
    const uint3 thw = (p.use_mrope != 0u)
        ? uint3(pos_thw[m * 3u + 0u], pos_thw[m * 3u + 1u], pos_thw[m * 3u + 2u])
        : uint3(scalar_pos, scalar_pos, scalar_pos);
    const float log_theta = log(p.rope_theta);
    const float inv_rdim = 1.0f / (float)p.rotary_dim;

    for (uint i = simd_lane; i < half_r; i += 32u) {
        const float x0 = idx_qk[src_base + i] * inv_rms * bf16_to_f32(q_norm[i]);
        const float x1 = idx_qk[src_base + half_r + i] * inv_rms * bf16_to_f32(q_norm[half_r + i]);
        const uint p_i = (p.use_mrope != 0u)
            ? select_mrope_pos(i, half_r, thw, p.mrope_sec_t, p.mrope_sec_h, p.mrope_sec_w, p.mrope_interleaved)
            : scalar_pos;
        const float freq = exp(-((float)(2u * i) * inv_rdim) * log_theta);
        const float ang = (float)p_i * freq;
        const float c = cos(ang);
        const float s = sin(ang);
        iq_out[dst_base + i] = x0 * c - x1 * s;
        iq_out[dst_base + half_r + i] = x0 * s + x1 * c;
    }
    for (uint i = p.rotary_dim + simd_lane; i < p.idx_head_dim; i += 32u) {
        iq_out[dst_base + i] = idx_qk[src_base + i] * inv_rms * bf16_to_f32(q_norm[i]);
    }
}

kernel void qwen4_qsa_update_block_keys(
    device const half* raw_k_cache [[buffer(0)]],
    device const ushort* k_norm    [[buffer(1)]],
    device half* block_k_cache     [[buffer(2)]],
    constant QsaIndexerParams& p   [[buffer(3)]],
    uint bi                        [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]])
{
    if (bi >= p.num_new_blks) return;
    const uint blk = p.first_blk + bi;
    const uint r = p.compress_ratio;
    const uint hd = p.idx_head_dim;
    const float inv_r = 1.0f / (float)r;

    float pooled[8];
    float sq = 0.0f;
    uint k_idx = 0u;
    for (uint i = simd_lane; i < hd; i += 32u) {
        float acc = 0.0f;
        for (uint t = 0u; t < r; ++t) {
            acc += float(raw_k_cache[(ulong)(blk * r + t) * (ulong)hd + (ulong)i]);
        }
        const float m_val = acc * inv_r;
        pooled[k_idx++] = m_val;
        sq += m_val * m_val;
    }
    sq = simd_sum(sq);
    const float inv_rms = rsqrt(sq / (float)hd + p.eps);

    threadgroup float s_norm[256];
    k_idx = 0u;
    for (uint i = simd_lane; i < hd; i += 32u) {
        s_norm[i] = pooled[k_idx++] * inv_rms * bf16_to_f32(k_norm[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_r = p.rotary_dim >> 1;
    const float pos_f = (float)(blk * r);
    const float log_theta = log(p.rope_theta);
    const float inv_rdim = 1.0f / (float)p.rotary_dim;
    const ulong dst_base = (ulong)blk * (ulong)hd;

    for (uint i = simd_lane; i < half_r; i += 32u) {
        const float x0 = s_norm[i];
        const float x1 = s_norm[half_r + i];
        const float freq = exp(-((float)(2u * i) * inv_rdim) * log_theta);
        const float ang = pos_f * freq;
        const float c = cos(ang);
        const float s = sin(ang);
        block_k_cache[dst_base + i] = half(x0 * c - x1 * s);
        block_k_cache[dst_base + half_r + i] = half(x0 * s + x1 * c);
    }
    for (uint i = p.rotary_dim + simd_lane; i < hd; i += 32u) {
        block_k_cache[dst_base + i] = half(s_norm[i]);
    }
}

kernel void qwen4_qsa_score_blocks(
    device const float* iq         [[buffer(0)]],
    device const half* block_k     [[buffer(1)]],
    device float* scores           [[buffer(2)]],
    constant QsaIndexerParams& p   [[buffer(3)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint blk = tg_id.x * 4u + simd_id;
    const uint m = tg_id.y;
    const uint max_complete = p.kv_len / p.compress_ratio;
    if (blk >= max_complete || m >= p.seq_len) return;

    const uint n_complete = (p.pos_offset + m + 1u) / p.compress_ratio;
    if (blk >= n_complete) {
        if (simd_lane == 0u) scores[(ulong)m * (ulong)max_complete + (ulong)blk] = -FLT_MAX;
        return;
    }

    const uint hd = p.idx_head_dim;
    device const half* bk = block_k + (ulong)blk * (ulong)hd;
    float total = 0.0f;
    for (uint h = 0u; h < p.idx_n_heads; ++h) {
        device const float* qh = iq + ((ulong)m * (ulong)p.idx_n_heads + (ulong)h) * (ulong)hd;
        float dot_h = 0.0f;
        for (uint i = simd_lane; i < hd; i += 32u) {
            dot_h += qh[i] * float(bk[i]);
        }
        dot_h = simd_sum(dot_h);
        if (dot_h > 0.0f) total += dot_h;
    }
    if (simd_lane == 0u) {
        scores[(ulong)m * (ulong)max_complete + (ulong)blk] = total * rsqrt((float)hd);
    }
}

#if QWEN4_HAS_MPP_NAX
// Tiled FP16 NAX QSA Indexer Block Scoring: `iq[M, idx_hd] @ block_k[B, idx_hd]^T` with fused ReLU-sum
// across `idx_n_heads` and 2x causal upper-triangle early-out!
// Tile: BM=32 queries x BN=64 blocks x BK=128 (4 independent per-SG 16x32x128 NAX tiles).
// Grid: (ceil(max_complete / 64), ceil(seq_len / 32), 1), TG: (128, 1, 1).
struct QsaScoreNaxShared {
    half k_tile[64][128];
    half q_tile[32][128];
};

kernel void qwen4_qsa_score_blocks_nax(
    device const float* iq         [[buffer(0)]],
    device const half* block_k     [[buffer(1)]],
    device float* scores           [[buffer(2)]],
    constant QsaIndexerParams& p   [[buffer(3)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint max_complete = p.kv_len / p.compress_ratio;
    const uint blk_base = tg_id.x * 64u;
    const uint m_base = tg_id.y * 32u;
    if (blk_base >= max_complete || m_base >= p.seq_len) return;

    const uint last_m = min(p.seq_len, m_base + 32u) - 1u;
    const uint max_n_complete = (p.pos_offset + last_m + 1u) / p.compress_ratio;

    // Causal upper-triangle early-out: every (m, blk) in this 32x64 tile has blk >= n_complete!
    if (blk_base >= max_n_complete) {
        const uint lid = simd_id * 32u + simd_lane;
        const uint m_end = min(p.seq_len, m_base + 32u);
        const uint blk_end = min(max_complete, blk_base + 64u);
        const uint cols = blk_end - blk_base;
        const uint rows = m_end - m_base;
        const uint total = rows * cols;
        for (uint idx = lid; idx < total; idx += 128u) {
            const uint r = idx / cols;
            const uint c = idx - r * cols;
            scores[(ulong)(m_base + r) * (ulong)max_complete + (ulong)(blk_base + c)] = -FLT_MAX;
        }
        return;
    }

    threadgroup QsaScoreNaxShared sh;
    const uint hd = p.idx_head_dim;

    // 1. Load K tile [64, 128] FP16 ONCE and reuse across all `idx_n_heads`!
    for (uint r = simd_id; r < 64u; r += 4u) {
        const uint blk = blk_base + r;
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.k_tile[r]);
        if (blk < max_complete && hd == 128u) {
            device const half4* src4 = reinterpret_cast<device const half4*>(block_k + (ulong)blk * 128ul);
            dst4[simd_lane] = src4[simd_lane];
        } else if (blk < max_complete) {
            const ulong base = (ulong)blk * (ulong)hd;
            for (uint d = simd_lane; d < 128u; d += 32u) {
                sh.k_tile[r][d] = (d < hd) ? block_k[base + d] : half(0.0h);
            }
        } else {
            dst4[simd_lane] = half4(0.0h);
        }
    }

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.q_tile[0][0], dextents<int32_t, 2>(128, 32));
    auto tK = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.k_tile[0][0], dextents<int32_t, 2>(128, 64));
    const int sg_m = (int)((simd_id >> 1) * 16u);
    const int sg_n = (int)((simd_id & 1u) * 32u);
    auto sQ = tQ.template slice<128, 16>(0, sg_m);
    auto sK = tK.template slice<128, 32>(0, sg_n);
    auto cT = op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
    constexpr uint16_t MAX_COOP_CAP = 32u;
    const uint16_t cap = min(cT.get_capacity(), MAX_COOP_CAP);

    float total_acc[MAX_COOP_CAP];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < MAX_COOP_CAP; ++i) total_acc[i] = 0.0f;

    // 2. Accumulate ReLU(iq_h @ block_k^T) across all indexer heads
    for (uint h = 0u; h < p.idx_n_heads; ++h) {
        for (uint r = simd_id; r < 32u; r += 4u) {
            const uint gm = m_base + r;
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.q_tile[r]);
            if (gm < p.seq_len && hd == 128u) {
                device const float4* src4 = reinterpret_cast<device const float4*>(
                    iq + ((ulong)gm * (ulong)p.idx_n_heads + (ulong)h) * 128ul);
                dst4[simd_lane] = half4(src4[simd_lane]);
            } else if (gm < p.seq_len) {
                const ulong base = ((ulong)gm * (ulong)p.idx_n_heads + (ulong)h) * (ulong)hd;
                for (uint d = simd_lane; d < 128u; d += 32u) {
                    sh.q_tile[r][d] = (d < hd) ? half(iq[base + d]) : half(0.0h);
                }
            } else {
                dst4[simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(sQ, sK, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                total_acc[i] += max(0.0f, cT[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_sqrt_hd = rsqrt((float)hd);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint gm = m_base + (uint)sg_m + (uint)idx[1];
            const uint gblk = blk_base + (uint)sg_n + (uint)idx[0];
            if (gm < p.seq_len && gblk < max_complete) {
                const uint n_complete = (p.pos_offset + gm + 1u) / p.compress_ratio;
                scores[(ulong)gm * (ulong)max_complete + (ulong)gblk] =
                    (gblk < n_complete) ? (total_acc[i] * inv_sqrt_hd) : -FLT_MAX;
            }
        }
    }
}
#endif

kernel void qwen4_qsa_select_topk(
    device const float* scores   [[buffer(0)]],
    device uint* sel_blocks      [[buffer(1)]],
    device uint* num_selected    [[buffer(2)]],
    constant QsaIndexerParams& p [[buffer(3)]],
    uint m                       [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    if (m >= p.seq_len) return;

    const uint max_complete = p.kv_len / p.compress_ratio;
    const uint n_complete = (p.pos_offset + m + 1u) / p.compress_ratio;
    const uint K = p.block_topk;
    const uint max_out = K + 1u;
    device uint* out_b = sel_blocks + (ulong)m * (ulong)max_out;

    if (n_complete <= K) {
        for (uint b = tid; b < n_complete; b += 256u) {
            out_b[b] = b;
        }
        if (tid == 0u) {
            out_b[n_complete] = n_complete;
            num_selected[m] = n_complete + 1u;
        }
        return;
    }

    device const float* sc = scores + (ulong)m * (ulong)max_complete;
    threadgroup atomic_uint hist[256];
    threadgroup uint target_prefix;
    threadgroup uint need_in_bucket;
    threadgroup atomic_uint write_cnt;

    uint prefix_val = 0u;
    uint remaining_k = K;

    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        const uint mask = (pass == 0u) ? 0u : (~0u << (32u - pass * 8u));
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = tid; b < n_complete; b += 256u) {
            const float f = sc[b];
            const uint bits = as_type<uint>(f);
            const uint ord = ((bits & 0x80000000u) != 0u) ? (~bits) : (bits ^ 0x80000000u);
            if ((ord & mask) == prefix_val) {
                const uint bin = (ord >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint rem = remaining_k;
            uint chosen_bin = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (c >= rem) {
                    chosen_bin = (uint)bin;
                    break;
                }
                rem -= c;
            }
            target_prefix = prefix_val | (chosen_bin << shift);
            need_in_bucket = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix_val = target_prefix;
        remaining_k = need_in_bucket;
    }

    if (tid == 0u) {
        atomic_store_explicit(&write_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < n_complete; b += 256u) {
        const uint bits = as_type<uint>(sc[b]);
        const uint ord = ((bits & 0x80000000u) != 0u) ? (~bits) : (bits ^ 0x80000000u);
        if (ord > prefix_val) {
            const uint dst = atomic_fetch_add_explicit(&write_cnt, 1u, memory_order_relaxed);
            if (dst < K) out_b[dst] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < n_complete; b += 256u) {
        if (atomic_load_explicit(&write_cnt, memory_order_relaxed) >= K) break;
        const uint bits = as_type<uint>(sc[b]);
        const uint ord = ((bits & 0x80000000u) != 0u) ? (~bits) : (bits ^ 0x80000000u);
        if (ord == prefix_val) {
            const uint dst = atomic_fetch_add_explicit(&write_cnt, 1u, memory_order_relaxed);
            if (dst < K) out_b[dst] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint cur = min(atomic_load_explicit(&write_cnt, memory_order_relaxed), K);
        out_b[cur] = n_complete;
        num_selected[m] = cur + 1u;
    }
}

struct QsaSdpaParams {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint q_pos_offset;
    uint compress_ratio;
    uint max_seq;
    uint max_selected;
    uint num_splits;
    float scale;
    uint _pad;
};

struct QsaSplitkShared {
    float tg_max[8];
    float tg_sum[8];
    float tg_factor[8];
    float inv_total_sum;
    float tg_acc[4][256];
};

#if QWEN4_HAS_MPP_NAX
// Apple M5+ NAX GQA-8 QSA Sparse FlashAttention Prefill:
//   - Launches (n_kv_heads, q_len, 1): ALL GQA Q-heads (8 on 35B) share identical `sel_blocks[q_idx]`!
//   - Packs up to 16 GQA Q-heads into `q_tile[16, 256]` FP16 (8 KiB)
//   - Gathers `32 / compress_ratio` (= 8) selected 4-token blocks (= 32 KV tokens) via vectorized `packed_char4`
//     into `kv_tile[32, 256]` FP16 (16 KiB) — cuts KV reads 8x!
//   - Runs NAX `matmul2d(16, 32, 256)` Q@K^T + strictly FP32 online softmax + in-register `cT_o` rescale +
//     NAX `matmul2d(16, 256, 32)` P@V, writing normalized output directly (ZERO `splitk_merge`!).
struct QsaGqaNaxShared {
    half q_tile[16][256];
    half kv_tile[32][256];
    union {
        float s_nax[16][32];
        half p_nax[16][32];
    } sp;
    float rs_tg[16];
    float inv_l_tg[16];
    uint tok_pos[32];
    uint tile_has_valid;
};

template <int KV_FMT>
static inline void qwen4_qsa_sdpa_prefill_gqa_nax_impl(
    device const float* q,
    device const float* k_f32,
    device const float* v_f32,
    device const char* k_i8,
    device const char* v_i8,
    device const float* k_scales,
    device const float* v_scales,
    device const uint* sel_blocks,
    device const uint* num_selected,
    device float* out,
    constant QsaSdpaParams& p,
    threadgroup QsaGqaNaxShared& sh,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint kv_head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (kv_head >= p.n_kv_heads || q_idx >= p.q_len) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint head_base = kv_head * gqa;
    const uint valid_kv = min(p.kv_len, p.q_pos_offset + q_idx + 1u);
    const uint n_sel = num_selected[q_idx];
    device const uint* sel_ptr = sel_blocks + (ulong)q_idx * (ulong)p.max_selected;
    const ulong head_tok_base = (ulong)kv_head * (ulong)p.max_seq;
    const uint r_comp = p.compress_ratio;
    const uint blocks_per_tile = 32u / r_comp;

    // 1. Pack all `gqa` (<= 16) Q-heads for (kv_head, q_idx) into `sh.q_tile[16][256]` FP16
    for (uint r = simd_id; r < 16u; r += 4u) {
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.q_tile[r]);
        if (r < gqa) {
            const ulong q_base = ((ulong)q_idx * (ulong)p.n_heads + (ulong)(head_base + r)) * (ulong)p.head_dim;
            if (p.head_dim == 256u) {
                device const float4* q4 = reinterpret_cast<device const float4*>(q + q_base);
                dst4[simd_lane] = half4(q4[simd_lane] * p.scale);
                dst4[32u + simd_lane] = half4(q4[32u + simd_lane] * p.scale);
            } else {
                for (uint d = simd_lane; d < 256u; d += 32u) {
                    sh.q_tile[r][d] = (d < p.head_dim) ? half(q[q_base + d] * p.scale) : half(0.0h);
                }
            }
        } else {
            dst4[simd_lane] = half4(0.0h);
            dst4[32u + simd_lane] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 256, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<4>> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 256, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ  = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.q_tile[0][0], dextents<int32_t, 2>(256, 16));
    auto tKV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0], dextents<int32_t, 2>(256, 32));
    auto tS  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.sp.s_nax[0][0], dextents<int32_t, 2>(32, 16));
    auto tP  = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.sp.p_nax[0][0], dextents<int32_t, 2>(32, 16));

    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
    }

    float m_i[4];
    float l_i[4];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        m_i[k] = -FLT_MAX;
        l_i[k] = 0.0f;
    }

    for (uint sb_base = 0u; sb_base < n_sel; sb_base += blocks_per_tile) {
        // Build 32 gathered token indices in O(1) parallel (SG 0)
        if (simd_id == 0u) {
            const uint b_local = simd_lane / r_comp;
            const uint t_local = simd_lane - b_local * r_comp;
            const uint sb = sb_base + b_local;
            uint tp = 0xFFFFFFFFu;
            if (sb < n_sel) {
                const uint blk = sel_ptr[sb];
                const uint cand = blk * r_comp + t_local;
                if (cand < valid_kv) tp = cand;
            }
            sh.tok_pos[simd_lane] = tp;
            const bool any_v = simd_any(tp != 0xFFFFFFFFu);
            if (simd_lane == 0u) sh.tile_has_valid = any_v ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh.tile_has_valid == 0u) continue;

        // 2. Collaboratively gather K tile [32, 256] -> FP16 `sh.kv_tile`
        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            const uint tp = sh.tok_pos[tk];
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (tp != 0xFFFFFFFFu) {
                const ulong tok_idx = head_tok_base + (ulong)tp;
                const ulong kv_base = tok_idx * (ulong)p.head_dim;
                if (KV_FMT == 0) {
                    if (p.head_dim == 256u) {
                        device const float4* k4 = reinterpret_cast<device const float4*>(k_f32 + kv_base);
                        dst4[simd_lane] = half4(k4[simd_lane]);
                        dst4[32u + simd_lane] = half4(k4[32u + simd_lane]);
                    } else {
                        for (uint d = simd_lane; d < 256u; d += 32u) {
                            sh.kv_tile[tk][d] = (d < p.head_dim) ? half(k_f32[kv_base + d]) : half(0.0h);
                        }
                    }
                } else {
                    const float ks = k_scales[tok_idx];
                    if (p.head_dim == 256u) {
                        device const packed_char4* k4 = reinterpret_cast<device const packed_char4*>(k_i8 + kv_base);
                        dst4[simd_lane] = half4(float4(char4(k4[simd_lane])) * ks);
                        dst4[32u + simd_lane] = half4(float4(char4(k4[32u + simd_lane])) * ks);
                    } else {
                        for (uint d = simd_lane; d < 256u; d += 32u) {
                            sh.kv_tile[tk][d] = (d < p.head_dim) ? half((float)k_i8[kv_base + d] * ks) : half(0.0h);
                        }
                    }
                }
            } else {
                dst4[simd_lane] = half4(0.0h);
                dst4[32u + simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. NAX Q @ K^T -> S[16, 32]
        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Strictly FP32 online softmax across all 32 lanes (4 Q-heads per SG)
        float s_row[4];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            s_row[k] = sh.sp.s_nax[simd_id + k * 4u][simd_lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool lane_valid = (sh.tok_pos[simd_lane] != 0xFFFFFFFFu);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            if (r < gqa) {
                const float s = lane_valid ? s_row[k] : -FLT_MAX;
                const float tile_max = simd_max(s);
                const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                const float rs = (l_i[k] > 0.0f) ? exp(m_i[k] - new_max) : 0.0f;
                const float w = lane_valid ? exp(s - new_max) : 0.0f;
                const float tile_sum = simd_sum(w);
                sh.sp.p_nax[r][simd_lane] = half(w);
                if (simd_lane == 0u) sh.rs_tg[r] = (l_i[k] > 0.0f) ? rs : 1.0f;
                l_i[k] = l_i[k] * rs + tile_sum;
                m_i[k] = new_max;
            } else {
                sh.sp.p_nax[r][simd_lane] = half(0.0h);
                if (simd_lane == 0u) sh.rs_tg[r] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // In-register FP32 rescale of cT_o (zero extra barrier!)
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                cT_o[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }

        // 5. Collaboratively gather V tile [32, 256] -> FP16 `sh.kv_tile`
        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            const uint tp = sh.tok_pos[tk];
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (tp != 0xFFFFFFFFu) {
                const ulong tok_idx = head_tok_base + (ulong)tp;
                const ulong kv_base = tok_idx * (ulong)p.head_dim;
                if (KV_FMT == 0) {
                    if (p.head_dim == 256u) {
                        device const float4* v4 = reinterpret_cast<device const float4*>(v_f32 + kv_base);
                        dst4[simd_lane] = half4(v4[simd_lane]);
                        dst4[32u + simd_lane] = half4(v4[32u + simd_lane]);
                    } else {
                        for (uint d = simd_lane; d < 256u; d += 32u) {
                            sh.kv_tile[tk][d] = (d < p.head_dim) ? half(v_f32[kv_base + d]) : half(0.0h);
                        }
                    }
                } else {
                    const float vs = v_scales[tok_idx];
                    if (p.head_dim == 256u) {
                        device const packed_char4* v4 = reinterpret_cast<device const packed_char4*>(v_i8 + kv_base);
                        dst4[simd_lane] = half4(float4(char4(v4[simd_lane])) * vs);
                        dst4[32u + simd_lane] = half4(float4(char4(v4[32u + simd_lane])) * vs);
                    } else {
                        for (uint d = simd_lane; d < 256u; d += 32u) {
                            sh.kv_tile[tk][d] = (d < p.head_dim) ? half((float)v_i8[kv_base + d] * vs) : half(0.0h);
                        }
                    }
                }
            } else {
                dst4[simd_lane] = half4(0.0h);
                dst4[32u + simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. NAX O[16, 256] += P[16, 32] @ V[32, 256]
        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 7. Normalize & write directly to `out` (ZERO `splitk_merge`!)
    if (simd_lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            sh.inv_l_tg[r] = (l_i[k] > 0.0f) ? (1.0f / l_i[k]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) {
            auto idx = cT_o.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            const uint d = (uint)idx[0];
            if (r < gqa && d < p.head_dim) {
                const ulong out_base = ((ulong)q_idx * (ulong)p.n_heads + (ulong)(head_base + r)) * (ulong)p.head_dim;
                out[out_base + d] = cT_o[i] * sh.inv_l_tg[r];
            }
        }
    }
}

kernel void qwen4_qsa_sdpa_prefill_gqa_nax_f32(
    device const float* q          [[buffer(0)]],
    device const float* k_cache    [[buffer(1)]],
    device const float* v_cache    [[buffer(2)]],
    device const uint* sel_blocks  [[buffer(3)]],
    device const uint* num_sel     [[buffer(4)]],
    device float* out              [[buffer(5)]],
    constant QsaSdpaParams& p      [[buffer(6)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaGqaNaxShared sh;
    qwen4_qsa_sdpa_prefill_gqa_nax_impl<0>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr,
        sel_blocks, num_sel, out, p, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen4_qsa_sdpa_prefill_gqa_nax_i8(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const float* k_scales   [[buffer(3)]],
    device const float* v_scales   [[buffer(4)]],
    device const uint* sel_blocks  [[buffer(5)]],
    device const uint* num_sel     [[buffer(6)]],
    device float* out              [[buffer(7)]],
    constant QsaSdpaParams& p      [[buffer(8)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    threadgroup QsaGqaNaxShared sh;
    qwen4_qsa_sdpa_prefill_gqa_nax_impl<1>(
        q, nullptr, nullptr, k_cache, v_cache, k_scales, v_scales,
        sel_blocks, num_sel, out, p, sh, tg_id, simd_lane, simd_id);
}
#endif

template <int KV_FMT>
static inline void qwen4_qsa_sdpa_splitk_impl(
    device const float* q,
    device const float* k_f32,
    device const float* v_f32,
    device const char* k_i8,
    device const char* v_i8,
    device const float* k_scales,
    device const float* v_scales,
    device const uint* sel_blocks,
    device const uint* num_selected,
    device float* partial_out,
    device float* partial_ml,
    constant QsaSdpaParams& p,
    threadgroup QsaSplitkShared& sh,
    uint3 tg_id,
    uint simd_lane,
    uint simd_id,
    uint simd_groups)
{
    const uint head = tg_id.x;
    const uint split_id = tg_id.y;
    const uint q_idx = tg_id.z;
    if (head >= p.n_heads || split_id >= p.num_splits || q_idx >= p.q_len) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint kv_head = head / gqa;
    const uint valid_kv = min(p.kv_len, p.q_pos_offset + q_idx + 1u);
    const uint n_sel = num_selected[q_idx];
    device const uint* sel_ptr = sel_blocks + (ulong)q_idx * (ulong)p.max_selected;

    const uint blk_per_split = (n_sel + p.num_splits - 1u) / p.num_splits;
    const uint sb_begin = split_id * blk_per_split;
    const uint sb_end = min(n_sel, sb_begin + blk_per_split);

    const ulong slot_idx = (ulong)q_idx * (ulong)p.n_heads + (ulong)head;
    const ulong part_slot = slot_idx * (ulong)p.num_splits + (ulong)split_id;
    const ulong part_out_base = part_slot * (ulong)p.head_dim;

    if (sb_begin >= sb_end) {
        if (simd_id == 0u && simd_lane == 0u) {
            partial_ml[part_slot * 2ul + 0ul] = -FLT_MAX;
            partial_ml[part_slot * 2ul + 1ul] = 0.0f;
        }
        const uint lid = simd_id * 32u + simd_lane;
        for (uint d = lid; d < p.head_dim; d += simd_groups * 32u) {
            partial_out[part_out_base + d] = 0.0f;
        }
        return;
    }

    const ulong q_base = slot_idx * (ulong)p.head_dim;
    const ulong head_tok_base = (ulong)kv_head * (ulong)p.max_seq;

    if (p.head_dim == 256u) {
        // Contiguous 8-elem/lane vectorized loads (`float4` / `packed_char4`!) + 1-barrier TG merge!
        const uint d0 = simd_lane * 8u;
        const float4 qa = *reinterpret_cast<device const float4*>(q + q_base + d0) * p.scale;
        const float4 qb = *reinterpret_cast<device const float4*>(q + q_base + d0 + 4u) * p.scale;
        float4 acc_a = float4(0.0f);
        float4 acc_b = float4(0.0f);

        float sg_max = -FLT_MAX;
        float sg_sum = 0.0f;
        bool sg_active = false;

        const uint r = p.compress_ratio;
        for (uint sb = sb_begin; sb < sb_end; ++sb) {
            const uint blk = sel_ptr[sb];
            const uint blk_start = blk * r;
            if (blk_start >= valid_kv) continue;
            const uint blk_end = min(blk_start + r, valid_kv);

            for (uint tp = blk_start + simd_id; tp < blk_end; tp += simd_groups) {
                const ulong tok_idx = head_tok_base + (ulong)tp;
                const ulong kv_base = tok_idx * 256ul + (ulong)d0;
                float partial;
                float4 va, vb;
                if (KV_FMT == 0) {
                    const float4 ka = *reinterpret_cast<device const float4*>(k_f32 + kv_base);
                    const float4 kb = *reinterpret_cast<device const float4*>(k_f32 + kv_base + 4u);
                    partial = dot(qa, ka) + dot(qb, kb);
                    va = *reinterpret_cast<device const float4*>(v_f32 + kv_base);
                    vb = *reinterpret_cast<device const float4*>(v_f32 + kv_base + 4u);
                } else {
                    const float ks = k_scales[tok_idx];
                    const float vs = v_scales[tok_idx];
                    const char4 ka = char4(*reinterpret_cast<device const packed_char4*>(k_i8 + kv_base));
                    const char4 kb = char4(*reinterpret_cast<device const packed_char4*>(k_i8 + kv_base + 4u));
                    partial = (dot(qa, float4(ka)) + dot(qb, float4(kb))) * ks;
                    const char4 vca = char4(*reinterpret_cast<device const packed_char4*>(v_i8 + kv_base));
                    const char4 vcb = char4(*reinterpret_cast<device const packed_char4*>(v_i8 + kv_base + 4u));
                    va = float4(vca) * vs;
                    vb = float4(vcb) * vs;
                }
                const float score = simd_sum(partial);
                if (!sg_active) {
                    sg_max = score;
                    sg_sum = 1.0f;
                    acc_a = va;
                    acc_b = vb;
                    sg_active = true;
                } else if (score > sg_max) {
                    const float factor = exp(sg_max - score);
                    sg_sum = sg_sum * factor + 1.0f;
                    acc_a = fma(acc_a, factor, va);
                    acc_b = fma(acc_b, factor, vb);
                    sg_max = score;
                } else {
                    const float w = exp(score - sg_max);
                    sg_sum += w;
                    acc_a = fma(w, va, acc_a);
                    acc_b = fma(w, vb, acc_b);
                }
            }
        }

        if (simd_lane == 0u) {
            sh.tg_max[simd_id] = sg_active ? sg_max : -FLT_MAX;
            sh.tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float global_max = -FLT_MAX;
        for (uint s = 0u; s < simd_groups; ++s) global_max = max(global_max, sh.tg_max[s]);
        if (simd_lane == 0u) {
            const float sm = sh.tg_max[simd_id];
            const float factor = (sh.tg_sum[simd_id] > 0.0f) ? exp(sm - global_max) : 0.0f;
            sh.tg_factor[simd_id] = factor;
            sh.tg_sum[simd_id] *= factor;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float total_sum = 0.0f;
            for (uint s = 0u; s < simd_groups; ++s) total_sum += sh.tg_sum[s];
            sh.inv_total_sum = (p.num_splits == 1u)
                ? ((total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f)
                : 1.0f;
            if (p.num_splits > 1u) {
                partial_ml[part_slot * 2ul + 0ul] = (total_sum > 0.0f) ? global_max : -FLT_MAX;
                partial_ml[part_slot * 2ul + 1ul] = total_sum;
            }
        }

        // 1-barrier coalesced 4-SG merge!
        const float f_sg = sh.tg_factor[simd_id];
        *reinterpret_cast<threadgroup float4*>(&sh.tg_acc[simd_id][d0]) = acc_a * f_sg;
        *reinterpret_cast<threadgroup float4*>(&sh.tg_acc[simd_id][d0 + 4u]) = acc_b * f_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float norm_s = sh.inv_total_sum;
        const uint lid = simd_id * 32u + simd_lane;
        for (uint d = lid; d < 256u; d += 128u) {
            float merged = sh.tg_acc[0][d] + sh.tg_acc[1][d] + sh.tg_acc[2][d] + sh.tg_acc[3][d];
            partial_out[part_out_base + d] = merged * norm_s;
        }
        return;
    }

    const uint num_chunks = (p.head_dim + 31u) >> 5;
    float q_reg[8];
    float acc[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        q_reg[c] = (d < p.head_dim) ? (q[q_base + d] * p.scale) : 0.0f;
        acc[c] = 0.0f;
    }

    float sg_max = -FLT_MAX;
    float sg_sum = 0.0f;
    bool sg_active = false;

    const uint r = p.compress_ratio;
    for (uint sb = sb_begin; sb < sb_end; ++sb) {
        const uint blk = sel_ptr[sb];
        const uint blk_start = blk * r;
        if (blk_start >= valid_kv) continue;
        const uint blk_end = min(blk_start + r, valid_kv);

        for (uint tp = blk_start + simd_id; tp < blk_end; tp += simd_groups) {
            const ulong tok_idx = head_tok_base + (ulong)tp;
            const ulong kv_base = tok_idx * (ulong)p.head_dim;
            float partial = 0.0f;
            float v_val[8];

            if (KV_FMT == 0) {
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < p.head_dim) {
                        partial += q_reg[c] * k_f32[kv_base + d];
                        v_val[c] = v_f32[kv_base + d];
                    } else {
                        v_val[c] = 0.0f;
                    }
                }
            } else {
                const float ks = k_scales[tok_idx];
                const float vs = v_scales[tok_idx];
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < p.head_dim) {
                        partial += q_reg[c] * ((float)k_i8[kv_base + d] * ks);
                        v_val[c] = (float)v_i8[kv_base + d] * vs;
                    } else {
                        v_val[c] = 0.0f;
                    }
                }
            }
            const float score = simd_sum(partial);
            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) acc[c] = v_val[c];
                sg_active = true;
            } else if (score > sg_max) {
                const float factor = exp(sg_max - score);
                sg_sum = sg_sum * factor + 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) acc[c] = acc[c] * factor + v_val[c];
                sg_max = score;
            } else {
                const float w = exp(score - sg_max);
                sg_sum += w;
                for (uint c = 0u; c < num_chunks; ++c) acc[c] += w * v_val[c];
            }
        }
    }

    if (simd_lane == 0u) {
        sh.tg_max[simd_id] = sg_active ? sg_max : -FLT_MAX;
        sh.tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float global_max = -FLT_MAX;
    for (uint s = 0u; s < simd_groups; ++s) global_max = max(global_max, sh.tg_max[s]);

    if (simd_lane == 0u) {
        const float sm = sh.tg_max[simd_id];
        const float factor = (sh.tg_sum[simd_id] > 0.0f) ? exp(sm - global_max) : 0.0f;
        sh.tg_factor[simd_id] = factor;
        sh.tg_sum[simd_id] *= factor;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        float total_sum = 0.0f;
        for (uint s = 0u; s < simd_groups; ++s) total_sum += sh.tg_sum[s];
        sh.inv_total_sum = (p.num_splits == 1u)
            ? ((total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f)
            : 1.0f;
        if (p.num_splits > 1u) {
            partial_ml[part_slot * 2ul + 0ul] = (total_sum > 0.0f) ? global_max : -FLT_MAX;
            partial_ml[part_slot * 2ul + 1ul] = total_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float norm_s = sh.inv_total_sum;

    for (uint c = 0u; c < num_chunks; ++c) {
        sh.tg_acc[simd_id][simd_lane] = acc[c] * sh.tg_factor[simd_id];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const uint d = c * 32u + simd_lane;
            if (d < p.head_dim) {
                float merged = 0.0f;
                for (uint s = 0u; s < simd_groups; ++s) merged += sh.tg_acc[s][simd_lane];
                partial_out[part_out_base + d] = merged * norm_s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen4_qsa_sdpa_splitk_f32(
    device const float* q          [[buffer(0)]],
    device const float* k_cache    [[buffer(1)]],
    device const float* v_cache    [[buffer(2)]],
    device const uint* sel_blocks  [[buffer(3)]],
    device const uint* num_sel     [[buffer(4)]],
    device float* partial_out      [[buffer(5)]],
    device float* partial_ml       [[buffer(6)]],
    constant QsaSdpaParams& p      [[buffer(7)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint simd_groups               [[simdgroups_per_threadgroup]])
{
    threadgroup QsaSplitkShared sh;
    qwen4_qsa_sdpa_splitk_impl<0>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr,
        sel_blocks, num_sel, partial_out, partial_ml, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen4_qsa_sdpa_splitk_i8(
    device const float* q          [[buffer(0)]],
    device const char* k_cache     [[buffer(1)]],
    device const char* v_cache     [[buffer(2)]],
    device const float* k_scales   [[buffer(3)]],
    device const float* v_scales   [[buffer(4)]],
    device const uint* sel_blocks  [[buffer(5)]],
    device const uint* num_sel     [[buffer(6)]],
    device float* partial_out      [[buffer(7)]],
    device float* partial_ml       [[buffer(8)]],
    constant QsaSdpaParams& p      [[buffer(9)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint simd_groups               [[simdgroups_per_threadgroup]])
{
    threadgroup QsaSplitkShared sh;
    qwen4_qsa_sdpa_splitk_impl<1>(
        q, nullptr, nullptr, k_cache, v_cache, k_scales, v_scales,
        sel_blocks, num_sel, partial_out, partial_ml, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen4_qsa_sdpa_splitk_merge(
    device const float* partial_out [[buffer(0)]],
    device const float* partial_ml  [[buffer(1)]],
    device float* out               [[buffer(2)]],
    constant QsaSdpaParams& p       [[buffer(3)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]])
{
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (head >= p.n_heads || q_idx >= p.q_len) return;

    const ulong slot_idx = (ulong)q_idx * (ulong)p.n_heads + (ulong)head;
    const ulong ml_base = slot_idx * (ulong)p.num_splits;
    const ulong out_base = slot_idx * (ulong)p.head_dim;

    float gmax = -FLT_MAX;
    for (uint s = 0u; s < p.num_splits; ++s) {
        gmax = max(gmax, partial_ml[(ml_base + s) * 2ul + 0ul]);
    }
    float gsum = 0.0f;
    float scales[16];
    for (uint s = 0u; s < p.num_splits; ++s) {
        const float sm = partial_ml[(ml_base + s) * 2ul + 0ul];
        const float sl = partial_ml[(ml_base + s) * 2ul + 1ul];
        const float sc = (sl > 0.0f) ? exp(sm - gmax) : 0.0f;
        scales[s] = sc;
        gsum += sl * sc;
    }
    const float inv_gsum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;

    for (uint d = simd_lane; d < p.head_dim; d += 32u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.num_splits; ++s) {
            if (scales[s] > 0.0f) {
                acc += partial_out[(ml_base + s) * (ulong)p.head_dim + (ulong)d] * scales[s];
            }
        }
        out[out_base + d] = acc * inv_gsum;
    }
}

// ============================================================================
// 7. MTP Combine Helper (`hyper[m, c, d] = fc_hid[m, c, d] + fc_emb[m, d]`)
// ============================================================================

kernel void qwen4_mtp_combine(
    device const float* fc_hid [[buffer(0)]],
    device const float* fc_emb [[buffer(1)]],
    device float* hyper_out    [[buffer(2)]],
    constant HcMixParams& p    [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;

    const float ev = fc_emb[(ulong)m * (ulong)p.d + (ulong)col];
    const ulong base = (ulong)m * (ulong)(p.hc_count * p.d);
    for (uint c = 0u; c < p.hc_count; ++c) {
        const ulong idx = base + (ulong)c * (ulong)p.d + (ulong)col;
        hyper_out[idx] = fc_hid[idx] + ev;
    }
}

// ============================================================================
// 8. GPU Argmax & Single-CB M = 2 Verify-to-MTP Bridge Kernels
// ============================================================================

struct ArgmaxParams {
    uint vocab_size;
    uint m;
    uint _pad0;
    uint _pad1;
};

// Vectorized GPU Argmax (`m` rows, 1 TG of 256 threads per row).
// Eliminates 1-2 MB scalar CPU logit scans and enables single-CB Verify+MTP!
kernel void qwen4_argmax_f32(
    device const float* logits [[buffer(0)]],
    device uint* out_tokens    [[buffer(1)]],
    constant ArgmaxParams& p   [[buffer(2)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.m) return;
    device const float* src = logits + (ulong)row * (ulong)p.vocab_size;

    float best_v = -FLT_MAX;
    uint best_i = 0u;
    const uint n4 = p.vocab_size >> 2;
    device const float4* src4 = reinterpret_cast<device const float4*>(src);
    for (uint i = tid; i < n4; i += 256u) {
        const float4 v = src4[i];
        const uint base = i << 2;
        if (v.x > best_v) { best_v = v.x; best_i = base + 0u; }
        if (v.y > best_v) { best_v = v.y; best_i = base + 1u; }
        if (v.z > best_v) { best_v = v.z; best_i = base + 2u; }
        if (v.w > best_v) { best_v = v.w; best_i = base + 3u; }
    }
    for (uint i = (n4 << 2) + tid; i < p.vocab_size; i += 256u) {
        const float v = src[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    // SIMDgroup reduction (deterministic tie-break: smallest index wins)
    const float sg_max = simd_max(best_v);
    const uint sg_idx = simd_min((best_v == sg_max) ? best_i : 0xffffffffu);

    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    if (simd_lane == 0u) {
        tg_v[simd_id] = sg_max;
        tg_i[simd_id] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lv = (simd_lane < 8u) ? tg_v[simd_lane] : -FLT_MAX;
        const uint li = (simd_lane < 8u) ? tg_i[simd_lane] : 0xffffffffu;
        const float gm = simd_max(lv);
        const uint gi = simd_min((lv == gm) ? li : 0xffffffffu);
        if (simd_lane == 0u) {
            out_tokens[row] = (gi == 0xffffffffu) ? 0u : gi;
        }
    }
}

struct PenEntry {
    uint token_id;
    uint count_and_prompt; // bits 0..30 = generated count, bit 31 = in_prompt
};

struct DraftPenEntry {
    uint row;
    uint token_id;
    uint count_and_prompt;
    uint _pad;
};

struct ApplyPenaltiesParams {
    uint m;
    uint vocab_size;
    uint num_base;
    uint num_draft;
    float rep_penalty;
    float pres_penalty;
    float freq_penalty;
    uint _pad;
};

static inline void q4_apply_penalty_scalar(
    device float* ptr,
    uint count_and_prompt,
    float rp,
    float pp,
    float fp)
{
    float v = *ptr;
    if (!isfinite(v)) return;
    const uint cnt = count_and_prompt & 0x7fffffffu;
    const bool in_prompt = (count_and_prompt & 0x80000000u) != 0u;
    if (rp != 1.0f && (in_prompt || cnt > 0u)) {
        v = (v > 0.0f) ? (v / rp) : (v * rp);
    }
    if (cnt > 0u) {
        if (pp != 0.0f) v -= pp;
        if (fp != 0.0f) v -= fp * (float)cnt;
    }
    *ptr = v;
}

// Applies exact HF repetition_penalty + OpenAI presence/frequency penalties in-place on [M, V] verify logits.
// Base entries exclude draft tokens (so each base token is identical across all M rows); draft entries
// carry exact per-row `(cnt, in_prompt)` so there are ZERO write conflicts!
kernel void qwen4_apply_penalties_verify_f32(
    device float* logits                    [[buffer(0)]],
    device const PenEntry* base_entries     [[buffer(1)]],
    device const DraftPenEntry* draft_ents  [[buffer(2)]],
    constant ApplyPenaltiesParams& p        [[buffer(3)]],
    uint gid                                [[thread_position_in_grid]])
{
    const uint total_base = p.num_base * p.m;
    if (gid < total_base) {
        const uint row = gid / p.num_base;
        const uint bi = gid - row * p.num_base;
        const PenEntry e = base_entries[bi];
        if (e.token_id < p.vocab_size) {
            q4_apply_penalty_scalar(
                logits + (ulong)row * (ulong)p.vocab_size + (ulong)e.token_id,
                e.count_and_prompt,
                p.rep_penalty,
                p.pres_penalty,
                p.freq_penalty);
        }
    }
    if (gid < p.num_draft) {
        const DraftPenEntry de = draft_ents[gid];
        if (de.row < p.m && de.token_id < p.vocab_size) {
            q4_apply_penalty_scalar(
                logits + (ulong)de.row * (ulong)p.vocab_size + (ulong)de.token_id,
                de.count_and_prompt,
                p.rep_penalty,
                p.pres_penalty,
                p.freq_penalty);
        }
    }
}

struct TopKSplitVParams {
    uint m;
    uint vocab_size;
    uint top_k;      // 1..64
    uint num_splits; // 8
};

// Stage 1 of spill-free Split-V GPU Top-K (64 TGs for M=8!):
// 1) Vectorized register pass checks finiteness + computes per-thread maxima (256 threads).
// 2) Exact K-th largest of 256 per-thread maxima yields a mathematically guaranteed lower bound `cutoff`.
// 3) Collects all slice elements >= cutoff into TG SRAM (<= 512) and extracts exact top-K (val desc, id asc).
// Sets part_flags bit 0 on non-finite logit, bit 1 on pathological tie overflow (> 512 cands) for CPU fallback.
// Grid: (num_splits, m, 1), TG: (256, 1, 1).
kernel void qwen4_topk_splitv_stage1_f32(
    device const float* logits   [[buffer(0)]],
    device uint* part_ids        [[buffer(1)]], // [m, num_splits, top_k]
    device float* part_vals      [[buffer(2)]], // [m, num_splits, top_k]
    device uint* part_flags      [[buffer(3)]], // [m, num_splits]
    constant TopKSplitVParams& p [[buffer(4)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint split = tg_id.x;
    const uint row = tg_id.y;
    const uint K = p.top_k;
    if (row >= p.m || split >= p.num_splits || K == 0u || K > 64u) return;

    const uint chunk = (p.vocab_size + p.num_splits - 1u) / p.num_splits;
    const uint v_beg = split * chunk;
    const uint v_end = min(v_beg + chunk, p.vocab_size);
    const ulong out_base = ((ulong)row * (ulong)p.num_splits + (ulong)split) * (ulong)K;

    if (v_beg >= v_end) {
        if (tid == 0u) part_flags[row * p.num_splits + split] = 0u;
        for (uint r = tid; r < K; r += 256u) {
            part_ids[out_base + r] = 0xffffffffu;
            part_vals[out_base + r] = -INFINITY;
        }
        return;
    }

    device const float* src = logits + (ulong)row * (ulong)p.vocab_size;

    // Pass 1: finiteness check + per-thread maximum
    float t_max_v = -INFINITY;
    uint t_max_id = 0xffffffffu;
    uint local_nf = 0u;
    for (uint v = v_beg + tid; v < v_end; v += 256u) {
        const float lv = src[v];
        if (!isfinite(lv)) {
            local_nf = 1u;
        } else if (lv > t_max_v || (lv == t_max_v && v < t_max_id)) {
            t_max_v = lv;
            t_max_id = v;
        }
    }

    threadgroup uint tg_nf[8];
    threadgroup float red_v[8];
    threadgroup uint red_id[8];
    threadgroup float win_v_sh;
    threadgroup uint win_id_sh;
    threadgroup atomic_uint cand_cnt;
    threadgroup float cand_v[512];
    threadgroup uint cand_id[512];

    const uint sg_nf = simd_max(local_nf);
    if (simd_lane == 0u) tg_nf[simd_id] = sg_nf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint any_nf = tg_nf[0] | tg_nf[1] | tg_nf[2] | tg_nf[3] | tg_nf[4] | tg_nf[5] | tg_nf[6] | tg_nf[7];
    if (any_nf != 0u) {
        if (tid == 0u) part_flags[row * p.num_splits + split] = 1u;
        return;
    }

    // Find exact K-th largest among the 256 per-thread maxima -> guaranteed lower bound `cutoff`
    float my_v = t_max_v;
    uint my_id = t_max_id;
    float cutoff_v = -INFINITY;
    uint cutoff_id = 0xffffffffu;
    const uint k_bound = min(K, min(256u, v_end - v_beg));

    for (uint r = 0u; r < k_bound; ++r) {
        const float sm = simd_max(my_v);
        const uint si = simd_min((my_v == sm) ? my_id : 0xffffffffu);
        if (simd_lane == 0u) {
            red_v[simd_id] = sm;
            red_id[simd_id] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float lv = (simd_lane < 8u) ? red_v[simd_lane] : -INFINITY;
            const uint li = (simd_lane < 8u) ? red_id[simd_lane] : 0xffffffffu;
            const float gm = simd_max(lv);
            const uint gi = simd_min((lv == gm) ? li : 0xffffffffu);
            if (simd_lane == 0u) {
                win_v_sh = gm;
                win_id_sh = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cutoff_v = win_v_sh;
        cutoff_id = win_id_sh;
        if (my_id == cutoff_id) {
            my_v = -INFINITY;
            my_id = 0xffffffffu;
        }
    }

    // Pass 2: collect all elements >= (cutoff_v, cutoff_id) into TG SRAM (<= 512)
    if (tid == 0u) atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint v = v_beg + tid; v < v_end; v += 256u) {
        const float lv = src[v];
        if (lv > cutoff_v || (lv == cutoff_v && v <= cutoff_id)) {
            const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
            if (idx < 512u) {
                cand_v[idx] = lv;
                cand_id[idx] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_cands = atomic_load_explicit(&cand_cnt, memory_order_relaxed);
    if (total_cands > 512u) {
        if (tid == 0u) part_flags[row * p.num_splits + split] = 2u;
        return;
    }
    if (tid == 0u) part_flags[row * p.num_splits + split] = 0u;

    // Extract exact top-K from <= 512 TG candidates (2 regs per thread, ZERO stack spills!)
    float cv0 = (tid < total_cands) ? cand_v[tid] : -INFINITY;
    uint ci0 = (tid < total_cands) ? cand_id[tid] : 0xffffffffu;
    float cv1 = (tid + 256u < total_cands) ? cand_v[tid + 256u] : -INFINITY;
    uint ci1 = (tid + 256u < total_cands) ? cand_id[tid + 256u] : 0xffffffffu;

    for (uint r = 0u; r < K; ++r) {
        const bool pick1 = (cv1 > cv0) || (cv1 == cv0 && ci1 < ci0);
        const float bv = pick1 ? cv1 : cv0;
        const uint bi = pick1 ? ci1 : ci0;

        const float sm = simd_max(bv);
        const uint si = simd_min((bv == sm) ? bi : 0xffffffffu);
        if (simd_lane == 0u) {
            red_v[simd_id] = sm;
            red_id[simd_id] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float lv = (simd_lane < 8u) ? red_v[simd_lane] : -INFINITY;
            const uint li = (simd_lane < 8u) ? red_id[simd_lane] : 0xffffffffu;
            const float gm = simd_max(lv);
            const uint gi = simd_min((lv == gm) ? li : 0xffffffffu);
            if (simd_lane == 0u) {
                win_v_sh = gm;
                win_id_sh = gi;
                part_ids[out_base + r] = gi;
                part_vals[out_base + r] = gm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint w = win_id_sh;
        if (ci0 == w) { cv0 = -INFINITY; ci0 = 0xffffffffu; }
        if (ci1 == w) { cv1 = -INFINITY; ci1 = 0xffffffffu; }
    }
}

// Stage 2 of Split-V GPU Top-K: merges `num_splits * K <= 512` candidates into exact `[m, top_k]`!
// Grid: (1, m, 1), TG: (256, 1, 1).
kernel void qwen4_topk_splitv_stage2_f32(
    device const uint* part_ids  [[buffer(0)]], // [m, num_splits, top_k]
    device const float* part_vals[[buffer(1)]], // [m, num_splits, top_k]
    device const uint* part_flags[[buffer(2)]], // [m, num_splits]
    device uint* out_ids         [[buffer(3)]], // [m, top_k]
    device float* out_vals       [[buffer(4)]], // [m, top_k]
    device uint* out_flags       [[buffer(5)]], // [m]
    constant TopKSplitVParams& p [[buffer(6)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.y;
    const uint K = p.top_k;
    if (row >= p.m || K == 0u || K > 64u) return;

    uint flags = 0u;
    for (uint s = 0u; s < p.num_splits; ++s) {
        flags |= part_flags[row * p.num_splits + s];
    }
    if (tid == 0u) out_flags[row] = flags;
    if (flags != 0u) return;

    const uint total = p.num_splits * K;
    const ulong in_base = (ulong)row * (ulong)total;
    const ulong out_base = (ulong)row * (ulong)K;

    float cv0 = (tid < total) ? part_vals[in_base + tid] : -INFINITY;
    uint ci0 = (tid < total) ? part_ids[in_base + tid] : 0xffffffffu;
    float cv1 = (tid + 256u < total) ? part_vals[in_base + tid + 256u] : -INFINITY;
    uint ci1 = (tid + 256u < total) ? part_ids[in_base + tid + 256u] : 0xffffffffu;

    threadgroup float red_v[8];
    threadgroup uint red_id[8];
    threadgroup uint win_id_sh;

    for (uint r = 0u; r < K; ++r) {
        const bool pick1 = (cv1 > cv0) || (cv1 == cv0 && ci1 < ci0);
        const float bv = pick1 ? cv1 : cv0;
        const uint bi = pick1 ? ci1 : ci0;

        const float sm = simd_max(bv);
        const uint si = simd_min((bv == sm) ? bi : 0xffffffffu);
        if (simd_lane == 0u) {
            red_v[simd_id] = sm;
            red_id[simd_id] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float lv = (simd_lane < 8u) ? red_v[simd_lane] : -INFINITY;
            const uint li = (simd_lane < 8u) ? red_id[simd_lane] : 0xffffffffu;
            const float gm = simd_max(lv);
            const uint gi = simd_min((lv == gm) ? li : 0xffffffffu);
            if (simd_lane == 0u) {
                win_id_sh = gi;
                out_ids[out_base + r] = gi;
                out_vals[out_base + r] = gm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint w = win_id_sh;
        if (ci0 == w) { cv0 = -INFINITY; ci0 = 0xffffffffu; }
        if (ci1 == w) { cv1 = -INFINITY; ci1 = 0xffffffffu; }
    }
}

struct MtpBridgeParams {
    uint hc_dim;
    uint draft_tok;
    uint _pad0;
    uint _pad1;
};

// Bridges Verify(M=2)+Argmax -> MTP(M=2) inside a SINGLE compute encoder:
// - Writes `tok_buf[0] = argmax[0]`, `tok_buf[1] = argmax[1]`, `argmax[3] = (argmax[0] == draft_tok ? 1 : 0)`
// - Saves `last_pre_mixer_hyper` from `hyper_buf[accepted]` so session state remains 100% consistent!
kernel void qwen4_mtp_prepare_m2_from_verify(
    device uint* argmax_buf          [[buffer(0)]], // [4]: [0]=tok0, [1]=tok1, [2]=next_draft, [3]=accepted
    device uint* tok_buf             [[buffer(1)]], // [2]
    device const float* hyper_buf    [[buffer(2)]], // [2, hc_dim]
    device float* last_hyper         [[buffer(3)]], // [hc_dim]
    constant MtpBridgeParams& p      [[buffer(4)]],
    uint gid                         [[thread_position_in_grid]])
{
    const uint t0 = argmax_buf[0];
    const uint acc = (t0 == p.draft_tok) ? 1u : 0u;
    if (gid == 0u) {
        tok_buf[0] = t0;
        tok_buf[1] = argmax_buf[1];
        argmax_buf[3] = acc;
    }
    if (gid < p.hc_dim) {
        last_hyper[gid] = hyper_buf[(ulong)acc * (ulong)p.hc_dim + (ulong)gid];
    }
}

// Selects MTP output row `accepted ? 1 : 0` into `hyper_buf[0]` and `mtp_prev_hyper` before single-row `mtp.hc_mixer`!
kernel void qwen4_mtp_select_row_hyper(
    device const uint* argmax_buf    [[buffer(0)]], // [4]: [3]=accepted
    device float* hyper_buf          [[buffer(1)]], // [2, hc_dim]
    device float* mtp_prev_hyper     [[buffer(2)]], // [hc_dim]
    constant MtpBridgeParams& p      [[buffer(3)]],
    uint gid                         [[thread_position_in_grid]])
{
    if (gid >= p.hc_dim) return;
    const uint acc = argmax_buf[3];
    const float v = hyper_buf[(ulong)acc * (ulong)p.hc_dim + (ulong)gid];
    if (acc != 0u) {
        hyper_buf[gid] = v;
    }
    mtp_prev_hyper[gid] = v;
}
