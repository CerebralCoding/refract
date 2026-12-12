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

    const uint blocks_in_grp = p.group_size >> 8;
    const uint grp_col_base = grp * p.group_size;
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

    const uint blocks_in_grp = p.group_size >> 8;
    const uint grp_col_base = grp * p.group_size;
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
    uint down_rows;  // lowrank + (use_combine ? hc_count : 0)
    uint hc_dim;     // hc_count * D
    uint num_blocks; // hc_dim / 256
    uint lowrank;    // 256
    uint hc_count;   // 4
    uint use_combine;
    uint m;
    uint seed;
};

// Fused M = 1 HINT8 `hc.down` + `silu(v/hc)` + `2*sigmoid(v/hc)` (2 rows/SG, pre-rotated `normed_rot`).
// Grid: (ceil(down_rows / 8), 1, 1), TG: (128, 1, 1).
kernel void qwen4_hc_down_act_h8_mv_f32(
    device const float* normed_rot [[buffer(0)]],
    device const char* w           [[buffer(1)]],
    device const float* scales     [[buffer(2)]], // [num_blocks, down_rows]
    device float* low_out          [[buffer(3)]],
    device float* inject_out       [[buffer(4)]],
    constant HcDownMvParams& p     [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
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
    for (uint g = 0u; g < p.num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < p.num_blocks) {
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
            const float4 xv0 = x4[x_off + 0u];
            const float4 xv1 = x4[x_off + 1u];
            const float4 xv2 = x4[x_off + 2u];
            const float4 xv3 = x4[x_off + 3u];
            const uint w_idx = (bg << 4) + lane_in_blk;
            const ulong s_off = (ulong)bg * (ulong)p.down_rows;
            acc0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_u4[w_idx]), scales[s_off + r0], acc0);
            if (has_r1) {
                acc1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_u4[w_idx]), scales[s_off + r1], acc1);
            }
        }
    }

    const float inv_hc = 1.0f / (float)p.hc_count;
    const float v0 = simd_reduce_sum_xor(acc0) * inv_hc;
    if (simd_lane == 0u) {
        if (r0 < p.lowrank) low_out[r0] = fast_silu(v0);
        else if (p.use_combine) inject_out[r0 - p.lowrank] = 2.0f * fast_sigmoid(v0);
    }
    if (has_r1) {
        const float v1 = simd_reduce_sum_xor(acc1) * inv_hc;
        if (simd_lane == 0u) {
            if (r1 < p.lowrank) low_out[r1] = fast_silu(v1);
            else if (p.use_combine) inject_out[r1 - p.lowrank] = 2.0f * fast_sigmoid(v1);
        }
    }
}

// Fused Small-M (M = 2..4) HINT8 `hc.down` + activation (reads `w` ONCE across all M tokens!).
// Grid: (ceil(down_rows / 4), 1, 1), TG: (128, 1, 1).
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
    const uint row = tg_id * 4u + simd_id;
    if (row >= p.down_rows) return;

    const uint M = p.m;
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const uint4* w_u4 = reinterpret_cast<device const uint4*>(w + (ulong)row * (ulong)p.hc_dim);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint g = 0u; g < p.num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < p.num_blocks) {
            const uint4 wv = w_u4[(bg << 4) + lane_in_blk];
            const float sc = scales[(ulong)bg * (ulong)p.down_rows + (ulong)row];
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define HCD_SM(COND, MI, AV) \
            if (COND) { \
                device const float4* xm = reinterpret_cast<device const float4*>(normed_rot + (ulong)(MI) * (ulong)p.hc_dim); \
                AV = fma(dot_f32x16_u4(xm[x_off], xm[x_off + 1u], xm[x_off + 2u], xm[x_off + 3u], wv), sc, AV); \
            }
            HCD_SM(true, 0u, a0);
            HCD_SM(M > 1u, 1u, a1);
            HCD_SM(M > 2u, 2u, a2);
            HCD_SM(M > 3u, 3u, a3);
#undef HCD_SM
        }
    }

    const float inv_hc = 1.0f / (float)p.hc_count;
    const float v0 = simd_reduce_sum_xor(a0) * inv_hc;
    const float v1 = (M > 1u) ? simd_reduce_sum_xor(a1) * inv_hc : 0.0f;
    const float v2 = (M > 2u) ? simd_reduce_sum_xor(a2) * inv_hc : 0.0f;
    const float v3 = (M > 3u) ? simd_reduce_sum_xor(a3) * inv_hc : 0.0f;
    if (simd_lane == 0u) {
#define HCD_WR(COND, MI, V) \
        if (COND) { \
            if (row < p.lowrank) low_out[(ulong)(MI) * (ulong)p.lowrank + (ulong)row] = fast_silu(V); \
            else if (p.use_combine) inject_out[(ulong)(MI) * (ulong)p.hc_count + (ulong)(row - p.lowrank)] = 2.0f * fast_sigmoid(V); \
        }
        HCD_WR(true, 0u, v0);
        HCD_WR(M > 1u, 1u, v1);
        HCD_WR(M > 2u, 2u, v2);
        HCD_WR(M > 3u, 3u, v3);
#undef HCD_WR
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

// Fused M = 1 HINT8 `hc.up` (inline TG FWHT-256 of `hc_low` when lowrank==256!) + `sigmoid * normed` + reduce -> `mixed`!
// Eliminates separate rotate dispatch + `hc_up` write/read + `hc_mix_reduce` dispatch!
// Grid: (ceil(D / 4), 1, 1), TG: (128, 1, 1).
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
    const uint col = tg_id * 4u + simd_id;
    const uint hc_dim = p.hc_count * p.d;

    // Inline TG signed FWHT-256 of `hc_low` (lowrank == 256 -> 1 KB TG memory, 1 SG in ~10 cycles!)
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
    if (col >= p.d) return;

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
            const float d = (dot(x0, w0) + dot(x1, w1)) * s_up[up_row];
            const float up_val = simd_reduce_sum_xor(d);
            if (simd_lane == 0u) {
                mixed_acc += fast_sigmoid(up_val) * normed[up_row];
            }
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
    if (simd_lane == 0u) {
        mixed_out[col] = mixed_acc / (float)p.hc_count;
    }
}

// Fused Small-M (M = 2..4) HINT8 `hc.up` (inline TG FWHT-256 of `hc_low[0..M-1]`) + `sigmoid * normed` + reduce!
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
    const uint col = tg_id * 4u + simd_id;
    const uint hc_dim = p.hc_count * p.d;

    threadgroup float low_rot[4][256];
    if (p.lowrank == 256u) {
        if (simd_id < M) {
            const uint base = simd_lane * 8u;
            device const float* src = hc_low + (ulong)simd_id * 256ul + (ulong)base;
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
            *reinterpret_cast<threadgroup float4*>(&low_rot[simd_id][base]) = float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<threadgroup float4*>(&low_rot[simd_id][base + 4u]) = float4(v[4], v[5], v[6], v[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col >= p.d) return;

    float ma0 = 0.0f, ma1 = 0.0f, ma2 = 0.0f, ma3 = 0.0f;
    if (p.lowrank == 256u) {
        const uint off8 = simd_lane * 8u;
        const float4 x0_0 = *reinterpret_cast<threadgroup const float4*>(&low_rot[0][off8]);
        const float4 x0_1 = *reinterpret_cast<threadgroup const float4*>(&low_rot[0][off8 + 4u]);
        const float4 x1_0 = (M > 1u) ? *reinterpret_cast<threadgroup const float4*>(&low_rot[1][off8]) : float4(0.0f);
        const float4 x1_1 = (M > 1u) ? *reinterpret_cast<threadgroup const float4*>(&low_rot[1][off8 + 4u]) : float4(0.0f);
        const float4 x2_0 = (M > 2u) ? *reinterpret_cast<threadgroup const float4*>(&low_rot[2][off8]) : float4(0.0f);
        const float4 x2_1 = (M > 2u) ? *reinterpret_cast<threadgroup const float4*>(&low_rot[2][off8 + 4u]) : float4(0.0f);
        const float4 x3_0 = (M > 3u) ? *reinterpret_cast<threadgroup const float4*>(&low_rot[3][off8]) : float4(0.0f);
        const float4 x3_1 = (M > 3u) ? *reinterpret_cast<threadgroup const float4*>(&low_rot[3][off8 + 4u]) : float4(0.0f);

        for (uint c = 0u; c < p.hc_count; ++c) {
            const uint up_row = c * p.d + col;
            device const char* wp = w_up + (ulong)up_row * 256ul + (ulong)off8;
            const float4 w0 = float4(*reinterpret_cast<device const char4*>(wp));
            const float4 w1 = float4(*reinterpret_cast<device const char4*>(wp + 4u));
            const float sc = s_up[up_row];

            const float u0 = simd_reduce_sum_xor((dot(x0_0, w0) + dot(x0_1, w1)) * sc);
            const float u1 = (M > 1u) ? simd_reduce_sum_xor((dot(x1_0, w0) + dot(x1_1, w1)) * sc) : 0.0f;
            const float u2 = (M > 2u) ? simd_reduce_sum_xor((dot(x2_0, w0) + dot(x2_1, w1)) * sc) : 0.0f;
            const float u3 = (M > 3u) ? simd_reduce_sum_xor((dot(x3_0, w0) + dot(x3_1, w1)) * sc) : 0.0f;
            if (simd_lane == 0u) {
                ma0 += fast_sigmoid(u0) * normed[up_row];
                if (M > 1u) ma1 += fast_sigmoid(u1) * normed[(ulong)hc_dim + (ulong)up_row];
                if (M > 2u) ma2 += fast_sigmoid(u2) * normed[(ulong)(2u * hc_dim) + (ulong)up_row];
                if (M > 3u) ma3 += fast_sigmoid(u3) * normed[(ulong)(3u * hc_dim) + (ulong)up_row];
            }
        }
    }
    if (simd_lane == 0u) {
        const float inv_hc = 1.0f / (float)p.hc_count;
        mixed_out[col] = ma0 * inv_hc;
        if (M > 1u) mixed_out[(ulong)p.d + (ulong)col] = ma1 * inv_hc;
        if (M > 2u) mixed_out[(ulong)(2u * p.d) + (ulong)col] = ma2 * inv_hc;
        if (M > 3u) mixed_out[(ulong)(3u * p.d) + (ulong)col] = ma3 * inv_hc;
    }
}

struct HcDownActParams {
    uint seq_len;
    uint lowrank;
    uint hc_count;
    uint use_combine;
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
    const float v = down_in[(ulong)m * (ulong)down_dim + (ulong)col] * inv_hc;
    if (col < p.lowrank) {
        low_out[(ulong)m * (ulong)p.lowrank + (ulong)col] = fast_silu(v);
    } else if (p.use_combine) {
        inject_out[(ulong)m * (ulong)p.hc_count + (ulong)(col - p.lowrank)] = 2.0f * fast_sigmoid(v);
    }
}

struct HcMixParams {
    uint seq_len;
    uint d;
    uint hc_count;
    uint _pad;
};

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

struct MvHcInjectParams {
    uint n;
    uint k;
    uint num_blocks;
    uint hc_count;
    uint m;
    uint _pad;
};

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
            const float4 xv0 = x4[x_off + 0u];
            const float4 xv1 = x4[x_off + 1u];
            const float4 xv2 = x4[x_off + 2u];
            const float4 xv3 = x4[x_off + 3u];
            const uint w_idx = (bg << 4) + lane_in_blk;
            const ulong s_off = (ulong)bg * (ulong)p.n;
            acc0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_u4[w_idx]), scales[s_off + r0], acc0);
            if (has_r1) {
                acc1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_u4[w_idx]), scales[s_off + r1], acc1);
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

// Fused Small-M (M = 2..4) HINT8 pre-rotated `out_proj` / `o_proj` + HyperConnection inject!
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
    for (uint j = simd_lane * 4u; j < p.d; j += 128u) {
        const ushort4 gb = *reinterpret_cast<device const ushort4*>(gw + j);
        const float4 gf = float4(bf16_to_f32(gb.x), bf16_to_f32(gb.y), bf16_to_f32(gb.z), bf16_to_f32(gb.w));
        const float4 xv = *reinterpret_cast<device const float4*>(xm + j);
        acc += dot(gf, xv);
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
};

// M = 1 (or generic small-M) 2-row/SG HINT8 pre-rotated MoE gate + up + SiLU*up.
// Grid: (ceil(moe_ff / 8), top_k, M), TG: (128, 1, 1).
kernel void qwen4_moe_gate_up_silu_h8(
    device const float* x_rot      [[buffer(0)]], // [M, D] pre-rotated
    device const uint* topk_idx    [[buffer(1)]], // [M, top_k]
    device const char* gate_w      [[buffer(2)]], // [E, moe_ff, D]
    device const float* gate_s     [[buffer(3)]], // [E, d_blocks, moe_ff]
    device const char* up_w        [[buffer(4)]], // [E, moe_ff, D]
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
    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * (ulong)p.d;
    const ulong exp_s_base = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;

    device const float4* x4 = reinterpret_cast<device const float4*>(x_rot + (ulong)m * (ulong)p.d);
    device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * (ulong)p.d);
    device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * (ulong)p.d);
    device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * (ulong)p.d);
    device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * (ulong)p.d);

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;

    for (uint g = 0u; g < p.d_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < p.d_blocks) {
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
            const float4 xv0 = x4[x_off + 0u];
            const float4 xv1 = x4[x_off + 1u];
            const float4 xv2 = x4[x_off + 2u];
            const float4 xv3 = x4[x_off + 3u];
            const uint w_idx = (bg << 4) + lane_in_blk;
            const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.moe_ff;
            g0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, gw0[w_idx]), gate_s[s_off + r0], g0);
            u0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, uw0[w_idx]), up_s[s_off + r0], u0);
            if (has_r1) {
                g1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, gw1[w_idx]), gate_s[s_off + r1], g1);
                u1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, uw1[w_idx]), up_s[s_off + r1], u1);
            }
        }
    }

    const float sg0 = simd_reduce_sum_xor(g0);
    const float su0 = simd_reduce_sum_xor(u0);
    const float sg1 = has_r1 ? simd_reduce_sum_xor(g1) : 0.0f;
    const float su1 = has_r1 ? simd_reduce_sum_xor(u1) : 0.0f;
    if (simd_lane == 0u) {
        const ulong base = ((ulong)m * (ulong)p.top_k + (ulong)k_slot) * (ulong)p.moe_ff;
        act_out[base + r0] = fast_silu(sg0) * su0;
        if (has_r1) act_out[base + r1] = fast_silu(sg1) * su1;
    }
}

// Fused M = 1 2-row/SG HINT8 pre-rotated MoE down + weighted reduce + shared expert down + HC inject!
// Grid: (ceil(D / 8), 1, 1), TG: (128, 1, 1).
kernel void qwen4_moe_down_inject_h8(
    device const float* moe_act_rot [[buffer(0)]], // [top_k, moe_ff] pre-rotated
    device const uint* topk_idx     [[buffer(1)]], // [top_k]
    device const float* topk_w      [[buffer(2)]], // [top_k]
    device const char* down_w       [[buffer(3)]], // [E, D, moe_ff]
    device const float* down_s      [[buffer(4)]], // [E, ff_blocks, D]
    device const float* sh_act_rot  [[buffer(5)]], // [shared_ff] pre-rotated
    device const float* sh_gate     [[buffer(6)]], // [1]
    device const char* sh_down_w    [[buffer(7)]], // [D, shared_ff]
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

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    float tot0 = 0.0f;
    float tot1 = 0.0f;

    for (uint k_slot = 0u; k_slot < p.top_k; ++k_slot) {
        const uint e = topk_idx[k_slot];
        const float wt = topk_w[k_slot];
        device const float4* a4 = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)k_slot * (ulong)p.moe_ff);
        const ulong exp_w_base = (ulong)e * (ulong)p.d * (ulong)p.moe_ff;
        const ulong exp_s_base = (ulong)e * (ulong)p.ff_blocks * (ulong)p.d;
        device const uint4* dw0 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r0 * (ulong)p.moe_ff);
        device const uint4* dw1 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r1 * (ulong)p.moe_ff);

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint g = 0u; g < p.ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.ff_blocks) {
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                const float4 xv0 = a4[x_off + 0u];
                const float4 xv1 = a4[x_off + 1u];
                const float4 xv2 = a4[x_off + 2u];
                const float4 xv3 = a4[x_off + 3u];
                const uint w_idx = (bg << 4) + lane_in_blk;
                const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.d;
                acc0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, dw0[w_idx]), down_s[s_off + r0], acc0);
                if (has_r1) {
                    acc1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, dw1[w_idx]), down_s[s_off + r1], acc1);
                }
            }
        }
        tot0 = fma(wt, acc0, tot0);
        tot1 = fma(wt, acc1, tot1);
    }

    // Shared expert down
    {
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
// 5a. Small-M (M = 2..4) Deduplicated HINT8 MoE Speculative Verify Kernels
// ============================================================================

kernel void qwen4_moe_smallm_dedup(
    device const uint* topk_idx   [[buffer(0)]],
    device uint* unique_meta      [[buffer(1)]],
    device uint* unique_masks     [[buffer(2)]],
    constant MoeRouterParams& p   [[buffer(3)]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    const uint total = p.m * p.top_k;
    threadgroup uint t_idx[32];
    if (lane < total) t_idx[lane] = topk_idx[lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        uint n_uniq = 0u;
        for (uint i = 0u; i < total; ++i) {
            const uint e = t_idx[i];
            uint found = n_uniq;
            for (uint u = 0u; u < n_uniq; ++u) {
                if (unique_meta[1u + u] == e) {
                    found = u;
                    break;
                }
            }
            if (found == n_uniq) {
                unique_meta[1u + n_uniq] = e;
                unique_masks[n_uniq] = (1u << i);
                n_uniq += 1u;
            } else {
                unique_masks[found] |= (1u << i);
            }
        }
        unique_meta[0] = n_uniq;
    }
}

// Deduplicated Small-M (M = 2..4) 2-row/SG HINT8 pre-rotated MoE gate + up + SiLU*up.
// Each unique active expert is read ONCE across all tokens that selected it!
kernel void qwen4_moe_gate_up_silu_dedup_h8(
    device const float* x_rot       [[buffer(0)]], // [M, D] pre-rotated
    device const uint* unique_meta  [[buffer(1)]],
    device const uint* unique_masks [[buffer(2)]],
    device const char* gate_w       [[buffer(3)]],
    device const float* gate_s      [[buffer(4)]],
    device const char* up_w         [[buffer(5)]],
    device const float* up_s        [[buffer(6)]],
    device float* act_out           [[buffer(7)]], // [M * top_k, moe_ff]
    constant MoeExpertParams& p     [[buffer(8)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint u = tg_id.y;
    const uint n_uniq = unique_meta[0];
    if (u >= n_uniq) return;

    const uint r0 = tg_id.x * 8u + simd_id * 2u;
    if (r0 >= p.moe_ff) return;
    const bool has_r1 = (r0 + 1u < p.moe_ff);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint e = unique_meta[1u + u];
    uint mask = unique_masks[u];
    const uint sl0 = ctz(mask); mask &= (mask - 1u);
    const bool hs1 = (mask != 0u);
    const uint sl1 = hs1 ? ctz(mask) : sl0; mask &= (mask - 1u);
    const bool hs2 = (mask != 0u);
    const uint sl2 = hs2 ? ctz(mask) : sl0; mask &= (mask - 1u);
    const bool hs3 = (mask != 0u);
    const uint sl3 = hs3 ? ctz(mask) : sl0;

    const uint m0 = sl0 / p.top_k;
    const uint m1 = sl1 / p.top_k;
    const uint m2 = sl2 / p.top_k;
    const uint m3 = sl3 / p.top_k;

    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * (ulong)p.d;
    const ulong exp_s_base = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;
    device const uint4* gw0 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r0 * (ulong)p.d);
    device const uint4* uw0 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r0 * (ulong)p.d);
    device const uint4* gw1 = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)r1 * (ulong)p.d);
    device const uint4* uw1 = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)r1 * (ulong)p.d);

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;

    float g0_0 = 0.0f, u0_0 = 0.0f, g1_0 = 0.0f, u1_0 = 0.0f;
    float g0_1 = 0.0f, u0_1 = 0.0f, g1_1 = 0.0f, u1_1 = 0.0f;
    float g0_2 = 0.0f, u0_2 = 0.0f, g1_2 = 0.0f, u1_2 = 0.0f;
    float g0_3 = 0.0f, u0_3 = 0.0f, g1_3 = 0.0f, u1_3 = 0.0f;

    for (uint g = 0u; g < p.d_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < p.d_blocks) {
            const uint w_idx = (bg << 4) + lane_in_blk;
            const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.moe_ff;
            const uint4 wg0 = gw0[w_idx], wu0 = uw0[w_idx];
            const float sg0 = gate_s[s_off + r0], su0 = up_s[s_off + r0];
            const uint4 wg1 = has_r1 ? gw1[w_idx] : wg0;
            const uint4 wu1 = has_r1 ? uw1[w_idx] : wu0;
            const float sg1 = has_r1 ? gate_s[s_off + r1] : 0.0f;
            const float su1 = has_r1 ? up_s[s_off + r1] : 0.0f;
            const uint x_off = (bg << 6) + (lane_in_blk << 2);

#define DEDUP_GU_H8(COND, MI, G0, U0, G1, U1) \
            if (COND) { \
                device const float4* xm = reinterpret_cast<device const float4*>(x_rot + (ulong)(MI) * (ulong)p.d); \
                const float4 xv0 = xm[x_off + 0u], xv1 = xm[x_off + 1u], xv2 = xm[x_off + 2u], xv3 = xm[x_off + 3u]; \
                G0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wg0), sg0, G0); \
                U0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wu0), su0, U0); \
                if (has_r1) { \
                    G1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wg1), sg1, G1); \
                    U1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wu1), su1, U1); \
                } \
            }
            DEDUP_GU_H8(true, m0, g0_0, u0_0, g1_0, u1_0);
            DEDUP_GU_H8(hs1,  m1, g0_1, u0_1, g1_1, u1_1);
            DEDUP_GU_H8(hs2,  m2, g0_2, u0_2, g1_2, u1_2);
            DEDUP_GU_H8(hs3,  m3, g0_3, u0_3, g1_3, u1_3);
#undef DEDUP_GU_H8
        }
    }

#define DEDUP_GU_WR(COND, SL, G0, U0, G1, U1) \
    if (COND) { \
        const float fg0 = simd_reduce_sum_xor(G0), fu0 = simd_reduce_sum_xor(U0); \
        const float fg1 = has_r1 ? simd_reduce_sum_xor(G1) : 0.0f; \
        const float fu1 = has_r1 ? simd_reduce_sum_xor(U1) : 0.0f; \
        if (simd_lane == 0u) { \
            const ulong base = (ulong)(SL) * (ulong)p.moe_ff; \
            act_out[base + r0] = fast_silu(fg0) * fu0; \
            if (has_r1) act_out[base + r1] = fast_silu(fg1) * fu1; \
        } \
    }
    DEDUP_GU_WR(true, sl0, g0_0, u0_0, g1_0, u1_0);
    DEDUP_GU_WR(hs1,  sl1, g0_1, u0_1, g1_1, u1_1);
    DEDUP_GU_WR(hs2,  sl2, g0_2, u0_2, g1_2, u1_2);
    DEDUP_GU_WR(hs3,  sl3, g0_3, u0_3, g1_3, u1_3);
#undef DEDUP_GU_WR
}

// Deduplicated Small-M (M = 2..4) 2-row/SG HINT8 pre-rotated MoE down + shared down + HC inject!
kernel void qwen4_moe_down_inject_dedup_h8(
    device const float* moe_act_rot [[buffer(0)]], // [M * top_k, moe_ff] pre-rotated
    device const uint* unique_meta  [[buffer(1)]],
    device const uint* unique_masks [[buffer(2)]],
    device const float* topk_w      [[buffer(3)]], // [M * top_k]
    device const char* down_w       [[buffer(4)]], // [E, D, moe_ff]
    device const float* down_s      [[buffer(5)]], // [E, ff_blocks, D]
    device const float* sh_act_rot  [[buffer(6)]], // [M, shared_ff] pre-rotated
    device const float* sh_gate     [[buffer(7)]], // [M]
    device const char* sh_down_w    [[buffer(8)]], // [D, shared_ff]
    device const float* sh_down_s   [[buffer(9)]], // [sh_ff_blocks, D]
    device const float* hc_inject   [[buffer(10)]],// [M, hc_count]
    device float* hyper             [[buffer(11)]],// [M, hc_count, D] in-place
    constant MoeExpertParams& p     [[buffer(12)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.d) return;
    const bool has_r1 = (r0 + 1u < p.d);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const uint M = p.m;
    const uint hc_dim = p.hc_count * p.d;
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;

    float t0_0 = 0.0f, t0_1 = 0.0f, t0_2 = 0.0f, t0_3 = 0.0f;
    float t1_0 = 0.0f, t1_1 = 0.0f, t1_2 = 0.0f, t1_3 = 0.0f;

    // 1. Shared expert down (read ONCE across all M tokens!)
    {
        device const uint4* dw0 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r0 * (ulong)p.shared_ff);
        device const uint4* dw1 = reinterpret_cast<device const uint4*>(sh_down_w + (ulong)r1 * (ulong)p.shared_ff);
        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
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
#define SHD_H8(COND, MI, A0, A1) \
                if (COND) { \
                    device const float4* am = reinterpret_cast<device const float4*>(sh_act_rot + (ulong)(MI) * (ulong)p.shared_ff); \
                    const float4 xv0 = am[x_off], xv1 = am[x_off + 1u], xv2 = am[x_off + 2u], xv3 = am[x_off + 3u]; \
                    A0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), sc0, A0); \
                    if (has_r1) A1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), sc1, A1); \
                }
                SHD_H8(true,   0u, s0_0, s1_0);
                SHD_H8(M > 1u, 1u, s0_1, s1_1);
                SHD_H8(M > 2u, 2u, s0_2, s1_2);
                SHD_H8(M > 3u, 3u, s0_3, s1_3);
#undef SHD_H8
            }
        }
        t0_0 = sh_gate[0] * s0_0; t1_0 = sh_gate[0] * s1_0;
        if (M > 1u) { t0_1 = sh_gate[1] * s0_1; t1_1 = sh_gate[1] * s1_1; }
        if (M > 2u) { t0_2 = sh_gate[2] * s0_2; t1_2 = sh_gate[2] * s1_2; }
        if (M > 3u) { t0_3 = sh_gate[3] * s0_3; t1_3 = sh_gate[3] * s1_3; }
    }

    // 2. Deduplicated routed experts
    const uint n_uniq = unique_meta[0];
    for (uint u = 0u; u < n_uniq; ++u) {
        const uint e = unique_meta[1u + u];
        uint mask = unique_masks[u];
        const uint sl0 = ctz(mask); mask &= (mask - 1u);
        const bool hs1 = (mask != 0u);
        const uint sl1 = hs1 ? ctz(mask) : sl0; mask &= (mask - 1u);
        const bool hs2 = (mask != 0u);
        const uint sl2 = hs2 ? ctz(mask) : sl0; mask &= (mask - 1u);
        const bool hs3 = (mask != 0u);
        const uint sl3 = hs3 ? ctz(mask) : sl0;

        const ulong exp_w_base = (ulong)e * (ulong)p.d * (ulong)p.moe_ff;
        const ulong exp_s_base = (ulong)e * (ulong)p.ff_blocks * (ulong)p.d;
        device const uint4* dw0 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r0 * (ulong)p.moe_ff);
        device const uint4* dw1 = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)r1 * (ulong)p.moe_ff);

        float a0_0 = 0.0f, a1_0 = 0.0f;
        float a0_1 = 0.0f, a1_1 = 0.0f;
        float a0_2 = 0.0f, a1_2 = 0.0f;
        float a0_3 = 0.0f, a1_3 = 0.0f;

        for (uint g = 0u; g < p.ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.ff_blocks) {
                const uint w_idx = (bg << 4) + lane_in_blk;
                const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.d;
                const uint4 wv0 = dw0[w_idx];
                const float sc0 = down_s[s_off + r0];
                const uint4 wv1 = has_r1 ? dw1[w_idx] : wv0;
                const float sc1 = has_r1 ? down_s[s_off + r1] : 0.0f;
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define DEDUP_DN_H8(COND, SL, A0, A1) \
                if (COND) { \
                    device const float4* am = reinterpret_cast<device const float4*>(moe_act_rot + (ulong)(SL) * (ulong)p.moe_ff); \
                    const float4 xv0 = am[x_off], xv1 = am[x_off + 1u], xv2 = am[x_off + 2u], xv3 = am[x_off + 3u]; \
                    A0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv0), sc0, A0); \
                    if (has_r1) A1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wv1), sc1, A1); \
                }
                DEDUP_DN_H8(true, sl0, a0_0, a1_0);
                DEDUP_DN_H8(hs1,  sl1, a0_1, a1_1);
                DEDUP_DN_H8(hs2,  sl2, a0_2, a1_2);
                DEDUP_DN_H8(hs3,  sl3, a0_3, a1_3);
#undef DEDUP_DN_H8
            }
        }

#define DEDUP_ACC_TOK(COND, SL, A0, A1) \
        if (COND) { \
            const uint mi = (SL) / p.top_k; \
            const float wt = topk_w[SL]; \
            if (mi == 0u)      { t0_0 = fma(wt, A0, t0_0); t1_0 = fma(wt, A1, t1_0); } \
            else if (mi == 1u) { t0_1 = fma(wt, A0, t0_1); t1_1 = fma(wt, A1, t1_1); } \
            else if (mi == 2u) { t0_2 = fma(wt, A0, t0_2); t1_2 = fma(wt, A1, t1_2); } \
            else               { t0_3 = fma(wt, A0, t0_3); t1_3 = fma(wt, A1, t1_3); } \
        }
        DEDUP_ACC_TOK(true, sl0, a0_0, a1_0);
        DEDUP_ACC_TOK(hs1,  sl1, a0_1, a1_1);
        DEDUP_ACC_TOK(hs2,  sl2, a0_2, a1_2);
        DEDUP_ACC_TOK(hs3,  sl3, a0_3, a1_3);
#undef DEDUP_ACC_TOK
    }

    const float v0_0 = simd_reduce_sum_xor(t0_0), v1_0 = has_r1 ? simd_reduce_sum_xor(t1_0) : 0.0f;
    const float v0_1 = (M > 1u) ? simd_reduce_sum_xor(t0_1) : 0.0f, v1_1 = (M > 1u && has_r1) ? simd_reduce_sum_xor(t1_1) : 0.0f;
    const float v0_2 = (M > 2u) ? simd_reduce_sum_xor(t0_2) : 0.0f, v1_2 = (M > 2u && has_r1) ? simd_reduce_sum_xor(t1_2) : 0.0f;
    const float v0_3 = (M > 3u) ? simd_reduce_sum_xor(t0_3) : 0.0f, v1_3 = (M > 3u && has_r1) ? simd_reduce_sum_xor(t1_3) : 0.0f;

    if (simd_lane == 0u) {
        for (uint c = 0u; c < p.hc_count; ++c) {
            const float iv0 = hc_inject[c];
            hyper[(ulong)c * (ulong)p.d + (ulong)r0] += iv0 * v0_0;
            if (has_r1) hyper[(ulong)c * (ulong)p.d + (ulong)r1] += iv0 * v1_0;
            if (M > 1u) {
                const float iv1 = hc_inject[p.hc_count + c];
                hyper[(ulong)hc_dim + (ulong)c * (ulong)p.d + (ulong)r0] += iv1 * v0_1;
                if (has_r1) hyper[(ulong)hc_dim + (ulong)c * (ulong)p.d + (ulong)r1] += iv1 * v1_1;
            }
            if (M > 2u) {
                const float iv2 = hc_inject[2u * p.hc_count + c];
                hyper[(ulong)(2u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)r0] += iv2 * v0_2;
                if (has_r1) hyper[(ulong)(2u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)r1] += iv2 * v1_2;
            }
            if (M > 3u) {
                const float iv3 = hc_inject[3u * p.hc_count + c];
                hyper[(ulong)(3u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)r0] += iv3 * v0_3;
                if (has_r1) hyper[(ulong)(3u * hc_dim) + (ulong)c * (ulong)p.d + (ulong)r1] += iv3 * v1_3;
            }
        }
    }
}

// ============================================================================
// 5b. Batched Prefill Grouped MoE — Native W8A8 INT8 NAX (Zero TG Memory / Zero Barriers!)
// ============================================================================

kernel void qwen4_moe_bucket_sort(
    device const uint* topk_idx  [[buffer(0)]],
    device uint* exp_offsets     [[buffer(1)]],
    device uint* sorted_slots    [[buffer(2)]],
    device uint* slot_to_sorted  [[buffer(3)]],
    constant MoeRouterParams& p  [[buffer(4)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]])
{
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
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
        for (uint e = 0u; e < p.num_experts; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            exp_offsets[e] = running;
            atomic_store_explicit(&cursors[e], running, memory_order_relaxed);
            running += c;
        }
        exp_offsets[p.num_experts] = running;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
// Zero-TG-memory, zero-barrier native `int8_t x int8_t -> int32_t` NAX Grouped MoE Gate + Up + SiLU*Up!
// 4 independent per-SG `32 x 32` `execution_simdgroup` tiles cover `32 x 128` (`BM=32, BN=128, BK=256`).
// `sorted_x_i8` has 32 padded tail rows so `tA.slice<256, 32>` is ALWAYS static & in-bounds!
// Grid: (ceil(moe_ff / 128), num_experts, 1), TG: (128, 1, 1).
kernel void qwen4_moe_grouped_gate_up_silu_w8a8_nax(
    device const int8_t* sorted_x_i8    [[buffer(0)]], // [M * top_k + 32, D]
    device const float* sorted_x_scales [[buffer(1)]], // [d_blocks, M * top_k]
    device const uint* exp_offsets      [[buffer(2)]], // [E + 1]
    device const int8_t* gate_w         [[buffer(3)]], // [E, moe_ff, D]
    device const float* gate_s          [[buffer(4)]], // [E, d_blocks, moe_ff]
    device const int8_t* up_w           [[buffer(5)]], // [E, moe_ff, D]
    device const float* up_s            [[buffer(6)]], // [E, d_blocks, moe_ff]
    device float* sorted_act            [[buffer(7)]], // [M * top_k, moe_ff]
    constant MoeExpertParams& p         [[buffer(8)]],
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]])
{
    constexpr int SG_M = 32;
    constexpr int SG_N = 32;
    constexpr int BLOCK_K = 256;
    constexpr uint16_t MAX_COOP_CAP = 32u;

    const uint e = tg_id.y;
    const uint block_n = tg_id.x * 128u + simd_id * 32u;
    if (e >= p.num_experts || block_n >= p.moe_ff) return;

    const uint start = exp_offsets[e];
    const uint end = exp_offsets[e + 1u];
    if (start >= end) return;

    const uint total_pairs = p.m * p.top_k;
    const int K = (int)p.d;
    const int N = (int)p.moe_ff;
    const ulong exp_w_off = (ulong)e * (ulong)p.moe_ff * (ulong)p.d;
    const ulong exp_s_off = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tA  = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(sorted_x_i8), dextents<int32_t, 2>(K, (int)(total_pairs + 32u)));
    auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(gate_w + exp_w_off), dextents<int32_t, 2>(K, N));
    auto tBu = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(up_w + exp_w_off), dextents<int32_t, 2>(K, N));

    auto sA0 = tA.template slice<BLOCK_K, SG_M>(0, 0);
    auto sB0 = tBg.template slice<BLOCK_K, SG_N>(0, (int)block_n);
    auto cTg = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto cTu = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    const uint16_t cap = min(cTg.get_capacity(), MAX_COOP_CAP);

    for (uint pos = start; pos < end; pos += 32u) {
        const uint cnt = min(32u, end - pos);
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

            const int k0 = (int)(g * 256u);
            auto sA  = tA.template slice<BLOCK_K, SG_M>(k0, (int)pos);
            auto sBg = tBg.template slice<BLOCK_K, SG_N>(k0, (int)block_n);
            auto sBu = tBu.template slice<BLOCK_K, SG_N>(k0, (int)block_n);
            op.run(sA, sBg, cTg);
            op.run(sA, sBu, cTu);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                const bool valid = cTg.is_valid_element(i);
                auto idx = cTg.get_multidimensional_index(i);
                const ushort r = valid ? (ushort)idx[1] : 0u;
                const ushort c = valid ? (ushort)idx[0] : 0u;
                const float xs_v  = simd_shuffle(xs_lane, r);
                const float wsg_v = simd_shuffle(wsg_lane, c);
                const float wsu_v = simd_shuffle(wsu_lane, c);
                if (valid) {
                    acc_g[i] = fma(float(cTg[i]), xs_v * wsg_v, acc_g[i]);
                    acc_u[i] = fma(float(cTu[i]), xs_v * wsu_v, acc_u[i]);
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            if (cTg.is_valid_element(i)) {
                auto idx = cTg.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                const uint c = (uint)idx[0];
                if (r < cnt && block_n + c < p.moe_ff) {
                    sorted_act[(ulong)(pos + r) * (ulong)p.moe_ff + (ulong)(block_n + c)] = fast_silu(acc_g[i]) * acc_u[i];
                }
            }
        }
    }
}

// Zero-TG-memory, zero-barrier native `int8_t x int8_t -> int32_t` NAX Grouped MoE Down Projection!
// Grid: (ceil(D / 128), num_experts, 1), TG: (128, 1, 1).
kernel void qwen4_moe_grouped_down_w8a8_nax(
    device const int8_t* sorted_act_i8     [[buffer(0)]], // [M * top_k + 32, moe_ff]
    device const float* sorted_act_scales  [[buffer(1)]], // [ff_blocks, M * top_k]
    device const uint* exp_offsets         [[buffer(2)]], // [E + 1]
    device const int8_t* down_w            [[buffer(3)]], // [E, D, moe_ff]
    device const float* down_s             [[buffer(4)]], // [E, ff_blocks, D]
    device float* sorted_down              [[buffer(5)]], // [M * top_k, D]
    constant MoeExpertParams& p            [[buffer(6)]],
    uint2 tg_id                            [[threadgroup_position_in_grid]],
    uint simd_lane                         [[thread_index_in_simdgroup]],
    uint simd_id                           [[simdgroup_index_in_threadgroup]])
{
    constexpr int SG_M = 32;
    constexpr int SG_N = 32;
    constexpr int BLOCK_K = 256;
    constexpr uint16_t MAX_COOP_CAP = 32u;

    const uint e = tg_id.y;
    const uint block_n = tg_id.x * 128u + simd_id * 32u;
    if (e >= p.num_experts || block_n >= p.d) return;

    const uint start = exp_offsets[e];
    const uint end = exp_offsets[e + 1u];
    if (start >= end) return;

    const uint total_pairs = p.m * p.top_k;
    const int K = (int)p.moe_ff;
    const int N = (int)p.d;
    const ulong exp_w_off = (ulong)e * (ulong)p.d * (ulong)p.moe_ff;
    const ulong exp_s_off = (ulong)e * (ulong)p.ff_blocks * (ulong)p.d;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(sorted_act_i8), dextents<int32_t, 2>(K, (int)(total_pairs + 32u)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(down_w + exp_w_off), dextents<int32_t, 2>(K, N));

    auto sA0 = tA.template slice<BLOCK_K, SG_M>(0, 0);
    auto sB0 = tB.template slice<BLOCK_K, SG_N>(0, (int)block_n);
    auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    const uint16_t cap = min(cT.get_capacity(), MAX_COOP_CAP);

    for (uint pos = start; pos < end; pos += 32u) {
        const uint cnt = min(32u, end - pos);
        float acc[MAX_COOP_CAP];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < MAX_COOP_CAP; ++i) acc[i] = 0.0f;

        for (uint g = 0u; g < p.ff_blocks; ++g) {
            const float xs_lane = (simd_lane < cnt)
                ? sorted_act_scales[(ulong)g * (ulong)total_pairs + (ulong)(pos + simd_lane)]
                : 0.0f;
            const float ws_lane = down_s[exp_s_off + (ulong)g * (ulong)p.d + (ulong)block_n + simd_lane];

            const int k0 = (int)(g * 256u);
            auto sA = tA.template slice<BLOCK_K, SG_M>(k0, (int)pos);
            auto sB = tB.template slice<BLOCK_K, SG_N>(k0, (int)block_n);
            op.run(sA, sB, cT);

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
                    sorted_down[(ulong)(pos + r) * (ulong)p.d + (ulong)(block_n + c)] = acc[i];
                }
            }
        }
    }
}
#endif

// Baseline non-NAX Grouped MoE HINT8 gate+up+SiLU*up (for Apple7..Apple9 fallback).
kernel void qwen4_moe_grouped_gate_up_silu_h8(
    device const float* x_rot       [[buffer(0)]],
    device const uint* exp_offsets  [[buffer(1)]],
    device const uint* sorted_slots [[buffer(2)]],
    device const char* gate_w       [[buffer(3)]],
    device const float* gate_s      [[buffer(4)]],
    device const char* up_w         [[buffer(5)]],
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

    const ulong exp_w_base = (ulong)e * (ulong)p.moe_ff * (ulong)p.d;
    const ulong exp_s_base = (ulong)e * (ulong)p.d_blocks * (ulong)p.moe_ff;
    device const uint4* gw = reinterpret_cast<device const uint4*>(gate_w + exp_w_base + (ulong)row * (ulong)p.d);
    device const uint4* uw = reinterpret_cast<device const uint4*>(up_w   + exp_w_base + (ulong)row * (ulong)p.d);
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;

    for (uint pos = start; pos < end; ++pos) {
        const uint tok = sorted_slots[pos] / p.top_k;
        device const float4* xm = reinterpret_cast<device const float4*>(x_rot + (ulong)tok * (ulong)p.d);
        float ag = 0.0f, au = 0.0f;
        for (uint g = 0u; g < p.d_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.d_blocks) {
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                const float4 xv0 = xm[x_off], xv1 = xm[x_off + 1u], xv2 = xm[x_off + 2u], xv3 = xm[x_off + 3u];
                const uint w_idx = (bg << 4) + lane_in_blk;
                const ulong s_off = exp_s_base + (ulong)bg * (ulong)p.moe_ff + (ulong)row;
                ag = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, gw[w_idx]), gate_s[s_off], ag);
                au = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, uw[w_idx]), up_s[s_off], au);
            }
        }
        const float fg = simd_reduce_sum_xor(ag);
        const float fu = simd_reduce_sum_xor(au);
        if (simd_lane == 0u) sorted_act[(ulong)pos * (ulong)p.moe_ff + (ulong)row] = fast_silu(fg) * fu;
    }
}

// Baseline non-NAX Grouped MoE HINT8 down projection.
kernel void qwen4_moe_grouped_down_h8(
    device const float* sorted_act_rot [[buffer(0)]],
    device const uint* exp_offsets     [[buffer(1)]],
    device const char* down_w          [[buffer(2)]],
    device const float* down_s         [[buffer(3)]],
    device float* sorted_down          [[buffer(4)]],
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

    const ulong exp_w_base = (ulong)e * (ulong)p.d * (ulong)p.moe_ff;
    const ulong exp_s_base = (ulong)e * (ulong)p.ff_blocks * (ulong)p.d;
    device const uint4* dw = reinterpret_cast<device const uint4*>(down_w + exp_w_base + (ulong)row * (ulong)p.moe_ff);
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;

    for (uint pos = start; pos < end; ++pos) {
        device const float4* am = reinterpret_cast<device const float4*>(sorted_act_rot + (ulong)pos * (ulong)p.moe_ff);
        float acc = 0.0f;
        for (uint g = 0u; g < p.ff_blocks; g += 2u) {
            const uint bg = g + blk_half;
            if (bg < p.ff_blocks) {
                const uint x_off = (bg << 6) + (lane_in_blk << 2);
                const float4 xv0 = am[x_off], xv1 = am[x_off + 1u], xv2 = am[x_off + 2u], xv3 = am[x_off + 3u];
                const uint w_idx = (bg << 4) + lane_in_blk;
                acc = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, dw[w_idx]),
                          down_s[exp_s_base + (ulong)bg * (ulong)p.d + (ulong)row], acc);
            }
        }
        const float val = simd_reduce_sum_xor(acc);
        if (simd_lane == 0u) sorted_down[(ulong)pos * (ulong)p.d + (ulong)row] = val;
    }
}

kernel void qwen4_moe_gather_reduce(
    device const float* sorted_down   [[buffer(0)]],
    device const uint* slot_to_sorted [[buffer(1)]],
    device const float* topk_w        [[buffer(2)]],
    device const float* sh_down_out   [[buffer(3)]],
    device const float* sh_gate       [[buffer(4)]],
    device float* out                 [[buffer(5)]],
    constant MoeExpertParams& p       [[buffer(6)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.m) return;

    float acc = sh_gate[m] * sh_down_out[(ulong)m * (ulong)p.d + (ulong)col];
    for (uint k = 0u; k < p.top_k; ++k) {
        const uint slot = m * p.top_k + k;
        const uint s_pos = slot_to_sorted[slot];
        acc += topk_w[slot] * sorted_down[(ulong)s_pos * (ulong)p.d + (ulong)col];
    }
    out[(ulong)m * (ulong)p.d + (ulong)col] = acc;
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

    if (tid == 0u) {
        uint cur = atomic_load_explicit(&write_cnt, memory_order_relaxed);
        for (uint b = 0u; b < n_complete && cur < K; ++b) {
            const uint bits = as_type<uint>(sc[b]);
            const uint ord = ((bits & 0x80000000u) != 0u) ? (~bits) : (bits ^ 0x80000000u);
            if (ord == prefix_val) {
                out_b[cur++] = b;
            }
        }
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
    float tg_acc[8][32];
};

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
        const uint d0 = simd_lane;
        const float q0 = q[q_base + d0 +   0u] * p.scale;
        const float q1 = q[q_base + d0 +  32u] * p.scale;
        const float q2 = q[q_base + d0 +  64u] * p.scale;
        const float q3 = q[q_base + d0 +  96u] * p.scale;
        const float q4 = q[q_base + d0 + 128u] * p.scale;
        const float q5 = q[q_base + d0 + 160u] * p.scale;
        const float q6 = q[q_base + d0 + 192u] * p.scale;
        const float q7 = q[q_base + d0 + 224u] * p.scale;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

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
                float partial = 0.0f;
                float v0, v1, v2, v3, v4, v5, v6, v7;
                if (KV_FMT == 0) {
                    partial = fma(q0, k_f32[kv_base +   0u], fma(q1, k_f32[kv_base +  32u],
                              fma(q2, k_f32[kv_base +  64u], fma(q3, k_f32[kv_base +  96u],
                              fma(q4, k_f32[kv_base + 128u], fma(q5, k_f32[kv_base + 160u],
                              fma(q6, k_f32[kv_base + 192u], q7 * k_f32[kv_base + 224u])))))));
                    v0 = v_f32[kv_base +   0u]; v1 = v_f32[kv_base +  32u];
                    v2 = v_f32[kv_base +  64u]; v3 = v_f32[kv_base +  96u];
                    v4 = v_f32[kv_base + 128u]; v5 = v_f32[kv_base + 160u];
                    v6 = v_f32[kv_base + 192u]; v7 = v_f32[kv_base + 224u];
                } else {
                    const float ks = k_scales[tok_idx];
                    const float vs = v_scales[tok_idx];
                    partial = (fma(q0, (float)k_i8[kv_base +   0u], fma(q1, (float)k_i8[kv_base +  32u],
                               fma(q2, (float)k_i8[kv_base +  64u], fma(q3, (float)k_i8[kv_base +  96u],
                               fma(q4, (float)k_i8[kv_base + 128u], fma(q5, (float)k_i8[kv_base + 160u],
                               fma(q6, (float)k_i8[kv_base + 192u], q7 * (float)k_i8[kv_base + 224u])))))))) * ks;
                    v0 = (float)v_i8[kv_base +   0u] * vs; v1 = (float)v_i8[kv_base +  32u] * vs;
                    v2 = (float)v_i8[kv_base +  64u] * vs; v3 = (float)v_i8[kv_base +  96u] * vs;
                    v4 = (float)v_i8[kv_base + 128u] * vs; v5 = (float)v_i8[kv_base + 160u] * vs;
                    v6 = (float)v_i8[kv_base + 192u] * vs; v7 = (float)v_i8[kv_base + 224u] * vs;
                }
                const float score = simd_sum(partial);
                if (!sg_active) {
                    sg_max = score;
                    sg_sum = 1.0f;
                    a0 = v0; a1 = v1; a2 = v2; a3 = v3; a4 = v4; a5 = v5; a6 = v6; a7 = v7;
                    sg_active = true;
                } else if (score > sg_max) {
                    const float factor = exp(sg_max - score);
                    sg_sum = sg_sum * factor + 1.0f;
                    a0 = fma(a0, factor, v0); a1 = fma(a1, factor, v1); a2 = fma(a2, factor, v2); a3 = fma(a3, factor, v3);
                    a4 = fma(a4, factor, v4); a5 = fma(a5, factor, v5); a6 = fma(a6, factor, v6); a7 = fma(a7, factor, v7);
                    sg_max = score;
                } else {
                    const float w = exp(score - sg_max);
                    sg_sum += w;
                    a0 = fma(w, v0, a0); a1 = fma(w, v1, a1); a2 = fma(w, v2, a2); a3 = fma(w, v3, a3);
                    a4 = fma(w, v4, a4); a5 = fma(w, v5, a5); a6 = fma(w, v6, a6); a7 = fma(w, v7, a7);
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
            partial_ml[part_slot * 2ul + 0ul] = (total_sum > 0.0f) ? global_max : -FLT_MAX;
            partial_ml[part_slot * 2ul + 1ul] = total_sum;
        }

        const float f_sg = sh.tg_factor[simd_id];
#define MERGE_CHUNK(VAL, OFF) \
        sh.tg_acc[simd_id][simd_lane] = (VAL) * f_sg; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (simd_id == 0u) { \
            float merged = 0.0f; \
            for (uint s = 0u; s < simd_groups; ++s) merged += sh.tg_acc[s][simd_lane]; \
            partial_out[part_out_base + (OFF) + simd_lane] = merged; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup);

        MERGE_CHUNK(a0,   0u); MERGE_CHUNK(a1,  32u); MERGE_CHUNK(a2,  64u); MERGE_CHUNK(a3,  96u);
        MERGE_CHUNK(a4, 128u); MERGE_CHUNK(a5, 160u); MERGE_CHUNK(a6, 192u); MERGE_CHUNK(a7, 224u);
#undef MERGE_CHUNK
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
        partial_ml[part_slot * 2ul + 0ul] = (total_sum > 0.0f) ? global_max : -FLT_MAX;
        partial_ml[part_slot * 2ul + 1ul] = total_sum;
    }

    for (uint c = 0u; c < num_chunks; ++c) {
        sh.tg_acc[simd_id][simd_lane] = acc[c] * sh.tg_factor[simd_id];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const uint d = c * 32u + simd_lane;
            if (d < p.head_dim) {
                float merged = 0.0f;
                for (uint s = 0u; s < simd_groups; ++s) merged += sh.tg_acc[s][simd_lane];
                partial_out[part_out_base + d] = merged;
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
