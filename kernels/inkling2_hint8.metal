#include <metal_stdlib>
#include <metal_simdgroup_matrix>

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define HINT8_HAS_MPP_NAX 1
#else
#define HINT8_HAS_MPP_NAX 0
#endif

using namespace metal;

static constant constexpr float HINT8_DUAL_FP16_LO_SCALE = 2048.0f;
static constant constexpr float HINT8_DUAL_FP16_LO_INV_SCALE = 0.00048828125f; // 2^-11 exact

// ---------------------------------------------------------------------------
// Parameter ABIs (16/32/64-byte aligned, matching src/inkling2/hint8.zig)
// ---------------------------------------------------------------------------

struct ConvertHint8Params {
    uint rows;
    uint cols;
    uint num_blocks; // cols / 256
    uint seed;
};

struct LinearHint8Params {
    uint m;
    uint n;
    uint k;
    uint num_blocks; // k / 256
    uint flags;      // bit 0: has_bias, bit 1: x_padded_m16
    uint seed;
    float softcap;   // > 0 -> softcap * tanh(v / softcap)
    uint _pad0;
};

struct StackedHint8Params {
    uint m;
    uint k;
    uint num_blocks;
    uint num_slices;
    uint slice_rows[4];
    uint scale_offsets[4]; // float element offsets into stacked scales buffer
    uint flags;            // bit 0: contiguous_out, bit 1: padded input, bit 2: BF16 output
    uint seed;
    float softcap;
    uint _pad1;
};

struct OutputTokenMask {
    uint start;
    uint blocked[2];
};

static inline bool output_allowed(uint tok, constant OutputTokenMask& mask) {
    const uint i = tok - mask.start;
    return i >= 64u || ((mask.blocked[i >> 5] >> (i & 31u)) & 1u) == 0u;
}

static inline bool is_nonfinite_bits(float x) {
    return (as_type<uint>(x) & 0x7F800000u) == 0x7F800000u;
}

static inline void consider_output(float value, uint tok, constant OutputTokenMask& mask,
                                   thread float& best_v, thread uint& best_id, thread uint& nf) {
    if (!output_allowed(tok, mask)) return;
    if (is_nonfinite_bits(value)) {
        nf = 1u;
    } else if (value > best_v || (value == best_v && tok < best_id)) {
        best_v = value;
        best_id = tok;
    }
}

struct LmHeadArgmaxHint8Params {
    uint m;
    uint vocab_size;
    uint k;
    uint num_blocks;
    uint num_tgs_per_row;
    uint flags;          // bit 1: x_padded_m16
    uint out_tok_offset;
    float softcap;       // > 0 -> softcap * tanh(v / softcap)
    OutputTokenMask mask;
};

struct LmHeadTopkStatsHint8Params {
    uint m;
    uint vocab_size;
    uint k;
    uint num_tiles_n;
    uint flags;          // bit 1: x_padded_m16
    float inv_temp;
    float softcap;
    OutputTokenMask mask;
    float suppressed_logit;
};

struct LmHeadTopkFromTilesStatsHint8Params {
    uint m;
    uint vocab_size;
    uint top_k;          // 1..128
    uint num_tiles_n;    // ceil(vocab_size / tile_n)
    uint tile_n;         // 64
    float inv_temp;
    uint _pad0;
    uint _pad1;
};

// ---------------------------------------------------------------------------
// Core Math Helpers (Exact Refract HINT8-PC / HINT8-B256 specification)
// ---------------------------------------------------------------------------

static inline float hint8_safe_inv_scale_i8(float amax) {
    return (amax > 0.0f && isfinite(amax)) ? precise::divide(127.0f, max(amax, 1e-20f)) : 0.0f;
}

static inline float hint8_hadamard_sign(uint col, uint seed) {
    uint h = (col ^ seed) * 0x9E3779B1u;
    h ^= (h >> 16u);
    h *= 0x85EBCA6Bu;
    h ^= (h >> 13u);
    return ((h & 1u) != 0u) ? -1.0f : 1.0f;
}

static inline float hint8_bf16_bits_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

static inline float hint8_apply_softcap(float v, float sc) {
    return (sc > 0.0f) ? (sc * tanh(v / sc)) : v;
}

static inline float4 hint8_apply_softcap4(float4 v, float sc) {
    return (sc > 0.0f) ? (sc * tanh(v / sc)) : v;
}

static inline float hint8_simd_sum_xor(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// In-register normalized 256-point radix-2 Walsh-Hadamard transform (H_256 / 16)
// across 1 SIMD-group (32 lanes x 8 floats/lane).
static inline void fwht256_in_register(thread float (&v)[8], uint simd_lane) {
    // Stage 0 (stride 1)
    {
        float t0 = v[0] + v[1], t1 = v[0] - v[1]; v[0] = t0; v[1] = t1;
        float t2 = v[2] + v[3], t3 = v[2] - v[3]; v[2] = t2; v[3] = t3;
        float t4 = v[4] + v[5], t5 = v[4] - v[5]; v[4] = t4; v[5] = t5;
        float t6 = v[6] + v[7], t7 = v[6] - v[7]; v[6] = t6; v[7] = t7;
    }
    // Stage 1 (stride 2)
    {
        float t0 = v[0] + v[2], t2 = v[0] - v[2]; v[0] = t0; v[2] = t2;
        float t1 = v[1] + v[3], t3 = v[1] - v[3]; v[1] = t1; v[3] = t3;
        float t4 = v[4] + v[6], t6 = v[4] - v[6]; v[4] = t4; v[6] = t6;
        float t5 = v[5] + v[7], t7 = v[5] - v[7]; v[5] = t5; v[7] = t7;
    }
    // Stage 2 (stride 4)
    {
        float t0 = v[0] + v[4], t4 = v[0] - v[4]; v[0] = t0; v[4] = t4;
        float t1 = v[1] + v[5], t5 = v[1] - v[5]; v[1] = t1; v[5] = t5;
        float t2 = v[2] + v[6], t6 = v[2] - v[6]; v[2] = t2; v[6] = t6;
        float t3 = v[3] + v[7], t7 = v[3] - v[7]; v[3] = t3; v[7] = t7;
    }
    // Stages 3..7 (strides 8, 16, 32, 64, 128 via simd_shuffle_xor)
    #pragma clang loop unroll(full)
    for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        const bool upper = ((simd_lane & mask) != 0u);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            const float peer = simd_shuffle_xor(v[i], mask);
            v[i] = upper ? (peer - v[i]) : (v[i] + peer);
        }
    }
    // Orthogonal normalization (1 / sqrt(256) = 1/16)
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        v[i] *= 0.0625f;
    }
}

static inline float dot_f32x16_u4(float4 x0, float4 x1, float4 x2, float4 x3, uint4 w16) {
    float s = dot(x0, float4(as_type<char4>(w16.x)));
    s += dot(x1, float4(as_type<char4>(w16.y)));
    s += dot(x2, float4(as_type<char4>(w16.z)));
    s += dot(x3, float4(as_type<char4>(w16.w)));
    return s;
}

static inline void split_dualfp16_f4(float4 v, thread half4& out_hi, thread half4& out_lo) {
    const float4 vc = clamp(v, -65504.0f, 65504.0f);
    const half4 hi = half4(vc);
    const float4 rem = vc - float4(hi);
    out_hi = hi;
    out_lo = half4(rem * HINT8_DUAL_FP16_LO_SCALE);
}

static inline void store_dualfp16_v8(
    thread const float (&v)[8],
    device half* out_dual,
    uint row,
    uint m,
    uint k,
    uint col_base
) {
    (void)m;
    half4 hi0, lo0, hi1, lo1;
    split_dualfp16_f4(float4(v[0], v[1], v[2], v[3]), hi0, lo0);
    split_dualfp16_f4(float4(v[4], v[5], v[6], v[7]), hi1, lo1);
    const size_t hi_off = (size_t)row * (size_t)k + (size_t)col_base;
    const size_t lo_off = (size_t)(8u + row) * (size_t)k + (size_t)col_base;
    *(device packed_half4*)(out_dual + hi_off) = packed_half4(hi0);
    *(device packed_half4*)(out_dual + hi_off + 4u) = packed_half4(hi1);
    *(device packed_half4*)(out_dual + lo_off) = packed_half4(lo0);
    *(device packed_half4*)(out_dual + lo_off + 4u) = packed_half4(lo1);
}

template <typename OutT>
static inline void store_scalar_out(device OutT* dst, size_t idx, float v) {
    dst[idx] = static_cast<OutT>(v);
}

template <typename OutT>
static inline void store_vec4_out(device OutT* dst, float4 v, bool aligned4);

template <>
inline void store_vec4_out<float>(device float* dst, float4 v, bool aligned4) {
    if (aligned4) {
        *reinterpret_cast<device float4*>(dst) = v;
    } else {
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    }
}

template <>
inline void store_vec4_out<bfloat>(device bfloat* dst, float4 v, bool aligned4) {
    const bfloat4 bv = bfloat4(v);
    if (aligned4) {
        *reinterpret_cast<device bfloat4*>(dst) = bv;
    } else {
        dst[0] = bv.x; dst[1] = bv.y; dst[2] = bv.z; dst[3] = bv.w;
    }
}

template <typename InT>
static inline void load_signed_v8(
    device const InT* row_ptr,
    uint col_base,
    uint seed,
    thread float (&v)[8]
);

template <>
inline void load_signed_v8<float>(
    device const float* row_ptr,
    uint col_base,
    uint seed,
    thread float (&v)[8]
) {
    const float4 a4 = float4(*(device const packed_float4*)(row_ptr + col_base));
    const float4 b4 = float4(*(device const packed_float4*)(row_ptr + col_base + 4u));
    v[0] = a4.x * hint8_hadamard_sign(col_base + 0u, seed);
    v[1] = a4.y * hint8_hadamard_sign(col_base + 1u, seed);
    v[2] = a4.z * hint8_hadamard_sign(col_base + 2u, seed);
    v[3] = a4.w * hint8_hadamard_sign(col_base + 3u, seed);
    v[4] = b4.x * hint8_hadamard_sign(col_base + 4u, seed);
    v[5] = b4.y * hint8_hadamard_sign(col_base + 5u, seed);
    v[6] = b4.z * hint8_hadamard_sign(col_base + 6u, seed);
    v[7] = b4.w * hint8_hadamard_sign(col_base + 7u, seed);
}

template <>
inline void load_signed_v8<bfloat>(
    device const bfloat* row_ptr,
    uint col_base,
    uint seed,
    thread float (&v)[8]
) {
    const uint4 raw = *reinterpret_cast<device const uint4*>(row_ptr + col_base);
    const float4 a4 = float4(as_type<bfloat4>(raw.xy));
    const float4 b4 = float4(as_type<bfloat4>(raw.zw));
    v[0] = a4.x * hint8_hadamard_sign(col_base + 0u, seed);
    v[1] = a4.y * hint8_hadamard_sign(col_base + 1u, seed);
    v[2] = a4.z * hint8_hadamard_sign(col_base + 2u, seed);
    v[3] = a4.w * hint8_hadamard_sign(col_base + 3u, seed);
    v[4] = b4.x * hint8_hadamard_sign(col_base + 4u, seed);
    v[5] = b4.y * hint8_hadamard_sign(col_base + 5u, seed);
    v[6] = b4.z * hint8_hadamard_sign(col_base + 6u, seed);
    v[7] = b4.w * hint8_hadamard_sign(col_base + 7u, seed);
}

// ---------------------------------------------------------------------------
// 1. Weight Conversion Kernels: GPU BF16 -> HINT8-PC & HINT8-B256, and HINT8 -> Q4_0
// ---------------------------------------------------------------------------

// Grid = ((rows + 3) / 4, 1, 1), tg = (128, 1, 1): 4 SGs/TG, 1 SG per row.
// Two register-resident passes over L1-cached BF16 row -> zero global scratch!
kernel void convert_bf16_to_hint8_pc(
    device const ushort* src_bf16 [[buffer(0)]],
    device int8_t* dst_i8 [[buffer(1)]],
    device float* dst_scales [[buffer(2)]],
    constant ConvertHint8Params& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint row = tg_id * simd_groups + simd_id;
    if (row >= p.rows) return;
    const ulong row_base = ulong(row) * ulong(p.cols);

    // Pass 1: find row max-abs after signed 256-pt FWHT
    float amax = 0.0f;
    for (uint b = 0u; b < p.num_blocks; ++b) {
        const uint col_base = b * 256u + simd_lane * 8u;
        float v[8];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const uint c = col_base + j;
            v[j] = hint8_bf16_bits_to_f32(src_bf16[row_base + c]) * hint8_hadamard_sign(c, p.seed);
        }
        fwht256_in_register(v, simd_lane);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            amax = max(amax, fabs(v[j]));
        }
    }
    amax = simd_max(amax);
    const float scale = (amax > 0.0f && isfinite(amax)) ? precise::divide(amax, 127.0f) : 0.0f;
    const float inv_scale = hint8_safe_inv_scale_i8(amax);
    if (simd_lane == 0u) dst_scales[row] = scale;

    // Pass 2: rotate & quantize directly to int8 [-127, 127] RNE
    for (uint b = 0u; b < p.num_blocks; ++b) {
        const uint col_base = b * 256u + simd_lane * 8u;
        float v[8];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const uint c = col_base + j;
            v[j] = hint8_bf16_bits_to_f32(src_bf16[row_base + c]) * hint8_hadamard_sign(c, p.seed);
        }
        fwht256_in_register(v, simd_lane);
        const char4 q0 = char4(
            static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f)));
        const char4 q1 = char4(
            static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f)));
        *(device packed_char4*)(dst_i8 + row_base + col_base) = packed_char4(q0);
        *(device packed_char4*)(dst_i8 + row_base + col_base + 4u) = packed_char4(q1);
    }
}

// Block-256 variant: stores block-major scales [num_blocks, rows] f32.
// Grid = (num_blocks, (rows + 3) / 4, 1), tg = (128, 1, 1).
kernel void convert_bf16_to_hint8_b256(
    device const ushort* src_bf16 [[buffer(0)]],
    device int8_t* dst_i8 [[buffer(1)]],
    device float* dst_scales [[buffer(2)]],
    constant ConvertHint8Params& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint b = tg_id.x;
    const uint row = tg_id.y * simd_groups + simd_id;
    if (b >= p.num_blocks || row >= p.rows) return;
    const ulong row_base = ulong(row) * ulong(p.cols);
    const uint col_base = b * 256u + simd_lane * 8u;

    float v[8];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        const uint c = col_base + j;
        v[j] = hint8_bf16_bits_to_f32(src_bf16[row_base + c]) * hint8_hadamard_sign(c, p.seed);
    }
    fwht256_in_register(v, simd_lane);

    float local_max = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) local_max = max(local_max, fabs(v[j]));
    const float amax = simd_max(local_max);
    const float scale = (amax > 0.0f && isfinite(amax)) ? precise::divide(amax, 127.0f) : 0.0f;
    const float inv_scale = hint8_safe_inv_scale_i8(amax);

    const char4 q0 = char4(
        static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f)));
    const char4 q1 = char4(
        static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f)));
    *(device packed_char4*)(dst_i8 + row_base + col_base) = packed_char4(q0);
    *(device packed_char4*)(dst_i8 + row_base + col_base + 4u) = packed_char4(q1);
    if (simd_lane == 0u) {
        dst_scales[ulong(b) * ulong(p.rows) + ulong(row)] = scale;
    }
}

// Reconstructs Q4_0 packed [rows, cols/2] + half scales [rows, cols/32] directly from
// HINT8-PC or HINT8-B256 weights via self-inverse FWHT (so DSpark needs zero BF16 unembed!).
// Packing matches `quantize_bf16_to_q4_0` in `kernels/inkling2.metal`.
// Grid = ((rows + 3) / 4, 1, 1), tg = (128, 1, 1).
template <bool PER_CHANNEL>
static inline void convert_hint8_to_q4_0_impl(
    device const int8_t* w_i8,
    device const float* w_scales,
    device uchar* q4_packed,
    device half* q4_scales,
    constant ConvertHint8Params& p,
    threadgroup float* tg_blk,
    uint tg_id,
    uint simd_lane,
    uint simd_id,
    uint simd_groups
) {
    const uint row = tg_id * simd_groups + simd_id;
    if (row >= p.rows) return;
    const ulong w_row_base = ulong(row) * ulong(p.cols);
    const ulong q_row_base = ulong(row) * ulong(p.cols >> 1);
    const ulong s_row_base = ulong(row) * ulong(p.cols >> 5);
    const float pc_scale = PER_CHANNEL ? w_scales[row] : 0.0f;

    threadgroup float* sg_blk = tg_blk + simd_id * 256u;

    for (uint b = 0u; b < p.num_blocks; ++b) {
        const float sc = PER_CHANNEL ? pc_scale : w_scales[ulong(b) * ulong(p.rows) + ulong(row)];
        const uint col_base = b * 256u + simd_lane * 8u;
        const char4 c0 = char4(*(device const packed_char4*)(w_i8 + w_row_base + col_base));
        const char4 c1 = char4(*(device const packed_char4*)(w_i8 + w_row_base + col_base + 4u));
        float v[8] = {
            float(c0.x) * sc, float(c0.y) * sc, float(c0.z) * sc, float(c0.w) * sc,
            float(c1.x) * sc, float(c1.y) * sc, float(c1.z) * sc, float(c1.w) * sc,
        };
        fwht256_in_register(v, simd_lane);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const uint c = col_base + j;
            sg_blk[simd_lane * 8u + j] = v[j] * hint8_hadamard_sign(c, p.seed);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Quantize 8 group-32 Q4_0 sub-blocks within this 256-element block
        for (uint sub = 0u; sub < 8u; ++sub) {
            const uint g = b * 8u + sub;
            const float val = sg_blk[sub * 32u + simd_lane];
            const float amax = simd_max(fabs(val));
            const half sh = half(amax * (1.0f / 7.0f));
            const float sf = float(sh);
            const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
            const uint q = uint(clamp(int(rint(val * inv)) + 8, 0, 15));
            const uint q_hi = simd_shuffle_down(q, 4u);
            if ((simd_lane & 4u) == 0u) {
                const uint byte_idx = (simd_lane >> 3u) * 4u + (simd_lane & 3u);
                q4_packed[q_row_base + ulong(g) * 16u + byte_idx] = uchar(q | (q_hi << 4u));
            }
            if (simd_lane == 0u) {
                q4_scales[s_row_base + g] = sh;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void convert_hint8_pc_to_q4_0(
    device const int8_t* w_i8 [[buffer(0)]],
    device const float* w_scales [[buffer(1)]],
    device uchar* q4_packed [[buffer(2)]],
    device half* q4_scales [[buffer(3)]],
    constant ConvertHint8Params& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    threadgroup float tg_blk[4 * 256];
    convert_hint8_to_q4_0_impl<true>(w_i8, w_scales, q4_packed, q4_scales, p, tg_blk, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void convert_hint8_b256_to_q4_0(
    device const int8_t* w_i8 [[buffer(0)]],
    device const float* w_scales [[buffer(1)]],
    device uchar* q4_packed [[buffer(2)]],
    device half* q4_scales [[buffer(3)]],
    constant ConvertHint8Params& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    threadgroup float tg_blk[4 * 256];
    convert_hint8_to_q4_0_impl<false>(w_i8, w_scales, q4_packed, q4_scales, p, tg_blk, tg_id, simd_lane, simd_id, simd_groups);
}

// ---------------------------------------------------------------------------
// 2. Activation Rotation & Prep Kernels (F32 & BF16 inputs)
//    - m = 1 decode: rotate -> F32 [M, K]
//    - m = 1..8 verify/lm_head: rotate + Dual-FP16 split -> half [2*M, K]
//    - m = 9..32 PC (9..16 B256): rotate -> half [M, K]
//    - Larger prefill: rotate + per-row INT8 quant -> int8 [M, K] + f32 [M] (or B256)
// ---------------------------------------------------------------------------

template <typename InT>
static inline void rotate_hint8_to_f32_impl(
    device const InT* x,
    device float* out_rot,
    constant LinearHint8Params& params,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id,
    uint simd_groups
) {
    const uint g = tg_id.x;
    const uint row = tg_id.y * simd_groups + simd_id;
    if (g >= params.num_blocks || row >= params.m) return;
    const uint col_base = g * 256u + simd_lane * 8u;
    const size_t row_off = (size_t)row * (size_t)params.k;
    float v[8];
    load_signed_v8<InT>(x + row_off, col_base, params.seed, v);
    fwht256_in_register(v, simd_lane);
    *(device packed_float4*)(out_rot + row_off + col_base) = packed_float4(v[0], v[1], v[2], v[3]);
    *(device packed_float4*)(out_rot + row_off + col_base + 4u) = packed_float4(v[4], v[5], v[6], v[7]);
}

kernel void rotate_hint8_f32(
    device const float* x [[buffer(0)]],
    device float* out_rot [[buffer(1)]],
    constant LinearHint8Params& params [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    rotate_hint8_to_f32_impl<float>(x, out_rot, params, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void rotate_hint8_bf16(
    device const bfloat* x [[buffer(0)]],
    device float* out_rot [[buffer(1)]],
    constant LinearHint8Params& params [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    rotate_hint8_to_f32_impl<bfloat>(x, out_rot, params, tg_id, simd_lane, simd_id, simd_groups);
}

template <typename InT>
static inline void rotate_hint8_dualfp16_impl(
    device const InT* x,
    device half* out_dual,
    constant LinearHint8Params& params,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id,
    uint simd_groups
) {
    const uint g = tg_id.x;
    const uint row = tg_id.y * simd_groups + simd_id;
    if (g >= params.num_blocks || row >= params.m || params.m > 8u) return;
    const uint col_base = g * 256u + simd_lane * 8u;
    const size_t row_off = (size_t)row * (size_t)params.k;
    float v[8];
    load_signed_v8<InT>(x + row_off, col_base, params.seed, v);
    fwht256_in_register(v, simd_lane);
    store_dualfp16_v8(v, out_dual, row, params.m, params.k, col_base);
}

kernel void rotate_hint8_dualfp16_f32(
    device const float* x [[buffer(0)]],
    device half* out_dual [[buffer(1)]],
    constant LinearHint8Params& params [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    rotate_hint8_dualfp16_impl<float>(x, out_dual, params, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void rotate_hint8_dualfp16_bf16(
    device const bfloat* x [[buffer(0)]],
    device half* out_dual [[buffer(1)]],
    constant LinearHint8Params& params [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    rotate_hint8_dualfp16_impl<bfloat>(x, out_dual, params, tg_id, simd_lane, simd_id, simd_groups);
}

template <typename InT>
static inline void rotate_hint8_f16_impl(
    device const InT* x,
    device half* out_f16,
    constant LinearHint8Params& params,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id,
    uint simd_groups
) {
    const uint g = tg_id.x;
    const uint row = tg_id.y * simd_groups + simd_id;
    if (g >= params.num_blocks || row >= params.m) return;
    const uint col_base = g * 256u + simd_lane * 8u;
    const size_t row_off = (size_t)row * (size_t)params.k;
    float v[8];
    load_signed_v8<InT>(x + row_off, col_base, params.seed, v);
    fwht256_in_register(v, simd_lane);
    const half4 h0 = half4(clamp(float4(v[0], v[1], v[2], v[3]), -65504.0f, 65504.0f));
    const half4 h1 = half4(clamp(float4(v[4], v[5], v[6], v[7]), -65504.0f, 65504.0f));
    *(device packed_half4*)(out_f16 + row_off + col_base) = packed_half4(h0);
    *(device packed_half4*)(out_f16 + row_off + col_base + 4u) = packed_half4(h1);
}

kernel void rotate_hint8_f16_f32(
    device const float* x [[buffer(0)]],
    device half* out_f16 [[buffer(1)]],
    constant LinearHint8Params& params [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    rotate_hint8_f16_impl<float>(x, out_f16, params, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void rotate_hint8_f16_bf16(
    device const bfloat* x [[buffer(0)]],
    device half* out_f16 [[buffer(1)]],
    constant LinearHint8Params& params [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    rotate_hint8_f16_impl<bfloat>(x, out_f16, params, tg_id, simd_lane, simd_id, simd_groups);
}

// Per-row signed 256-pt FWHT + INT8 quantization for prefill W8A8 NAX (1 TG per row, 8 SGs = 256 threads).
template <typename InT>
static inline void fwht_quantize_i8_pc_impl(
    device const InT* x,
    device int8_t* out_i8,
    device float* out_scales,
    constant LinearHint8Params& params,
    threadgroup float* sg_amax,
    uint tg_id,
    uint simd_lane,
    uint simd_id,
    uint simd_groups
) {
    const uint row = tg_id;
    if (row >= params.m) return;
    const size_t row_off = (size_t)row * (size_t)params.k;

    if (params.num_blocks == simd_groups) {
        float v[8];
        const uint col_base = simd_id * 256u + simd_lane * 8u;
        load_signed_v8<InT>(x + row_off, col_base, params.seed, v);
        fwht256_in_register(v, simd_lane);
        const float m0 = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
        const float m1 = max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7])));
        const float local_amax = simd_max(max(m0, m1));
        if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_amax = 0.0f;
        for (uint s = 0u; s < simd_groups; ++s) row_amax = max(row_amax, sg_amax[s]);
        const float scale = (row_amax > 0.0f && isfinite(row_amax)) ? precise::divide(row_amax, 127.0f) : 0.0f;
        const float inv_scale = hint8_safe_inv_scale_i8(row_amax);

        *(device packed_char4*)(out_i8 + row_off + col_base) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f)));
        *(device packed_char4*)(out_i8 + row_off + col_base + 4u) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f)));
        if (simd_id == 0u && simd_lane == 0u) out_scales[row] = scale;
        return;
    }

    if (params.num_blocks <= simd_groups * 2u) {
        float v[2][8];
        float local_amax = 0.0f;
        uint nb = 0u;
        for (uint g = simd_id; g < params.num_blocks; g += simd_groups, ++nb) {
            const uint col_base = g * 256u + simd_lane * 8u;
            load_signed_v8<InT>(x + row_off, col_base, params.seed, v[nb]);
            fwht256_in_register(v[nb], simd_lane);
            const float m0 = max(max(fabs(v[nb][0]), fabs(v[nb][1])), max(fabs(v[nb][2]), fabs(v[nb][3])));
            const float m1 = max(max(fabs(v[nb][4]), fabs(v[nb][5])), max(fabs(v[nb][6]), fabs(v[nb][7])));
            local_amax = max(local_amax, max(m0, m1));
        }
        local_amax = simd_max(local_amax);
        if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_amax = 0.0f;
        for (uint s = 0u; s < simd_groups; ++s) row_amax = max(row_amax, sg_amax[s]);
        const float scale = (row_amax > 0.0f && isfinite(row_amax)) ? precise::divide(row_amax, 127.0f) : 0.0f;
        const float inv_scale = hint8_safe_inv_scale_i8(row_amax);

        nb = 0u;
        for (uint g = simd_id; g < params.num_blocks; g += simd_groups, ++nb) {
            const uint col_base = g * 256u + simd_lane * 8u;
            *(device packed_char4*)(out_i8 + row_off + col_base) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[nb][0] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][1] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][2] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][3] * inv_scale), -127.0f, 127.0f)));
            *(device packed_char4*)(out_i8 + row_off + col_base + 4u) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[nb][4] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][5] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][6] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][7] * inv_scale), -127.0f, 127.0f)));
        }
        if (simd_id == 0u && simd_lane == 0u) out_scales[row] = scale;
        return;
    }

    if (params.num_blocks <= simd_groups * 4u) {
        float v[4][8];
        float local_amax = 0.0f;
        uint nb = 0u;
        for (uint g = simd_id; g < params.num_blocks; g += simd_groups, ++nb) {
            const uint col_base = g * 256u + simd_lane * 8u;
            load_signed_v8<InT>(x + row_off, col_base, params.seed, v[nb]);
            fwht256_in_register(v[nb], simd_lane);
            const float m0 = max(max(fabs(v[nb][0]), fabs(v[nb][1])), max(fabs(v[nb][2]), fabs(v[nb][3])));
            const float m1 = max(max(fabs(v[nb][4]), fabs(v[nb][5])), max(fabs(v[nb][6]), fabs(v[nb][7])));
            local_amax = max(local_amax, max(m0, m1));
        }
        local_amax = simd_max(local_amax);
        if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_amax = 0.0f;
        for (uint s = 0u; s < simd_groups; ++s) row_amax = max(row_amax, sg_amax[s]);
        const float scale = (row_amax > 0.0f && isfinite(row_amax)) ? precise::divide(row_amax, 127.0f) : 0.0f;
        const float inv_scale = hint8_safe_inv_scale_i8(row_amax);

        nb = 0u;
        for (uint g = simd_id; g < params.num_blocks; g += simd_groups, ++nb) {
            const uint col_base = g * 256u + simd_lane * 8u;
            *(device packed_char4*)(out_i8 + row_off + col_base) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[nb][0] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][1] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][2] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][3] * inv_scale), -127.0f, 127.0f)));
            *(device packed_char4*)(out_i8 + row_off + col_base + 4u) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[nb][4] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][5] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][6] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][7] * inv_scale), -127.0f, 127.0f)));
        }
        if (simd_id == 0u && simd_lane == 0u) out_scales[row] = scale;
        return;
    }

    // 2-pass fallback for K > 8192
    float local_amax = 0.0f;
    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        float v[8];
        load_signed_v8<InT>(x + row_off, col_base, params.seed, v);
        fwht256_in_register(v, simd_lane);
        const float m0 = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
        const float m1 = max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7])));
        local_amax = max(local_amax, max(m0, m1));
    }
    local_amax = simd_max(local_amax);
    if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_amax = 0.0f;
    for (uint s = 0u; s < simd_groups; ++s) row_amax = max(row_amax, sg_amax[s]);
    const float scale = (row_amax > 0.0f && isfinite(row_amax)) ? precise::divide(row_amax, 127.0f) : 0.0f;
    const float inv_scale = hint8_safe_inv_scale_i8(row_amax);

    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        float v[8];
        load_signed_v8<InT>(x + row_off, col_base, params.seed, v);
        fwht256_in_register(v, simd_lane);
        *(device packed_char4*)(out_i8 + row_off + col_base) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f)));
        *(device packed_char4*)(out_i8 + row_off + col_base + 4u) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f)));
    }
    if (simd_id == 0u && simd_lane == 0u) out_scales[row] = scale;
}

kernel void fwht_quantize_i8_pc_f32(
    device const float* x [[buffer(0)]],
    device int8_t* out_i8 [[buffer(1)]],
    device float* out_scales [[buffer(2)]],
    constant LinearHint8Params& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_amax[32];
    fwht_quantize_i8_pc_impl<float>(x, out_i8, out_scales, params, sg_amax, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void fwht_quantize_i8_pc_bf16(
    device const bfloat* x [[buffer(0)]],
    device int8_t* out_i8 [[buffer(1)]],
    device float* out_scales [[buffer(2)]],
    constant LinearHint8Params& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    threadgroup float sg_amax[32];
    fwht_quantize_i8_pc_impl<bfloat>(x, out_i8, out_scales, params, sg_amax, tg_id, simd_lane, simd_id, simd_groups);
}

// Block-256 activation FWHT + INT8 quantization -> block-major scales [num_blocks, M].
template <typename InT>
static inline void fwht_quantize_i8_b256_impl(
    device const InT* x,
    device int8_t* out_i8,
    device float* out_scales,
    constant LinearHint8Params& params,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id,
    uint simd_groups
) {
    const uint g = tg_id.x;
    const uint row = tg_id.y * simd_groups + simd_id;
    if (g >= params.num_blocks || row >= params.m) return;
    const uint col_base = g * 256u + simd_lane * 8u;
    const size_t row_off = (size_t)row * (size_t)params.k;
    float v[8];
    load_signed_v8<InT>(x + row_off, col_base, params.seed, v);
    fwht256_in_register(v, simd_lane);

    float local_max = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) local_max = max(local_max, fabs(v[i]));
    const float block_max = simd_max(local_max);
    const float scale = (block_max > 0.0f && isfinite(block_max)) ? precise::divide(block_max, 127.0f) : 0.0f;
    const float inv_scale = hint8_safe_inv_scale_i8(block_max);

    *(device packed_char4*)(out_i8 + row_off + col_base) = packed_char4(
        static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f)));
    *(device packed_char4*)(out_i8 + row_off + col_base + 4u) = packed_char4(
        static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f)));
    if (simd_lane == 0u) out_scales[(size_t)g * (size_t)params.m + (size_t)row] = scale;
}

kernel void fwht_quantize_i8_b256_f32(
    device const float* x [[buffer(0)]],
    device int8_t* out_i8 [[buffer(1)]],
    device float* out_scales [[buffer(2)]],
    constant LinearHint8Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    fwht_quantize_i8_b256_impl<float>(x, out_i8, out_scales, params, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void fwht_quantize_i8_b256_bf16(
    device const bfloat* x [[buffer(0)]],
    device int8_t* out_i8 [[buffer(1)]],
    device float* out_scales [[buffer(2)]],
    constant LinearHint8Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    fwht_quantize_i8_b256_impl<bfloat>(x, out_i8, out_scales, params, tg_id, simd_lane, simd_id, simd_groups);
}

// ---------------------------------------------------------------------------
// 3. M = 1 Decode W8A32 GEMV (128-bit uint4 = 16xi8/lane, 0 inner-loop scale loads for PC)
// ---------------------------------------------------------------------------

static inline float dot_hint8_pc_prerotated_1row(
    device const float* x_rot_row,
    device const char* w_row0,
    uint num_blocks,
    uint simd_lane
) {
    float a0 = 0.0f, b0 = 0.0f;
    const uint k_vec16 = num_blocks << 4;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_rot_row);
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w_row0);
    uint idx = simd_lane;
    for (; idx + 32u < k_vec16; idx += 64u) {
        const uint idx1 = idx + 32u;
        const uint4 w0a = w0_u4[idx];
        const uint4 w0b = w0_u4[idx1];
        const uint x_off0 = idx << 2;
        a0 += dot_f32x16_u4(x4[x_off0 + 0u], x4[x_off0 + 1u], x4[x_off0 + 2u], x4[x_off0 + 3u], w0a);
        const uint x_off1 = idx1 << 2;
        b0 += dot_f32x16_u4(x4[x_off1 + 0u], x4[x_off1 + 1u], x4[x_off1 + 2u], x4[x_off1 + 3u], w0b);
    }
    for (; idx < k_vec16; idx += 32u) {
        const uint x_off = idx << 2;
        a0 += dot_f32x16_u4(x4[x_off + 0u], x4[x_off + 1u], x4[x_off + 2u], x4[x_off + 3u], w0_u4[idx]);
    }
    return a0 + b0;
}

static inline void dot_hint8_pc_prerotated_4rows(
    device const float* x_rot_row,
    device const char* w_row0,
    device const char* w_row1,
    device const char* w_row2,
    device const char* w_row3,
    uint num_blocks,
    uint simd_lane,
    thread float& a0,
    thread float& a1,
    thread float& a2,
    thread float& a3
) {
    a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
    const uint k_vec16 = num_blocks << 4;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_rot_row);
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w_row0);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w_row1);
    device const uint4* w2_u4 = reinterpret_cast<device const uint4*>(w_row2);
    device const uint4* w3_u4 = reinterpret_cast<device const uint4*>(w_row3);
    for (uint idx = simd_lane; idx < k_vec16; idx += 32u) {
        const uint4 w0 = w0_u4[idx];
        const uint4 w1 = w1_u4[idx];
        const uint4 w2 = w2_u4[idx];
        const uint4 w3 = w3_u4[idx];
        const uint x_off = idx << 2;
        const float4 xv0 = x4[x_off + 0u];
        const float4 xv1 = x4[x_off + 1u];
        const float4 xv2 = x4[x_off + 2u];
        const float4 xv3 = x4[x_off + 3u];
        a0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w0);
        a1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w1);
        a2 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w2);
        a3 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w3);
    }
}

static inline void dot_hint8_b256_prerotated_2rows(
    device const float* x_rot_row,
    device const char* w_row0,
    device const char* w_row1,
    device const float* s_base0,
    uint s_stride0,
    device const float* s_base1,
    uint s_stride1,
    bool has_n1,
    uint num_blocks,
    uint simd_lane,
    thread float& acc0,
    thread float& acc1
) {
    acc0 = 0.0f;
    acc1 = 0.0f;
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_rot_row);
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w_row0);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w_row1);
    for (uint g = 0u; g < num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < num_blocks) {
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
            const float4 xv0 = x4[x_off + 0u];
            const float4 xv1 = x4[x_off + 1u];
            const float4 xv2 = x4[x_off + 2u];
            const float4 xv3 = x4[x_off + 3u];
            const uint w_idx = (bg << 4) + lane_in_blk;
            const float s0 = s_base0[(size_t)bg * (size_t)s_stride0];
            acc0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_u4[w_idx]) * s0;
            if (has_n1) {
                const float s1 = s_base1[(size_t)bg * (size_t)s_stride1];
                acc1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_u4[w_idx]) * s1;
            }
        }
    }
}

template <typename OutT, bool PER_CHANNEL>
static inline void gemv_hint8_prerotated_impl(
    device const float* x_rot,
    device const char* w_i8,
    device const float* w_scales,
    device OutT* out,
    constant LinearHint8Params& params,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id,
    uint simd_groups
) {
    const uint m = tg_id.y;
    if (m >= params.m) return;

    if (PER_CHANNEL) {
        const uint n0 = tg_id.x * simd_groups + simd_id;
        if (n0 >= params.n) return;
        const size_t k_u = (size_t)params.k;
        const float acc = dot_hint8_pc_prerotated_1row(
            x_rot + (size_t)m * k_u,
            w_i8 + (size_t)n0 * k_u,
            params.num_blocks, simd_lane);
        const float total = hint8_simd_sum_xor(acc) * w_scales[n0];
        if (simd_lane == 0u) {
            store_scalar_out<OutT>(out, (size_t)m * (size_t)params.n + (size_t)n0, hint8_apply_softcap(total, params.softcap));
        }
        return;
    }

    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    if (n0 >= params.n) return;

    const bool has_n1 = (n1 < params.n);
    float acc0 = 0.0f, acc1 = 0.0f;
    dot_hint8_b256_prerotated_2rows(
        x_rot + (size_t)m * (size_t)params.k,
        w_i8 + (size_t)n0 * (size_t)params.k,
        has_n1 ? (w_i8 + (size_t)n1 * (size_t)params.k) : (w_i8 + (size_t)n0 * (size_t)params.k),
        w_scales + n0, params.n,
        has_n1 ? (w_scales + n1) : (w_scales + n0), params.n,
        has_n1, params.num_blocks, simd_lane, acc0, acc1);

    const float total0 = hint8_simd_sum_xor(acc0);
    if (simd_lane == 0u) {
        store_scalar_out<OutT>(out, (size_t)m * (size_t)params.n + (size_t)n0, hint8_apply_softcap(total0, params.softcap));
    }
    if (has_n1) {
        const float total1 = hint8_simd_sum_xor(acc1);
        if (simd_lane == 0u) {
            store_scalar_out<OutT>(out, (size_t)m * (size_t)params.n + (size_t)n1, hint8_apply_softcap(total1, params.softcap));
        }
    }
}

kernel void gemv_hint8_pc_prerotated_f32(
    device const float* x_rot [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    gemv_hint8_prerotated_impl<float, true>(x_rot, w_i8, w_scales, out, params, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void gemv_hint8_pc_prerotated_bf16out(
    device const float* x_rot [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    gemv_hint8_prerotated_impl<bfloat, true>(x_rot, w_i8, w_scales, out, params, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void gemv_hint8_b256_prerotated_f32(
    device const float* x_rot [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    gemv_hint8_prerotated_impl<float, false>(x_rot, w_i8, w_scales, out, params, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void gemv_hint8_b256_prerotated_bf16out(
    device const float* x_rot [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    gemv_hint8_prerotated_impl<bfloat, false>(x_rot, w_i8, w_scales, out, params, tg_id, simd_lane, simd_id, simd_groups);
}

template <typename OutT, bool PER_CHANNEL>
static inline void gemv_hint8_prerotated_stacked_impl(
    device const float* x_rot,
    device const char* w_stacked,
    device const float* s_stacked,
    device OutT* out0,
    device OutT* out1,
    device OutT* out2,
    device OutT* out3,
    constant StackedHint8Params& params,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id,
    uint simd_groups
) {
    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);
    const uint m = tg_id.y;
    if (m >= params.m) return;
    const bool contiguous_out = (params.flags & 1u) != 0u;

    if (PER_CHANNEL) {
        const uint r0 = tg_id.x * simd_groups + simd_id;
        if (r0 >= total_n) return;
        const size_t k_u = (size_t)params.k;
        const float acc = dot_hint8_pc_prerotated_1row(
            x_rot + (size_t)m * k_u,
            w_stacked + (size_t)r0 * k_u,
            params.num_blocks, simd_lane);
        uint s_idx = 0u, local_r = r0;
        if (r0 < n0_lim) { s_idx = 0u; local_r = r0; }
        else if (r0 < n1_lim) { s_idx = 1u; local_r = r0 - n0_lim; }
        else if (r0 < n2_lim) { s_idx = 2u; local_r = r0 - n1_lim; }
        else { s_idx = 3u; local_r = r0 - n2_lim; }
        const float sc = s_stacked[(size_t)params.scale_offsets[s_idx] + (size_t)local_r];
        const float total = hint8_simd_sum_xor(acc) * sc;
        if (simd_lane == 0u) {
            if (contiguous_out) {
                store_scalar_out<OutT>(out0, (size_t)m * (size_t)total_n + (size_t)r0, total);
            } else {
                device OutT* dst = (s_idx == 0u) ? out0 : ((s_idx == 1u) ? out1 : ((s_idx == 2u) ? out2 : out3));
                store_scalar_out<OutT>(dst, (size_t)m * (size_t)params.slice_rows[s_idx] + (size_t)local_r, total);
            }
        }
        return;
    }

    const uint r0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= total_n) return;
    const bool has_r1 = (r1 < total_n);

    uint s_idx0 = 0u, local_r0 = r0;
    if (r0 < n0_lim) { s_idx0 = 0u; local_r0 = r0; }
    else if (r0 < n1_lim) { s_idx0 = 1u; local_r0 = r0 - n0_lim; }
    else if (r0 < n2_lim) { s_idx0 = 2u; local_r0 = r0 - n1_lim; }
    else { s_idx0 = 3u; local_r0 = r0 - n2_lim; }
    const uint s_stride0 = params.slice_rows[s_idx0];
    device const float* s_ptr0 = s_stacked + (size_t)params.scale_offsets[s_idx0] + (size_t)local_r0;

    uint s_idx1 = s_idx0, local_r1 = local_r0;
    if (has_r1) {
        if (r1 < n0_lim) { s_idx1 = 0u; local_r1 = r1; }
        else if (r1 < n1_lim) { s_idx1 = 1u; local_r1 = r1 - n0_lim; }
        else if (r1 < n2_lim) { s_idx1 = 2u; local_r1 = r1 - n1_lim; }
        else { s_idx1 = 3u; local_r1 = r1 - n2_lim; }
    }
    const uint s_stride1 = params.slice_rows[s_idx1];
    device const float* s_ptr1 = s_stacked + (size_t)params.scale_offsets[s_idx1] + (size_t)local_r1;

    float acc0 = 0.0f, acc1 = 0.0f;
    dot_hint8_b256_prerotated_2rows(
        x_rot + (size_t)m * (size_t)params.k,
        w_stacked + (size_t)r0 * (size_t)params.k,
        has_r1 ? (w_stacked + (size_t)r1 * (size_t)params.k) : (w_stacked + (size_t)r0 * (size_t)params.k),
        s_ptr0, s_stride0, s_ptr1, s_stride1,
        has_r1, params.num_blocks, simd_lane, acc0, acc1);

    const float total0 = hint8_simd_sum_xor(acc0);
    if (simd_lane == 0u) {
        if (contiguous_out) {
            store_scalar_out<OutT>(out0, (size_t)m * (size_t)total_n + (size_t)r0, total0);
        } else {
            device OutT* dst0 = (s_idx0 == 0u) ? out0 : ((s_idx0 == 1u) ? out1 : ((s_idx0 == 2u) ? out2 : out3));
            store_scalar_out<OutT>(dst0, (size_t)m * (size_t)s_stride0 + (size_t)local_r0, total0);
        }
    }
    if (has_r1) {
        const float total1 = hint8_simd_sum_xor(acc1);
        if (simd_lane == 0u) {
            if (contiguous_out) {
                store_scalar_out<OutT>(out0, (size_t)m * (size_t)total_n + (size_t)r1, total1);
            } else {
                device OutT* dst1 = (s_idx1 == 0u) ? out0 : ((s_idx1 == 1u) ? out1 : ((s_idx1 == 2u) ? out2 : out3));
                store_scalar_out<OutT>(dst1, (size_t)m * (size_t)s_stride1 + (size_t)local_r1, total1);
            }
        }
    }
}

kernel void gemv_hint8_pc_prerotated_stacked_f32(
    device const float* x_rot [[buffer(0)]],
    device const char* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device float* out0 [[buffer(3)]],
    device float* out1 [[buffer(4)]],
    device float* out2 [[buffer(5)]],
    device float* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    gemv_hint8_prerotated_stacked_impl<float, true>(x_rot, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void gemv_hint8_pc_prerotated_stacked_bf16out(
    device const float* x_rot [[buffer(0)]],
    device const char* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device bfloat* out0 [[buffer(3)]],
    device bfloat* out1 [[buffer(4)]],
    device bfloat* out2 [[buffer(5)]],
    device bfloat* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    gemv_hint8_prerotated_stacked_impl<bfloat, true>(x_rot, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void gemv_hint8_b256_prerotated_stacked_f32(
    device const float* x_rot [[buffer(0)]],
    device const char* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device float* out0 [[buffer(3)]],
    device float* out1 [[buffer(4)]],
    device float* out2 [[buffer(5)]],
    device float* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    gemv_hint8_prerotated_stacked_impl<float, false>(x_rot, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void gemv_hint8_b256_prerotated_stacked_bf16out(
    device const float* x_rot [[buffer(0)]],
    device const char* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device bfloat* out0 [[buffer(3)]],
    device bfloat* out1 [[buffer(4)]],
    device bfloat* out2 [[buffer(5)]],
    device bfloat* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    gemv_hint8_prerotated_stacked_impl<bfloat, false>(x_rot, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_id, simd_lane, simd_id, simd_groups);
}

// ---------------------------------------------------------------------------
// 4. Apple10 NAX Helpers & Stacked Slice Resolvers
// ---------------------------------------------------------------------------

#if HINT8_HAS_MPP_NAX

static inline uint2 swizzle_tile_prefill(uint2 tg_id, uint tiles_x, uint tiles_y, uint n_dim, uint m_dim) {
    if (tiles_x < 8u || tiles_y < 8u) return tg_id;
    const uint group_m = 8u;
    const uint group_id = tg_id.y / group_m;
    const uint first_m = group_id * group_m;
    const uint group_size_m = min(tiles_y - first_m, group_m);
    const uint linear = (tg_id.y - first_m) * tiles_x + tg_id.x;
    const uint tile_x = linear / group_size_m;
    const uint tile_y = first_m + (linear % group_size_m);
    (void)n_dim;
    (void)m_dim;
    return uint2(tile_x, tile_y);
}

template <int MR, int NC, typename CoopT>
static inline bool nax_is_canonical_ct_layout(thread const CoopT& cT, uint simd_lane) {
    constexpr uint16_t EXPECTED_CAP = static_cast<uint16_t>(MR * NC * 8);
    if (cT.get_capacity() != EXPECTED_CAP) return false;
    const uint r0 = ((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u);
    const uint c0 = ((simd_lane & 1u) << 2) | (simd_lane & 8u);
    bool ok = true;
    #pragma clang loop unroll(full)
    for (uint16_t mr = 0; mr < MR; ++mr) {
        #pragma clang loop unroll(full)
        for (uint16_t nc = 0; nc < NC; ++nc) {
            #pragma clang loop unroll(full)
            for (uint16_t rh = 0; rh < 2; ++rh) {
                const uint er = r0 + static_cast<uint>(mr) * 16u + static_cast<uint>(rh) * 8u;
                const uint ec_base = c0 + static_cast<uint>(nc) * 16u;
                const uint16_t base = ((mr * NC + nc) * 2u + rh) * 4u;
                #pragma clang loop unroll(full)
                for (uint16_t q = 0; q < 4; ++q) {
                    const uint16_t idx_i = base + q;
                    auto idx = cT.get_multidimensional_index(idx_i);
                    ok = ok && cT.is_valid_element(idx_i) &&
                         (static_cast<uint>(idx[1]) == er) &&
                         (static_cast<uint>(idx[0]) == ec_base + q);
                }
            }
        }
    }
    return simd_all(ok);
}

static inline void resolve_stacked_scale_lane(
    device const float* s_stacked,
    constant StackedHint8Params& params,
    uint n0_lim,
    uint n1_lim,
    uint n2_lim,
    uint total_n,
    uint gn,
    thread device const float*& ws_base,
    thread uint& ws_stride
) {
    if (gn >= total_n) {
        ws_base = s_stacked;
        ws_stride = 0u;
        return;
    }
    uint s_idx = 0u, local_r = gn;
    if (gn < n0_lim) { s_idx = 0u; local_r = gn; }
    else if (gn < n1_lim) { s_idx = 1u; local_r = gn - n0_lim; }
    else if (gn < n2_lim) { s_idx = 2u; local_r = gn - n1_lim; }
    else { s_idx = 3u; local_r = gn - n2_lim; }
    ws_base = s_stacked + (size_t)params.scale_offsets[s_idx] + (size_t)local_r;
    ws_stride = params.slice_rows[s_idx];
}

template <typename OutT>
static inline device OutT* stacked_out_ptr(
    device OutT* out0,
    device OutT* out1,
    device OutT* out2,
    device OutT* out3,
    constant StackedHint8Params& params,
    uint n0_lim,
    uint n1_lim,
    uint n2_lim,
    uint total_n,
    uint gm,
    uint gn
) {
    if ((params.flags & 1u) != 0u) {
        return out0 + (size_t)gm * (size_t)total_n + (size_t)gn;
    }
    uint s_idx = 0u, local_r = gn;
    if (gn < n0_lim) { s_idx = 0u; local_r = gn; }
    else if (gn < n1_lim) { s_idx = 1u; local_r = gn - n0_lim; }
    else if (gn < n2_lim) { s_idx = 2u; local_r = gn - n1_lim; }
    else { s_idx = 3u; local_r = gn - n2_lim; }
    device OutT* dst = (s_idx == 0u) ? out0 : ((s_idx == 1u) ? out1 : ((s_idx == 2u) ? out2 : out3));
    return dst + (size_t)gm * (size_t)params.slice_rows[s_idx] + (size_t)local_r;
}

// ---------------------------------------------------------------------------
// 5. Dual-FP16 (m = 1..8) & Exact FP16-in (m = 9..16) 16x32 Split-K NAX GEMMs
//    - DUAL_MODE = true:  m = 1..8, x has [2*m, K] (hi + lo), <1e-11 KL vs FP32!
//    - DUAL_MODE = false: m = 9..16, x has [m, K] exact FP16 rotated activations.
//    Zero SRAM weight dequant: native Apple10 `half x int8_t -> float` NAX!
// ---------------------------------------------------------------------------

// Static BLOCK_K=64 Strided Split-K NAX helper for PER_CHANNEL.
// When DUAL_MODE == true, combines (y_hi + y_lo * 2^-11) IN REGISTERS (using fixed stride-8 x_dual)
// and stores only 8x32 = 1 KB/SG to `sg_dst`, halving TG SRAM & epilogue bandwidth!
template <uint NUM_SGS, bool DUAL_MODE = false, int TILE_M = 16>
static inline void hint8_nax_sg_kslice(
    device const half* x_in,
    device const int8_t* w_i8,
    threadgroup float* sg_dst,
    int K,
    int N,
    int M_act,
    int M_eff,
    int block_n,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = 64;
    constexpr uint TILE_ELEMS = DUAL_MODE ? (8u * 32u) : (TILE_M * 32u);

    const uint num_k_tiles = static_cast<uint>(K) >> 6;
    if (simd_id >= num_k_tiles) {
        #pragma clang loop unroll(full)
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0.0f;
        return;
    }

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, TILE_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, TILE_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
    mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

    if (M_eff == TILE_M && block_n + TILE_N <= N) {
        auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(x_in), dextents<int32_t, 2>(K, TILE_M));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
        auto sA0 = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(simd_id << 6), 0);
        auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(simd_id << 6), block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
        op_mul.run(sA0, sB0, cT);
        for (uint g = simd_id + NUM_SGS; g < num_k_tiles; g += NUM_SGS) {
            const int k0 = static_cast<int>(g << 6);
            auto sA = tA.template slice<BLOCK_K, TILE_M>(k0, 0);
            auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
            op_mac.run(sA, sB, cT);
        }
        if (DUAL_MODE) {
            if (nax_is_canonical_ct_layout<1, 2>(cT, simd_lane)) {
                const uint r0 = ((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u);
                const uint c0 = ((simd_lane & 1u) << 2) | (simd_lane & 8u);
                const float4 v0 = fma(float4(cT[4], cT[5], cT[6], cT[7]), HINT8_DUAL_FP16_LO_INV_SCALE, float4(cT[0], cT[1], cT[2], cT[3]));
                const float4 v1 = fma(float4(cT[12], cT[13], cT[14], cT[15]), HINT8_DUAL_FP16_LO_INV_SCALE, float4(cT[8], cT[9], cT[10], cT[11]));
                *reinterpret_cast<threadgroup float4*>(sg_dst + r0 * 32u + c0) = v0;
                *reinterpret_cast<threadgroup float4*>(sg_dst + r0 * 32u + c0 + 16u) = v1;
                return;
            }
            #pragma clang loop unroll(full)
            for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint16_t cap = cT.get_capacity();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint r = static_cast<uint>(idx[1]);
                    const uint c = static_cast<uint>(idx[0]);
                    if (r < 8u && c < 32u) sg_dst[r * 32u + c] += cT[i];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint r = static_cast<uint>(idx[1]);
                    const uint c = static_cast<uint>(idx[0]);
                    if (r >= 8u && r < 16u && c < 32u) sg_dst[(r - 8u) * 32u + c] = fma(cT[i], HINT8_DUAL_FP16_LO_INV_SCALE, sg_dst[(r - 8u) * 32u + c]);
                }
            }
            return;
        }
        auto tPart = tensor<threadgroup float, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
            sg_dst, extents<int32_t, TILE_N, TILE_M>());
        cT.store(tPart);
    } else {
        const size_t k0_init = (size_t)simd_id << 6;
        auto tA0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(x_in + k0_init), dextents<int32_t, 2>(BLOCK_K, M_act), array<int32_t, 2>{1, K});
        auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
        auto mA0 = tA0.slice(0, 0);
        auto mB0 = tB0.slice(0, block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
        op_mul.run(mA0, mB0, cT);
        for (uint g = simd_id + NUM_SGS; g < num_k_tiles; g += NUM_SGS) {
            const size_t k0 = (size_t)g << 6;
            auto tAg = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device half*>(x_in + k0), dextents<int32_t, 2>(BLOCK_K, M_act), array<int32_t, 2>{1, K});
            auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_i8 + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
            auto mA = tAg.slice(0, 0);
            auto mB = tBg.slice(0, block_n);
            op_mac.run(mA, mB, cT);
        }
        #pragma clang loop unroll(full)
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint16_t cap = cT.get_capacity();
        if (DUAL_MODE) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint r = static_cast<uint>(idx[1]);
                    const uint c = static_cast<uint>(idx[0]);
                    if (r < 8u && c < 32u) sg_dst[r * 32u + c] = cT[i];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint r = static_cast<uint>(idx[1]);
                    const uint c = static_cast<uint>(idx[0]);
                    if (r >= 8u && r < 16u && c < 32u) sg_dst[(r - 8u) * 32u + c] = fma(cT[i], HINT8_DUAL_FP16_LO_INV_SCALE, sg_dst[(r - 8u) * 32u + c]);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint r = static_cast<uint>(idx[1]);
                    const uint c = static_cast<uint>(idx[0]);
                    if (r < TILE_M && c < 32u) sg_dst[r * 32u + c] = cT[i];
                }
            }
        }
    }
}

// M=17..32: reuse each weight once across all rows, with four disjoint K slices.
kernel void matmul_i8_hint8_pc_f16in_32x32_sg4(
    device const half* x [[buffer(0)]],
    device const int8_t* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device uchar* out0 [[buffer(3)]],
    device uchar* out1 [[buffer(4)]],
    device uchar* out2 [[buffer(5)]],
    device uchar* out3 [[buffer(6)]],
    constant StackedHint8Params& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = p.slice_rows[0];
    const uint n1 = n0 + p.slice_rows[1];
    const uint n2 = n1 + p.slice_rows[2];
    const uint n = n2 + p.slice_rows[3];
    const uint col = tg_id.x * 32u + lane;
    threadgroup float parts[4 * 32 * 32];
    const int padded_m = (p.flags & 2u) ? 32 : int(p.m);
    hint8_nax_sg_kslice<4, false, 32>(x, w, parts + sg * 1024u, p.k, n, p.m, padded_m, tg_id.x * 32u, lane, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (col >= n) return;

    const uint slice = col < n0 ? 0u : (col < n1 ? 1u : (col < n2 ? 2u : 3u));
    const uint local_col = col - (slice == 0u ? 0u : (slice == 1u ? n0 : (slice == 2u ? n1 : n2)));
    const float scale = scales[p.scale_offsets[slice] + local_col];
    const bool contiguous = (p.flags & 1u) != 0u;
    device uchar* out = contiguous || slice == 0u ? out0 : (slice == 1u ? out1 : (slice == 2u ? out2 : out3));
    const uint stride = contiguous ? n : p.slice_rows[slice];
    for (uint r = sg; r < p.m; r += 4u) {
        const uint i = r * 32u + lane;
        const float acc = (parts[i] + parts[1024u+i]) + (parts[2048u+i] + parts[3072u+i]);
        const float value = hint8_apply_softcap(acc * scale, p.softcap);
        const size_t dst = size_t(r) * stride + (contiguous ? col : local_col);
        if (p.flags & 4u) reinterpret_cast<device bfloat*>(out)[dst] = bfloat(value);
        else reinterpret_cast<device float*>(out)[dst] = value;
    }
}

template <typename OutT, uint NUM_SGS, bool DUAL_MODE, bool PER_CHANNEL>
static inline void matmul_i8_f16_nax_16x32_impl(
    device const half* x_in,
    device const int8_t* w_i8,
    device const float* w_scales,
    device OutT* out,
    constant LinearHint8Params& params,
    threadgroup float* tg_partials,
    uint2 tg_id,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = PER_CHANNEL ? 64 : 256;
    constexpr uint TILE_ELEMS = DUAL_MODE ? (8u * 32u) : (16u * 32u);

    const uint m_u = params.m;
    const uint m_max = DUAL_MODE ? 8u : 16u;
    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (m_u == 0u || m_u > m_max || block_n >= N || K <= 0) return;

    const bool x_padded_flag = (params.flags & 2u) != 0u;
    const int M_act = DUAL_MODE ? static_cast<int>(8u + m_u) : static_cast<int>(m_u);
    const int M_eff = x_padded_flag ? TILE_M : M_act;
    const uint num_k_tiles = params.k / static_cast<uint>(BLOCK_K);

    threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    if (PER_CHANNEL) {
        hint8_nax_sg_kslice<NUM_SGS, DUAL_MODE>(x_in, w_i8, sg_dst, K, N, M_act, M_eff, block_n, simd_lane, simd_id);
    } else {
        // B256: per-block scale applied per 256-block `g` inside each SG's private SRAM slice
        #pragma clang loop unroll(full)
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;

        for (uint g = simd_id; g < num_k_tiles; g += NUM_SGS) {
            const uint gn_lane = static_cast<uint>(block_n) + simd_lane;
            const float ws_lane = (gn_lane < params.n) ? w_scales[(size_t)g * (size_t)params.n + (size_t)gn_lane] : 0.0f;

            if (M_eff == TILE_M && block_n + TILE_N <= N) {
                auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device half*>(x_in), dextents<int32_t, 2>(K, TILE_M));
                auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
                auto sA = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(g * 256u), 0);
                auto sB = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(g * 256u), block_n);
                auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
                op_mul.run(sA, sB, cT);
                const uint16_t cap = cT.get_capacity();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cap; ++i) {
                    const bool valid = cT.is_valid_element(i);
                    auto idx = cT.get_multidimensional_index(i);
                    const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                    const float ws = simd_shuffle(ws_lane, c);
                    if (valid) {
                        const uint r = static_cast<uint>(idx[1]);
                        if (r < 16u && c < 32u) {
                            if (DUAL_MODE) {
                                const uint dr = r & 7u;
                                const float ds = (r >= 8u) ? HINT8_DUAL_FP16_LO_INV_SCALE : 1.0f;
                                sg_dst[dr * 32u + c] += cT[i] * (ws * ds);
                            } else {
                                sg_dst[r * 32u + c] += cT[i] * ws;
                            }
                        }
                    }
                }
            } else {
                const size_t k0 = (size_t)g * 256u;
                auto tAg = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device half*>(x_in + k0), dextents<int32_t, 2>(BLOCK_K, M_act), array<int32_t, 2>{1, K});
                auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_i8 + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
                auto mA = tAg.slice(0, 0);
                auto mB = tBg.slice(0, block_n);
                auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
                op_mul.run(mA, mB, cT);
                const uint16_t cap = cT.get_capacity();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cap; ++i) {
                    const bool valid = cT.is_valid_element(i);
                    auto idx = cT.get_multidimensional_index(i);
                    const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                    const float ws = simd_shuffle(ws_lane, c);
                    if (valid) {
                        const uint r = static_cast<uint>(idx[1]);
                        if (r < 16u && c < 32u) {
                            if (DUAL_MODE) {
                                const uint dr = r & 7u;
                                const float ds = (r >= 8u) ? HINT8_DUAL_FP16_LO_INV_SCALE : 1.0f;
                                sg_dst[dr * 32u + c] += cT[i] * (ws * ds);
                            } else {
                                sg_dst[r * 32u + c] += cT[i] * ws;
                            }
                        }
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = tid & 31u;
    const uint row0 = tid >> 5;
    const uint gn = static_cast<uint>(block_n) + col;
    if (gn < params.n) {
        const float ws = PER_CHANNEL ? w_scales[gn] : 1.0f;
        constexpr uint ROW_ITERS = DUAL_MODE ? ((NUM_SGS == 8u) ? 1u : 2u) : ((NUM_SGS == 8u) ? 2u : 4u);
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < ROW_ITERS; ++it) {
            const uint r = row0 + it * NUM_SGS;
            if (r < m_u) {
                const uint off = r * 32u + col;
                float val = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                            (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                if (NUM_SGS == 8u) {
                    val += (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                           (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                }
                val = hint8_apply_softcap(val * ws, params.softcap);
                store_scalar_out<OutT>(out, (size_t)r * (size_t)params.n + (size_t)gn, val);
            }
        }
    }
}

// --- Dual-FP16 (m = 1..8) PC ---
kernel void matmul_i8_dualfp16_nax_pc_16x32_sg8_f32(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 8u * 32u];
    matmul_i8_f16_nax_16x32_impl<float, 8u, true, true>(x_dual, w_i8, w_scales, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_dualfp16_nax_pc_16x32_sg8_bf16out(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 8u * 32u];
    matmul_i8_f16_nax_16x32_impl<bfloat, 8u, true, true>(x_dual, w_i8, w_scales, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_dualfp16_nax_pc_16x32_sg4_f32(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 8u * 32u];
    matmul_i8_f16_nax_16x32_impl<float, 4u, true, true>(x_dual, w_i8, w_scales, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_dualfp16_nax_pc_16x32_sg4_bf16out(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 8u * 32u];
    matmul_i8_f16_nax_16x32_impl<bfloat, 4u, true, true>(x_dual, w_i8, w_scales, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

// --- Dual-FP16 (m = 1..8) B256 ---
kernel void matmul_i8_dualfp16_nax_b256_16x32_sg4_f32(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 8u * 32u];
    matmul_i8_f16_nax_16x32_impl<float, 4u, true, false>(x_dual, w_i8, w_scales, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_dualfp16_nax_b256_16x32_sg4_bf16out(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 8u * 32u];
    matmul_i8_f16_nax_16x32_impl<bfloat, 4u, true, false>(x_dual, w_i8, w_scales, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

// --- Exact FP16-in (m = 9..16) PC & B256 ---
kernel void matmul_i8_hint8_pc_f16in_16x32_sg8_f32(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 16u * 32u];
    matmul_i8_f16_nax_16x32_impl<float, 8u, false, true>(x_f16, w_i8, w_scales, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_hint8_pc_f16in_16x32_sg8_bf16out(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 16u * 32u];
    matmul_i8_f16_nax_16x32_impl<bfloat, 8u, false, true>(x_f16, w_i8, w_scales, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_hint8_pc_f16in_16x32_sg4_f32(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 16u * 32u];
    matmul_i8_f16_nax_16x32_impl<float, 4u, false, true>(x_f16, w_i8, w_scales, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_hint8_pc_f16in_16x32_sg4_bf16out(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 16u * 32u];
    matmul_i8_f16_nax_16x32_impl<bfloat, 4u, false, true>(x_f16, w_i8, w_scales, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_hint8_b256_f16in_16x32_sg4_f32(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 16u * 32u];
    matmul_i8_f16_nax_16x32_impl<float, 4u, false, false>(x_f16, w_i8, w_scales, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_hint8_b256_f16in_16x32_sg4_bf16out(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 16u * 32u];
    matmul_i8_f16_nax_16x32_impl<bfloat, 4u, false, false>(x_f16, w_i8, w_scales, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

// --- Stacked-4 Dual-FP16 (m = 1..8) & Exact FP16-in (m = 9..16) 16x32 Split-K NAX ---
template <typename OutT, uint NUM_SGS, bool DUAL_MODE, bool PER_CHANNEL>
static inline void matmul_i8_f16_nax_stacked4_16x32_impl(
    device const half* x_in,
    device const int8_t* w_stacked,
    device const float* s_stacked,
    device OutT* out0,
    device OutT* out1,
    device OutT* out2,
    device OutT* out3,
    constant StackedHint8Params& params,
    threadgroup float* tg_partials,
    uint2 tg_id,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = PER_CHANNEL ? 64 : 256;
    constexpr uint TILE_ELEMS = DUAL_MODE ? (8u * 32u) : (16u * 32u);

    const uint m_u = params.m;
    const uint m_max = DUAL_MODE ? 8u : 16u;
    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);

    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int N = static_cast<int>(total_n);
    const int K = static_cast<int>(params.k);
    if (m_u == 0u || m_u > m_max || block_n >= N || K <= 0) return;

    const bool contiguous_out = (params.flags & 1u) != 0u;
    const bool x_padded_flag = (params.flags & 2u) != 0u;
    const int M_act = DUAL_MODE ? static_cast<int>(8u + m_u) : static_cast<int>(m_u);
    const int M_eff = x_padded_flag ? TILE_M : M_act;
    const uint num_k_tiles = params.k / static_cast<uint>(BLOCK_K);

    threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    if (PER_CHANNEL) {
        hint8_nax_sg_kslice<NUM_SGS, DUAL_MODE>(x_in, w_stacked, sg_dst, K, N, M_act, M_eff, block_n, simd_lane, simd_id);
    } else {
        #pragma clang loop unroll(full)
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn_lane = static_cast<uint>(block_n) + simd_lane;
        device const float* ws_base = s_stacked;
        uint ws_stride = 0u;
        resolve_stacked_scale_lane(s_stacked, params, n0_lim, n1_lim, n2_lim, total_n, gn_lane, ws_base, ws_stride);

        constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;

        for (uint g = simd_id; g < num_k_tiles; g += NUM_SGS) {
            const float ws_lane = (gn_lane < total_n) ? ws_base[(size_t)g * (size_t)ws_stride] : 0.0f;
            if (M_eff == TILE_M && block_n + TILE_N <= N) {
                auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device half*>(x_in), dextents<int32_t, 2>(K, TILE_M));
                auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N));
                auto sA = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(g * 256u), 0);
                auto sB = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(g * 256u), block_n);
                auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
                op_mul.run(sA, sB, cT);
                const uint16_t cap = cT.get_capacity();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cap; ++i) {
                    const bool valid = cT.is_valid_element(i);
                    auto idx = cT.get_multidimensional_index(i);
                    const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                    const float ws = simd_shuffle(ws_lane, c);
                    if (valid) {
                        const uint r = static_cast<uint>(idx[1]);
                        if (r < 16u && c < 32u) {
                            if (DUAL_MODE) {
                                const uint dr = r & 7u;
                                const float ds = (r >= 8u) ? HINT8_DUAL_FP16_LO_INV_SCALE : 1.0f;
                                sg_dst[dr * 32u + c] += cT[i] * (ws * ds);
                            } else {
                                sg_dst[r * 32u + c] += cT[i] * ws;
                            }
                        }
                    }
                }
            } else {
                const size_t k0 = (size_t)g * 256u;
                auto tAg = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device half*>(x_in + k0), dextents<int32_t, 2>(BLOCK_K, M_act), array<int32_t, 2>{1, K});
                auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_stacked + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
                auto mA = tAg.slice(0, 0);
                auto mB = tBg.slice(0, block_n);
                auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
                op_mul.run(mA, mB, cT);
                const uint16_t cap = cT.get_capacity();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cap; ++i) {
                    const bool valid = cT.is_valid_element(i);
                    auto idx = cT.get_multidimensional_index(i);
                    const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                    const float ws = simd_shuffle(ws_lane, c);
                    if (valid) {
                        const uint r = static_cast<uint>(idx[1]);
                        if (r < 16u && c < 32u) {
                            if (DUAL_MODE) {
                                const uint dr = r & 7u;
                                const float ds = (r >= 8u) ? HINT8_DUAL_FP16_LO_INV_SCALE : 1.0f;
                                sg_dst[dr * 32u + c] += cT[i] * (ws * ds);
                            } else {
                                sg_dst[r * 32u + c] += cT[i] * ws;
                            }
                        }
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = tid & 31u;
    const uint row0 = tid >> 5;
    const uint u_block_n = static_cast<uint>(block_n);
    const uint gn = u_block_n + col;
    constexpr uint ROW_ITERS = DUAL_MODE ? ((NUM_SGS == 8u) ? 1u : 2u) : ((NUM_SGS == 8u) ? 2u : 4u);

    uint s_idx = 0u, slice_start = 0u;
    if (u_block_n < n0_lim) { s_idx = 0u; slice_start = 0u; }
    else if (u_block_n < n1_lim) { s_idx = 1u; slice_start = n0_lim; }
    else if (u_block_n < n2_lim) { s_idx = 2u; slice_start = n1_lim; }
    else { s_idx = 3u; slice_start = n2_lim; }
    const uint slice_n = params.slice_rows[s_idx];
    const uint local_block_n = u_block_n - slice_start;
    const bool single_slice_interior = (local_block_n + static_cast<uint>(TILE_N) <= slice_n);

    if (single_slice_interior) {
        const float ws = PER_CHANNEL ? s_stacked[(size_t)params.scale_offsets[s_idx] + (size_t)(local_block_n + col)] : 1.0f;
        device OutT* dst = contiguous_out
            ? out0
            : ((s_idx == 0u) ? out0 : ((s_idx == 1u) ? out1 : ((s_idx == 2u) ? out2 : out3)));
        const uint dst_col = contiguous_out ? gn : (local_block_n + col);
        const uint dst_stride = contiguous_out ? total_n : slice_n;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < ROW_ITERS; ++it) {
            const uint r = row0 + it * NUM_SGS;
            if (r < m_u) {
                const uint off = r * 32u + col;
                float val = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                            (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                if (NUM_SGS == 8u) {
                    val += (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                           (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                }
                store_scalar_out<OutT>(dst, (size_t)r * (size_t)dst_stride + (size_t)dst_col, val * ws);
            }
        }
        return;
    }

    if (gn < total_n) {
        device const float* ws_base = s_stacked;
        uint ws_stride = 0u;
        resolve_stacked_scale_lane(s_stacked, params, n0_lim, n1_lim, n2_lim, total_n, gn, ws_base, ws_stride);
        const float ws = PER_CHANNEL ? ws_base[0] : 1.0f;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < ROW_ITERS; ++it) {
            const uint r = row0 + it * NUM_SGS;
            if (r < m_u) {
                const uint off = r * 32u + col;
                float val = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                            (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                if (NUM_SGS == 8u) {
                    val += (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                           (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                }
                *stacked_out_ptr<OutT>(out0, out1, out2, out3, params, n0_lim, n1_lim, n2_lim, total_n, r, gn) = static_cast<OutT>(val * ws);
            }
        }
    }
}

kernel void matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg8_f32(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device float* out0 [[buffer(3)]],
    device float* out1 [[buffer(4)]],
    device float* out2 [[buffer(5)]],
    device float* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 8u * 32u];
    matmul_i8_f16_nax_stacked4_16x32_impl<float, 8u, true, true>(x_dual, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg8_bf16out(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device bfloat* out0 [[buffer(3)]],
    device bfloat* out1 [[buffer(4)]],
    device bfloat* out2 [[buffer(5)]],
    device bfloat* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 8u * 32u];
    matmul_i8_f16_nax_stacked4_16x32_impl<bfloat, 8u, true, true>(x_dual, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_f32(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device float* out0 [[buffer(3)]],
    device float* out1 [[buffer(4)]],
    device float* out2 [[buffer(5)]],
    device float* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 8u * 32u];
    matmul_i8_f16_nax_stacked4_16x32_impl<float, 4u, true, true>(x_dual, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_dualfp16_nax_pc_stacked4_16x32_sg4_bf16out(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device bfloat* out0 [[buffer(3)]],
    device bfloat* out1 [[buffer(4)]],
    device bfloat* out2 [[buffer(5)]],
    device bfloat* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 8u * 32u];
    matmul_i8_f16_nax_stacked4_16x32_impl<bfloat, 4u, true, true>(x_dual, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_dualfp16_nax_b256_stacked4_16x32_sg4_f32(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device float* out0 [[buffer(3)]],
    device float* out1 [[buffer(4)]],
    device float* out2 [[buffer(5)]],
    device float* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 8u * 32u];
    matmul_i8_f16_nax_stacked4_16x32_impl<float, 4u, true, false>(x_dual, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_dualfp16_nax_b256_stacked4_16x32_sg4_bf16out(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device bfloat* out0 [[buffer(3)]],
    device bfloat* out1 [[buffer(4)]],
    device bfloat* out2 [[buffer(5)]],
    device bfloat* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 8u * 32u];
    matmul_i8_f16_nax_stacked4_16x32_impl<bfloat, 4u, true, false>(x_dual, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_hint8_pc_f16in_stacked4_16x32_sg8_f32(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device float* out0 [[buffer(3)]],
    device float* out1 [[buffer(4)]],
    device float* out2 [[buffer(5)]],
    device float* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 16u * 32u];
    matmul_i8_f16_nax_stacked4_16x32_impl<float, 8u, false, true>(x_f16, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_hint8_pc_f16in_stacked4_16x32_sg8_bf16out(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device bfloat* out0 [[buffer(3)]],
    device bfloat* out1 [[buffer(4)]],
    device bfloat* out2 [[buffer(5)]],
    device bfloat* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 16u * 32u];
    matmul_i8_f16_nax_stacked4_16x32_impl<bfloat, 8u, false, true>(x_f16, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_hint8_pc_f16in_stacked4_16x32_sg4_f32(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device float* out0 [[buffer(3)]],
    device float* out1 [[buffer(4)]],
    device float* out2 [[buffer(5)]],
    device float* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 16u * 32u];
    matmul_i8_f16_nax_stacked4_16x32_impl<float, 4u, false, true>(x_f16, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_hint8_pc_f16in_stacked4_16x32_sg4_bf16out(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device bfloat* out0 [[buffer(3)]],
    device bfloat* out1 [[buffer(4)]],
    device bfloat* out2 [[buffer(5)]],
    device bfloat* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 16u * 32u];
    matmul_i8_f16_nax_stacked4_16x32_impl<bfloat, 4u, false, true>(x_f16, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_hint8_b256_f16in_stacked4_16x32_sg4_f32(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device float* out0 [[buffer(3)]],
    device float* out1 [[buffer(4)]],
    device float* out2 [[buffer(5)]],
    device float* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 16u * 32u];
    matmul_i8_f16_nax_stacked4_16x32_impl<float, 4u, false, false>(x_f16, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_hint8_b256_f16in_stacked4_16x32_sg4_bf16out(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device bfloat* out0 [[buffer(3)]],
    device bfloat* out1 [[buffer(4)]],
    device bfloat* out2 [[buffer(5)]],
    device bfloat* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 16u * 32u];
    matmul_i8_f16_nax_stacked4_16x32_impl<bfloat, 4u, false, false>(x_f16, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

// ---------------------------------------------------------------------------
// 6. Prefill W8A8 NAX GEMMs (m >= 17): Zero-SRAM, Zero-Barrier, 8x8 L2 Swizzle
//    - 128x128 8-SG (4x2 SGs, each 32x64) for m >= 65
//    - 64x128  4-SG (2x2 SGs, each 32x64) for m = 17..64 (or B256)
// ---------------------------------------------------------------------------

template <typename OutT, typename CoopT>
static inline void nax_store_pc_32x64_interior(
    thread const CoopT& cT,
    device const float* x_scales,
    device const float* w_scales,
    device OutT* out,
    uint n_stride,
    float softcap,
    int block_m,
    uint dst_col_base,
    uint simd_lane
) {
    const float xs_lane = x_scales[block_m + static_cast<int>(simd_lane)];
    const float ws_lo = w_scales[simd_lane];
    const float ws_hi = w_scales[simd_lane + 32u];

    if (nax_is_canonical_ct_layout<2, 4>(cT, simd_lane)) {
        const ushort r0 = static_cast<ushort>(((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u));
        const ushort c0 = static_cast<ushort>(((simd_lane & 1u) << 2) | (simd_lane & 8u));
        const float xs0 = simd_shuffle(xs_lane, r0);
        const float xs1 = simd_shuffle(xs_lane, r0 + 8u);
        const float xs2 = simd_shuffle(xs_lane, r0 + 16u);
        const float xs3 = simd_shuffle(xs_lane, r0 + 24u);

        const size_t n_u = (size_t)n_stride;
        device OutT* out_r0 = out + (size_t)(block_m + static_cast<int>(r0)) * n_u + (size_t)(dst_col_base + static_cast<uint>(c0));
        device OutT* out_r1 = out_r0 + 8u * n_u;
        device OutT* out_r2 = out_r0 + 16u * n_u;
        device OutT* out_r3 = out_r0 + 24u * n_u;
        const bool aligned4 = ((n_stride & 3u) == 0u) && ((dst_col_base & 3u) == 0u);

        #pragma clang loop unroll(full)
        for (uint16_t nc = 0u; nc < 4u; ++nc) {
            const float ws_src = (nc < 2u) ? ws_lo : ws_hi;
            const ushort col_base = c0 + static_cast<ushort>((nc & 1u) * 16u);
            const uint16_t b0 = nc * 8u;
            const uint16_t b1 = 32u + nc * 8u;
            const float4 wv = float4(
                simd_shuffle(ws_src, col_base + 0u),
                simd_shuffle(ws_src, col_base + 1u),
                simd_shuffle(ws_src, col_base + 2u),
                simd_shuffle(ws_src, col_base + 3u));
            const float4 v0 = hint8_apply_softcap4(float4(float(cT[b0 + 0u]), float(cT[b0 + 1u]), float(cT[b0 + 2u]), float(cT[b0 + 3u])) * (xs0 * wv), softcap);
            const float4 v1 = hint8_apply_softcap4(float4(float(cT[b0 + 4u]), float(cT[b0 + 5u]), float(cT[b0 + 6u]), float(cT[b0 + 7u])) * (xs1 * wv), softcap);
            const float4 v2 = hint8_apply_softcap4(float4(float(cT[b1 + 0u]), float(cT[b1 + 1u]), float(cT[b1 + 2u]), float(cT[b1 + 3u])) * (xs2 * wv), softcap);
            const float4 v3 = hint8_apply_softcap4(float4(float(cT[b1 + 4u]), float(cT[b1 + 5u]), float(cT[b1 + 6u]), float(cT[b1 + 7u])) * (xs3 * wv), softcap);
            const uint co = (uint)nc * 16u;
            store_vec4_out<OutT>(out_r0 + co, v0, aligned4);
            store_vec4_out<OutT>(out_r1 + co, v1, aligned4);
            store_vec4_out<OutT>(out_r2 + co, v2, aligned4);
            store_vec4_out<OutT>(out_r3 + co, v3, aligned4);
        }
        return;
    }

    const uint16_t cap = cT.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        const bool valid = cT.is_valid_element(i);
        auto idx = cT.get_multidimensional_index(i);
        const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
        const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
        const float xs_v = simd_shuffle(xs_lane, r);
        const float ws_v = (c < 32u) ? simd_shuffle(ws_lo, c & 31u) : simd_shuffle(ws_hi, c & 31u);
        if (valid) {
            const uint gm = static_cast<uint>(block_m + idx[1]);
            const float val = hint8_apply_softcap(float(cT[i]) * (xs_v * ws_v), softcap);
            store_scalar_out<OutT>(out, (size_t)gm * (size_t)n_stride + (size_t)(dst_col_base + static_cast<uint>(idx[0])), val);
        }
    }
}

template <typename OutT, int TILE_M>
static inline void matmul_i8_w8a8_nax_pc_prefill_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* w_i8,
    device const float* w_scales,
    device OutT* out,
    constant LinearHint8Params& params,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_N = 128;
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;

    const uint tiles_x = (params.n + 127u) >> 7;
    const uint tiles_y = (params.m + static_cast<uint>(TILE_M - 1)) / static_cast<uint>(TILE_M);
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) return;
    const uint2 tile = swizzle_tile_prefill(tg_id, tiles_x, tiles_y, params.n, params.m);

    const int block_m = static_cast<int>(tile.y) * TILE_M + static_cast<int>(simd_id >> 1) * SG_M;
    const int block_n = static_cast<int>(tile.x) * TILE_N + static_cast<int>(simd_id & 1u) * SG_N;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));

    if (block_m + SG_M <= M && block_n + SG_N <= N) {
        auto sA = tA.template slice<dynamic_extent, SG_M>(0, block_m);
        auto sB = tB.template slice<dynamic_extent, SG_N>(0, block_n);
        auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
        op_full.run(sA, sB, cT);
        nax_store_pc_32x64_interior<OutT>(cT, x_scales, w_scales + (size_t)block_n, out, params.n, params.softcap, block_m, static_cast<uint>(block_n), simd_lane);
        return;
    }

    auto mA = tA.slice(0, block_m);
    auto mB = tB.slice(0, block_n);
    auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op_full.run(mA, mB, cT);

    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const uint lane_gn_lo = static_cast<uint>(block_n) + simd_lane;
    const uint lane_gn_hi = lane_gn_lo + 32u;
    const float xs_lane = (lane_gm < params.m) ? x_scales[lane_gm] : 0.0f;
    const float ws_lo = (lane_gn_lo < params.n) ? w_scales[lane_gn_lo] : 0.0f;
    const float ws_hi = (lane_gn_hi < params.n) ? w_scales[lane_gn_hi] : 0.0f;

    const uint16_t cap = cT.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        const bool valid = cT.is_valid_element(i);
        auto idx = cT.get_multidimensional_index(i);
        const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
        const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
        const float xs_v = simd_shuffle(xs_lane, r);
        const float ws_v = (c < 32u) ? simd_shuffle(ws_lo, c & 31u) : simd_shuffle(ws_hi, c & 31u);
        if (valid) {
            const uint gn = static_cast<uint>(block_n + idx[0]);
            const uint gm = static_cast<uint>(block_m + idx[1]);
            if (gn < params.n && gm < params.m) {
                const float val = hint8_apply_softcap(float(cT[i]) * (xs_v * ws_v), params.softcap);
                store_scalar_out<OutT>(out, (size_t)gm * (size_t)params.n + (size_t)gn, val);
            }
        }
    }
}

kernel void matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearHint8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    matmul_i8_w8a8_nax_pc_prefill_impl<float, 128>(x_i8, x_scales, w_i8, w_scales, out, params, tg_id, simd_lane, simd_id);
}

kernel void matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_bf16out(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant LinearHint8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    matmul_i8_w8a8_nax_pc_prefill_impl<bfloat, 128>(x_i8, x_scales, w_i8, w_scales, out, params, tg_id, simd_lane, simd_id);
}

kernel void matmul_i8_w8a8_nax_pc_layouts_64x128_sg4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearHint8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    matmul_i8_w8a8_nax_pc_prefill_impl<float, 64>(x_i8, x_scales, w_i8, w_scales, out, params, tg_id, simd_lane, simd_id);
}

kernel void matmul_i8_w8a8_nax_pc_layouts_64x128_sg4_bf16out(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant LinearHint8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    matmul_i8_w8a8_nax_pc_prefill_impl<bfloat, 64>(x_i8, x_scales, w_i8, w_scales, out, params, tg_id, simd_lane, simd_id);
}

template <typename OutT, int TILE_M>
static inline void matmul_i8_w8a8_nax_pc_prefill_stacked4_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* w_stacked,
    device const float* s_stacked,
    device OutT* out0,
    device OutT* out1,
    device OutT* out2,
    device OutT* out3,
    constant StackedHint8Params& params,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_N = 128;
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;

    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);

    const uint tiles_x = (total_n + 127u) >> 7;
    const uint tiles_y = (params.m + static_cast<uint>(TILE_M - 1)) / static_cast<uint>(TILE_M);
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) return;
    const uint2 tile = swizzle_tile_prefill(tg_id, tiles_x, tiles_y, total_n, params.m);

    const int block_m = static_cast<int>(tile.y) * TILE_M + static_cast<int>(simd_id >> 1) * SG_M;
    const int block_n = static_cast<int>(tile.x) * TILE_N + static_cast<int>(simd_id & 1u) * SG_N;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(total_n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const bool contiguous_out = (params.flags & 1u) != 0u;
    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N));

    const uint u_block_n = static_cast<uint>(block_n);
    uint s_idx = 0u, slice_start = 0u;
    if (u_block_n < n0_lim) { s_idx = 0u; slice_start = 0u; }
    else if (u_block_n < n1_lim) { s_idx = 1u; slice_start = n0_lim; }
    else if (u_block_n < n2_lim) { s_idx = 2u; slice_start = n1_lim; }
    else { s_idx = 3u; slice_start = n2_lim; }
    const uint slice_n = params.slice_rows[s_idx];
    const uint local_block_n = u_block_n - slice_start;
    const bool single_slice_interior = (block_m + SG_M <= M) && (local_block_n + static_cast<uint>(SG_N) <= slice_n);

    if (single_slice_interior) {
        auto sA = tA.template slice<dynamic_extent, SG_M>(0, block_m);
        auto sB = tB.template slice<dynamic_extent, SG_N>(0, block_n);
        auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
        op_full.run(sA, sB, cT);

        device const float* ws_slice = s_stacked + (size_t)params.scale_offsets[s_idx] + (size_t)local_block_n;
        device OutT* dst = contiguous_out
            ? out0
            : ((s_idx == 0u) ? out0 : ((s_idx == 1u) ? out1 : ((s_idx == 2u) ? out2 : out3)));
        const uint dst_col_base = contiguous_out ? u_block_n : local_block_n;
        const uint dst_stride = contiguous_out ? total_n : slice_n;
        nax_store_pc_32x64_interior<OutT>(cT, x_scales, ws_slice, dst, dst_stride, 0.0f, block_m, dst_col_base, simd_lane);
        return;
    }

    const uint lane_gn_lo = u_block_n + simd_lane;
    const uint lane_gn_hi = lane_gn_lo + 32u;
    device const float* ws_base_lo = s_stacked;
    device const float* ws_base_hi = s_stacked;
    uint ws_stride_lo = 0u, ws_stride_hi = 0u;
    resolve_stacked_scale_lane(s_stacked, params, n0_lim, n1_lim, n2_lim, total_n, lane_gn_lo, ws_base_lo, ws_stride_lo);
    resolve_stacked_scale_lane(s_stacked, params, n0_lim, n1_lim, n2_lim, total_n, lane_gn_hi, ws_base_hi, ws_stride_hi);

    auto mA = tA.slice(0, block_m);
    auto mB = tB.slice(0, block_n);
    auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op_full.run(mA, mB, cT);

    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const float xs_lane = (lane_gm < params.m) ? x_scales[lane_gm] : 0.0f;
    const float ws_lo = (lane_gn_lo < total_n) ? ws_base_lo[0] : 0.0f;
    const float ws_hi = (lane_gn_hi < total_n) ? ws_base_hi[0] : 0.0f;

    const uint16_t cap = cT.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        const bool valid = cT.is_valid_element(i);
        auto idx = cT.get_multidimensional_index(i);
        const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
        const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
        const float xs_v = simd_shuffle(xs_lane, r);
        const float ws_v = (c < 32u) ? simd_shuffle(ws_lo, c & 31u) : simd_shuffle(ws_hi, c & 31u);
        if (valid) {
            const uint gn = static_cast<uint>(block_n + idx[0]);
            const uint gm = static_cast<uint>(block_m + idx[1]);
            if (gn < total_n && gm < params.m) {
                *stacked_out_ptr<OutT>(out0, out1, out2, out3, params, n0_lim, n1_lim, n2_lim, total_n, gm, gn) =
                    static_cast<OutT>(float(cT[i]) * (xs_v * ws_v));
            }
        }
    }
}

kernel void matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_stacked [[buffer(2)]],
    device const float* s_stacked [[buffer(3)]],
    device float* out0 [[buffer(4)]],
    device float* out1 [[buffer(5)]],
    device float* out2 [[buffer(6)]],
    device float* out3 [[buffer(7)]],
    constant StackedHint8Params& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    matmul_i8_w8a8_nax_pc_prefill_stacked4_impl<float, 128>(x_i8, x_scales, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_id, simd_lane, simd_id);
}

kernel void matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_bf16out(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_stacked [[buffer(2)]],
    device const float* s_stacked [[buffer(3)]],
    device bfloat* out0 [[buffer(4)]],
    device bfloat* out1 [[buffer(5)]],
    device bfloat* out2 [[buffer(6)]],
    device bfloat* out3 [[buffer(7)]],
    constant StackedHint8Params& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    matmul_i8_w8a8_nax_pc_prefill_stacked4_impl<bfloat, 128>(x_i8, x_scales, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_id, simd_lane, simd_id);
}

kernel void matmul_i8_w8a8_nax_pc_layouts_stacked4_64x128_sg4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_stacked [[buffer(2)]],
    device const float* s_stacked [[buffer(3)]],
    device float* out0 [[buffer(4)]],
    device float* out1 [[buffer(5)]],
    device float* out2 [[buffer(6)]],
    device float* out3 [[buffer(7)]],
    constant StackedHint8Params& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    matmul_i8_w8a8_nax_pc_prefill_stacked4_impl<float, 64>(x_i8, x_scales, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_id, simd_lane, simd_id);
}

kernel void matmul_i8_w8a8_nax_pc_layouts_stacked4_64x128_sg4_bf16out(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_stacked [[buffer(2)]],
    device const float* s_stacked [[buffer(3)]],
    device bfloat* out0 [[buffer(4)]],
    device bfloat* out1 [[buffer(5)]],
    device bfloat* out2 [[buffer(6)]],
    device bfloat* out3 [[buffer(7)]],
    constant StackedHint8Params& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    matmul_i8_w8a8_nax_pc_prefill_stacked4_impl<bfloat, 64>(x_i8, x_scales, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_id, simd_lane, simd_id);
}

// B256 W8A8 NAX Prefill (64x128 4-SG, 0 SRAM, 0 barriers)
template <typename OutT>
static inline void matmul_i8_w8a8_nax_b256_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* w_i8,
    device const float* w_scales,
    device OutT* out,
    constant LinearHint8Params& params,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 128;
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;
    constexpr int BLOCK_K = 256;

    const uint tiles_x = (params.n + 127u) >> 7;
    const uint tiles_y = (params.m + 63u) >> 6;
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) return;
    const uint2 tile = swizzle_tile_prefill(tg_id, tiles_x, tiles_y, params.n, params.m);

    const int block_m = static_cast<int>(tile.y) * TILE_M + static_cast<int>(simd_id >> 1) * SG_M;
    const int block_n = static_cast<int>(tile.x) * TILE_N + static_cast<int>(simd_id & 1u) * SG_N;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));

    float acc[64];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < 64u; ++i) acc[i] = 0.0f;

    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const uint lane_gn_lo = static_cast<uint>(block_n) + simd_lane;
    const uint lane_gn_hi = lane_gn_lo + 32u;

    const bool interior = (block_m + SG_M <= M) && (block_n + SG_N <= N);
    if (interior) {
        auto sA0 = tA.template slice<BLOCK_K, SG_M>(0, block_m);
        auto sB0 = tB.template slice<BLOCK_K, SG_N>(0, block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
        const uint16_t cap = cT.get_capacity();
        for (uint g = 0u; g < params.num_blocks; ++g) {
            const int k0 = static_cast<int>(g * 256u);
            auto sA = tA.template slice<BLOCK_K, SG_M>(k0, block_m);
            auto sB = tB.template slice<BLOCK_K, SG_N>(k0, block_n);
            op_mul.run(sA, sB, cT);
            const float xs_lane = x_scales[(size_t)g * (size_t)params.m + (size_t)lane_gm];
            const float ws_lo = w_scales[(size_t)g * (size_t)params.n + (size_t)lane_gn_lo];
            const float ws_hi = w_scales[(size_t)g * (size_t)params.n + (size_t)lane_gn_hi];
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v = (c < 32u) ? simd_shuffle(ws_lo, c & 31u) : simd_shuffle(ws_hi, c & 31u);
                if (valid) acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn = static_cast<uint>(block_n + idx[0]);
                const uint gm = static_cast<uint>(block_m + idx[1]);
                store_scalar_out<OutT>(out, (size_t)gm * (size_t)params.n + (size_t)gn, hint8_apply_softcap(acc[i], params.softcap));
            }
        }
        return;
    }

    auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
    auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
    auto mA0 = tA0.slice(0, block_m);
    auto mB0 = tB0.slice(0, block_n);
    auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
    const uint16_t cap = cT.get_capacity();
    for (uint g = 0u; g < params.num_blocks; ++g) {
        const size_t k0 = (size_t)g * 256u;
        auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8 + k0), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
        auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8 + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
        auto mA = tAg.slice(0, block_m);
        auto mB = tBg.slice(0, block_n);
        op_mul.run(mA, mB, cT);
        const float xs_lane = (lane_gm < params.m) ? x_scales[(size_t)g * (size_t)params.m + (size_t)lane_gm] : 0.0f;
        const float ws_lo = (lane_gn_lo < params.n) ? w_scales[(size_t)g * (size_t)params.n + (size_t)lane_gn_lo] : 0.0f;
        const float ws_hi = (lane_gn_hi < params.n) ? w_scales[(size_t)g * (size_t)params.n + (size_t)lane_gn_hi] : 0.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cT.is_valid_element(i);
            auto idx = cT.get_multidimensional_index(i);
            const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
            const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
            const float xs_v = simd_shuffle(xs_lane, r);
            const float ws_v = (c < 32u) ? simd_shuffle(ws_lo, c & 31u) : simd_shuffle(ws_hi, c & 31u);
            if (valid) acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint gn = static_cast<uint>(block_n + idx[0]);
            const uint gm = static_cast<uint>(block_m + idx[1]);
            if (gn < params.n && gm < params.m) {
                store_scalar_out<OutT>(out, (size_t)gm * (size_t)params.n + (size_t)gn, hint8_apply_softcap(acc[i], params.softcap));
            }
        }
    }
}

kernel void matmul_i8_w8a8_nax_b256_layouts_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearHint8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    matmul_i8_w8a8_nax_b256_impl<float>(x_i8, x_scales, w_i8, w_scales, out, params, tg_id, simd_lane, simd_id);
}

kernel void matmul_i8_w8a8_nax_b256_layouts_bf16out(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant LinearHint8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    matmul_i8_w8a8_nax_b256_impl<bfloat>(x_i8, x_scales, w_i8, w_scales, out, params, tg_id, simd_lane, simd_id);
}

template <typename OutT>
static inline void matmul_i8_w8a8_nax_b256_stacked4_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* w_stacked,
    device const float* s_stacked,
    device OutT* out0,
    device OutT* out1,
    device OutT* out2,
    device OutT* out3,
    constant StackedHint8Params& params,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 128;
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;
    constexpr int BLOCK_K = 256;

    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);

    const uint tiles_x = (total_n + 127u) >> 7;
    const uint tiles_y = (params.m + 63u) >> 6;
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) return;
    const uint2 tile = swizzle_tile_prefill(tg_id, tiles_x, tiles_y, total_n, params.m);

    const int block_m = static_cast<int>(tile.y) * TILE_M + static_cast<int>(simd_id >> 1) * SG_M;
    const int block_n = static_cast<int>(tile.x) * TILE_N + static_cast<int>(simd_id & 1u) * SG_N;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(total_n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const uint lane_gn_lo = static_cast<uint>(block_n) + simd_lane;
    const uint lane_gn_hi = lane_gn_lo + 32u;
    device const float* ws_base_lo = s_stacked;
    device const float* ws_base_hi = s_stacked;
    uint ws_stride_lo = 0u, ws_stride_hi = 0u;
    resolve_stacked_scale_lane(s_stacked, params, n0_lim, n1_lim, n2_lim, total_n, lane_gn_lo, ws_base_lo, ws_stride_lo);
    resolve_stacked_scale_lane(s_stacked, params, n0_lim, n1_lim, n2_lim, total_n, lane_gn_hi, ws_base_hi, ws_stride_hi);

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;

    float acc[64];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < 64u; ++i) acc[i] = 0.0f;

    auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
    auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
    auto mA0 = tA0.slice(0, block_m);
    auto mB0 = tB0.slice(0, block_n);
    auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
    const uint16_t cap = cT.get_capacity();

    for (uint g = 0u; g < params.num_blocks; ++g) {
        const size_t k0 = (size_t)g * 256u;
        auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8 + k0), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
        auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_stacked + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
        auto mA = tAg.slice(0, block_m);
        auto mB = tBg.slice(0, block_n);
        op_mul.run(mA, mB, cT);
        const float xs_lane = (lane_gm < params.m) ? x_scales[(size_t)g * (size_t)params.m + (size_t)lane_gm] : 0.0f;
        const float ws_lo = (lane_gn_lo < total_n) ? ws_base_lo[(size_t)g * (size_t)ws_stride_lo] : 0.0f;
        const float ws_hi = (lane_gn_hi < total_n) ? ws_base_hi[(size_t)g * (size_t)ws_stride_hi] : 0.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cT.is_valid_element(i);
            auto idx = cT.get_multidimensional_index(i);
            const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
            const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
            const float xs_v = simd_shuffle(xs_lane, r);
            const float ws_v = (c < 32u) ? simd_shuffle(ws_lo, c & 31u) : simd_shuffle(ws_hi, c & 31u);
            if (valid) acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint gn = static_cast<uint>(block_n + idx[0]);
            const uint gm = static_cast<uint>(block_m + idx[1]);
            if (gn < total_n && gm < params.m) {
                *stacked_out_ptr<OutT>(out0, out1, out2, out3, params, n0_lim, n1_lim, n2_lim, total_n, gm, gn) = static_cast<OutT>(acc[i]);
            }
        }
    }
}

kernel void matmul_i8_w8a8_nax_b256_layouts_stacked4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_stacked [[buffer(2)]],
    device const float* s_stacked [[buffer(3)]],
    device float* out0 [[buffer(4)]],
    device float* out1 [[buffer(5)]],
    device float* out2 [[buffer(6)]],
    device float* out3 [[buffer(7)]],
    constant StackedHint8Params& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    matmul_i8_w8a8_nax_b256_stacked4_impl<float>(x_i8, x_scales, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_id, simd_lane, simd_id);
}

kernel void matmul_i8_w8a8_nax_b256_layouts_stacked4_bf16out(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_stacked [[buffer(2)]],
    device const float* s_stacked [[buffer(3)]],
    device bfloat* out0 [[buffer(4)]],
    device bfloat* out1 [[buffer(5)]],
    device bfloat* out2 [[buffer(6)]],
    device bfloat* out3 [[buffer(7)]],
    constant StackedHint8Params& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    matmul_i8_w8a8_nax_b256_stacked4_impl<bfloat>(x_i8, x_scales, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_id, simd_lane, simd_id);
}

// ---------------------------------------------------------------------------
// 7. Fused LM Head Kernels (Argmax Stage-1/Stage-2 & TopK-Stats, Softcap Epilogue)
//    All Argmax Stage-1 kernels cover 64 vocab rows per TG -> exact match with
//    `num_tgs_per_row = (vocab_size + 63) / 64` in Inkling-2's ScratchLayout!
// ---------------------------------------------------------------------------

// Stage 1 (m = 1..8 Dual-FP16 or m = 9..16 FP16-in): 2 x 32-col NAX passes per TG = 64 rows/TG!
// Grid = ((vocab_size + 63) / 64, 1, 1), tg = (256, 1, 1) (8 SGs).
template <uint NUM_SGS, bool DUAL_MODE, bool PER_CHANNEL>
static inline void lm_head_argmax_f16_nax_64_impl(
    device const half* x_in,
    device const int8_t* w_i8,
    device const float* w_scales,
    device float* partial_vals,
    device uint* partial_ids,
    device uint* partial_flags,
    constant LmHeadArgmaxHint8Params& p,
    threadgroup float* tg_partials,
    uint tile_x,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = PER_CHANNEL ? 64 : 256;
    constexpr uint TILE_ELEMS = DUAL_MODE ? (8u * 32u) : (16u * 32u);

    const uint m_u = p.m;
    const uint m_max = DUAL_MODE ? 8u : 16u;
    const int N = static_cast<int>(p.vocab_size);
    const int K = static_cast<int>(p.k);
    if (m_u == 0u || m_u > m_max || K <= 0) return;

    const bool x_padded_flag = (p.flags & 2u) != 0u;
    const int M_act = DUAL_MODE ? static_cast<int>(8u + m_u) : static_cast<int>(m_u);
    const int M_eff = x_padded_flag ? TILE_M : M_act;
    const uint num_k_tiles = p.k / static_cast<uint>(BLOCK_K);

    constexpr uint ROW_ITERS = DUAL_MODE ? ((NUM_SGS == 8u) ? 1u : 2u) : ((NUM_SGS == 8u) ? 2u : 4u);
    float best_v[ROW_ITERS];
    uint best_id[ROW_ITERS];
    uint any_nf[ROW_ITERS];
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < ROW_ITERS; ++it) {
        best_v[it] = -FLT_MAX;
        best_id[it] = 0xFFFFFFFFu;
        any_nf[it] = 0u;
    }

    threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    #pragma clang loop unroll(full)
    for (uint sub = 0u; sub < 2u; ++sub) {
        const int block_n = static_cast<int>(tile_x * 64u + sub * 32u);
        if (block_n >= N) break;

        if (PER_CHANNEL) {
            hint8_nax_sg_kslice<NUM_SGS, DUAL_MODE>(x_in, w_i8, sg_dst, K, N, M_act, M_eff, block_n, simd_lane, simd_id);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
                TILE_M, TILE_N, BLOCK_K, false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
            mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;

            for (uint g = simd_id; g < num_k_tiles; g += NUM_SGS) {
                const uint gn_lane = static_cast<uint>(block_n) + simd_lane;
                const float ws_lane = (gn_lane < p.vocab_size) ? w_scales[(size_t)g * (size_t)p.vocab_size + (size_t)gn_lane] : 0.0f;
                const size_t k0 = (size_t)g * 256u;
                auto tAg = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device half*>(x_in + k0), dextents<int32_t, 2>(BLOCK_K, M_act), array<int32_t, 2>{1, K});
                auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_i8 + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
                auto mA = tAg.slice(0, 0);
                auto mB = tBg.slice(0, block_n);
                auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
                op_mul.run(mA, mB, cT);
                const uint16_t cap = cT.get_capacity();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cap; ++i) {
                    const bool valid = cT.is_valid_element(i);
                    auto idx = cT.get_multidimensional_index(i);
                    const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                    const float ws = simd_shuffle(ws_lane, c);
                    if (valid) {
                        const uint r = static_cast<uint>(idx[1]);
                        if (r < 16u && c < 32u) {
                            if (DUAL_MODE) {
                                const uint dr = r & 7u;
                                const float ds = (r >= 8u) ? HINT8_DUAL_FP16_LO_INV_SCALE : 1.0f;
                                sg_dst[dr * 32u + c] += cT[i] * (ws * ds);
                            } else {
                                sg_dst[r * 32u + c] += cT[i] * ws;
                            }
                        }
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint col = simd_lane;
        const uint gn = static_cast<uint>(block_n) + col;
        const bool valid_col = gn < p.vocab_size && output_allowed(gn, p.mask);
        const float ws = (PER_CHANNEL && valid_col) ? w_scales[gn] : 1.0f;

        #pragma clang loop unroll(full)
        for (uint it = 0u; it < ROW_ITERS; ++it) {
            const uint r = simd_id + it * NUM_SGS;
            if (r < m_u) {
                const uint off = r * 32u + col;
                float val = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                            (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                if (NUM_SGS == 8u) {
                    val += (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                           (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                }
                if (valid_col) {
                    const float scaled = val * ws;
                    if (is_nonfinite_bits(scaled)) {
                        any_nf[it] = 1u;
                    } else if (scaled > best_v[it] || (scaled == best_v[it] && gn < best_id[it])) {
                        best_v[it] = scaled;
                        best_id[it] = gn;
                    }
                }
            }
        }
        if (sub == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Each lane owns the same row in both 32-column halves.
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < ROW_ITERS; ++it) {
        const uint r = simd_id + it * NUM_SGS;
        if (r < m_u) {
            const float vmax = simd_max(best_v[it]);
            const uint id = simd_min(best_v[it] == vmax ? best_id[it] : 0xFFFFFFFFu);
            const uint nf = simd_or(any_nf[it]);
            if (simd_lane == 0u) {
                const ulong tidx = ulong(r) * ulong(p.num_tgs_per_row) + ulong(tile_x);
                partial_vals[tidx] = vmax;
                partial_ids[tidx] = id;
                partial_flags[tidx] = nf;
            }
        }
    }
}

kernel void lm_head_argmax_hint8_pc_dualfp16(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* partial_vals [[buffer(3)]],
    device uint* partial_ids [[buffer(4)]],
    device uint* partial_flags [[buffer(5)]],
    constant LmHeadArgmaxHint8Params& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 8u * 32u];
    lm_head_argmax_f16_nax_64_impl<8u, true, true>(x_dual, w_i8, w_scales, partial_vals, partial_ids, partial_flags, p, tg_partials, tg_id.x, simd_lane, simd_id);
}

kernel void lm_head_argmax_hint8_pc_f16in(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* partial_vals [[buffer(3)]],
    device uint* partial_ids [[buffer(4)]],
    device uint* partial_flags [[buffer(5)]],
    constant LmHeadArgmaxHint8Params& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 16u * 32u];
    lm_head_argmax_f16_nax_64_impl<8u, false, true>(x_f16, w_i8, w_scales, partial_vals, partial_ids, partial_flags, p, tg_partials, tg_id.x, simd_lane, simd_id);
}

kernel void lm_head_argmax_hint8_b256_dualfp16(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* partial_vals [[buffer(3)]],
    device uint* partial_ids [[buffer(4)]],
    device uint* partial_flags [[buffer(5)]],
    constant LmHeadArgmaxHint8Params& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 8u * 32u];
    lm_head_argmax_f16_nax_64_impl<4u, true, false>(x_dual, w_i8, w_scales, partial_vals, partial_ids, partial_flags, p, tg_partials, tg_id.x, simd_lane, simd_id);
}

kernel void lm_head_argmax_hint8_b256_f16in(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* partial_vals [[buffer(3)]],
    device uint* partial_ids [[buffer(4)]],
    device uint* partial_flags [[buffer(5)]],
    constant LmHeadArgmaxHint8Params& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 16u * 32u];
    lm_head_argmax_f16_nax_64_impl<4u, false, false>(x_f16, w_i8, w_scales, partial_vals, partial_ids, partial_flags, p, tg_partials, tg_id.x, simd_lane, simd_id);
}

// Fused Dual-FP16 / F16-in LM Head + Softcap + Tile-Max + Tile-SumExp (64 cols/TG, 2 x 32-col NAX passes).
// Grid = (ceil(vocab_size / 64), 1, 1), tg = (256, 1, 1) (8 SGs).
static inline float topk_logit(float raw, uint col, constant LmHeadTopkStatsHint8Params& p) {
    return output_allowed(col, p.mask) ? hint8_apply_softcap(raw, p.softcap) : p.suppressed_logit;
}

template <bool DUAL_MODE>
static inline void lm_head_topk_stats_f16_nax_64_impl(
    device const half* x_in,
    device const int8_t* w_i8,
    device const float* w_scales,
    device float* logits_out,
    device float* tile_max,
    device float* tile_sum_exp,
    constant LmHeadTopkStatsHint8Params& p,
    threadgroup float* tg_partials,
    uint tile_x,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_M = 16;
    constexpr uint NUM_SGS = 8u;
    constexpr uint TILE_ELEMS = DUAL_MODE ? (8u * 32u) : (16u * 32u);
    constexpr uint ROW_ITERS = DUAL_MODE ? 1u : 2u;

    const uint m_u = p.m;
    const uint m_max = DUAL_MODE ? 8u : 16u;
    const int N = static_cast<int>(p.vocab_size);
    const int K = static_cast<int>(p.k);
    if (m_u == 0u || m_u > m_max || K <= 0) return;

    const bool x_padded_flag = (p.flags & 2u) != 0u;
    const int M_act = DUAL_MODE ? static_cast<int>(8u + m_u) : static_cast<int>(m_u);
    const int M_eff = x_padded_flag ? TILE_M : M_act;
    const float inv_temp_log2e = p.inv_temp * M_LOG2E_F;

    float m_acc[ROW_ITERS];
    float se_acc[ROW_ITERS];
    uint nf_acc[ROW_ITERS];
    #pragma clang loop unroll(full)
    for (uint it = 0u; it < ROW_ITERS; ++it) {
        m_acc[it] = -INFINITY;
        se_acc[it] = 0.0f;
        nf_acc[it] = 0u;
    }

    threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    #pragma clang loop unroll(full)
    for (uint sub = 0u; sub < 2u; ++sub) {
        const int block_n = static_cast<int>(tile_x * 64u + sub * 32u);
        if (block_n >= N) break;

        hint8_nax_sg_kslice<NUM_SGS, DUAL_MODE>(x_in, w_i8, sg_dst, K, N, M_act, M_eff, block_n, simd_lane, simd_id);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint col = simd_lane;
        const uint gn = static_cast<uint>(block_n) + col;
        const bool valid_col = (gn < p.vocab_size);
        const float ws = valid_col ? w_scales[gn] : 0.0f;

        #pragma clang loop unroll(full)
        for (uint it = 0u; it < ROW_ITERS; ++it) {
            const uint r = simd_id + it * NUM_SGS;
            if (r < m_u) {
                const uint off = r * 32u + col;
                const float y_acc =
                    (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                    (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]) +
                    (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                    (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                const float raw = y_acc * ws;
                const float val = valid_col ? topk_logit(raw, gn, p) : -INFINITY;
                if (valid_col) {
                    logits_out[ulong(r) * ulong(p.vocab_size) + ulong(gn)] = val;
                }
                const uint nf = (valid_col && is_nonfinite_bits(val)) ? 1u : 0u;
                nf_acc[it] |= simd_or(nf);
                const float sm = simd_max(val);
                const float sse = simd_sum(valid_col ? exp2((val - sm) * inv_temp_log2e) : 0.0f);
                if (simd_lane == 0u) {
                    if (sub == 0u) {
                        m_acc[it] = sm;
                        se_acc[it] = sse;
                    } else if (sse > 0.0f) {
                        const float nm = max(m_acc[it], sm);
                        const float old_s = (se_acc[it] > 0.0f) ? exp2((m_acc[it] - nm) * inv_temp_log2e) : 0.0f;
                        const float new_s = exp2((sm - nm) * inv_temp_log2e);
                        se_acc[it] = se_acc[it] * old_s + sse * new_s;
                        m_acc[it] = nm;
                    }
                }
            }
        }
        if (sub == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < ROW_ITERS; ++it) {
            const uint r = simd_id + it * NUM_SGS;
            if (r < m_u) {
                const ulong tidx = ulong(r) * ulong(p.num_tiles_n) + ulong(tile_x);
                const bool nf = (nf_acc[it] != 0u);
                tile_max[tidx] = nf ? NAN : m_acc[it];
                tile_sum_exp[tidx] = nf ? 0.0f : se_acc[it];
            }
        }
    }
}

kernel void lm_head_topk_stats_dualfp16_hint8_pc(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* logits_out [[buffer(3)]],
    device float* tile_max [[buffer(4)]],
    device float* tile_sum_exp [[buffer(5)]],
    constant LmHeadTopkStatsHint8Params& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 8u * 32u];
    lm_head_topk_stats_f16_nax_64_impl<true>(x_dual, w_i8, w_scales, logits_out, tile_max, tile_sum_exp, p, tg_partials, tg_id.x, simd_lane, simd_id);
}

kernel void lm_head_topk_stats_f16in_hint8_pc(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* logits_out [[buffer(3)]],
    device float* tile_max [[buffer(4)]],
    device float* tile_sum_exp [[buffer(5)]],
    constant LmHeadTopkStatsHint8Params& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 16u * 32u];
    lm_head_topk_stats_f16_nax_64_impl<false>(x_f16, w_i8, w_scales, logits_out, tile_max, tile_sum_exp, p, tg_partials, tg_id.x, simd_lane, simd_id);
}

#endif // HINT8_HAS_MPP_NAX

// ---------------------------------------------------------------------------
// 8. M = 1 W8A32 LM Head Argmax Stage-1 (64 rows/TG, 4 SGs x 16 rows, 128-bit uint4)
//    + Stage-2 Argmax Reduction (exact tie-break + optional softcap epilogue)
// ---------------------------------------------------------------------------

template <bool PER_CHANNEL>
static inline void lm_head_argmax_m1_impl(
    device const float* x_rot,
    device const char* w_i8,
    device const float* w_scales,
    device float* partial_vals,
    device uint* partial_ids,
    device uint* partial_flags,
    constant LmHeadArgmaxHint8Params& p,
    threadgroup float* tg_v,
    threadgroup uint* tg_i,
    threadgroup uint* tg_f,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id
) {
    const uint tok = tg_id.y;
    if (tok >= p.m) return;
    const uint base_row = tg_id.x * 64u + simd_id * 16u;
    device const float* x_row = x_rot + ulong(tok) * ulong(p.k);

    float best_v = -FLT_MAX;
    uint best_id = 0xFFFFFFFFu;
    uint nf = 0u;

    if (PER_CHANNEL) {
        const ulong ku = ulong(p.k);
        for (uint r = 0u; r < 16u; r += 4u) {
            const uint n0 = base_row + r;
            if (n0 >= p.vocab_size) break;
            if (n0 + 3u < p.vocab_size) {
                float a0, a1, a2, a3;
                dot_hint8_pc_prerotated_4rows(
                    x_row,
                    w_i8 + ulong(n0 + 0u) * ku,
                    w_i8 + ulong(n0 + 1u) * ku,
                    w_i8 + ulong(n0 + 2u) * ku,
                    w_i8 + ulong(n0 + 3u) * ku,
                    p.num_blocks, simd_lane, a0, a1, a2, a3);
                const float v0 = hint8_simd_sum_xor(a0) * w_scales[n0 + 0u];
                const float v1 = hint8_simd_sum_xor(a1) * w_scales[n0 + 1u];
                const float v2 = hint8_simd_sum_xor(a2) * w_scales[n0 + 2u];
                const float v3 = hint8_simd_sum_xor(a3) * w_scales[n0 + 3u];
                if (simd_lane == 0u) {
                    const float vs[4] = { v0, v1, v2, v3 };
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        consider_output(vs[j], n0 + j, p.mask, best_v, best_id, nf);
                    }
                }
            } else {
                for (uint j = 0u; j < 4u && (n0 + j) < p.vocab_size; ++j) {
                    const uint nj = n0 + j;
                    const float a0 = dot_hint8_pc_prerotated_1row(x_row, w_i8 + ulong(nj) * ku, p.num_blocks, simd_lane);
                    const float v0 = hint8_simd_sum_xor(a0) * w_scales[nj];
                    if (simd_lane == 0u) consider_output(v0, nj, p.mask, best_v, best_id, nf);
                }
            }
        }
    } else {
        for (uint r = 0u; r < 16u; r += 2u) {
            const uint n0 = base_row + r;
            const uint n1 = n0 + 1u;
            if (n0 >= p.vocab_size) break;
            const bool has_n1 = (n1 < p.vocab_size);
            float acc0 = 0.0f, acc1 = 0.0f;
            dot_hint8_b256_prerotated_2rows(
                x_row,
                w_i8 + ulong(n0) * ulong(p.k),
                has_n1 ? (w_i8 + ulong(n1) * ulong(p.k)) : (w_i8 + ulong(n0) * ulong(p.k)),
                w_scales + n0, p.vocab_size,
                has_n1 ? (w_scales + n1) : (w_scales + n0), p.vocab_size,
                has_n1, p.num_blocks, simd_lane, acc0, acc1);

            const float v0 = hint8_simd_sum_xor(acc0);
            if (simd_lane == 0u) consider_output(v0, n0, p.mask, best_v, best_id, nf);
            if (has_n1) {
                const float v1 = hint8_simd_sum_xor(acc1);
                if (simd_lane == 0u) consider_output(v1, n1, p.mask, best_v, best_id, nf);
            }
        }
    }

    if (simd_lane == 0u) {
        tg_v[simd_id] = best_v;
        tg_i[simd_id] = best_id;
        tg_f[simd_id] = nf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        float fv = tg_v[0];
        uint fi = tg_i[0];
        uint ff = tg_f[0];
        for (uint s = 1u; s < 4u; ++s) {
            ff |= tg_f[s];
            if (tg_v[s] > fv || (tg_v[s] == fv && tg_i[s] < fi)) {
                fv = tg_v[s];
                fi = tg_i[s];
            }
        }
        const ulong tidx = ulong(tok) * ulong(p.num_tgs_per_row) + ulong(tg_id.x);
        partial_vals[tidx] = fv;
        partial_ids[tidx] = fi;
        partial_flags[tidx] = ff;
    }
}

kernel void lm_head_argmax_hint8_pc_m1(
    device const float* x_rot [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* partial_vals [[buffer(3)]],
    device uint* partial_ids [[buffer(4)]],
    device uint* partial_flags [[buffer(5)]],
    constant LmHeadArgmaxHint8Params& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_v[4];
    threadgroup uint tg_i[4];
    threadgroup uint tg_f[4];
    lm_head_argmax_m1_impl<true>(x_rot, w_i8, w_scales, partial_vals, partial_ids, partial_flags, p, tg_v, tg_i, tg_f, tg_id, simd_lane, simd_id);
}

kernel void lm_head_argmax_hint8_b256_m1(
    device const float* x_rot [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* partial_vals [[buffer(3)]],
    device uint* partial_ids [[buffer(4)]],
    device uint* partial_flags [[buffer(5)]],
    constant LmHeadArgmaxHint8Params& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_v[4];
    threadgroup uint tg_i[4];
    threadgroup uint tg_f[4];
    lm_head_argmax_m1_impl<false>(x_rot, w_i8, w_scales, partial_vals, partial_ids, partial_flags, p, tg_v, tg_i, tg_f, tg_id, simd_lane, simd_id);
}

// M = 1 (or non-NAX) Fused HINT8-PC LM Head + Softcap + Tile-Max + Tile-SumExp (64 cols/TG, 4-row reuse).
// Grid = (ceil(vocab_size / 64), m, 1), tg = (128, 1, 1).
kernel void lm_head_topk_stats_m1_hint8_pc(
    device const float* x_rot [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* logits_out [[buffer(3)]],
    device float* tile_max [[buffer(4)]],
    device float* tile_sum_exp [[buffer(5)]],
    constant LmHeadTopkStatsHint8Params& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint tok = tg_id.y;
    if (tok >= p.m) return;
    const uint base_row = tg_id.x * 64u + simd_id * 16u;
    const ulong ku = ulong(p.k);
    const uint num_blocks = p.k >> 8;
    device const float* x_row = x_rot + ulong(tok) * ku;
    device float* dst_row = logits_out + ulong(tok) * ulong(p.vocab_size);
    const float inv_temp_log2e = p.inv_temp * M_LOG2E_F;

    float vals[16];
    uint count = 0u;
    float sg_max = -INFINITY;
    uint sg_nf = 0u;

    for (uint r = 0u; r < 16u; r += 4u) {
        const uint n0 = base_row + r;
        if (n0 >= p.vocab_size) break;
        if (n0 + 3u < p.vocab_size) {
            float a0, a1, a2, a3;
            dot_hint8_pc_prerotated_4rows(
                x_row,
                w_i8 + ulong(n0 + 0u) * ku,
                w_i8 + ulong(n0 + 1u) * ku,
                w_i8 + ulong(n0 + 2u) * ku,
                w_i8 + ulong(n0 + 3u) * ku,
                num_blocks, simd_lane, a0, a1, a2, a3);
            const float v0 = topk_logit(hint8_simd_sum_xor(a0) * w_scales[n0 + 0u], n0 + 0u, p);
            const float v1 = topk_logit(hint8_simd_sum_xor(a1) * w_scales[n0 + 1u], n0 + 1u, p);
            const float v2 = topk_logit(hint8_simd_sum_xor(a2) * w_scales[n0 + 2u], n0 + 2u, p);
            const float v3 = topk_logit(hint8_simd_sum_xor(a3) * w_scales[n0 + 3u], n0 + 3u, p);
            if (simd_lane == 0u) {
                dst_row[n0 + 0u] = v0; dst_row[n0 + 1u] = v1; dst_row[n0 + 2u] = v2; dst_row[n0 + 3u] = v3;
                vals[count + 0u] = v0; vals[count + 1u] = v1; vals[count + 2u] = v2; vals[count + 3u] = v3;
                if (is_nonfinite_bits(v0) || is_nonfinite_bits(v1) || is_nonfinite_bits(v2) || is_nonfinite_bits(v3)) sg_nf = 1u;
                sg_max = max(sg_max, max(max(v0, v1), max(v2, v3)));
                count += 4u;
            }
        } else {
            for (uint j = 0u; j < 4u && (n0 + j) < p.vocab_size; ++j) {
                const uint nj = n0 + j;
                const float a0 = dot_hint8_pc_prerotated_1row(x_row, w_i8 + ulong(nj) * ku, num_blocks, simd_lane);
                const float vj = topk_logit(hint8_simd_sum_xor(a0) * w_scales[nj], nj, p);
                if (simd_lane == 0u) {
                    dst_row[nj] = vj;
                    vals[count++] = vj;
                    if (is_nonfinite_bits(vj)) sg_nf = 1u;
                    else sg_max = max(sg_max, vj);
                }
            }
        }
    }

    threadgroup float tg_max[4];
    threadgroup float tg_se[4];
    threadgroup uint tg_nf[4];

    if (simd_lane == 0u) {
        float sg_se = 0.0f;
        if (sg_nf == 0u && count > 0u) {
            for (uint i = 0u; i < count; ++i) sg_se += exp2((vals[i] - sg_max) * inv_temp_log2e);
        }
        tg_max[simd_id] = sg_max;
        tg_se[simd_id] = sg_se;
        tg_nf[simd_id] = sg_nf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        const uint any_nf = tg_nf[0] | tg_nf[1] | tg_nf[2] | tg_nf[3];
        const ulong tidx = ulong(tok) * ulong(p.num_tiles_n) + ulong(tg_id.x);
        if (any_nf != 0u) {
            tile_max[tidx] = NAN;
            tile_sum_exp[tidx] = 0.0f;
        } else {
            const float fm = max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));
            float fse = 0.0f;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_se[s] > 0.0f) fse += tg_se[s] * exp2((tg_max[s] - fm) * inv_temp_log2e);
            }
            tile_max[tidx] = fm;
            tile_sum_exp[tidx] = fse;
        }
    }
}

static inline void hint8_bitonic_sort_256(threadgroup float* v, threadgroup uint* id, uint tid) {
    for (uint k = 2u; k <= 256u; k <<= 1) {
        if (k > 64u) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            if (tid < 128u) {
                const uint low_mask = j - 1u;
                const uint i0 = ((tid & ~low_mask) << 1) | (tid & low_mask);
                const uint i1 = i0 | j;
                const bool want_desc = ((i0 & k) == 0u);
                const float v0 = v[i0], v1 = v[i1];
                const uint id0 = id[i0], id1 = id[i1];
                const bool v1_better = (v1 > v0) || (v1 == v0 && id1 < id0);
                if (want_desc ? v1_better : !v1_better) {
                    v[i0] = v1; v[i1] = v0;
                    id[i0] = id1; id[i1] = id0;
                }
            }
            if (j >= 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
            else if (tid < 128u) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void hint8_bitonic_sort_512(threadgroup float* v, threadgroup uint* id, uint tid) {
    for (uint k = 2u; k <= 512u; k <<= 1) {
        if (k > 64u) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            const uint low_mask = j - 1u;
            const uint i0 = ((tid & ~low_mask) << 1) | (tid & low_mask);
            const uint i1 = i0 | j;
            const bool want_desc = ((i0 & k) == 0u);
            const float v0 = v[i0], v1 = v[i1];
            const uint id0 = id[i0], id1 = id[i1];
            const bool v1_better = (v1 > v0) || (v1 == v0 && id1 < id0);
            if (want_desc ? v1_better : !v1_better) {
                v[i0] = v1; v[i1] = v0;
                id[i0] = id1; id[i1] = id0;
            }
            if (j >= 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
            else simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void hint8_bitonic_sort_1024(threadgroup float* v, threadgroup uint* id, uint tid) {
    for (uint k = 2u; k <= 1024u; k <<= 1) {
        if (k > 64u) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            const uint low_mask = j - 1u;
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint t = tid + pass * 256u;
                const uint i0 = ((t & ~low_mask) << 1) | (t & low_mask);
                const uint i1 = i0 | j;
                const bool want_desc = ((i0 & k) == 0u);
                const float v0 = v[i0], v1 = v[i1];
                const uint id0 = id[i0], id1 = id[i1];
                const bool v1_better = (v1 > v0) || (v1 == v0 && id1 < id0);
                if (want_desc ? v1_better : !v1_better) {
                    v[i0] = v1; v[i1] = v0;
                    id[i0] = id1; id[i1] = id0;
                }
            }
            if (j >= 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
            else simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Exact Tile-Skipping GPU Top-K + Sum-Exp Reduction (Stage 2 of Fused Creative LM Head).
// Consumes per-tile (tile_max, tile_sum_exp) from Stage 1 and reads <2% of logits_buf.
// Grid: (1, m, 1), tg = (256, 1, 1).
kernel void lm_head_topk_from_tiles_stats_hint8(
    device const float* logits [[buffer(0)]],
    device const float* tile_max [[buffer(1)]],
    device const float* tile_sum_exp [[buffer(2)]],
    device uint* out_ids [[buffer(3)]],
    device float* out_vals [[buffer(4)]],
    device uint* out_flags [[buffer(5)]],
    device float* out_sum_exp [[buffer(6)]],
    constant LmHeadTopkFromTilesStatsHint8Params& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id.y;
    const uint K = p.top_k;
    if (row >= p.m || K == 0u || K > 128u || p.num_tiles_n == 0u) return;

    const ulong tile_base = ulong(row) * ulong(p.num_tiles_n);
    device const float* tmax_row = tile_max + tile_base;
    device const float* tse_row = tile_sum_exp + tile_base;
    device const float* src = logits + ulong(row) * ulong(p.vocab_size);
    const ulong out_base = ulong(row) * ulong(K);

    float t_best_v = -INFINITY;
    uint local_nf = 0u;
    for (uint t = tid; t < p.num_tiles_n; t += 256u) {
        const float tm = tmax_row[t];
        if (is_nonfinite_bits(tm)) local_nf = 1u;
        else if (tm > t_best_v) t_best_v = tm;
    }

    threadgroup uint tg_nf[8];
    threadgroup float red_se[8];
    threadgroup uint red_u[8];
    threadgroup atomic_uint surv_cnt;
    threadgroup atomic_uint cand_cnt;
    threadgroup float surv_max[1024];
    threadgroup uint surv_idx[1024];
    threadgroup float cand_v[1024];
    threadgroup uint cand_id[1024];

    const uint sg_nf = simd_max(local_nf);
    if (simd_lane == 0u) tg_nf[simd_id] = sg_nf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint any_nf = tg_nf[0] | tg_nf[1] | tg_nf[2] | tg_nf[3] | tg_nf[4] | tg_nf[5] | tg_nf[6] | tg_nf[7];
    if (any_nf != 0u) {
        if (tid == 0u) {
            out_flags[row] = 1u;
            out_sum_exp[row] = 0.0f;
        }
        if (tid < K) {
            out_ids[out_base + tid] = 0u;
            out_vals[out_base + tid] = 0.0f;
        }
        return;
    }

    cand_v[tid] = t_best_v;
    cand_id[tid] = tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hint8_bitonic_sort_256(cand_v, cand_id, tid);

    const float gmax = cand_v[0];
    const float lb0 = (p.num_tiles_n <= K) ? -INFINITY : cand_v[K - 1u];

    if (tid == 0u) {
        atomic_store_explicit(&surv_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_temp_log2e = p.inv_temp * M_LOG2E_F;
    float local_se = 0.0f;
    for (uint t = tid; t < p.num_tiles_n; t += 256u) {
        const float tm = tmax_row[t];
        const float tse = tse_row[t];
        if (tse > 0.0f) local_se += tse * exp2((tm - gmax) * inv_temp_log2e);
        if (tm >= lb0) {
            const uint idx = atomic_fetch_add_explicit(&surv_cnt, 1u, memory_order_relaxed);
            if (idx < 1024u) {
                surv_max[idx] = tm;
                surv_idx[idx] = t;
            }
        }
    }

    const float sg_se = simd_sum(local_se);
    if (simd_lane == 0u) red_se[simd_id] = sg_se;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        out_sum_exp[row] =
            ((red_se[0] + red_se[1]) + (red_se[2] + red_se[3])) +
            ((red_se[4] + red_se[5]) + (red_se[6] + red_se[7]));
    }

    const uint num_surv = atomic_load_explicit(&surv_cnt, memory_order_relaxed);
    if (num_surv > 1024u) {
        if (tid == 0u) {
            out_flags[row] = 2u;
            out_vals[out_base] = gmax;
            out_ids[out_base] = 0u;
        }
        return;
    }

    float cutoff_lb = lb0;
    uint num_tight = num_surv;
    if (num_surv > K) {
        if (num_surv <= 512u) {
            if (tid >= num_surv) { surv_max[tid] = -INFINITY; surv_idx[tid] = 0xffffffffu; }
            if (tid + 256u >= num_surv) { surv_max[tid + 256u] = -INFINITY; surv_idx[tid + 256u] = 0xffffffffu; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            hint8_bitonic_sort_512(surv_max, surv_idx, tid);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint idx = tid + j * 256u;
                if (idx >= num_surv) { surv_max[idx] = -INFINITY; surv_idx[idx] = 0xffffffffu; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            hint8_bitonic_sort_1024(surv_max, surv_idx, tid);
        }
        cutoff_lb = surv_max[K - 1u];
        uint local_end = K;
        for (uint s = K + tid; s < num_surv; s += 256u) {
            if (surv_max[s] >= cutoff_lb) local_end = max(local_end, s + 1u);
        }
        const uint sg_end = simd_max(local_end);
        if (simd_lane == 0u) red_u[simd_id] = sg_end;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        num_tight = max(max(max(red_u[0], red_u[1]), max(red_u[2], red_u[3])),
                        max(max(red_u[4], red_u[5]), max(red_u[6], red_u[7])));
    }

    const uint total_elems = num_tight * p.tile_n;
    for (uint flat = tid; flat < total_elems; flat += 256u) {
        const uint s = flat / p.tile_n;
        const uint c = flat - s * p.tile_n;
        const uint v = surv_idx[s] * p.tile_n + c;
        if (v < p.vocab_size) {
            const float lv = src[v];
            if (lv >= cutoff_lb) {
                const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                if (idx < 1024u) {
                    cand_v[idx] = lv;
                    cand_id[idx] = v;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_cands = atomic_load_explicit(&cand_cnt, memory_order_relaxed);
    if (total_cands > 1024u) {
        if (tid == 0u) {
            out_flags[row] = 2u;
            out_vals[out_base] = gmax;
            out_ids[out_base] = 0u;
        }
        return;
    }

    if (total_cands <= 512u) {
        if (tid >= total_cands) { cand_v[tid] = -INFINITY; cand_id[tid] = 0xffffffffu; }
        if (tid + 256u >= total_cands) { cand_v[tid + 256u] = -INFINITY; cand_id[tid + 256u] = 0xffffffffu; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        hint8_bitonic_sort_512(cand_v, cand_id, tid);
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint idx = tid + j * 256u;
            if (idx >= total_cands) { cand_v[idx] = -INFINITY; cand_id[idx] = 0xffffffffu; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        hint8_bitonic_sort_1024(cand_v, cand_id, tid);
    }

    if (tid == 0u) out_flags[row] = 0u;
    if (tid < K) {
        const uint cid = cand_id[tid];
        out_ids[out_base + tid] = (cid == 0xffffffffu) ? 0u : cid;
        out_vals[out_base + tid] = cand_v[tid];
    }
}

// ---------------------------------------------------------------------------
// 9. Ultra-Fast M = 1 Zero-SRAM Register-Only Inline-FWHT 4-Row/SG W8A32 GEMV
//    0 bytes threadgroup SRAM -> 100% max GPU occupancy, 0 threadgroup barriers, 0 global rotates!
//    Each SG rotates 256 elems in registers (`v[8]`), then dots against 4 coalesced 256B weight rows (`uint2`).
// ---------------------------------------------------------------------------

static inline float dot_f32x8_u2(thread const float (&x)[8], uint2 w8) {
    const float4 w0 = float4(as_type<char4>(w8.x));
    const float4 w1 = float4(as_type<char4>(w8.y));
    return dot(float4(x[0], x[1], x[2], x[3]), w0) + dot(float4(x[4], x[5], x[6], x[7]), w1);
}

template <typename InT>
static inline void dot_hint8_pc_inline_reg_4rows(
    device const InT* x,
    device const char* w0_ptr,
    device const char* w1_ptr,
    device const char* w2_ptr,
    device const char* w3_ptr,
    bool has1,
    bool has2,
    bool has3,
    uint num_blocks,
    uint seed,
    uint simd_lane,
    thread float& a0,
    thread float& a1,
    thread float& a2,
    thread float& a3
) {
    a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
    device const uint2* w0 = reinterpret_cast<device const uint2*>(w0_ptr);
    device const uint2* w1 = reinterpret_cast<device const uint2*>(w1_ptr);
    device const uint2* w2 = reinterpret_cast<device const uint2*>(w2_ptr);
    device const uint2* w3 = reinterpret_cast<device const uint2*>(w3_ptr);
    for (uint g = 0u; g < num_blocks; ++g) {
        const uint col_base = g * 256u + simd_lane * 8u;
        float v[8];
        load_signed_v8<InT>(x, col_base, seed, v);
        fwht256_in_register(v, simd_lane);
        const uint w_idx = (g << 5) + simd_lane; // 32 lanes x 8 B = 256 B contiguous per row!
        a0 += dot_f32x8_u2(v, w0[w_idx]);
        if (has1) a1 += dot_f32x8_u2(v, w1[w_idx]);
        if (has2) a2 += dot_f32x8_u2(v, w2[w_idx]);
        if (has3) a3 += dot_f32x8_u2(v, w3[w_idx]);
    }
}

template <typename InT, typename OutT>
static inline void gemv_hint8_pc_inline_m1_impl(
    device const InT* x,
    device const char* w_i8,
    device const float* w_scales,
    device OutT* out,
    constant LinearHint8Params& params,
    uint tg_id_x,
    uint simd_lane,
    uint simd_id
) {
    const uint n0 = (tg_id_x * 4u + simd_id) * 4u;
    if (n0 >= params.n) return;
    const bool has1 = (n0 + 1u) < params.n;
    const bool has2 = (n0 + 2u) < params.n;
    const bool has3 = (n0 + 3u) < params.n;

    const size_t k_u = (size_t)params.k;
    device const char* w0 = w_i8 + (size_t)n0 * k_u;
    float a0, a1, a2, a3;
    dot_hint8_pc_inline_reg_4rows<InT>(
        x,
        w0,
        has1 ? (w0 + k_u) : w0,
        has2 ? (w0 + 2u * k_u) : w0,
        has3 ? (w0 + 3u * k_u) : w0,
        has1, has2, has3,
        params.num_blocks, params.seed, simd_lane, a0, a1, a2, a3);

    const float t0 = hint8_simd_sum_xor(a0) * w_scales[n0];
    if (simd_lane == 0u) store_scalar_out<OutT>(out, n0, hint8_apply_softcap(t0, params.softcap));
    if (has1) {
        const float t1 = hint8_simd_sum_xor(a1) * w_scales[n0 + 1u];
        if (simd_lane == 0u) store_scalar_out<OutT>(out, n0 + 1u, hint8_apply_softcap(t1, params.softcap));
    }
    if (has2) {
        const float t2 = hint8_simd_sum_xor(a2) * w_scales[n0 + 2u];
        if (simd_lane == 0u) store_scalar_out<OutT>(out, n0 + 2u, hint8_apply_softcap(t2, params.softcap));
    }
    if (has3) {
        const float t3 = hint8_simd_sum_xor(a3) * w_scales[n0 + 3u];
        if (simd_lane == 0u) store_scalar_out<OutT>(out, n0 + 3u, hint8_apply_softcap(t3, params.softcap));
    }
}

kernel void gemv_hint8_pc_inline_m1_bf16_io(
    device const bfloat* x [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    gemv_hint8_pc_inline_m1_impl<bfloat, bfloat>(x, w_i8, w_scales, out, params, tg_id.x, simd_lane, simd_id);
}

kernel void gemv_hint8_pc_inline_m1_f32(
    device const float* x [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    gemv_hint8_pc_inline_m1_impl<float, float>(x, w_i8, w_scales, out, params, tg_id.x, simd_lane, simd_id);
}

template <typename InT, typename OutT>
static inline void gemv_hint8_pc_inline_m1_stacked_impl(
    device const InT* x,
    device const char* w_stacked,
    device const float* s_stacked,
    device OutT* out0,
    device OutT* out1,
    device OutT* out2,
    device OutT* out3,
    constant StackedHint8Params& params,
    uint tg_id_x,
    uint simd_lane,
    uint simd_id
) {
    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);

    const uint r0 = (tg_id_x * 4u + simd_id) * 4u;
    if (r0 >= total_n) return;
    const bool has1 = (r0 + 1u) < total_n;
    const bool has2 = (r0 + 2u) < total_n;
    const bool has3 = (r0 + 3u) < total_n;

    const size_t k_u = (size_t)params.k;
    device const char* w0 = w_stacked + (size_t)r0 * k_u;
    float a0, a1, a2, a3;
    dot_hint8_pc_inline_reg_4rows<InT>(
        x,
        w0,
        has1 ? (w0 + k_u) : w0,
        has2 ? (w0 + 2u * k_u) : w0,
        has3 ? (w0 + 3u * k_u) : w0,
        has1, has2, has3,
        params.num_blocks, params.seed, simd_lane, a0, a1, a2, a3);

    const bool contiguous_out = (params.flags & 1u) != 0u;
    const float accs[4] = { a0, a1, a2, a3 };
    const bool has_r[4] = { true, has1, has2, has3 };
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        if (has_r[i]) {
            const uint ri = r0 + i;
            uint s_idx = 0u, local_r = ri;
            if (ri < n0_lim) { s_idx = 0u; local_r = ri; }
            else if (ri < n1_lim) { s_idx = 1u; local_r = ri - n0_lim; }
            else if (ri < n2_lim) { s_idx = 2u; local_r = ri - n1_lim; }
            else { s_idx = 3u; local_r = ri - n2_lim; }
            const float sc = s_stacked[(size_t)params.scale_offsets[s_idx] + (size_t)local_r];
            const float total = hint8_simd_sum_xor(accs[i]) * sc;
            if (simd_lane == 0u) {
                if (contiguous_out) {
                    store_scalar_out<OutT>(out0, ri, total);
                } else {
                    device OutT* dst = (s_idx == 0u) ? out0 : ((s_idx == 1u) ? out1 : ((s_idx == 2u) ? out2 : out3));
                    store_scalar_out<OutT>(dst, local_r, total);
                }
            }
        }
    }
}

kernel void gemv_hint8_pc_inline_m1_stacked_bf16_io(
    device const bfloat* x [[buffer(0)]],
    device const char* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device bfloat* out0 [[buffer(3)]],
    device bfloat* out1 [[buffer(4)]],
    device bfloat* out2 [[buffer(5)]],
    device bfloat* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    gemv_hint8_pc_inline_m1_stacked_impl<bfloat, bfloat>(x, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_id.x, simd_lane, simd_id);
}

kernel void gemv_hint8_pc_inline_m1_stacked_f32(
    device const float* x [[buffer(0)]],
    device const char* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device float* out0 [[buffer(3)]],
    device float* out1 [[buffer(4)]],
    device float* out2 [[buffer(5)]],
    device float* out3 [[buffer(6)]],
    constant StackedHint8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    gemv_hint8_pc_inline_m1_stacked_impl<float, float>(x, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_id.x, simd_lane, simd_id);
}

// Inline-FWHT Register-Only M = 1 LM Head Argmax (kept for standalone testing / zero-scratch callers)
kernel void lm_head_argmax_hint8_pc_inline_m1(
    device const float* x [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* partial_vals [[buffer(3)]],
    device uint* partial_ids [[buffer(4)]],
    device uint* partial_flags [[buffer(5)]],
    constant LmHeadArgmaxHint8Params& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_v[4];
    threadgroup uint tg_i[4];
    threadgroup uint tg_f[4];

    const uint base_row = tg_id.x * 64u + simd_id * 16u;
    const size_t k_u = (size_t)p.k;

    float best_v = -FLT_MAX;
    uint best_id = 0xFFFFFFFFu;
    uint nf = 0u;

    for (uint r = 0u; r < 16u; r += 4u) {
        const uint n0 = base_row + r;
        if (n0 >= p.vocab_size) break;
        const bool has1 = (n0 + 1u) < p.vocab_size;
        const bool has2 = (n0 + 2u) < p.vocab_size;
        const bool has3 = (n0 + 3u) < p.vocab_size;

        device const char* w0 = w_i8 + (size_t)n0 * k_u;
        float a0, a1, a2, a3;
        dot_hint8_pc_inline_reg_4rows<float>(
            x,
            w0,
            has1 ? (w0 + k_u) : w0,
            has2 ? (w0 + 2u * k_u) : w0,
            has3 ? (w0 + 3u * k_u) : w0,
            has1, has2, has3,
            p.num_blocks, 0x52454652u, simd_lane, a0, a1, a2, a3);

        const float accs[4] = { a0, a1, a2, a3 };
        const bool has_r[4] = { true, has1, has2, has3 };
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            if (has_r[i]) {
                const uint ni = n0 + i;
                const float v = hint8_simd_sum_xor(accs[i]) * w_scales[ni];
                if (simd_lane == 0u) consider_output(v, ni, p.mask, best_v, best_id, nf);
            }
        }
    }

    if (simd_lane == 0u) {
        tg_v[simd_id] = best_v;
        tg_i[simd_id] = best_id;
        tg_f[simd_id] = nf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        float fv = tg_v[0];
        uint fi = tg_i[0];
        uint ff = tg_f[0];
        for (uint s = 1u; s < 4u; ++s) {
            ff |= tg_f[s];
            if (tg_v[s] > fv || (tg_v[s] == fv && tg_i[s] < fi)) {
                fv = tg_v[s];
                fi = tg_i[s];
            }
        }
        partial_vals[tg_id.x] = fv;
        partial_ids[tg_id.x] = fi;
        partial_flags[tg_id.x] = ff;
    }
}

// ---------------------------------------------------------------------------
// 10. Zero-Barrier 16x128 Dual-FP16 NAX (4 SGs x 16x32, dynamic_extent full-K MPP, 8 KB SRAM)
//     for high-N m = 2..8 projections (`lm_head` logits & argmax, `qrg_bank` / `o_proj`)!
// ---------------------------------------------------------------------------

#if HINT8_HAS_MPP_NAX

kernel void matmul_i8_dualfp16_nax_pc_16x128_f32(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LinearHint8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 128;
    constexpr int SG_N = 32;

    const uint m_u = params.m;
    const int block_n = static_cast<int>(tg_id.x) * TILE_N + static_cast<int>(simd_id) * SG_N;
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (m_u == 0u || m_u > 8u || block_n >= N || K <= 0) return;

    const bool x_padded_flag = (params.flags & 2u) != 0u;
    const int M_dual = static_cast<int>(8u + m_u);
    const int M_eff = x_padded_flag ? TILE_M : M_dual;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    if (M_eff == TILE_M && block_n + SG_N <= N) {
        auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(x_dual), dextents<int32_t, 2>(K, TILE_M));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
        auto sA = tA.template slice<dynamic_extent, TILE_M>(0, 0);
        auto sB = tB.template slice<dynamic_extent, SG_N>(0, block_n);
        auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
        op_full.run(sA, sB, cT);

        if (nax_is_canonical_ct_layout<1, 2>(cT, simd_lane)) {
            const uint r0 = ((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u);
            const uint c0 = ((simd_lane & 1u) << 2) | (simd_lane & 8u);
            const float ws_lane = w_scales[block_n + static_cast<int>(simd_lane)];
            const float4 ws0 = float4(
                simd_shuffle(ws_lane, c0 + 0u), simd_shuffle(ws_lane, c0 + 1u),
                simd_shuffle(ws_lane, c0 + 2u), simd_shuffle(ws_lane, c0 + 3u));
            const float4 ws1 = float4(
                simd_shuffle(ws_lane, c0 + 16u), simd_shuffle(ws_lane, c0 + 17u),
                simd_shuffle(ws_lane, c0 + 18u), simd_shuffle(ws_lane, c0 + 19u));
            if (r0 < m_u) {
                const float4 v0 = hint8_apply_softcap4(fma(float4(cT[4], cT[5], cT[6], cT[7]), HINT8_DUAL_FP16_LO_INV_SCALE, float4(cT[0], cT[1], cT[2], cT[3])) * ws0, params.softcap);
                const float4 v1 = hint8_apply_softcap4(fma(float4(cT[12], cT[13], cT[14], cT[15]), HINT8_DUAL_FP16_LO_INV_SCALE, float4(cT[8], cT[9], cT[10], cT[11])) * ws1, params.softcap);
                const size_t base = (size_t)r0 * (size_t)params.n + (size_t)(block_n + static_cast<int>(c0));
                const bool aligned4 = ((params.n & 3u) == 0u);
                store_vec4_out<float>(out + base, v0, aligned4);
                store_vec4_out<float>(out + base + 16u, v1, aligned4);
            }
            return;
        }
    }

    // Fallback for tail N or non-canonical layout
    constexpr uint SG_ELEMS = 8u * 32u;
    threadgroup float tg_stage[4u * SG_ELEMS];
    threadgroup float* sg_dst = tg_stage + simd_id * SG_ELEMS;
    #pragma clang loop unroll(full)
    for (uint i = simd_lane; i < SG_ELEMS; i += 32u) sg_dst[i] = 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x_dual), dextents<int32_t, 2>(K, M_eff));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
    auto mA = tA.slice(0, 0);
    auto mB = tB.slice(0, block_n);
    auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op_full.run(mA, mB, cT);
    const uint16_t cap = cT.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint r = static_cast<uint>(idx[1]);
            const uint c = static_cast<uint>(idx[0]);
            if (r < 8u && c < 32u) sg_dst[r * 32u + c] = cT[i];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint r = static_cast<uint>(idx[1]);
            const uint c = static_cast<uint>(idx[0]);
            if (r >= 8u && r < 16u && c < 32u) sg_dst[(r - 8u) * 32u + c] = fma(cT[i], HINT8_DUAL_FP16_LO_INV_SCALE, sg_dst[(r - 8u) * 32u + c]);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint gn = static_cast<uint>(block_n) + simd_lane;
    if (gn < params.n) {
        const float ws = w_scales[gn];
        for (uint r = 0u; r < m_u; ++r) {
            const float v = hint8_apply_softcap(sg_dst[r * 32u + simd_lane] * ws, params.softcap);
            out[(size_t)r * (size_t)params.n + (size_t)gn] = v;
        }
    }
}

kernel void lm_head_argmax_hint8_pc_dualfp16_16x128(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* partial_vals [[buffer(3)]],
    device uint* partial_ids [[buffer(4)]],
    device uint* partial_flags [[buffer(5)]],
    constant LmHeadArgmaxHint8Params& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 128;
    constexpr int SG_N = 32;

    const uint m_u = p.m;
    const int block_n = static_cast<int>(tg_id.x) * TILE_N + static_cast<int>(simd_id) * SG_N;
    const int N = static_cast<int>(p.vocab_size);
    const int K = static_cast<int>(p.k);
    if (m_u == 0u || m_u > 8u || K <= 0) return;

    // Only 384 bytes of TG memory on canonical interior tiles (0 tg_stage!)
    threadgroup float tg_v[4][8];
    threadgroup uint tg_i[4][8];
    threadgroup uint tg_f[4][8];

    if (block_n < N) {
        const bool x_padded_flag = (p.flags & 2u) != 0u;
        const int M_dual = static_cast<int>(8u + m_u);
        const int M_eff = x_padded_flag ? TILE_M : M_dual;

        constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

        bool fast_done = false;
        if (M_eff == TILE_M && block_n + SG_N <= N) {
            auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device half*>(x_dual), dextents<int32_t, 2>(K, TILE_M));
            auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
            auto sA = tA.template slice<dynamic_extent, TILE_M>(0, 0);
            auto sB = tB.template slice<dynamic_extent, SG_N>(0, block_n);
            auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
            op_full.run(sA, sB, cT);

            if (nax_is_canonical_ct_layout<1, 2>(cT, simd_lane)) {
                const uint r0 = ((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u);
                const uint c0 = ((simd_lane & 1u) << 2) | (simd_lane & 8u);
                const float ws_lane = w_scales[block_n + static_cast<int>(simd_lane)];
                const float4 ws0 = float4(
                    simd_shuffle(ws_lane, c0 + 0u), simd_shuffle(ws_lane, c0 + 1u),
                    simd_shuffle(ws_lane, c0 + 2u), simd_shuffle(ws_lane, c0 + 3u));
                const float4 ws1 = float4(
                    simd_shuffle(ws_lane, c0 + 16u), simd_shuffle(ws_lane, c0 + 17u),
                    simd_shuffle(ws_lane, c0 + 18u), simd_shuffle(ws_lane, c0 + 19u));
                const float4 v0 = fma(float4(cT[4], cT[5], cT[6], cT[7]), HINT8_DUAL_FP16_LO_INV_SCALE, float4(cT[0], cT[1], cT[2], cT[3])) * ws0;
                const float4 v1 = fma(float4(cT[12], cT[13], cT[14], cT[15]), HINT8_DUAL_FP16_LO_INV_SCALE, float4(cT[8], cT[9], cT[10], cT[11])) * ws1;
                const uint g0 = static_cast<uint>(block_n) + c0;
                const uint g1 = g0 + 16u;

                float bv = -FLT_MAX;
                uint bi = 0xFFFFFFFFu;
                uint nf = 0u;
                const float arr_v[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
                const uint arr_i[8] = { g0, g0 + 1u, g0 + 2u, g0 + 3u, g1, g1 + 1u, g1 + 2u, g1 + 3u };
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    consider_output(arr_v[j], arr_i[j], p.mask, bv, bi, nf);
                }
                // Reduce across the 4 lanes sharing r0 (masks 1 and 8)
                const float bv1 = simd_shuffle_xor(bv, 1u);
                const uint bi1 = simd_shuffle_xor(bi, 1u);
                nf |= simd_shuffle_xor(nf, 1u);
                if (bv1 > bv || (bv1 == bv && bi1 < bi)) { bv = bv1; bi = bi1; }
                const float bv8 = simd_shuffle_xor(bv, 8u);
                const uint bi8 = simd_shuffle_xor(bi, 8u);
                nf |= simd_shuffle_xor(nf, 8u);
                if (bv8 > bv || (bv8 == bv && bi8 < bi)) { bv = bv8; bi = bi8; }

                if (c0 == 0u && r0 < m_u) {
                    tg_v[simd_id][r0] = bv;
                    tg_i[simd_id][r0] = bi;
                    tg_f[simd_id][r0] = nf;
                }
                fast_done = true;
            }
        }

        if (!fast_done) {
            // Tail N fallback: direct dot over <=32 cols (only last vocab TG out of 1563!)
            const uint gn = static_cast<uint>(block_n) + simd_lane;
            const bool valid_col = gn < p.vocab_size && output_allowed(gn, p.mask);
            const float ws = valid_col ? w_scales[gn] : 0.0f;
            for (uint r = 0u; r < m_u; ++r) {
                float acc_hi = 0.0f, acc_lo = 0.0f;
                if (valid_col) {
                    device const half* xh = x_dual + (size_t)r * (size_t)K;
                    device const half* xl = x_dual + (size_t)(8u + r) * (size_t)K;
                    device const int8_t* wr = w_i8 + (size_t)gn * (size_t)K;
                    for (int ki = 0; ki < K; ki += 4) {
                        const float4 wf = float4(wr[ki], wr[ki + 1], wr[ki + 2], wr[ki + 3]);
                        acc_hi += dot(float4(*reinterpret_cast<device const half4*>(xh + ki)), wf);
                        acc_lo += dot(float4(*reinterpret_cast<device const half4*>(xl + ki)), wf);
                    }
                }
                const float val = valid_col ? (fma(acc_lo, HINT8_DUAL_FP16_LO_INV_SCALE, acc_hi) * ws) : -FLT_MAX;
                const uint nf = simd_or((valid_col && is_nonfinite_bits(val)) ? 1u : 0u);
                const float gm_v = simd_max(val);
                const uint gi = simd_min((val == gm_v && valid_col) ? gn : 0xFFFFFFFFu);
                if (simd_lane == 0u) {
                    tg_v[simd_id][r] = gm_v;
                    tg_i[simd_id][r] = gi;
                    tg_f[simd_id][r] = nf;
                }
            }
        }
    } else if (simd_lane == 0u) {
        for (uint r = 0u; r < m_u; ++r) {
            tg_v[simd_id][r] = -FLT_MAX;
            tg_i[simd_id][r] = 0xFFFFFFFFu;
            tg_f[simd_id][r] = 0u;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane < m_u) {
        const uint r = simd_lane;
        float fv = tg_v[0][r];
        uint fi = tg_i[0][r];
        uint ff = tg_f[0][r];
        for (uint s = 1u; s < 4u; ++s) {
            ff |= tg_f[s][r];
            if (tg_v[s][r] > fv || (tg_v[s][r] == fv && tg_i[s][r] < fi)) {
                fv = tg_v[s][r];
                fi = tg_i[s][r];
            }
        }
        const ulong tidx = ulong(r) * ulong(p.num_tgs_per_row) + ulong(tg_id.x);
        partial_vals[tidx] = fv;
        partial_ids[tidx] = fi;
        partial_flags[tidx] = ff;
    }
}

#endif // HINT8_HAS_MPP_NAX

// Stage 2: Reduces `num_tgs_per_row` partials per row into final argmax ID, (softcapped) value, and flag.
// Grid: tg_grid = (m, 1, 1), tg = (256, 1, 1).
kernel void lm_head_argmax_hint8_stage2(
    device const float* partial_vals [[buffer(0)]],
    device const uint* partial_ids [[buffer(1)]],
    device const uint* partial_flags [[buffer(2)]],
    device uint* out_ids [[buffer(3)]],
    device float* out_vals [[buffer(4)]],
    device uint* out_flags [[buffer(5)]],
    constant LmHeadArgmaxHint8Params& p [[buffer(6)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint tok = tg_id.x;
    if (tok >= p.m) return;

    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const ulong base = ulong(tok) * ulong(p.num_tgs_per_row);

    float best_v = -FLT_MAX;
    uint best_id = 0xFFFFFFFFu;
    uint nf = 0u;
    for (uint i = tid; i < p.num_tgs_per_row; i += 256u) {
        const float v = partial_vals[base + i];
        const uint id = partial_ids[base + i];
        nf |= partial_flags[base + i];
        if (v > best_v || (v == best_v && id < best_id)) {
            best_v = v;
            best_id = id;
        }
    }

    const float sg_max = simd_max(best_v);
    const uint sg_cand = (best_v == sg_max) ? best_id : 0xFFFFFFFFu;
    const uint sg_id = simd_min(sg_cand);
    const uint sg_nf = simd_or(nf);

    threadgroup float tg_v[8];
    threadgroup uint tg_i[8];
    threadgroup uint tg_f[8];
    if (lane == 0u) {
        tg_v[sg] = sg_max;
        tg_i[sg] = sg_id;
        tg_f[sg] = sg_nf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fv = tg_v[0];
        uint fi = tg_i[0];
        uint ff = tg_f[0];
        for (uint s = 1u; s < 8u; ++s) {
            ff |= tg_f[s];
            if (tg_v[s] > fv || (tg_v[s] == fv && tg_i[s] < fi)) {
                fv = tg_v[s];
                fi = tg_i[s];
            }
        }
        const uint dst = p.out_tok_offset + tok;
        out_ids[dst] = (fi == 0xFFFFFFFFu) ? 0u : fi;
        out_vals[dst] = hint8_apply_softcap(fv, p.softcap);
        out_flags[dst] = ff;
    }
}

// ---------------------------------------------------------------------------
// 11. Parallel Multi-Row (m = 1..8) HINT8-PC Dual-FP16 LM Head Top-K Stage 1
//     Zero extra unembed VRAM for DFlash2: directly shares target's HINT8-PC `unembed`!
//     Outputs `partial_vals/partial_ids` [m, num_tgs_per_row, top_k] for `dflash2_unembed_topk_stage2`.
//     Grid: tg_grid = ((vocab_size + 63) / 64, 1, 1), tg = (128, 1, 1) (4 SGs, 10 KB SRAM).
// ---------------------------------------------------------------------------

struct LmHeadTopKHint8Params {
    uint m;               // 1..8
    uint vocab_size;      // e.g. 200058
    uint k;               // hidden_size (2304, % 64 == 0)
    uint num_tgs_per_row; // (vocab_size + 63) / 64
    uint top_k;           // <= 16
    uint flags;           // bit 1: x_dual padded to 16 rows
};

#if HINT8_HAS_MPP_NAX

kernel void lm_head_topk_hint8_pc_dualfp16(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* partial_vals [[buffer(3)]],
    device uint* partial_ids [[buffer(4)]],
    constant LmHeadTopKHint8Params& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 16;
    constexpr uint NUM_SGS = 4u;
    constexpr uint TILE_ELEMS = 8u * 32u;

    const uint n_base = tg_id.x * 64u;
    const uint m_u = p.m;
    const int N = static_cast<int>(p.vocab_size);
    const int K = static_cast<int>(p.k);
    if (n_base >= p.vocab_size || m_u == 0u || m_u > 8u || K <= 0) return;

    threadgroup float tg_partials[NUM_SGS * TILE_ELEMS]; // 4 KB
    threadgroup float tg_scores[8u * 64u];               // 2 KB
    threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    const bool x_padded_flag = (p.flags & 2u) != 0u;
    const int M_act = static_cast<int>(8u + m_u);
    const int M_eff = x_padded_flag ? TILE_M : M_act;

    const uint col = tid & 31u;
    const uint row0 = tid >> 5;

    for (uint half_n = 0u; half_n < 2u; ++half_n) {
        const uint u_bn = n_base + half_n * 32u;
        const int block_n = static_cast<int>(u_bn);

        if (u_bn < p.vocab_size) {
            hint8_nax_sg_kslice<NUM_SGS, true>(x_dual, w_i8, sg_dst, K, N, M_act, M_eff, block_n, simd_lane, simd_id);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn = u_bn + col;
        const bool valid_col = (gn < p.vocab_size);
        const float ws = valid_col ? w_scales[gn] : 0.0f;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 2u; ++it) {
            const uint r = row0 + it * NUM_SGS;
            if (r < m_u) {
                float val = -FLT_MAX;
                if (valid_col) {
                    const uint off = r * 32u + col;
                    const float y_acc = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                                        (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                    const float sc_v = y_acc * ws;
                    val = isfinite(sc_v) ? sc_v : -FLT_MAX;
                }
                tg_scores[r * 64u + half_n * 32u + col] = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint tk = min(p.top_k, 16u);
    for (uint row = simd_id; row < m_u; row += 4u) {
        const uint id0 = n_base + simd_lane;
        const uint id1 = n_base + simd_lane + 32u;
        float v0 = (id0 < p.vocab_size) ? tg_scores[row * 64u + simd_lane] : -FLT_MAX;
        float v1 = (id1 < p.vocab_size) ? tg_scores[row * 64u + simd_lane + 32u] : -FLT_MAX;
        const ulong base_out = (ulong(row) * ulong(p.num_tgs_per_row) + ulong(tg_id.x)) * ulong(tk);
        for (uint rank = 0u; rank < tk; ++rank) {
            const bool pick0 = (v0 >= v1);
            const float my_v = pick0 ? v0 : v1;
            const uint my_id = pick0 ? id0 : id1;
            const float mv = simd_max(my_v);
            const uint best_id = simd_min((my_v == mv) ? my_id : 0xFFFFFFFFu);
            if (simd_lane == 0u) {
                partial_vals[base_out + rank] = mv;
                partial_ids[base_out + rank] = best_id;
            }
            if (id0 == best_id) v0 = -FLT_MAX;
            if (id1 == best_id) v1 = -FLT_MAX;
        }
    }
}

// ---------------------------------------------------------------------------
// 11. High-M Vision / Prefill HINT8-PC W8A8 NAX GEMMs with Fused BF16 Bias + Exact GELU
//     - 128x128 8-SG (4x2 SGs, each 32x64) for m >= 65
//     -  64x128 4-SG (2x2 SGs, each 32x64) for m = 1..64
//     `params.flags`: bit 0 = has_bias (BF16), bit 2 (4) = apply_gelu_exact.
// ---------------------------------------------------------------------------

static inline float hint8_erf_approx(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp2(-ax * ax * 1.4426950408889634f);
    return sign * y;
}

static inline float hint8_gelu_exact(float x) {
    return 0.5f * x * (1.0f + hint8_erf_approx(x * 0.7071067811865475f));
}

static inline float4 hint8_gelu_exact4(float4 v) {
    return float4(hint8_gelu_exact(v.x), hint8_gelu_exact(v.y), hint8_gelu_exact(v.z), hint8_gelu_exact(v.w));
}

template <typename OutT, typename CoopT>
static inline void nax_store_pc_32x64_bg_interior(
    thread const CoopT& cT,
    device const float* x_scales,
    device const float* w_scales,
    device const ushort* bias,
    device OutT* out,
    uint n_stride,
    uint flags,
    int block_m,
    uint dst_col_base,
    uint simd_lane
) {
    const bool has_bias = (flags & 1u) != 0u;
    const bool apply_gelu = (flags & 4u) != 0u;
    const float xs_lane = x_scales[block_m + static_cast<int>(simd_lane)];
    const float ws_lo = w_scales[simd_lane];
    const float ws_hi = w_scales[simd_lane + 32u];
    const float b_lo = has_bias ? hint8_bf16_bits_to_f32(bias[dst_col_base + simd_lane]) : 0.0f;
    const float b_hi = has_bias ? hint8_bf16_bits_to_f32(bias[dst_col_base + simd_lane + 32u]) : 0.0f;

    if (nax_is_canonical_ct_layout<2, 4>(cT, simd_lane)) {
        const ushort r0 = static_cast<ushort>(((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u));
        const ushort c0 = static_cast<ushort>(((simd_lane & 1u) << 2) | (simd_lane & 8u));
        const float xs0 = simd_shuffle(xs_lane, r0);
        const float xs1 = simd_shuffle(xs_lane, r0 + 8u);
        const float xs2 = simd_shuffle(xs_lane, r0 + 16u);
        const float xs3 = simd_shuffle(xs_lane, r0 + 24u);

        const size_t n_u = (size_t)n_stride;
        device OutT* out_r0 = out + (size_t)(block_m + static_cast<int>(r0)) * n_u + (size_t)(dst_col_base + static_cast<uint>(c0));
        device OutT* out_r1 = out_r0 + 8u * n_u;
        device OutT* out_r2 = out_r0 + 16u * n_u;
        device OutT* out_r3 = out_r0 + 24u * n_u;
        const bool aligned4 = ((n_stride & 3u) == 0u) && ((dst_col_base & 3u) == 0u);

        #pragma clang loop unroll(full)
        for (uint16_t nc = 0u; nc < 4u; ++nc) {
            const float ws_src = (nc < 2u) ? ws_lo : ws_hi;
            const float b_src = (nc < 2u) ? b_lo : b_hi;
            const ushort col_base = c0 + static_cast<ushort>((nc & 1u) * 16u);
            const uint16_t b0 = nc * 8u;
            const uint16_t b1 = 32u + nc * 8u;
            const float4 wv = float4(
                simd_shuffle(ws_src, col_base + 0u),
                simd_shuffle(ws_src, col_base + 1u),
                simd_shuffle(ws_src, col_base + 2u),
                simd_shuffle(ws_src, col_base + 3u));
            const float4 bv = has_bias ? float4(
                simd_shuffle(b_src, col_base + 0u),
                simd_shuffle(b_src, col_base + 1u),
                simd_shuffle(b_src, col_base + 2u),
                simd_shuffle(b_src, col_base + 3u)) : float4(0.0f);
            float4 v0 = float4(float(cT[b0 + 0u]), float(cT[b0 + 1u]), float(cT[b0 + 2u]), float(cT[b0 + 3u])) * (xs0 * wv) + bv;
            float4 v1 = float4(float(cT[b0 + 4u]), float(cT[b0 + 5u]), float(cT[b0 + 6u]), float(cT[b0 + 7u])) * (xs1 * wv) + bv;
            float4 v2 = float4(float(cT[b1 + 0u]), float(cT[b1 + 1u]), float(cT[b1 + 2u]), float(cT[b1 + 3u])) * (xs2 * wv) + bv;
            float4 v3 = float4(float(cT[b1 + 4u]), float(cT[b1 + 5u]), float(cT[b1 + 6u]), float(cT[b1 + 7u])) * (xs3 * wv) + bv;
            if (apply_gelu) {
                v0 = hint8_gelu_exact4(v0);
                v1 = hint8_gelu_exact4(v1);
                v2 = hint8_gelu_exact4(v2);
                v3 = hint8_gelu_exact4(v3);
            }
            const uint co = (uint)nc * 16u;
            store_vec4_out<OutT>(out_r0 + co, v0, aligned4);
            store_vec4_out<OutT>(out_r1 + co, v1, aligned4);
            store_vec4_out<OutT>(out_r2 + co, v2, aligned4);
            store_vec4_out<OutT>(out_r3 + co, v3, aligned4);
        }
        return;
    }

    const uint16_t cap = cT.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        const bool valid = cT.is_valid_element(i);
        auto idx = cT.get_multidimensional_index(i);
        const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
        const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
        const float xs_v = simd_shuffle(xs_lane, r);
        const float ws_v = (c < 32u) ? simd_shuffle(ws_lo, c & 31u) : simd_shuffle(ws_hi, c & 31u);
        const float b_v = has_bias ? ((c < 32u) ? simd_shuffle(b_lo, c & 31u) : simd_shuffle(b_hi, c & 31u)) : 0.0f;
        if (valid) {
            const uint gm = static_cast<uint>(block_m + idx[1]);
            float val = float(cT[i]) * (xs_v * ws_v) + b_v;
            if (apply_gelu) val = hint8_gelu_exact(val);
            store_scalar_out<OutT>(out, (size_t)gm * (size_t)n_stride + (size_t)(dst_col_base + static_cast<uint>(idx[0])), val);
        }
    }
}

template <typename OutT, int TILE_M>
static inline void matmul_i8_w8a8_nax_pc_prefill_bg_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* w_i8,
    device const float* w_scales,
    device const ushort* bias,
    device OutT* out,
    constant LinearHint8Params& params,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_N = 128;
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;

    const uint tiles_x = (params.n + 127u) >> 7;
    const uint tiles_y = (params.m + static_cast<uint>(TILE_M - 1)) / static_cast<uint>(TILE_M);
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) return;
    const uint2 tile = swizzle_tile_prefill(tg_id, tiles_x, tiles_y, params.n, params.m);

    const int block_m = static_cast<int>(tile.y) * TILE_M + static_cast<int>(simd_id >> 1) * SG_M;
    const int block_n = static_cast<int>(tile.x) * TILE_N + static_cast<int>(simd_id & 1u) * SG_N;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));

    if (block_m + SG_M <= M && block_n + SG_N <= N) {
        auto sA = tA.template slice<dynamic_extent, SG_M>(0, block_m);
        auto sB = tB.template slice<dynamic_extent, SG_N>(0, block_n);
        auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
        op_full.run(sA, sB, cT);
        nax_store_pc_32x64_bg_interior<OutT>(cT, x_scales, w_scales + (size_t)block_n, bias, out, params.n, params.flags, block_m, static_cast<uint>(block_n), simd_lane);
        return;
    }

    auto mA = tA.slice(0, block_m);
    auto mB = tB.slice(0, block_n);
    auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op_full.run(mA, mB, cT);

    const bool has_bias = (params.flags & 1u) != 0u;
    const bool apply_gelu = (params.flags & 4u) != 0u;
    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const uint lane_gn_lo = static_cast<uint>(block_n) + simd_lane;
    const uint lane_gn_hi = lane_gn_lo + 32u;
    const float xs_lane = (lane_gm < params.m) ? x_scales[lane_gm] : 0.0f;
    const float ws_lo = (lane_gn_lo < params.n) ? w_scales[lane_gn_lo] : 0.0f;
    const float ws_hi = (lane_gn_hi < params.n) ? w_scales[lane_gn_hi] : 0.0f;
    const float b_lo = (has_bias && lane_gn_lo < params.n) ? hint8_bf16_bits_to_f32(bias[lane_gn_lo]) : 0.0f;
    const float b_hi = (has_bias && lane_gn_hi < params.n) ? hint8_bf16_bits_to_f32(bias[lane_gn_hi]) : 0.0f;

    const uint16_t cap = cT.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        const bool valid = cT.is_valid_element(i);
        auto idx = cT.get_multidimensional_index(i);
        const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
        const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
        const float xs_v = simd_shuffle(xs_lane, r);
        const float ws_v = (c < 32u) ? simd_shuffle(ws_lo, c & 31u) : simd_shuffle(ws_hi, c & 31u);
        const float b_v = has_bias ? ((c < 32u) ? simd_shuffle(b_lo, c & 31u) : simd_shuffle(b_hi, c & 31u)) : 0.0f;
        if (valid) {
            const uint gn = static_cast<uint>(block_n + idx[0]);
            const uint gm = static_cast<uint>(block_m + idx[1]);
            if (gn < params.n && gm < params.m) {
                float val = float(cT[i]) * (xs_v * ws_v) + b_v;
                if (apply_gelu) val = hint8_gelu_exact(val);
                store_scalar_out<OutT>(out, (size_t)gm * (size_t)params.n + (size_t)gn, val);
            }
        }
    }
}

kernel void matmul_i8_w8a8_nax_pc_prefill_bg_128x128_sg8_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearHint8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    matmul_i8_w8a8_nax_pc_prefill_bg_impl<float, 128>(x_i8, x_scales, w_i8, w_scales, bias, out, params, tg_id, simd_lane, simd_id);
}

kernel void matmul_i8_w8a8_nax_pc_prefill_bg_64x128_sg4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearHint8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    matmul_i8_w8a8_nax_pc_prefill_bg_impl<float, 64>(x_i8, x_scales, w_i8, w_scales, bias, out, params, tg_id, simd_lane, simd_id);
}

kernel void matmul_i8_w8a8_nax_pc_prefill_bg_128x128_sg8_bf16(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant LinearHint8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    matmul_i8_w8a8_nax_pc_prefill_bg_impl<bfloat, 128>(x_i8, x_scales, w_i8, w_scales, bias, out, params, tg_id, simd_lane, simd_id);
}

kernel void matmul_i8_w8a8_nax_pc_prefill_bg_64x128_sg4_bf16(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const ushort* bias [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant LinearHint8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    matmul_i8_w8a8_nax_pc_prefill_bg_impl<bfloat, 64>(x_i8, x_scales, w_i8, w_scales, bias, out, params, tg_id, simd_lane, simd_id);
}

// ---------------------------------------------------------------------------
// 12. Fused Vision ViT Turbo Kernels (Apple10 NAX + Single-Pass Register Fusion)
//     - vision_layernorm_fwht_i8_f32: LayerNorm + FWHT-256 + I8 quantize (0 norm DRAM)
//     - vision_ls_add_layernorm_fwht_i8_bf16proj: LayerScaleAdd(BF16 proj) + LayerNorm + FWHT-256 + I8 quantize
//     - vision_ls_add_merge_fwht_i8_bf16proj: LayerScaleAdd(BF16 proj) + 2x2 SpatialMerge + FWHT-256 + I8 quantize
//     - vision_qk_rope_hm_f16_w8a8_nax_{128x128_sg8,64x128_sg4}: Q/K W8A8 NAX + 2D RoPE + head-major FP16
//     - vision_v_hm_f16_w8a8_nax_{128x128_sg8,64x128_sg4}: V W8A8 NAX + head-major FP16 (0 RoPE/trig)
//     - vision_sdpa_flash_nax_hm_f16: per-SG 0-TG-barrier head-major NAX FlashAttention (SG_M=16, 8 KB SRAM, BF16 out)
// ---------------------------------------------------------------------------

struct VisionLnFwhtParams {
    uint n_tokens;
    uint dim;
    uint num_blocks;
    uint seed;
    float eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct VisionQkvRopeParams {
    uint m;
    uint n;
    uint k;
    uint m_pad;
    uint grid_w;
    uint flags;
    float neg_log2_theta_div16;
    float inv_freq_step;
};

struct VisionSdpaHmParams {
    uint n_tokens;
    uint n_tokens_pad;
    uint num_heads;
    uint head_dim;
};

struct VisionMergeLsFwhtParams {
    uint grid_h;
    uint grid_w;
    uint merge;
    uint hidden;
    uint num_blocks;
    uint seed;
    uint _pad0;
    uint _pad1;
};

static inline void hint8_load_bf16_8(device const ushort* ptr, uint off, thread float (&out)[8]) {
    const ushort4 a = *reinterpret_cast<device const ushort4*>(ptr + off);
    const ushort4 b = *reinterpret_cast<device const ushort4*>(ptr + off + 4u);
    out[0] = hint8_bf16_bits_to_f32(a.x);
    out[1] = hint8_bf16_bits_to_f32(a.y);
    out[2] = hint8_bf16_bits_to_f32(a.z);
    out[3] = hint8_bf16_bits_to_f32(a.w);
    out[4] = hint8_bf16_bits_to_f32(b.x);
    out[5] = hint8_bf16_bits_to_f32(b.y);
    out[6] = hint8_bf16_bits_to_f32(b.z);
    out[7] = hint8_bf16_bits_to_f32(b.w);
}

// Fused Vision LayerNorm + Signed FWHT-256 + Per-Row INT8 Quantization (0 norm buffer traffic).
// Grid = (n_tokens, 1, 1), tg = (min(num_blocks, 8) * 32, 1, 1).
kernel void vision_layernorm_fwht_i8_f32(
    device const float* x [[buffer(0)]],
    device const ushort* ln_w [[buffer(1)]],
    device const ushort* ln_b [[buffer(2)]],
    device int8_t* out_i8 [[buffer(3)]],
    device float* out_scales [[buffer(4)]],
    constant VisionLnFwhtParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint tok = tg_id;
    if (tok >= p.n_tokens) return;
    const size_t row_off = (size_t)tok * (size_t)p.dim;
    device const float* src = x + row_off;

    threadgroup float tg_sum[8];
    threadgroup float tg_sq[8];

    if (p.num_blocks == simd_groups) {
        const uint col_base = simd_id * 256u + simd_lane * 8u;
        const float4 a4 = *reinterpret_cast<device const float4*>(src + col_base);
        const float4 b4 = *reinterpret_cast<device const float4*>(src + col_base + 4u);
        float v[8] = { a4.x, a4.y, a4.z, a4.w, b4.x, b4.y, b4.z, b4.w };
        const float sgs = simd_sum((a4.x + a4.y) + (a4.z + a4.w) + (b4.x + b4.y) + (b4.z + b4.w));
        const float sgsq = simd_sum(dot(a4, a4) + dot(b4, b4));
        if (simd_lane == 0u) { tg_sum[simd_id] = sgs; tg_sq[simd_id] = sgsq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ts = 0.0f, tsq = 0.0f;
        for (uint k = 0u; k < simd_groups; ++k) { ts += tg_sum[k]; tsq += tg_sq[k]; }
        const float inv_d = 1.0f / float(p.dim);
        const float mean = ts * inv_d;
        const float inv_std = rsqrt(max(tsq * inv_d - mean * mean, 0.0f) + p.eps);

        float w[8], b[8];
        hint8_load_bf16_8(ln_w, col_base, w);
        hint8_load_bf16_8(ln_b, col_base, b);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float normed = fma((v[j] - mean) * inv_std, w[j], b[j]);
            v[j] = normed * hint8_hadamard_sign(col_base + j, p.seed);
        }
        fwht256_in_register(v, simd_lane);
        const float m0 = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
        const float m1 = max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7])));
        const float local_amax = simd_max(max(m0, m1));
        if (simd_lane == 0u) tg_sum[simd_id] = local_amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_amax = 0.0f;
        for (uint k = 0u; k < simd_groups; ++k) row_amax = max(row_amax, tg_sum[k]);
        const float scale = (row_amax > 0.0f && isfinite(row_amax)) ? precise::divide(row_amax, 127.0f) : 0.0f;
        const float inv_scale = hint8_safe_inv_scale_i8(row_amax);

        *(device packed_char4*)(out_i8 + row_off + col_base) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f)));
        *(device packed_char4*)(out_i8 + row_off + col_base + 4u) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f)));
        if (simd_id == 0u && simd_lane == 0u) out_scales[tok] = scale;
        return;
    }

    float v[4][8];
    float s = 0.0f;
    float sq = 0.0f;
    uint nb = 0u;
    for (uint g = simd_id; g < p.num_blocks; g += simd_groups, ++nb) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const float4 a4 = *reinterpret_cast<device const float4*>(src + col_base);
        const float4 b4 = *reinterpret_cast<device const float4*>(src + col_base + 4u);
        v[nb][0] = a4.x; v[nb][1] = a4.y; v[nb][2] = a4.z; v[nb][3] = a4.w;
        v[nb][4] = b4.x; v[nb][5] = b4.y; v[nb][6] = b4.z; v[nb][7] = b4.w;
        s += (a4.x + a4.y) + (a4.z + a4.w) + (b4.x + b4.y) + (b4.z + b4.w);
        sq += dot(a4, a4) + dot(b4, b4);
    }

    const float sgs = simd_sum(s);
    const float sgsq = simd_sum(sq);
    if (simd_lane == 0u) { tg_sum[simd_id] = sgs; tg_sq[simd_id] = sgsq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ts = 0.0f, tsq = 0.0f;
    for (uint k = 0u; k < simd_groups; ++k) { ts += tg_sum[k]; tsq += tg_sq[k]; }
    const float inv_d = 1.0f / float(p.dim);
    const float mean = ts * inv_d;
    const float inv_std = rsqrt(max(tsq * inv_d - mean * mean, 0.0f) + p.eps);

    float local_amax = 0.0f;
    nb = 0u;
    for (uint g = simd_id; g < p.num_blocks; g += simd_groups, ++nb) {
        const uint col_base = g * 256u + simd_lane * 8u;
        float w[8], b[8];
        hint8_load_bf16_8(ln_w, col_base, w);
        hint8_load_bf16_8(ln_b, col_base, b);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float normed = fma((v[nb][j] - mean) * inv_std, w[j], b[j]);
            v[nb][j] = normed * hint8_hadamard_sign(col_base + j, p.seed);
        }
        fwht256_in_register(v[nb], simd_lane);
        const float m0 = max(max(fabs(v[nb][0]), fabs(v[nb][1])), max(fabs(v[nb][2]), fabs(v[nb][3])));
        const float m1 = max(max(fabs(v[nb][4]), fabs(v[nb][5])), max(fabs(v[nb][6]), fabs(v[nb][7])));
        local_amax = max(local_amax, max(m0, m1));
    }

    local_amax = simd_max(local_amax);
    if (simd_lane == 0u) tg_sum[simd_id] = local_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_amax = 0.0f;
    for (uint k = 0u; k < simd_groups; ++k) row_amax = max(row_amax, tg_sum[k]);
    const float scale = (row_amax > 0.0f && isfinite(row_amax)) ? precise::divide(row_amax, 127.0f) : 0.0f;
    const float inv_scale = hint8_safe_inv_scale_i8(row_amax);

    nb = 0u;
    for (uint g = simd_id; g < p.num_blocks; g += simd_groups, ++nb) {
        const uint col_base = g * 256u + simd_lane * 8u;
        *(device packed_char4*)(out_i8 + row_off + col_base) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[nb][0] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][1] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][2] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][3] * inv_scale), -127.0f, 127.0f)));
        *(device packed_char4*)(out_i8 + row_off + col_base + 4u) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[nb][4] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][5] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][6] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][7] * inv_scale), -127.0f, 127.0f)));
    }
    if (simd_id == 0u && simd_lane == 0u) out_scales[tok] = scale;
}

// Fused Vision LayerScale Residual Add (BF16 proj -> FP32 hidden) + LayerNorm + Signed FWHT-256 + Per-Row INT8 Quantization.
// Replaces 3 dispatches + 3 barriers with 1 single pass (hidden updated in-place in FP32 while cached in regs).
// Grid = (n_tokens, 1, 1), tg = (min(num_blocks, 8) * 32, 1, 1).
kernel void vision_ls_add_layernorm_fwht_i8_bf16proj(
    device float* hidden [[buffer(0)]],
    device const bfloat* proj [[buffer(1)]],
    device const ushort* ls_gamma [[buffer(2)]],
    device const ushort* ln_w [[buffer(3)]],
    device const ushort* ln_b [[buffer(4)]],
    device int8_t* out_i8 [[buffer(5)]],
    device float* out_scales [[buffer(6)]],
    constant VisionLnFwhtParams& p [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint tok = tg_id;
    if (tok >= p.n_tokens) return;
    const size_t row_off = (size_t)tok * (size_t)p.dim;
    device float* h_row = hidden + row_off;
    device const bfloat* p_row = proj + row_off;

    threadgroup float tg_sum[8];
    threadgroup float tg_sq[8];

    if (p.num_blocks == simd_groups) {
        const uint col_base = simd_id * 256u + simd_lane * 8u;
        const float4 ha = *reinterpret_cast<device const float4*>(h_row + col_base);
        const float4 hb = *reinterpret_cast<device const float4*>(h_row + col_base + 4u);
        const float4 pa = float4(*reinterpret_cast<device const bfloat4*>(p_row + col_base));
        const float4 pb = float4(*reinterpret_cast<device const bfloat4*>(p_row + col_base + 4u));
        float gm[8];
        hint8_load_bf16_8(ls_gamma, col_base, gm);
        const float4 ua = fma(pa, float4(gm[0], gm[1], gm[2], gm[3]), ha);
        const float4 ub = fma(pb, float4(gm[4], gm[5], gm[6], gm[7]), hb);
        *reinterpret_cast<device float4*>(h_row + col_base) = ua;
        *reinterpret_cast<device float4*>(h_row + col_base + 4u) = ub;
        float v[8] = { ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w };
        const float sgs = simd_sum((ua.x + ua.y) + (ua.z + ua.w) + (ub.x + ub.y) + (ub.z + ub.w));
        const float sgsq = simd_sum(dot(ua, ua) + dot(ub, ub));
        if (simd_lane == 0u) { tg_sum[simd_id] = sgs; tg_sq[simd_id] = sgsq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ts = 0.0f, tsq = 0.0f;
        for (uint k = 0u; k < simd_groups; ++k) { ts += tg_sum[k]; tsq += tg_sq[k]; }
        const float inv_d = 1.0f / float(p.dim);
        const float mean = ts * inv_d;
        const float inv_std = rsqrt(max(tsq * inv_d - mean * mean, 0.0f) + p.eps);

        float w[8], b[8];
        hint8_load_bf16_8(ln_w, col_base, w);
        hint8_load_bf16_8(ln_b, col_base, b);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float normed = fma((v[j] - mean) * inv_std, w[j], b[j]);
            v[j] = normed * hint8_hadamard_sign(col_base + j, p.seed);
        }
        fwht256_in_register(v, simd_lane);
        const float m0 = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
        const float m1 = max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7])));
        const float local_amax = simd_max(max(m0, m1));
        if (simd_lane == 0u) tg_sum[simd_id] = local_amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_amax = 0.0f;
        for (uint k = 0u; k < simd_groups; ++k) row_amax = max(row_amax, tg_sum[k]);
        const float scale = (row_amax > 0.0f && isfinite(row_amax)) ? precise::divide(row_amax, 127.0f) : 0.0f;
        const float inv_scale = hint8_safe_inv_scale_i8(row_amax);

        *(device packed_char4*)(out_i8 + row_off + col_base) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f)));
        *(device packed_char4*)(out_i8 + row_off + col_base + 4u) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f)));
        if (simd_id == 0u && simd_lane == 0u) out_scales[tok] = scale;
        return;
    }

    float v[4][8];
    float s = 0.0f;
    float sq = 0.0f;
    uint nb = 0u;
    for (uint g = simd_id; g < p.num_blocks; g += simd_groups, ++nb) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const float4 ha = *reinterpret_cast<device const float4*>(h_row + col_base);
        const float4 hb = *reinterpret_cast<device const float4*>(h_row + col_base + 4u);
        const float4 pa = float4(*reinterpret_cast<device const bfloat4*>(p_row + col_base));
        const float4 pb = float4(*reinterpret_cast<device const bfloat4*>(p_row + col_base + 4u));
        float gm[8];
        hint8_load_bf16_8(ls_gamma, col_base, gm);
        const float4 ua = fma(pa, float4(gm[0], gm[1], gm[2], gm[3]), ha);
        const float4 ub = fma(pb, float4(gm[4], gm[5], gm[6], gm[7]), hb);
        *reinterpret_cast<device float4*>(h_row + col_base) = ua;
        *reinterpret_cast<device float4*>(h_row + col_base + 4u) = ub;
        v[nb][0] = ua.x; v[nb][1] = ua.y; v[nb][2] = ua.z; v[nb][3] = ua.w;
        v[nb][4] = ub.x; v[nb][5] = ub.y; v[nb][6] = ub.z; v[nb][7] = ub.w;
        s += (ua.x + ua.y) + (ua.z + ua.w) + (ub.x + ub.y) + (ub.z + ub.w);
        sq += dot(ua, ua) + dot(ub, ub);
    }

    const float sgs = simd_sum(s);
    const float sgsq = simd_sum(sq);
    if (simd_lane == 0u) { tg_sum[simd_id] = sgs; tg_sq[simd_id] = sgsq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ts = 0.0f, tsq = 0.0f;
    for (uint k = 0u; k < simd_groups; ++k) { ts += tg_sum[k]; tsq += tg_sq[k]; }
    const float inv_d = 1.0f / float(p.dim);
    const float mean = ts * inv_d;
    const float inv_std = rsqrt(max(tsq * inv_d - mean * mean, 0.0f) + p.eps);

    float local_amax = 0.0f;
    nb = 0u;
    for (uint g = simd_id; g < p.num_blocks; g += simd_groups, ++nb) {
        const uint col_base = g * 256u + simd_lane * 8u;
        float w[8], b[8];
        hint8_load_bf16_8(ln_w, col_base, w);
        hint8_load_bf16_8(ln_b, col_base, b);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float normed = fma((v[nb][j] - mean) * inv_std, w[j], b[j]);
            v[nb][j] = normed * hint8_hadamard_sign(col_base + j, p.seed);
        }
        fwht256_in_register(v[nb], simd_lane);
        const float m0 = max(max(fabs(v[nb][0]), fabs(v[nb][1])), max(fabs(v[nb][2]), fabs(v[nb][3])));
        const float m1 = max(max(fabs(v[nb][4]), fabs(v[nb][5])), max(fabs(v[nb][6]), fabs(v[nb][7])));
        local_amax = max(local_amax, max(m0, m1));
    }

    local_amax = simd_max(local_amax);
    if (simd_lane == 0u) tg_sum[simd_id] = local_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_amax = 0.0f;
    for (uint k = 0u; k < simd_groups; ++k) row_amax = max(row_amax, tg_sum[k]);
    const float scale = (row_amax > 0.0f && isfinite(row_amax)) ? precise::divide(row_amax, 127.0f) : 0.0f;
    const float inv_scale = hint8_safe_inv_scale_i8(row_amax);

    nb = 0u;
    for (uint g = simd_id; g < p.num_blocks; g += simd_groups, ++nb) {
        const uint col_base = g * 256u + simd_lane * 8u;
        *(device packed_char4*)(out_i8 + row_off + col_base) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[nb][0] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][1] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][2] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][3] * inv_scale), -127.0f, 127.0f)));
        *(device packed_char4*)(out_i8 + row_off + col_base + 4u) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[nb][4] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][5] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][6] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][7] * inv_scale), -127.0f, 127.0f)));
    }
    if (simd_id == 0u && simd_lane == 0u) out_scales[tok] = scale;
}

// Fused Final LayerScale Add (BF16 proj) + 2x2 Spatial Merge + Signed FWHT-256 + Per-Row INT8 Quantization.
// Replaces final `vision_layerscale_add` + `vision_spatial_merge` + `fwht_quantize_i8_pc` (0 merged DRAM).
// Grid = (n_vis_toks, 1, 1), tg = (min(num_blocks, 8) * 32, 1, 1).
kernel void vision_ls_add_merge_fwht_i8_bf16proj(
    device const float* hidden [[buffer(0)]],
    device const bfloat* proj [[buffer(1)]],
    device const ushort* ls_gamma [[buffer(2)]],
    device int8_t* out_i8 [[buffer(3)]],
    device float* out_scales [[buffer(4)]],
    constant VisionMergeLsFwhtParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint th = p.grid_h / p.merge;
    const uint tw = p.grid_w / p.merge;
    const uint t_idx = tg_id;
    if (t_idx >= th * tw) return;

    const uint ty = t_idx / tw;
    const uint tx = t_idx % tw;
    const uint blocks_per_slot = p.hidden >> 8;
    const uint mg = p.merge * p.merge * p.hidden;
    const size_t out_row_off = (size_t)t_idx * (size_t)mg;

    threadgroup float tg_amax[8];
    float v[2][8];
    float local_amax = 0.0f;
    uint nb = 0u;

    for (uint g = simd_id; g < p.num_blocks; g += simd_groups, ++nb) {
        const uint slot = g / blocks_per_slot;
        const uint g_in_slot = g - slot * blocks_per_slot;
        const uint dy = slot / p.merge;
        const uint dx = slot - dy * p.merge;
        const uint gy = ty * p.merge + dy;
        const uint gx = tx * p.merge + dx;
        const uint tok_idx = 1u + gy * p.grid_w + gx;
        const uint d_base = g_in_slot * 256u + simd_lane * 8u;
        const uint col_base = g * 256u + simd_lane * 8u;

        const size_t src_off = (size_t)tok_idx * (size_t)p.hidden + (size_t)d_base;
        const float4 ha = *reinterpret_cast<device const float4*>(hidden + src_off);
        const float4 hb = *reinterpret_cast<device const float4*>(hidden + src_off + 4u);
        const float4 pa = float4(*reinterpret_cast<device const bfloat4*>(proj + src_off));
        const float4 pb = float4(*reinterpret_cast<device const bfloat4*>(proj + src_off + 4u));
        float gm[8];
        hint8_load_bf16_8(ls_gamma, d_base, gm);
        const float4 ua = fma(pa, float4(gm[0], gm[1], gm[2], gm[3]), ha);
        const float4 ub = fma(pb, float4(gm[4], gm[5], gm[6], gm[7]), hb);
        v[nb][0] = ua.x * hint8_hadamard_sign(col_base + 0u, p.seed);
        v[nb][1] = ua.y * hint8_hadamard_sign(col_base + 1u, p.seed);
        v[nb][2] = ua.z * hint8_hadamard_sign(col_base + 2u, p.seed);
        v[nb][3] = ua.w * hint8_hadamard_sign(col_base + 3u, p.seed);
        v[nb][4] = ub.x * hint8_hadamard_sign(col_base + 4u, p.seed);
        v[nb][5] = ub.y * hint8_hadamard_sign(col_base + 5u, p.seed);
        v[nb][6] = ub.z * hint8_hadamard_sign(col_base + 6u, p.seed);
        v[nb][7] = ub.w * hint8_hadamard_sign(col_base + 7u, p.seed);
        fwht256_in_register(v[nb], simd_lane);
        const float m0 = max(max(fabs(v[nb][0]), fabs(v[nb][1])), max(fabs(v[nb][2]), fabs(v[nb][3])));
        const float m1 = max(max(fabs(v[nb][4]), fabs(v[nb][5])), max(fabs(v[nb][6]), fabs(v[nb][7])));
        local_amax = max(local_amax, max(m0, m1));
    }

    local_amax = simd_max(local_amax);
    if (simd_lane == 0u) tg_amax[simd_id] = local_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_amax = 0.0f;
    for (uint k = 0u; k < simd_groups; ++k) row_amax = max(row_amax, tg_amax[k]);
    const float scale = (row_amax > 0.0f && isfinite(row_amax)) ? precise::divide(row_amax, 127.0f) : 0.0f;
    const float inv_scale = hint8_safe_inv_scale_i8(row_amax);

    nb = 0u;
    for (uint g = simd_id; g < p.num_blocks; g += simd_groups, ++nb) {
        const uint col_base = g * 256u + simd_lane * 8u;
        *(device packed_char4*)(out_i8 + out_row_off + col_base) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[nb][0] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][1] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][2] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][3] * inv_scale), -127.0f, 127.0f)));
        *(device packed_char4*)(out_i8 + out_row_off + col_base + 4u) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[nb][4] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][5] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][6] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][7] * inv_scale), -127.0f, 127.0f)));
    }
    if (simd_id == 0u && simd_lane == 0u) out_scales[t_idx] = scale;
}

static inline float4 vision_rope_rotate_f4(float4 v, float pos, float inv0, float inv1) {
    float c0, c1;
    const float s0 = sincos(pos * inv0, c0);
    const float s1 = sincos(pos * inv1, c1);
    return float4(
        v.x * c0 - v.y * s0,
        v.x * s0 + v.y * c0,
        v.z * c1 - v.w * s1,
        v.z * s1 + v.w * c1);
}

static inline float4 vision_rope_apply_cs4(float4 v, float c0, float s0, float c1, float s1) {
    return float4(
        v.x * c0 - v.y * s0,
        v.x * s0 + v.y * c0,
        v.z * c1 - v.w * s1,
        v.z * s1 + v.w * c1);
}

static inline void vision_tok_pos(uint tok, uint grid_w, thread float& pos_x, thread float& pos_y) {
    if (tok == 0u) {
        pos_x = 0.0f;
        pos_y = 0.0f;
    } else {
        const uint patch = tok - 1u;
        const uint py = patch / grid_w;
        const uint px = patch - py * grid_w;
        pos_x = float(px + 1u);
        pos_y = float(py + 1u);
    }
}

// Single-dispatch Fused QKV W8A8 NAX + BF16 Bias + 2D RoPE + Q sm_scale*LOG2E + Head-Major FP16 Output!
// Grid = ((H + 127) / 128, ceil(n_tokens / TILE_M), 3), where tg_id.z = 0 (Q), 1 (K), 2 (V).
// Uses 1 exp2/thread, uniform same_y123 sincos reuse, and padded-M32 static NAX even on tail tile!
template <int TILE_M>
static inline void vision_qkv_rope_hm_f16_w8a8_nax_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* q_w,
    device const float* q_s,
    device const ushort* q_b,
    device const int8_t* k_w,
    device const float* k_s,
    device const ushort* k_b,
    device const int8_t* v_w,
    device const float* v_s,
    device const ushort* v_b,
    device half* q_hm,
    device half* k_hm,
    device half* v_hm,
    constant VisionQkvRopeParams& params,
    uint3 tg_id,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_N = 128;
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;
    constexpr float Q_SCALE_L2 = 0.18033688011112042f; // rsqrt(64.0) * log2(e)

    const uint slice = tg_id.z;
    const uint tiles_x = (params.n + 127u) >> 7;
    const uint tiles_y = (params.m + static_cast<uint>(TILE_M - 1)) / static_cast<uint>(TILE_M);
    if (slice >= 3u || tg_id.x >= tiles_x || tg_id.y >= tiles_y) return;
    const uint2 tile = swizzle_tile_prefill(tg_id.xy, tiles_x, tiles_y, params.n, params.m);

    const int block_m = static_cast<int>(tile.y) * TILE_M + static_cast<int>(simd_id >> 1) * SG_M;
    const int block_n = static_cast<int>(tile.x) * TILE_N + static_cast<int>(simd_id & 1u) * SG_N;
    const int M = static_cast<int>(params.m);
    const int M_pad = static_cast<int>(params.m_pad);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M_pad) return;

    device const int8_t* w_i8 = (slice == 0u) ? q_w : ((slice == 1u) ? k_w : v_w);
    device const float* w_scales = (slice == 0u) ? q_s : ((slice == 1u) ? k_s : v_s);
    device const ushort* bias = (slice == 0u) ? q_b : ((slice == 1u) ? k_b : v_b);
    device half* dst_hm = (slice == 0u) ? q_hm : ((slice == 1u) ? k_hm : v_hm);
    const uint head_idx = static_cast<uint>(block_n) >> 6;
    device half* dst_head = dst_hm + (size_t)head_idx * (size_t)params.m_pad * 64ul;

    if (block_m >= M) {
        const uint r_end = min(static_cast<uint>(block_m + SG_M), params.m_pad);
        for (uint r = static_cast<uint>(block_m); r < r_end; ++r) {
            *reinterpret_cast<device half2*>(dst_head + (size_t)r * 64ul + (size_t)simd_lane * 2ul) = half2(0.0h);
        }
        return;
    }

    const bool has_bias = (params.flags & 1u) != 0u;
    const bool x_padded_m32 = (params.flags & 8u) != 0u;
    const bool apply_rope = (slice < 2u);
    const float post_scale = (slice == 0u) ? Q_SCALE_L2 : 1.0f;
    const int M_tA = x_padded_m32 ? ((M + 31) & ~31) : M;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_tA));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));

    if (block_m + SG_M <= M_tA && block_n + SG_N <= N) {
        auto sA = tA.template slice<dynamic_extent, SG_M>(0, block_m);
        auto sB = tB.template slice<dynamic_extent, SG_N>(0, block_n);
        auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
        op_full.run(sA, sB, cT);

        const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
        const float xs_lane = (lane_gm < params.m) ? x_scales[lane_gm] : 0.0f;
        const float ws_lo = w_scales[block_n + static_cast<int>(simd_lane)];
        const float ws_hi = w_scales[block_n + static_cast<int>(simd_lane) + 32];
        const float b_lo = has_bias ? hint8_bf16_bits_to_f32(bias[block_n + static_cast<int>(simd_lane)]) : 0.0f;
        const float b_hi = has_bias ? hint8_bf16_bits_to_f32(bias[block_n + static_cast<int>(simd_lane) + 32]) : 0.0f;

        if (nax_is_canonical_ct_layout<2, 4>(cT, simd_lane)) {
            const ushort r0 = static_cast<ushort>(((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u));
            const ushort c0 = static_cast<ushort>(((simd_lane & 1u) << 2) | (simd_lane & 8u));
            const float xs0 = simd_shuffle(xs_lane, r0);
            const float xs1 = simd_shuffle(xs_lane, r0 + 8u);
            const float xs2 = simd_shuffle(xs_lane, r0 + 16u);
            const float xs3 = simd_shuffle(xs_lane, r0 + 24u);

            const uint gm0 = static_cast<uint>(block_m) + static_cast<uint>(r0);
            const bool interior_m = (block_m + SG_M <= M);
            float px0 = 0.0f, py0 = 0.0f, px1 = 0.0f, py1 = 0.0f, px2 = 0.0f, py2 = 0.0f, px3 = 0.0f, py3 = 0.0f;
            float inv0_lo = 0.0f, inv1_lo = 0.0f, inv0_hi = 0.0f, inv1_hi = 0.0f;
            bool same_y123 = false;
            if (apply_rope) {
                vision_tok_pos(gm0 + 0u, params.grid_w, px0, py0);
                vision_tok_pos(gm0 + 8u, params.grid_w, px1, py1);
                vision_tok_pos(gm0 + 16u, params.grid_w, px2, py2);
                vision_tok_pos(gm0 + 24u, params.grid_w, px3, py3);
                inv0_lo = exp2(params.neg_log2_theta_div16 * float(c0 >> 1));
                inv1_lo = inv0_lo * params.inv_freq_step;
                const float step2 = params.inv_freq_step * params.inv_freq_step;
                const float step4 = step2 * step2;
                const float step8 = step4 * step4;
                inv0_hi = inv0_lo * step8;
                inv1_hi = inv1_lo * step8;
                same_y123 = simd_all(py1 == py2 && py1 == py3);
            }

            device half* out_r0 = dst_head + (size_t)gm0 * 64ul + (size_t)c0;
            device half* out_r1 = out_r0 + 8ul * 64ul;
            device half* out_r2 = out_r0 + 16ul * 64ul;
            device half* out_r3 = out_r0 + 24ul * 64ul;

            #pragma clang loop unroll(full)
            for (uint16_t nc = 0u; nc < 4u; ++nc) {
                const float ws_src = (nc < 2u) ? ws_lo : ws_hi;
                const float b_src = (nc < 2u) ? b_lo : b_hi;
                const ushort col_base = c0 + static_cast<ushort>((nc & 1u) * 16u);
                const uint16_t b0 = nc * 8u;
                const uint16_t b1 = 32u + nc * 8u;
                const float4 wv = float4(
                    simd_shuffle(ws_src, col_base + 0u),
                    simd_shuffle(ws_src, col_base + 1u),
                    simd_shuffle(ws_src, col_base + 2u),
                    simd_shuffle(ws_src, col_base + 3u));
                const float4 bv = has_bias ? float4(
                    simd_shuffle(b_src, col_base + 0u),
                    simd_shuffle(b_src, col_base + 1u),
                    simd_shuffle(b_src, col_base + 2u),
                    simd_shuffle(b_src, col_base + 3u)) : float4(0.0f);
                float4 v0 = float4(float(cT[b0 + 0u]), float(cT[b0 + 1u]), float(cT[b0 + 2u]), float(cT[b0 + 3u])) * (xs0 * wv) + bv;
                float4 v1 = float4(float(cT[b0 + 4u]), float(cT[b0 + 5u]), float(cT[b0 + 6u]), float(cT[b0 + 7u])) * (xs1 * wv) + bv;
                float4 v2 = float4(float(cT[b1 + 0u]), float(cT[b1 + 1u]), float(cT[b1 + 2u]), float(cT[b1 + 3u])) * (xs2 * wv) + bv;
                float4 v3 = float4(float(cT[b1 + 4u]), float(cT[b1 + 5u]), float(cT[b1 + 6u]), float(cT[b1 + 7u])) * (xs3 * wv) + bv;
                if (apply_rope) {
                    const float inv0 = ((nc & 1u) == 0u) ? inv0_lo : inv0_hi;
                    const float inv1 = ((nc & 1u) == 0u) ? inv1_lo : inv1_hi;
                    if (nc < 2u) {
                        v0 = vision_rope_rotate_f4(v0, px0, inv0, inv1);
                        v1 = vision_rope_rotate_f4(v1, px1, inv0, inv1);
                        v2 = vision_rope_rotate_f4(v2, px2, inv0, inv1);
                        v3 = vision_rope_rotate_f4(v3, px3, inv0, inv1);
                    } else if (same_y123) {
                        v0 = vision_rope_rotate_f4(v0, py0, inv0, inv1);
                        float cy0, cy1;
                        const float sy0 = sincos(py1 * inv0, cy0);
                        const float sy1 = sincos(py1 * inv1, cy1);
                        v1 = vision_rope_apply_cs4(v1, cy0, sy0, cy1, sy1);
                        v2 = vision_rope_apply_cs4(v2, cy0, sy0, cy1, sy1);
                        v3 = vision_rope_apply_cs4(v3, cy0, sy0, cy1, sy1);
                    } else {
                        v0 = vision_rope_rotate_f4(v0, py0, inv0, inv1);
                        v1 = vision_rope_rotate_f4(v1, py1, inv0, inv1);
                        v2 = vision_rope_rotate_f4(v2, py2, inv0, inv1);
                        v3 = vision_rope_rotate_f4(v3, py3, inv0, inv1);
                    }
                }
                if (slice == 0u) {
                    v0 *= post_scale;
                    v1 *= post_scale;
                    v2 *= post_scale;
                    v3 *= post_scale;
                }
                const uint co = (uint)nc * 16u;
                if (interior_m) {
                    *reinterpret_cast<device half4*>(out_r0 + co) = half4(v0);
                    *reinterpret_cast<device half4*>(out_r1 + co) = half4(v1);
                    *reinterpret_cast<device half4*>(out_r2 + co) = half4(v2);
                    *reinterpret_cast<device half4*>(out_r3 + co) = half4(v3);
                } else {
                    if (gm0 < params.m_pad) *reinterpret_cast<device half4*>(out_r0 + co) = (gm0 < params.m) ? half4(v0) : half4(0.0h);
                    if (gm0 + 8u < params.m_pad) *reinterpret_cast<device half4*>(out_r1 + co) = (gm0 + 8u < params.m) ? half4(v1) : half4(0.0h);
                    if (gm0 + 16u < params.m_pad) *reinterpret_cast<device half4*>(out_r2 + co) = (gm0 + 16u < params.m) ? half4(v2) : half4(0.0h);
                    if (gm0 + 24u < params.m_pad) *reinterpret_cast<device half4*>(out_r3 + co) = (gm0 + 24u < params.m) ? half4(v3) : half4(0.0h);
                }
            }
            return;
        }
    }

    auto mA = tA.slice(0, block_m);
    auto mB = tB.slice(0, block_n);
    auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op_full.run(mA, mB, cT);

    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const uint lane_gn_lo = static_cast<uint>(block_n) + simd_lane;
    const uint lane_gn_hi = lane_gn_lo + 32u;
    const float xs_lane = (lane_gm < params.m) ? x_scales[lane_gm] : 0.0f;
    const float ws_lo = (lane_gn_lo < params.n) ? w_scales[lane_gn_lo] : 0.0f;
    const float ws_hi = (lane_gn_hi < params.n) ? w_scales[lane_gn_hi] : 0.0f;
    const float b_lo = (has_bias && lane_gn_lo < params.n) ? hint8_bf16_bits_to_f32(bias[lane_gn_lo]) : 0.0f;
    const float b_hi = (has_bias && lane_gn_hi < params.n) ? hint8_bf16_bits_to_f32(bias[lane_gn_hi]) : 0.0f;

    const uint16_t cap = cT.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        const bool valid = cT.is_valid_element(i);
        auto idx = cT.get_multidimensional_index(i);
        const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
        const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
        const float xs_v = simd_shuffle(xs_lane, r);
        const float ws_v = (c < 32u) ? simd_shuffle(ws_lo, c & 31u) : simd_shuffle(ws_hi, c & 31u);
        const float b_v = has_bias ? ((c < 32u) ? simd_shuffle(b_lo, c & 31u) : simd_shuffle(b_hi, c & 31u)) : 0.0f;
        if (valid) {
            const uint gm = static_cast<uint>(block_m + idx[1]);
            const uint lc = static_cast<uint>(idx[0]);
            if (gm < params.m && lc < 64u) {
                float val = float(cT[i]) * (xs_v * ws_v) + b_v;
                if (!apply_rope) val *= post_scale;
                dst_head[(size_t)gm * 64ul + (size_t)lc] = half(val);
            }
        }
    }

    if (apply_rope) {
        simdgroup_barrier(mem_flags::mem_device);
        const uint r_valid_end = min(static_cast<uint>(block_m + SG_M), params.m);
        const uint local_pair = simd_lane & 15u;
        const bool is_y = (simd_lane >= 16u);
        const float inv_freq = exp2(params.neg_log2_theta_div16 * float(local_pair));
        const uint d0 = (is_y ? 32u : 0u) + 2u * local_pair;
        for (uint gm = static_cast<uint>(block_m); gm < r_valid_end; ++gm) {
            float px, py;
            vision_tok_pos(gm, params.grid_w, px, py);
            const float angle = (is_y ? py : px) * inv_freq;
            float cs;
            const float sn = sincos(angle, cs);
            const float v0 = float(dst_head[(size_t)gm * 64ul + (size_t)d0]);
            const float v1 = float(dst_head[(size_t)gm * 64ul + (size_t)d0 + 1ul]);
            dst_head[(size_t)gm * 64ul + (size_t)d0] = half((v0 * cs - v1 * sn) * post_scale);
            dst_head[(size_t)gm * 64ul + (size_t)d0 + 1ul] = half((v0 * sn + v1 * cs) * post_scale);
        }
    }

    const uint r_pad_end = min(static_cast<uint>(block_m + SG_M), params.m_pad);
    for (uint r = max(static_cast<uint>(block_m), params.m); r < r_pad_end; ++r) {
        *reinterpret_cast<device half2*>(dst_head + (size_t)r * 64ul + (size_t)simd_lane * 2ul) = half2(0.0h);
    }
}

kernel void vision_qkv_rope_hm_f16_w8a8_nax_128x128_sg8(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* q_w [[buffer(2)]],
    device const float* q_s [[buffer(3)]],
    device const ushort* q_b [[buffer(4)]],
    device const int8_t* k_w [[buffer(5)]],
    device const float* k_s [[buffer(6)]],
    device const ushort* k_b [[buffer(7)]],
    device const int8_t* v_w [[buffer(8)]],
    device const float* v_s [[buffer(9)]],
    device const ushort* v_b [[buffer(10)]],
    device half* q_hm [[buffer(11)]],
    device half* k_hm [[buffer(12)]],
    device half* v_hm [[buffer(13)]],
    constant VisionQkvRopeParams& params [[buffer(14)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    vision_qkv_rope_hm_f16_w8a8_nax_impl<128>(x_i8, x_scales, q_w, q_s, q_b, k_w, k_s, k_b, v_w, v_s, v_b, q_hm, k_hm, v_hm, params, tg_id, simd_lane, simd_id);
}

kernel void vision_qkv_rope_hm_f16_w8a8_nax_64x128_sg4(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* q_w [[buffer(2)]],
    device const float* q_s [[buffer(3)]],
    device const ushort* q_b [[buffer(4)]],
    device const int8_t* k_w [[buffer(5)]],
    device const float* k_s [[buffer(6)]],
    device const ushort* k_b [[buffer(7)]],
    device const int8_t* v_w [[buffer(8)]],
    device const float* v_s [[buffer(9)]],
    device const ushort* v_b [[buffer(10)]],
    device half* q_hm [[buffer(11)]],
    device half* k_hm [[buffer(12)]],
    device half* v_hm [[buffer(13)]],
    constant VisionQkvRopeParams& params [[buffer(14)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    vision_qkv_rope_hm_f16_w8a8_nax_impl<64>(x_i8, x_scales, q_w, q_s, q_b, k_w, k_s, k_b, v_w, v_s, v_b, q_hm, k_hm, v_hm, params, tg_id, simd_lane, simd_id);
}

// Per-SG Zero-TG-Barrier Head-Major NAX FlashAttention for Vision ViT (head_dim == 64)!
// - Reads pre-scaled Q and K, V directly from contiguous head-major `device half` [H, n_tokens_pad, 64] (0 K/V TG copy!)
// - 4 independent SGs/TG (SG_M=16, BC=64, HD=64): optimal register occupancy (64 regs/lane), 0 threadgroup_barrier,
//   8 KB TG SRAM, BF16 output (halves S.attn DRAM traffic for downstream FWHT-I8)!
// - Online softmax & oT rescale 100% in registers via canonical <1,4> 4-lane shuffle (masks 1, 8)!
// Grid = (num_heads, (n_tokens + 63) / 64, 1), tg = (128, 1, 1).
kernel void vision_sdpa_flash_nax_hm_f16(
    device const half* q_hm [[buffer(0)]],
    device const half* k_hm [[buffer(1)]],
    device const half* v_hm [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant VisionSdpaHmParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int SG_M = 16;
    constexpr int BC = 64;
    constexpr int HD = 64;

    const uint h = tg_id.x;
    const uint m_sg = tg_id.y * 64u + simd_id * 16u;
    if (h >= p.num_heads || m_sg >= p.n_tokens) return;

    const size_t head_stride = (size_t)p.n_tokens_pad * 64ul;
    device const half* q_head = q_hm + (size_t)h * head_stride;
    device const half* k_head = k_hm + (size_t)h * head_stride;
    device const half* v_head = v_hm + (size_t)h * head_stride;

    threadgroup half tg_P[4u * 16u * 64u]; // 8 KB total for entire TG!
    threadgroup half* sg_P = tg_P + simd_id * (16u * 64u);

    auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(q_head), dextents<int32_t, 2>(HD, static_cast<int>(p.n_tokens_pad)));
    auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(k_head), dextents<int32_t, 2>(HD, static_cast<int>(p.n_tokens_pad)));
    auto tV = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(v_head), dextents<int32_t, 2>(HD, static_cast<int>(p.n_tokens_pad)));
    auto tP = tensor<threadgroup half, extents<int32_t, BC, SG_M>, tensor_inline>(
        sg_P, extents<int32_t, BC, SG_M>());

    auto sQ = tQ.template slice<HD, SG_M>(0, static_cast<int>(m_sg));
    auto sK0 = tK.template slice<HD, BC>(0, 0);
    auto sV0 = tV.template slice<HD, BC>(0, 0);

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, BC, HD, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<qk_desc, execution_simdgroup> qk_op;

    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, HD, BC, false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto sT = qk_op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK0), float>();
    auto oT = pv_op.template get_destination_cooperative_tensor<decltype(tP), decltype(sV0), float>();

    const bool canon = nax_is_canonical_ct_layout<1, 4>(sT, simd_lane) && nax_is_canonical_ct_layout<1, 4>(oT, simd_lane);

    if (canon) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < 32u; ++i) oT[i] = 0.0f;

        const uint r0 = ((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u);
        const uint c0 = ((simd_lane & 1u) << 2) | (simd_lane & 8u);
        float m0 = -FLT_MAX, l0 = 0.0f;
        float m1 = -FLT_MAX, l1 = 0.0f;

        for (uint kb = 0u; kb < p.n_tokens; kb += 64u) {
            auto sK = tK.template slice<HD, BC>(0, static_cast<int>(kb));
            qk_op.run(sQ, sK, sT);

            const bool is_tail = (kb + 64u > p.n_tokens);
            const uint n_kv = p.n_tokens - kb;

            float mb0 = -FLT_MAX, mb1 = -FLT_MAX;
            if (!is_tail) {
                #pragma clang loop unroll(full)
                for (uint16_t nc = 0u; nc < 4u; ++nc) {
                    const uint16_t b0 = nc * 8u;
                    mb0 = max(mb0, max(max(sT[b0 + 0u], sT[b0 + 1u]), max(sT[b0 + 2u], sT[b0 + 3u])));
                    mb1 = max(mb1, max(max(sT[b0 + 4u], sT[b0 + 5u]), max(sT[b0 + 6u], sT[b0 + 7u])));
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint16_t nc = 0u; nc < 4u; ++nc) {
                    const uint16_t b0 = nc * 8u;
                    const uint cb = c0 + static_cast<uint>(nc) * 16u;
                    #pragma clang loop unroll(full)
                    for (uint16_t q = 0u; q < 4u; ++q) {
                        if (cb + q < n_kv) {
                            mb0 = max(mb0, sT[b0 + q]);
                            mb1 = max(mb1, sT[b0 + 4u + q]);
                        }
                    }
                }
            }

            mb0 = max(mb0, simd_shuffle_xor(mb0, 1u)); mb0 = max(mb0, simd_shuffle_xor(mb0, 8u));
            mb1 = max(mb1, simd_shuffle_xor(mb1, 1u)); mb1 = max(mb1, simd_shuffle_xor(mb1, 8u));

            const float mn0 = max(m0, mb0), mn1 = max(m1, mb1);
            const float a0 = (l0 > 0.0f) ? exp2(m0 - mn0) : 0.0f;
            const float a1 = (l1 > 0.0f) ? exp2(m1 - mn1) : 0.0f;

            float lb0 = 0.0f, lb1 = 0.0f;
            if (!is_tail) {
                #pragma clang loop unroll(full)
                for (uint16_t nc = 0u; nc < 4u; ++nc) {
                    const uint16_t b0 = nc * 8u;
                    const uint cb = c0 + static_cast<uint>(nc) * 16u;
                    const float4 p0 = exp2(float4(sT[b0 + 0u], sT[b0 + 1u], sT[b0 + 2u], sT[b0 + 3u]) - mn0);
                    const float4 p1 = exp2(float4(sT[b0 + 4u], sT[b0 + 5u], sT[b0 + 6u], sT[b0 + 7u]) - mn1);
                    lb0 += (p0.x + p0.y) + (p0.z + p0.w);
                    lb1 += (p1.x + p1.y) + (p1.z + p1.w);
                    *reinterpret_cast<threadgroup half4*>(sg_P + r0 * 64u + cb) = half4(p0);
                    *reinterpret_cast<threadgroup half4*>(sg_P + (r0 + 8u) * 64u + cb) = half4(p1);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint16_t nc = 0u; nc < 4u; ++nc) {
                    const uint16_t b0 = nc * 8u;
                    const uint cb = c0 + static_cast<uint>(nc) * 16u;
                    const float4 p0 = float4(
                        (cb + 0u < n_kv) ? exp2(sT[b0 + 0u] - mn0) : 0.0f,
                        (cb + 1u < n_kv) ? exp2(sT[b0 + 1u] - mn0) : 0.0f,
                        (cb + 2u < n_kv) ? exp2(sT[b0 + 2u] - mn0) : 0.0f,
                        (cb + 3u < n_kv) ? exp2(sT[b0 + 3u] - mn0) : 0.0f);
                    const float4 p1 = float4(
                        (cb + 0u < n_kv) ? exp2(sT[b0 + 4u] - mn1) : 0.0f,
                        (cb + 1u < n_kv) ? exp2(sT[b0 + 5u] - mn1) : 0.0f,
                        (cb + 2u < n_kv) ? exp2(sT[b0 + 6u] - mn1) : 0.0f,
                        (cb + 3u < n_kv) ? exp2(sT[b0 + 7u] - mn1) : 0.0f);
                    lb0 += (p0.x + p0.y) + (p0.z + p0.w);
                    lb1 += (p1.x + p1.y) + (p1.z + p1.w);
                    *reinterpret_cast<threadgroup half4*>(sg_P + r0 * 64u + cb) = half4(p0);
                    *reinterpret_cast<threadgroup half4*>(sg_P + (r0 + 8u) * 64u + cb) = half4(p1);
                }
            }

            lb0 += simd_shuffle_xor(lb0, 1u); lb0 += simd_shuffle_xor(lb0, 8u);
            lb1 += simd_shuffle_xor(lb1, 1u); lb1 += simd_shuffle_xor(lb1, 8u);
            l0 = l0 * a0 + lb0; m0 = mn0;
            l1 = l1 * a1 + lb1; m1 = mn1;

            if (kb > 0u) {
                #pragma clang loop unroll(full)
                for (uint16_t nc = 0u; nc < 4u; ++nc) {
                    const uint16_t b0 = nc * 8u;
                    oT[b0 + 0u] *= a0; oT[b0 + 1u] *= a0; oT[b0 + 2u] *= a0; oT[b0 + 3u] *= a0;
                    oT[b0 + 4u] *= a1; oT[b0 + 5u] *= a1; oT[b0 + 6u] *= a1; oT[b0 + 7u] *= a1;
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto sV = tV.template slice<HD, BC>(0, static_cast<int>(kb));
            pv_op.run(tP, sV, oT);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const uint gm0 = m_sg + r0;
        const ulong row_stride = ulong(p.num_heads) * 64ul;

        if (gm0 < p.n_tokens) {
            device bfloat* dst0 = out + ulong(gm0) * row_stride + ulong(h) * 64ul + ulong(c0);
            #pragma clang loop unroll(full)
            for (uint16_t nc = 0u; nc < 4u; ++nc) {
                const uint16_t b0 = nc * 8u;
                *reinterpret_cast<device bfloat4*>(dst0 + (uint)nc * 16u) =
                    bfloat4(float4(oT[b0 + 0u], oT[b0 + 1u], oT[b0 + 2u], oT[b0 + 3u]) * inv_l0);
            }
        }
        if (gm0 + 8u < p.n_tokens) {
            device bfloat* dst1 = out + ulong(gm0 + 8u) * row_stride + ulong(h) * 64ul + ulong(c0);
            #pragma clang loop unroll(full)
            for (uint16_t nc = 0u; nc < 4u; ++nc) {
                const uint16_t b0 = nc * 8u;
                *reinterpret_cast<device bfloat4*>(dst1 + (uint)nc * 16u) =
                    bfloat4(float4(oT[b0 + 4u], oT[b0 + 5u], oT[b0 + 6u], oT[b0 + 7u]) * inv_l1);
            }
        }
        return;
    }

    // Non-canonical fallback (1 SG processes 16 rows sequentially)
    for (uint lr = 0u; lr < 16u; ++lr) {
        const uint gm = m_sg + lr;
        if (gm >= p.n_tokens) break;
        const float2 q_reg = float2(*reinterpret_cast<device const half2*>(q_head + (size_t)gm * 64ul + (size_t)simd_lane * 2ul));
        float2 acc = float2(0.0f);
        float m_sg_r = -FLT_MAX;
        float l_sg_r = 0.0f;
        for (uint j = 0u; j < p.n_tokens; ++j) {
            const float2 kv = float2(*reinterpret_cast<device const half2*>(k_head + (size_t)j * 64ul + (size_t)simd_lane * 2ul));
            const float sc = simd_sum(dot(q_reg, kv));
            const float mn = max(m_sg_r, sc);
            const float al = (l_sg_r > 0.0f) ? exp2(m_sg_r - mn) : 0.0f;
            const float bt = exp2(sc - mn);
            l_sg_r = l_sg_r * al + bt;
            m_sg_r = mn;
            const float2 vv = float2(*reinterpret_cast<device const half2*>(v_head + (size_t)j * 64ul + (size_t)simd_lane * 2ul));
            acc = fma(float2(bt), vv, acc * al);
        }
        const float inv_l = (l_sg_r > 0.0f) ? (1.0f / l_sg_r) : 0.0f;
        *reinterpret_cast<device bfloat2*>(out + (ulong(gm) * ulong(p.num_heads) + ulong(h)) * 64ul + ulong(simd_lane) * 2ul) = bfloat2(acc * inv_l);
    }
}

#endif // HINT8_HAS_MPP_NAX
