#include <metal_stdlib>
#include <metal_simdgroup_matrix>

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define REFRACT_HAS_MPP_NAX 1
#else
#define REFRACT_HAS_MPP_NAX 0
#endif

using namespace metal;

static inline float refract_safe_inv_scale_i8(float amax) {
    return (amax > 0.0f && isfinite(amax)) ? precise::divide(127.0f, max(amax, 1e-20f)) : 0.0f;
}

// ---------------------------------------------------------------------------
// Parameter block (32-byte aligned ABI matching src/metal/int8_kernels.zig)
// ---------------------------------------------------------------------------

struct LinearI8Params {
    uint m;
    uint n;
    uint k;
    uint group_size;
    uint num_groups;
    uint has_bias;
    uint _pad0;
    uint _pad1;
};

struct LinearI8QkvParams {
    uint m;
    uint n_q;
    uint n_kv;
    uint k;
    uint has_bias;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct LinearW8A8Params {
    uint m;
    uint n;
    uint k;
    uint num_blocks; // k / 256
    uint has_bias;
    uint seed;
    uint _pad0;
    uint _pad1;
};

struct RmsNormFwhtParams {
    uint m;
    uint k;
    uint num_blocks; // k / 256
    float eps;
    uint seed;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct StackedHint8Params {
    uint m;
    uint k;
    uint num_blocks;
    uint num_slices;
    uint slice_rows[4];
    uint scale_offsets[4]; // float element offsets into stacked scales buffer
    uint out_mode;         // 0 = separate out0..out3 buffers, 1 = contiguous out0 [m, sum(slice_rows)]
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

static inline float hadamard_sign_f32(uint col, uint seed) {
    uint h = (col ^ seed) * 0x9E3779B1u;
    h ^= (h >> 16u);
    h *= 0x85EBCA6Bu;
    h ^= (h >> 13u);
    return ((h & 1u) != 0u) ? -1.0f : 1.0f;
}

static inline float simd_reduce_sum_xor(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

static inline float dot_f32x16_u4(float4 x0, float4 x1, float4 x2, float4 x3, uint4 w16) {
    float s = dot(x0, float4(as_type<char4>(w16.x)));
    s += dot(x1, float4(as_type<char4>(w16.y)));
    s += dot(x2, float4(as_type<char4>(w16.z)));
    s += dot(x3, float4(as_type<char4>(w16.w)));
    return s;
}

static inline void dot_i8_2rows(
    device const float* x_row,
    device const char* w_row0,
    device const char* w_row1,
    bool has_n1,
    uint k_dim,
    uint simd_lane,
    thread float& acc0,
    thread float& acc1
) {
    acc0 = 0.0f;
    acc1 = 0.0f;

    // 128-bit uint4 fast path (16x INT8 weights per lane per load, 512 elements per SIMD-group step).
    const bool aligned16 =
        ((k_dim & 15u) == 0u) &&
        ((((uintptr_t)x_row | (uintptr_t)w_row0 | (uintptr_t)w_row1) & 15u) == 0u);
    if (aligned16) {
        const uint k_vec16 = k_dim >> 4; // number of 16-element chunks
        device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
        device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w_row0);
        device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w_row1);
        for (uint idx = simd_lane; idx < k_vec16; idx += 32u) {
            const uint x_off = idx << 2;
            const float4 xv0 = x4[x_off + 0u];
            const float4 xv1 = x4[x_off + 1u];
            const float4 xv2 = x4[x_off + 2u];
            const float4 xv3 = x4[x_off + 3u];
            const uint4 w0_16 = w0_u4[idx];
            acc0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_16);
            if (has_n1) {
                const uint4 w1_16 = w1_u4[idx];
                acc1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_16);
            }
        }
        return;
    }

    const uint k_vec_limit = k_dim & ~3u;
    uint k = simd_lane * 4u;
    for (; k + 128u < k_vec_limit; k += 256u) {
        const float4 xv0 = float4(*(device const packed_float4*)(x_row + k));
        const char4 w0_a = char4(*(device const packed_char4*)(w_row0 + k));
        acc0 += dot(xv0, float4(w0_a));
        if (has_n1) {
            const char4 w1_a = char4(*(device const packed_char4*)(w_row1 + k));
            acc1 += dot(xv0, float4(w1_a));
        }

        const uint k2 = k + 128u;
        const float4 xv1 = float4(*(device const packed_float4*)(x_row + k2));
        const char4 w0_b = char4(*(device const packed_char4*)(w_row0 + k2));
        acc0 += dot(xv1, float4(w0_b));
        if (has_n1) {
            const char4 w1_b = char4(*(device const packed_char4*)(w_row1 + k2));
            acc1 += dot(xv1, float4(w1_b));
        }
    }
    for (; k < k_vec_limit; k += 128u) {
        const float4 xv = float4(*(device const packed_float4*)(x_row + k));
        const char4 w0_v = char4(*(device const packed_char4*)(w_row0 + k));
        acc0 += dot(xv, float4(w0_v));
        if (has_n1) {
            const char4 w1_v = char4(*(device const packed_char4*)(w_row1 + k));
            acc1 += dot(xv, float4(w1_v));
        }
    }
    const uint k_tail = k_vec_limit + simd_lane;
    if (k_tail < k_dim) {
        const float xv = x_row[k_tail];
        acc0 += xv * float(w_row0[k_tail]);
        if (has_n1) {
            acc1 += xv * float(w_row1[k_tail]);
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Baseline per-row INT8 matvec (Apple7..Apple10, M = 1 decode optimized)
//    Y[m, n] = (sum_k X[m, k] * W_i8[n, k]) * scales[n] + optional bias[n]
//    4 SIMD-groups (128 threads) per threadgroup; each SIMD-group computes
//    2 output rows sharing X loads in registers with coalesced packed_char4
//    weight reads (128B per SIMD-group per step).
// ---------------------------------------------------------------------------

kernel void matvec_i8_per_row_f32(
    device const float* x [[buffer(0)]],
    device const char* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearI8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m = tg_id.y;
    if (n0 >= params.n || m >= params.m) {
        return;
    }

    const bool has_n1 = (n1 < params.n);
    device const float* x_row = x + (size_t)m * (size_t)params.k;
    device const char* w_row0 = w + (size_t)n0 * (size_t)params.k;
    device const char* w_row1 = has_n1 ? (w + (size_t)n1 * (size_t)params.k) : w_row0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    dot_i8_2rows(x_row, w_row0, w_row1, has_n1, params.k, simd_lane, acc0, acc1);

    float total0 = simd_reduce_sum_xor(acc0) * scales[n0];
    if (simd_lane == 0u) {
        if (params.has_bias != 0u) {
            total0 += bias[n0];
        }
        out[(size_t)m * (size_t)params.n + (size_t)n0] = total0;
    }

    if (has_n1) {
        float total1 = simd_reduce_sum_xor(acc1) * scales[n1];
        if (simd_lane == 0u) {
            if (params.has_bias != 0u) {
                total1 += bias[n1];
            }
            out[(size_t)m * (size_t)params.n + (size_t)n1] = total1;
        }
    }
}

// ---------------------------------------------------------------------------
// 1c. Fused Per-Row INT8 Matvec + Residual Add (W_o + residual, W_down + residual)
//     out[m, n] = residual[m, n] + (X[m, :] . W_i8[n, :]) * scales[n] + optional bias[n]
// ---------------------------------------------------------------------------

kernel void matvec_i8_add_residual_f32(
    device const float* x [[buffer(0)]],
    device const char* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* residual [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearI8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m = tg_id.y;
    if (n0 >= params.n || m >= params.m) {
        return;
    }

    const bool has_n1 = (n1 < params.n);
    device const float* x_row = x + (size_t)m * (size_t)params.k;
    device const char* w_row0 = w + (size_t)n0 * (size_t)params.k;
    device const char* w_row1 = has_n1 ? (w + (size_t)n1 * (size_t)params.k) : w_row0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    dot_i8_2rows(x_row, w_row0, w_row1, has_n1, params.k, simd_lane, acc0, acc1);

    const size_t row_off = (size_t)m * (size_t)params.n;
    float total0 = simd_reduce_sum_xor(acc0) * scales[n0];
    if (simd_lane == 0u) {
        if (params.has_bias != 0u) {
            total0 += bias[n0];
        }
        out[row_off + (size_t)n0] = residual[row_off + (size_t)n0] + total0;
    }

    if (has_n1) {
        float total1 = simd_reduce_sum_xor(acc1) * scales[n1];
        if (simd_lane == 0u) {
            if (params.has_bias != 0u) {
                total1 += bias[n1];
            }
            out[row_off + (size_t)n1] = residual[row_off + (size_t)n1] + total1;
        }
    }
}

// ---------------------------------------------------------------------------
// 1d. Fused QKV Per-Row INT8 Matvec (reads normed X ONCE across Q, K, V)
//     Grid covers total_n = n_q + 2 * n_kv rows; handles arbitrary GQA & odd dims.
// ---------------------------------------------------------------------------

kernel void matvec_i8_qkv_f32(
    device const float* x [[buffer(0)]],
    device const char* w_q [[buffer(1)]],
    device const float* s_q [[buffer(2)]],
    device const char* w_k [[buffer(3)]],
    device const float* s_k [[buffer(4)]],
    device const char* w_v [[buffer(5)]],
    device const float* s_v [[buffer(6)]],
    device const float* b_q [[buffer(7)]],
    device const float* b_k [[buffer(8)]],
    device const float* b_v [[buffer(9)]],
    device float* out_q [[buffer(10)]],
    device float* out_k [[buffer(11)]],
    device float* out_v [[buffer(12)]],
    constant LinearI8QkvParams& params [[buffer(13)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n_qk = params.n_q + params.n_kv;
    const uint total_n = n_qk + params.n_kv;
    const uint r0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint r1 = r0 + 1u;
    const uint m = tg_id.y;
    if (r0 >= total_n || m >= params.m) {
        return;
    }
    const bool has_r1 = (r1 < total_n);
    const bool use_bias = (params.has_bias != 0u);

    device const float* x_row = x + (size_t)m * (size_t)params.k;

    device const char* w_row0;
    float scale0;
    float bias0 = 0.0f;
    device float* dst0;
    if (r0 < params.n_q) {
        w_row0 = w_q + (size_t)r0 * (size_t)params.k;
        scale0 = s_q[r0];
        if (use_bias) bias0 = b_q[r0];
        dst0 = out_q + (size_t)m * (size_t)params.n_q + (size_t)r0;
    } else if (r0 < n_qk) {
        const uint rk = r0 - params.n_q;
        w_row0 = w_k + (size_t)rk * (size_t)params.k;
        scale0 = s_k[rk];
        if (use_bias) bias0 = b_k[rk];
        dst0 = out_k + (size_t)m * (size_t)params.n_kv + (size_t)rk;
    } else {
        const uint rv = r0 - n_qk;
        w_row0 = w_v + (size_t)rv * (size_t)params.k;
        scale0 = s_v[rv];
        if (use_bias) bias0 = b_v[rv];
        dst0 = out_v + (size_t)m * (size_t)params.n_kv + (size_t)rv;
    }

    device const char* w_row1 = w_row0;
    float scale1 = 0.0f;
    float bias1 = 0.0f;
    device float* dst1 = dst0;
    if (has_r1) {
        if (r1 < params.n_q) {
            w_row1 = w_q + (size_t)r1 * (size_t)params.k;
            scale1 = s_q[r1];
            if (use_bias) bias1 = b_q[r1];
            dst1 = out_q + (size_t)m * (size_t)params.n_q + (size_t)r1;
        } else if (r1 < n_qk) {
            const uint rk = r1 - params.n_q;
            w_row1 = w_k + (size_t)rk * (size_t)params.k;
            scale1 = s_k[rk];
            if (use_bias) bias1 = b_k[rk];
            dst1 = out_k + (size_t)m * (size_t)params.n_kv + (size_t)rk;
        } else {
            const uint rv = r1 - n_qk;
            w_row1 = w_v + (size_t)rv * (size_t)params.k;
            scale1 = s_v[rv];
            if (use_bias) bias1 = b_v[rv];
            dst1 = out_v + (size_t)m * (size_t)params.n_kv + (size_t)rv;
        }
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    dot_i8_2rows(x_row, w_row0, w_row1, has_r1, params.k, simd_lane, acc0, acc1);

    const float total0 = simd_reduce_sum_xor(acc0) * scale0 + bias0;
    if (simd_lane == 0u) {
        *dst0 = total0;
    }
    if (has_r1) {
        const float total1 = simd_reduce_sum_xor(acc1) * scale1 + bias1;
        if (simd_lane == 0u) {
            *dst1 = total1;
        }
    }
}

// ---------------------------------------------------------------------------
// 1e. Fused SwiGLU Per-Row INT8 Matvec: out[m, n] = silu(X @ W_gate^T) * (X @ W_up^T)
//     Reads normed X ONCE per (gate, up) row pair and eliminates intermediate buffers + barrier!
// ---------------------------------------------------------------------------

kernel void matvec_i8_swiglu_f32(
    device const float* x [[buffer(0)]],
    device const char* w_gate [[buffer(1)]],
    device const float* scales_gate [[buffer(2)]],
    device const char* w_up [[buffer(3)]],
    device const float* scales_up [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearI8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m = tg_id.y;
    if (n0 >= params.n || m >= params.m) {
        return;
    }

    const bool has_n1 = (n1 < params.n);
    device const float* x_row = x + (size_t)m * (size_t)params.k;
    device const char* wg0 = w_gate + (size_t)n0 * (size_t)params.k;
    device const char* wu0 = w_up + (size_t)n0 * (size_t)params.k;
    device const char* wg1 = has_n1 ? (w_gate + (size_t)n1 * (size_t)params.k) : wg0;
    device const char* wu1 = has_n1 ? (w_up + (size_t)n1 * (size_t)params.k) : wu0;

    float ag0 = 0.0f, au0 = 0.0f;
    float ag1 = 0.0f, au1 = 0.0f;

    const bool aligned16 =
        ((params.k & 15u) == 0u) &&
        ((((uintptr_t)x_row | (uintptr_t)wg0 | (uintptr_t)wu0 | (uintptr_t)wg1 | (uintptr_t)wu1) & 15u) == 0u);
    if (aligned16) {
        const uint k_vec16 = params.k >> 4;
        device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
        device const uint4* wg0_u4 = reinterpret_cast<device const uint4*>(wg0);
        device const uint4* wu0_u4 = reinterpret_cast<device const uint4*>(wu0);
        device const uint4* wg1_u4 = reinterpret_cast<device const uint4*>(wg1);
        device const uint4* wu1_u4 = reinterpret_cast<device const uint4*>(wu1);
        for (uint idx = simd_lane; idx < k_vec16; idx += 32u) {
            const uint x_off = idx << 2;
            const float4 xv0 = x4[x_off + 0u];
            const float4 xv1 = x4[x_off + 1u];
            const float4 xv2 = x4[x_off + 2u];
            const float4 xv3 = x4[x_off + 3u];
            ag0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg0_u4[idx]);
            au0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu0_u4[idx]);
            if (has_n1) {
                ag1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg1_u4[idx]);
                au1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu1_u4[idx]);
            }
        }
    } else {
        const uint k_vec_limit = params.k & ~3u;
        uint k = simd_lane * 4u;
        for (; k + 128u < k_vec_limit; k += 256u) {
            const float4 xv0 = float4(*(device const packed_float4*)(x_row + k));
            ag0 += dot(xv0, float4(char4(*(device const packed_char4*)(wg0 + k))));
            au0 += dot(xv0, float4(char4(*(device const packed_char4*)(wu0 + k))));
            if (has_n1) {
                ag1 += dot(xv0, float4(char4(*(device const packed_char4*)(wg1 + k))));
                au1 += dot(xv0, float4(char4(*(device const packed_char4*)(wu1 + k))));
            }

            const uint k2 = k + 128u;
            const float4 xv1 = float4(*(device const packed_float4*)(x_row + k2));
            ag0 += dot(xv1, float4(char4(*(device const packed_char4*)(wg0 + k2))));
            au0 += dot(xv1, float4(char4(*(device const packed_char4*)(wu0 + k2))));
            if (has_n1) {
                ag1 += dot(xv1, float4(char4(*(device const packed_char4*)(wg1 + k2))));
                au1 += dot(xv1, float4(char4(*(device const packed_char4*)(wu1 + k2))));
            }
        }
        for (; k < k_vec_limit; k += 128u) {
            const float4 xv = float4(*(device const packed_float4*)(x_row + k));
            ag0 += dot(xv, float4(char4(*(device const packed_char4*)(wg0 + k))));
            au0 += dot(xv, float4(char4(*(device const packed_char4*)(wu0 + k))));
            if (has_n1) {
                ag1 += dot(xv, float4(char4(*(device const packed_char4*)(wg1 + k))));
                au1 += dot(xv, float4(char4(*(device const packed_char4*)(wu1 + k))));
            }
        }
        const uint k_tail = k_vec_limit + simd_lane;
        if (k_tail < params.k) {
            const float xv = x_row[k_tail];
            ag0 += xv * float(wg0[k_tail]);
            au0 += xv * float(wu0[k_tail]);
            if (has_n1) {
                ag1 += xv * float(wg1[k_tail]);
                au1 += xv * float(wu1[k_tail]);
            }
        }
    }

    const float g0 = simd_reduce_sum_xor(ag0) * scales_gate[n0];
    const float u0 = simd_reduce_sum_xor(au0) * scales_up[n0];
    if (simd_lane == 0u) {
        out[(size_t)m * (size_t)params.n + (size_t)n0] = (g0 / (1.0f + exp(-g0))) * u0;
    }

    if (has_n1) {
        const float g1 = simd_reduce_sum_xor(ag1) * scales_gate[n1];
        const float u1 = simd_reduce_sum_xor(au1) * scales_up[n1];
        if (simd_lane == 0u) {
            out[(size_t)m * (size_t)params.n + (size_t)n1] = (g1 / (1.0f + exp(-g1))) * u1;
        }
    }
}

// ---------------------------------------------------------------------------
// 1b. Bandwidth-optimal small-M per-row INT8 matvec (2 <= M <= 4, ADR-0005)
//     Reads W_i8 rows (n0, n1) ONCE via coalesced packed_char4 across all M rows
//     in the exact same 2x unrolled K-order as `matvec_i8_per_row_f32` -> 0.0 ULP
//     bit-identical to M=1 decode while amortizing weight bandwidth across M!
// ---------------------------------------------------------------------------

kernel void matvec_i8_per_row_small_m_f32(
    device const float* x [[buffer(0)]],
    device const char* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearI8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m_cnt = params.m;
    if (n0 >= params.n || m_cnt == 0u) {
        return;
    }

    const bool has_n1 = (n1 < params.n);
    const size_t k_stride = (size_t)params.k;
    device const float* x0 = x;
    device const float* x1 = (m_cnt > 1u) ? (x + k_stride) : x0;
    device const float* x2 = (m_cnt > 2u) ? (x + 2u * k_stride) : x0;
    device const float* x3 = (m_cnt > 3u) ? (x + 3u * k_stride) : x0;

    device const char* w_row0 = w + (size_t)n0 * k_stride;
    device const char* w_row1 = has_n1 ? (w + (size_t)n1 * k_stride) : w_row0;

    float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
    float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;

    const bool aligned16 =
        ((params.k & 15u) == 0u) &&
        ((((uintptr_t)x0 | (uintptr_t)w_row0 | (uintptr_t)w_row1) & 15u) == 0u);
    if (aligned16) {
        const uint k_vec16 = params.k >> 4;
        device const float4* x0_4 = reinterpret_cast<device const float4*>(x0);
        device const float4* x1_4 = reinterpret_cast<device const float4*>(x1);
        device const float4* x2_4 = reinterpret_cast<device const float4*>(x2);
        device const float4* x3_4 = reinterpret_cast<device const float4*>(x3);
        device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w_row0);
        device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w_row1);
        for (uint idx = simd_lane; idx < k_vec16; idx += 32u) {
            const uint4 w0_16 = w0_u4[idx];
            const float4 w0_a = float4(as_type<char4>(w0_16.x));
            const float4 w0_b = float4(as_type<char4>(w0_16.y));
            const float4 w0_c = float4(as_type<char4>(w0_16.z));
            const float4 w0_d = float4(as_type<char4>(w0_16.w));

            float4 w1_a = float4(0.0f), w1_b = float4(0.0f), w1_c = float4(0.0f), w1_d = float4(0.0f);
            if (has_n1) {
                const uint4 w1_16 = w1_u4[idx];
                w1_a = float4(as_type<char4>(w1_16.x));
                w1_b = float4(as_type<char4>(w1_16.y));
                w1_c = float4(as_type<char4>(w1_16.z));
                w1_d = float4(as_type<char4>(w1_16.w));
            }

            const uint x_off = idx << 2;
            {
                const float4 xv0 = x0_4[x_off + 0u];
                const float4 xv1 = x0_4[x_off + 1u];
                const float4 xv2 = x0_4[x_off + 2u];
                const float4 xv3 = x0_4[x_off + 3u];
                acc0_0 += dot(xv0, w0_a) + dot(xv1, w0_b) + dot(xv2, w0_c) + dot(xv3, w0_d);
                if (has_n1) acc1_0 += dot(xv0, w1_a) + dot(xv1, w1_b) + dot(xv2, w1_c) + dot(xv3, w1_d);
            }
            if (m_cnt > 1u) {
                const float4 xv0 = x1_4[x_off + 0u];
                const float4 xv1 = x1_4[x_off + 1u];
                const float4 xv2 = x1_4[x_off + 2u];
                const float4 xv3 = x1_4[x_off + 3u];
                acc0_1 += dot(xv0, w0_a) + dot(xv1, w0_b) + dot(xv2, w0_c) + dot(xv3, w0_d);
                if (has_n1) acc1_1 += dot(xv0, w1_a) + dot(xv1, w1_b) + dot(xv2, w1_c) + dot(xv3, w1_d);
            }
            if (m_cnt > 2u) {
                const float4 xv0 = x2_4[x_off + 0u];
                const float4 xv1 = x2_4[x_off + 1u];
                const float4 xv2 = x2_4[x_off + 2u];
                const float4 xv3 = x2_4[x_off + 3u];
                acc0_2 += dot(xv0, w0_a) + dot(xv1, w0_b) + dot(xv2, w0_c) + dot(xv3, w0_d);
                if (has_n1) acc1_2 += dot(xv0, w1_a) + dot(xv1, w1_b) + dot(xv2, w1_c) + dot(xv3, w1_d);
            }
            if (m_cnt > 3u) {
                const float4 xv0 = x3_4[x_off + 0u];
                const float4 xv1 = x3_4[x_off + 1u];
                const float4 xv2 = x3_4[x_off + 2u];
                const float4 xv3 = x3_4[x_off + 3u];
                acc0_3 += dot(xv0, w0_a) + dot(xv1, w0_b) + dot(xv2, w0_c) + dot(xv3, w0_d);
                if (has_n1) acc1_3 += dot(xv0, w1_a) + dot(xv1, w1_b) + dot(xv2, w1_c) + dot(xv3, w1_d);
            }
        }
    } else {
        const uint k_vec_limit = params.k & ~3u;
        uint k = simd_lane * 4u;

        for (; k + 128u < k_vec_limit; k += 256u) {
            const float4 w0_a = float4(char4(*(device const packed_char4*)(w_row0 + k)));
            const float4 w1_a = has_n1 ? float4(char4(*(device const packed_char4*)(w_row1 + k))) : float4(0.0f);

            const float4 xv0_a = float4(*(device const packed_float4*)(x0 + k));
            acc0_0 += dot(xv0_a, w0_a);
            if (has_n1) acc1_0 += dot(xv0_a, w1_a);

            if (m_cnt > 1u) {
                const float4 xv1_a = float4(*(device const packed_float4*)(x1 + k));
                acc0_1 += dot(xv1_a, w0_a);
                if (has_n1) acc1_1 += dot(xv1_a, w1_a);
            }
            if (m_cnt > 2u) {
                const float4 xv2_a = float4(*(device const packed_float4*)(x2 + k));
                acc0_2 += dot(xv2_a, w0_a);
                if (has_n1) acc1_2 += dot(xv2_a, w1_a);
            }
            if (m_cnt > 3u) {
                const float4 xv3_a = float4(*(device const packed_float4*)(x3 + k));
                acc0_3 += dot(xv3_a, w0_a);
                if (has_n1) acc1_3 += dot(xv3_a, w1_a);
            }

            const uint k2 = k + 128u;
            const float4 w0_b = float4(char4(*(device const packed_char4*)(w_row0 + k2)));
            const float4 w1_b = has_n1 ? float4(char4(*(device const packed_char4*)(w_row1 + k2))) : float4(0.0f);

            const float4 xv0_b = float4(*(device const packed_float4*)(x0 + k2));
            acc0_0 += dot(xv0_b, w0_b);
            if (has_n1) acc1_0 += dot(xv0_b, w1_b);

            if (m_cnt > 1u) {
                const float4 xv1_b = float4(*(device const packed_float4*)(x1 + k2));
                acc0_1 += dot(xv1_b, w0_b);
                if (has_n1) acc1_1 += dot(xv1_b, w1_b);
            }
            if (m_cnt > 2u) {
                const float4 xv2_b = float4(*(device const packed_float4*)(x2 + k2));
                acc0_2 += dot(xv2_b, w0_b);
                if (has_n1) acc1_2 += dot(xv2_b, w1_b);
            }
            if (m_cnt > 3u) {
                const float4 xv3_b = float4(*(device const packed_float4*)(x3 + k2));
                acc0_3 += dot(xv3_b, w0_b);
                if (has_n1) acc1_3 += dot(xv3_b, w1_b);
            }
        }

        for (; k < k_vec_limit; k += 128u) {
            const float4 w0_v = float4(char4(*(device const packed_char4*)(w_row0 + k)));
            const float4 w1_v = has_n1 ? float4(char4(*(device const packed_char4*)(w_row1 + k))) : float4(0.0f);

            const float4 xv0 = float4(*(device const packed_float4*)(x0 + k));
            acc0_0 += dot(xv0, w0_v);
            if (has_n1) acc1_0 += dot(xv0, w1_v);

            if (m_cnt > 1u) {
                const float4 xv1 = float4(*(device const packed_float4*)(x1 + k));
                acc0_1 += dot(xv1, w0_v);
                if (has_n1) acc1_1 += dot(xv1, w1_v);
            }
            if (m_cnt > 2u) {
                const float4 xv2 = float4(*(device const packed_float4*)(x2 + k));
                acc0_2 += dot(xv2, w0_v);
                if (has_n1) acc1_2 += dot(xv2, w1_v);
            }
            if (m_cnt > 3u) {
                const float4 xv3 = float4(*(device const packed_float4*)(x3 + k));
                acc0_3 += dot(xv3, w0_v);
                if (has_n1) acc1_3 += dot(xv3, w1_v);
            }
        }

        const uint k_tail = k_vec_limit + simd_lane;
        if (k_tail < params.k) {
            const float w0_t = float(w_row0[k_tail]);
            const float w1_t = has_n1 ? float(w_row1[k_tail]) : 0.0f;

            acc0_0 += x0[k_tail] * w0_t;
            if (has_n1) acc1_0 += x0[k_tail] * w1_t;
            if (m_cnt > 1u) {
                acc0_1 += x1[k_tail] * w0_t;
                if (has_n1) acc1_1 += x1[k_tail] * w1_t;
            }
            if (m_cnt > 2u) {
                acc0_2 += x2[k_tail] * w0_t;
                if (has_n1) acc1_2 += x2[k_tail] * w1_t;
            }
            if (m_cnt > 3u) {
                acc0_3 += x3[k_tail] * w0_t;
                if (has_n1) acc1_3 += x3[k_tail] * w1_t;
            }
        }
    }

    const size_t n_stride = (size_t)params.n;
    const float s0 = scales[n0];
    const float b0 = (params.has_bias != 0u) ? bias[n0] : 0.0f;

    {
        float t0 = simd_reduce_sum_xor(acc0_0) * s0;
        if (simd_lane == 0u) out[(size_t)n0] = t0 + b0;
        if (m_cnt > 1u) {
            float t1 = simd_reduce_sum_xor(acc0_1) * s0;
            if (simd_lane == 0u) out[n_stride + (size_t)n0] = t1 + b0;
        }
        if (m_cnt > 2u) {
            float t2 = simd_reduce_sum_xor(acc0_2) * s0;
            if (simd_lane == 0u) out[2u * n_stride + (size_t)n0] = t2 + b0;
        }
        if (m_cnt > 3u) {
            float t3 = simd_reduce_sum_xor(acc0_3) * s0;
            if (simd_lane == 0u) out[3u * n_stride + (size_t)n0] = t3 + b0;
        }
    }

    if (has_n1) {
        const float s1 = scales[n1];
        const float b1 = (params.has_bias != 0u) ? bias[n1] : 0.0f;
        float t0 = simd_reduce_sum_xor(acc1_0) * s1;
        if (simd_lane == 0u) out[(size_t)n1] = t0 + b1;
        if (m_cnt > 1u) {
            float t1 = simd_reduce_sum_xor(acc1_1) * s1;
            if (simd_lane == 0u) out[n_stride + (size_t)n1] = t1 + b1;
        }
        if (m_cnt > 2u) {
            float t2 = simd_reduce_sum_xor(acc1_2) * s1;
            if (simd_lane == 0u) out[2u * n_stride + (size_t)n1] = t2 + b1;
        }
        if (m_cnt > 3u) {
            float t3 = simd_reduce_sum_xor(acc1_3) * s1;
            if (simd_lane == 0u) out[3u * n_stride + (size_t)n1] = t3 + b1;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Baseline group-wise INT8 matvec (Apple7..Apple10, M = 1 decode optimized)
//    Y[m, n] = sum_g (scales[n, g] * sum_{k in g} X[m, k] * W_i8[n, k]) + bias[n]
//    4 SIMD-groups (128 threads) per threadgroup; each SIMD-group computes
//    2 output rows sharing X loads. When group_size is a multiple of 4 (32, 64, 128),
//    all 32 lanes stay 100% active on coalesced packed_char4 loads.
// ---------------------------------------------------------------------------

kernel void matvec_i8_group_f32(
    device const float* x [[buffer(0)]],
    device const char* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearI8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m = tg_id.y;
    if (n0 >= params.n || m >= params.m) {
        return;
    }

    const bool has_n1 = (n1 < params.n);
    device const float* x_row = x + (size_t)m * (size_t)params.k;
    device const char* w_row0 = w + (size_t)n0 * (size_t)params.k;
    device const char* w_row1 = has_n1 ? (w + (size_t)n1 * (size_t)params.k) : w_row0;
    device const float* s_row0 = scales + (size_t)n0 * (size_t)params.num_groups;
    device const float* s_row1 = has_n1 ? (scales + (size_t)n1 * (size_t)params.num_groups) : s_row0;

    float total_acc0 = 0.0f;
    float total_acc1 = 0.0f;

    if ((params.group_size & 3u) == 0u) {
        // Fast path: every aligned 4-element chunk lies inside a single quantization group.
        const uint k_vec_limit = params.k & ~3u;
        for (uint k = simd_lane * 4u; k < k_vec_limit; k += 128u) {
            const uint g = k / params.group_size;
            const float4 xv = float4(*(device const packed_float4*)(x_row + k));
            const char4 w0_v = char4(*(device const packed_char4*)(w_row0 + k));
            total_acc0 += dot(xv, float4(w0_v)) * s_row0[g];
            if (has_n1) {
                const char4 w1_v = char4(*(device const packed_char4*)(w_row1 + k));
                total_acc1 += dot(xv, float4(w1_v)) * s_row1[g];
            }
        }
        const uint k_tail = k_vec_limit + simd_lane;
        if (k_tail < params.k) {
            const uint g = k_tail / params.group_size;
            const float xv = x_row[k_tail];
            total_acc0 += xv * float(w_row0[k_tail]) * s_row0[g];
            if (has_n1) {
                total_acc1 += xv * float(w_row1[k_tail]) * s_row1[g];
            }
        }
    } else {
        // General path for arbitrary group sizes not divisible by 4.
        for (uint g = 0u; g < params.num_groups; ++g) {
            const uint k_start = g * params.group_size;
            const uint k_end = min(k_start + params.group_size, params.k);
            float g_acc0 = 0.0f;
            float g_acc1 = 0.0f;
            for (uint k = k_start + simd_lane; k < k_end; k += 32u) {
                const float xv = x_row[k];
                g_acc0 += xv * float(w_row0[k]);
                if (has_n1) {
                    g_acc1 += xv * float(w_row1[k]);
                }
            }
            total_acc0 += g_acc0 * s_row0[g];
            if (has_n1) {
                total_acc1 += g_acc1 * s_row1[g];
            }
        }
    }

    float total0 = simd_sum(total_acc0);
    if (simd_lane == 0u) {
        if (params.has_bias != 0u) {
            total0 += bias[n0];
        }
        out[(size_t)m * (size_t)params.n + (size_t)n0] = total0;
    }

    if (has_n1) {
        float total1 = simd_sum(total_acc1);
        if (simd_lane == 0u) {
            if (params.has_bias != 0u) {
                total1 += bias[n1];
            }
            out[(size_t)m * (size_t)params.n + (size_t)n1] = total1;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Baseline tiled SIMD-group per-row INT8 GEMM (Apple7..Apple10, M > 1)
//    32x32 output tile, K-tile 16, 4 SIMD-groups (128 threads), 2x2 simdgroup_float8x8.
//    Scales applied once in epilogue; handles arbitrary non-divisible M, N, K.
// ---------------------------------------------------------------------------

kernel void matmul_i8_per_row_f32(
    device const float* x [[buffer(0)]],
    device const char* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearI8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tile_a[32 * 16];
    threadgroup float tile_b[16 * 32];
    threadgroup float tile_c[32 * 32];

    const uint block_n = tg_id.x * 32u;
    const uint block_m = tg_id.y * 32u;
    if (block_n >= params.n || block_m >= params.m) {
        return;
    }

    const uint sg_m = simd_id >> 1;
    const uint sg_n = simd_id & 1u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint load_col = tid & 15u;
    const uint load_row_base = tid >> 4;

    for (uint k_base = 0u; k_base < params.k; k_base += 16u) {
        const uint gk = k_base + load_col;
        const bool k_in_bounds = (gk < params.k);

        for (uint i = 0u; i < 4u; ++i) {
            const uint r = load_row_base + i * 8u;
            const uint gm = block_m + r;
            tile_a[r * 16u + load_col] =
                (gm < params.m && k_in_bounds) ? x[(size_t)gm * (size_t)params.k + (size_t)gk] : 0.0f;
        }

        for (uint i = 0u; i < 4u; ++i) {
            const uint c = load_row_base + i * 8u;
            const uint gn = block_n + c;
            tile_b[load_col * 32u + c] =
                (gn < params.n && k_in_bounds) ? float(w[(size_t)gn * (size_t)params.k + (size_t)gk]) : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, tile_a + (sg_m * 16u + 0u) * 16u + kk, 16);
            simdgroup_load(a1, tile_a + (sg_m * 16u + 8u) * 16u + kk, 16);
            simdgroup_load(b0, tile_b + kk * 32u + (sg_n * 16u + 0u), 32);
            simdgroup_load(b1, tile_b + kk * 32u + (sg_n * 16u + 8u), 32);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, tile_c + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 0u), 32);
    simdgroup_store(acc01, tile_c + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 8u), 32);
    simdgroup_store(acc10, tile_c + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 0u), 32);
    simdgroup_store(acc11, tile_c + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 8u), 32);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_col = tid & 31u;
    const uint out_row_base = tid >> 5;
    const uint gn = block_n + out_col;
    if (gn < params.n) {
        const float s_val = scales[gn];
        const float b_val = (params.has_bias != 0u) ? bias[gn] : 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = out_row_base + i * 4u;
            const uint gm = block_m + r;
            if (gm < params.m) {
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = tile_c[r * 32u + out_col] * s_val + b_val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Baseline tiled SIMD-group group-wise INT8 GEMM (Apple7..Apple10, M > 1)
//    Dequantizes W_i8[n, k] * scales[n, k / group_size] on load into threadgroup tile.
// ---------------------------------------------------------------------------

kernel void matmul_i8_group_f32(
    device const float* x [[buffer(0)]],
    device const char* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearI8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tile_a[32 * 16];
    threadgroup float tile_b[16 * 32];
    threadgroup float tile_c[32 * 32];

    const uint block_n = tg_id.x * 32u;
    const uint block_m = tg_id.y * 32u;
    if (block_n >= params.n || block_m >= params.m) {
        return;
    }

    const uint sg_m = simd_id >> 1;
    const uint sg_n = simd_id & 1u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint load_col = tid & 15u;
    const uint load_row_base = tid >> 4;

    for (uint k_base = 0u; k_base < params.k; k_base += 16u) {
        const uint gk = k_base + load_col;
        const bool k_in_bounds = (gk < params.k);
        const uint g_idx = k_in_bounds ? (gk / params.group_size) : 0u;

        for (uint i = 0u; i < 4u; ++i) {
            const uint r = load_row_base + i * 8u;
            const uint gm = block_m + r;
            tile_a[r * 16u + load_col] =
                (gm < params.m && k_in_bounds) ? x[(size_t)gm * (size_t)params.k + (size_t)gk] : 0.0f;
        }

        for (uint i = 0u; i < 4u; ++i) {
            const uint c = load_row_base + i * 8u;
            const uint gn = block_n + c;
            if (gn < params.n && k_in_bounds) {
                const float w_q = float(w[(size_t)gn * (size_t)params.k + (size_t)gk]);
                const float s = scales[(size_t)gn * (size_t)params.num_groups + (size_t)g_idx];
                tile_b[load_col * 32u + c] = w_q * s;
            } else {
                tile_b[load_col * 32u + c] = 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, tile_a + (sg_m * 16u + 0u) * 16u + kk, 16);
            simdgroup_load(a1, tile_a + (sg_m * 16u + 8u) * 16u + kk, 16);
            simdgroup_load(b0, tile_b + kk * 32u + (sg_n * 16u + 0u), 32);
            simdgroup_load(b1, tile_b + kk * 32u + (sg_n * 16u + 8u), 32);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, tile_c + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 0u), 32);
    simdgroup_store(acc01, tile_c + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 8u), 32);
    simdgroup_store(acc10, tile_c + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 0u), 32);
    simdgroup_store(acc11, tile_c + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 8u), 32);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_col = tid & 31u;
    const uint out_row_base = tid >> 5;
    const uint gn = block_n + out_col;
    if (gn < params.n) {
        const float b_val = (params.has_bias != 0u) ? bias[gn] : 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = out_row_base + i * 4u;
            const uint gm = block_m + r;
            if (gm < params.m) {
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = tile_c[r * 32u + out_col] + b_val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Apple M5+ NAX (MTLGPUFamilyApple10 + Metal 4 MetalPerformancePrimitives)
//    Native hardware matrix-unit INT8 GEMM via `mpp::tensor_ops::matmul2d`:
//      - Left operand:  `float` (`X[M, K]`, extent(0)=K, extent(1)=M)
//      - Right operand: `int8_t` (`W[N, K]`, transpose_right=true, extent(0)=K, extent(1)=N)
//      - Accumulator:   `float` cooperative tensor in registers (zero dequant scratch,
//                       zero FP16 activation truncation!), fused in-register scale + bias.
//    Tile: 64x64 output across 4 SIMD-groups (128 threads); static slice interior fast path.
// ---------------------------------------------------------------------------

#if REFRACT_HAS_MPP_NAX

// Pure-ALU 2D L2 cache tile swizzling (4- or 8-tile-row strip bijection).
// STRIP_H = 4 keeps 256 rows of X_i8 (1.7 MB @ K=6656, 5.1 MB @ K=19968) L2-resident on Apple M5 Max
// while reusing each 128-row weight tile across 4 adjacent M-tiles (+26% on K=19968 @ M=4096, +1.3% @ M=2048).
template <uint STRIP_H>
static inline uint2 swizzle_tile_m_strip(uint2 tg_id, uint tiles_x, uint tiles_y) {
    const uint idx = tg_id.y * tiles_x + tg_id.x;
    const uint strip_tiles = tiles_x * STRIP_H;
    const uint strip_id = idx / strip_tiles;
    const uint tile_y0 = strip_id * STRIP_H;
    const uint actual_h = min(STRIP_H, tiles_y - tile_y0);
    const uint in_strip = idx - strip_id * strip_tiles;
    return uint2(in_strip / actual_h, tile_y0 + (in_strip % actual_h));
}

static inline uint2 swizzle_tile_8x8(uint2 tg_id, uint tiles_x, uint tiles_y) {
    return swizzle_tile_m_strip<8u>(tg_id, tiles_x, tiles_y);
}

static inline uint2 swizzle_tile_prefill(uint2 tg_id, uint tiles_x, uint tiles_y, uint n_rows, uint m_rows) {
    return (n_rows > m_rows && tiles_y >= 8u)
        ? swizzle_tile_m_strip<4u>(tg_id, tiles_x, tiles_y)
        : swizzle_tile_m_strip<8u>(tg_id, tiles_x, tiles_y);
}

kernel void matmul_i8_nax_f32(
    device const float* x [[buffer(0)]],
    device const int8_t* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearI8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 64;

    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) {
        return;
    }

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M,
        TILE_N,
        static_cast<int>(dynamic_extent),
        false, // transpose_left
        true,  // transpose_right: W is row-major [N, K]
        false, // relaxed_precision
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device float*>(x), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w), dextents<int32_t, 2>(K, N));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        out, dextents<int32_t, 2>(N, M));

    if (block_m + TILE_M <= M && block_n + TILE_N <= N) {
        auto sA = tA.template slice<dynamic_extent, TILE_M>(0, block_m);
        auto sB = tB.template slice<dynamic_extent, TILE_N>(0, block_n);
        auto sC = tC.template slice<TILE_N, TILE_M>(block_n, block_m);

        auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
        op.run(sA, sB, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn = static_cast<uint>(block_n + idx[0]);
                float val = cT[i] * scales[gn];
                if ((params.has_bias & 1u) != 0u) {
                    val += bias[gn];
                }
                cT[i] = val;
            }
        }
        cT.store(sC);
    } else {
        auto mA = tA.slice(0, block_m);
        auto mB = tB.slice(0, block_n);
        auto mC = tC.slice(block_n, block_m);

        auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        op.run(mA, mB, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn = static_cast<uint>(block_n + idx[0]);
                const uint gm = static_cast<uint>(block_m + idx[1]);
                if (gn < params.n && gm < params.m) {
                    float val = cT[i] * scales[gn];
                    if ((params.has_bias & 1u) != 0u) {
                        val += bias[gn];
                    }
                    cT[i] = val;
                }
            }
        }
        cT.store(mC);
    }
}

// ---------------------------------------------------------------------------
// 6. Apple M5+ NAX W8A16 variant (`half` activations x `int8_t` weights -> `float`)
//    Converts each [64, K] activation tile to `half` via threadgroup staging or direct
//    pre-converted `half` input to benchmark M5 Max NAX W8A16 vs W8A32 throughput!
// ---------------------------------------------------------------------------

kernel void cast_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        const float v = src[gid];
        // A finite Hadamard rotation can exceed the half range.
        dst[gid] = half((as_type<uint>(v) & 0x7fffffffu) < 0x7f800000u
                        ? clamp(v, -65504.0f, 65504.0f) : v);
    }
}

template <int TILE_M, int TILE_N>
static inline void matmul_i8_nax_f16_impl(
    device const half* x,
    device const int8_t* w,
    device const float* scales,
    device const float* bias,
    device float* out,
    constant LinearI8Params& params,
    uint2 tg_id
) {
    const uint tiles_x = (params.n + static_cast<uint>(TILE_N) - 1u) / static_cast<uint>(TILE_N);
    const uint tiles_y = (params.m + static_cast<uint>(TILE_M) - 1u) / static_cast<uint>(TILE_M);
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) {
        return;
    }
    const uint2 tile = swizzle_tile_8x8(tg_id, tiles_x, tiles_y);

    const int block_n = static_cast<int>(tile.x) * TILE_N;
    const int block_m = static_cast<int>(tile.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) {
        return;
    }

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M,
        TILE_N,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    const bool has_bias_flag = (params.has_bias & 1u) != 0u;
    const bool x_padded_flag = (params.has_bias & 2u) != 0u;
    const int M_eff = x_padded_flag ? ((M + TILE_M - 1) & ~(TILE_M - 1)) : M;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(K, M_eff));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w), dextents<int32_t, 2>(K, N));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        out, dextents<int32_t, 2>(N, M));

    if (block_m + TILE_M <= M && block_n + TILE_N <= N) {
        auto sA = tA.template slice<dynamic_extent, TILE_M>(0, block_m);
        auto sB = tB.template slice<dynamic_extent, TILE_N>(0, block_n);
        auto sC = tC.template slice<TILE_N, TILE_M>(block_n, block_m);

        auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
        op.run(sA, sB, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn = static_cast<uint>(block_n + idx[0]);
                float val = cT[i] * scales[gn];
                if (has_bias_flag) {
                    val += bias[gn];
                }
                cT[i] = val;
            }
        }
        cT.store(sC);
    } else if (block_m + TILE_M <= M_eff && block_n + TILE_N <= N) {
        auto sA = tA.template slice<dynamic_extent, TILE_M>(0, block_m);
        auto sB = tB.template slice<dynamic_extent, TILE_N>(0, block_n);

        auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
        op.run(sA, sB, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn = static_cast<uint>(block_n + idx[0]);
                const uint gm = static_cast<uint>(block_m + idx[1]);
                if (gm < params.m) {
                    float val = cT[i] * scales[gn];
                    if (has_bias_flag) {
                        val += bias[gn];
                    }
                    out[(size_t)gm * (size_t)params.n + (size_t)gn] = val;
                }
            }
        }
    } else {
        auto tA_b = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(x), dextents<int32_t, 2>(K, M));
        auto mA = tA_b.slice(0, block_m);
        auto mB = tB.slice(0, block_n);
        auto mC = tC.slice(block_n, block_m);

        auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        op.run(mA, mB, cT);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn = static_cast<uint>(block_n + idx[0]);
                const uint gm = static_cast<uint>(block_m + idx[1]);
                if (gn < params.n && gm < params.m) {
                    float val = cT[i] * scales[gn];
                    if (has_bias_flag) {
                        val += bias[gn];
                    }
                    cT[i] = val;
                }
            }
        }
        cT.store(mC);
    }
}

// Prefill / Large-M W8A16 NAX GEMM: 64x128 tile (execution_simdgroups<4>) + 8x8 L2 swizzle.
kernel void matmul_i8_nax_f16_f32(
    device const half* x [[buffer(0)]],
    device const int8_t* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearI8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    matmul_i8_nax_f16_impl<64, 128>(x, w, scales, bias, out, params, tg_id);
}

// Narrow / Small-M (M <= 16) W8A16 NAX GEMM:
//   For K >= 512, 4 SIMD-groups run independent per-SIMD-group `execution_simdgroup`
//   matmul2d(16, 64, 32) split-K across the 4 SIMD-groups with deterministic threadgroup reduction.
//   For small K (< 512), uses direct cooperative `16x64` to avoid idle SIMD-groups and TG sync overhead.
kernel void matmul_i8_nax_f16_m16_f32(
    device const half* x [[buffer(0)]],
    device const int8_t* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearI8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (params.k < 512u) {
        matmul_i8_nax_f16_impl<16, 64>(x, w, scales, bias, out, params, tg_id);
        return;
    }

    constexpr int TILE_M = 16;
    constexpr int TILE_N = 64;
    constexpr int TILE_K = 64;
    constexpr uint TILE_ELEMS = 16u * 64u;

    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) {
        return;
    }

    const bool has_bias_flag = (params.has_bias & 1u) != 0u;
    const bool x_padded_flag = (params.has_bias & 2u) != 0u;
    const int M_eff = x_padded_flag ? ((M + 15) & ~15) : M;

    threadgroup float tg_partials[4u * TILE_ELEMS];

    constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M,
        TILE_N,
        TILE_K,
        false,
        true,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc_acc, execution_simdgroup> op_sg;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(K, M_eff));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w), dextents<int32_t, 2>(K, N));
    auto tTG = tensor<threadgroup float, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
        tg_partials + simd_id * TILE_ELEMS, extents<int32_t, TILE_N, TILE_M>());

    const int k_start = static_cast<int>(simd_id) * TILE_K;
    if (block_m + TILE_M <= M_eff && block_n + TILE_N <= N && K >= TILE_K) {
        auto sA0 = tA.template slice<TILE_K, TILE_M>(0, block_m);
        auto sB0 = tB.template slice<TILE_K, TILE_N>(0, block_n);
        auto cT = op_sg.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
            }
        }
        int k = k_start;
        for (; k + TILE_K <= K; k += TILE_K * 4) {
            auto sA = tA.template slice<TILE_K, TILE_M>(k, block_m);
            auto sB = tB.template slice<TILE_K, TILE_N>(k, block_n);
            op_sg.run(sA, sB, cT);
        }
        if (k < K) {
            auto mA = tA.template slice<dynamic_extent, TILE_M>(k, block_m);
            auto mB = tB.template slice<dynamic_extent, TILE_N>(k, block_n);
            op_sg.run(mA, mB, cT);
        }
        cT.store(tTG);
    } else if (block_n + TILE_N <= N && K >= TILE_K) {
        auto mA0 = tA.slice(0, block_m);
        auto sB0 = tB.template slice<TILE_K, TILE_N>(0, block_n);
        auto cT = op_sg.template get_destination_cooperative_tensor<decltype(mA0), decltype(sB0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
            }
        }
        int k = k_start;
        for (; k + TILE_K <= K; k += TILE_K * 4) {
            auto mA = tA.slice(k, block_m);
            auto sB = tB.template slice<TILE_K, TILE_N>(k, block_n);
            op_sg.run(mA, sB, cT);
        }
        if (k < K) {
            auto mA = tA.slice(k, block_m);
            auto mB = tB.template slice<dynamic_extent, TILE_N>(k, block_n);
            op_sg.run(mA, mB, cT);
        }
        cT.store(tTG);
    } else {
        auto mA0 = tA.slice(0, block_m);
        auto mB0 = tB.slice(0, block_n);
        auto cT = op_sg.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
            }
        }
        for (int k = k_start; k < K; k += TILE_K * 4) {
            auto mA = tA.slice(k, block_m);
            auto mB = tB.slice(k, block_n);
            op_sg.run(mA, mB, cT);
        }
        cT.store(tTG);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Deterministic fixed-order reduction across the 4 SIMD-groups (128 threads -> 8 outputs/thread).
    const uint col = tid & 63u;
    const uint row_half = tid >> 6; // 0 or 1
    const uint gn = static_cast<uint>(block_n) + col;
    if (gn < params.n) {
        const float s = scales[gn];
        const float b = has_bias_flag ? bias[gn] : 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = row_half * 8u + i;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const uint off = r * 64u + col;
                const float total =
                    (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                    (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = total * s + b;
            }
        }
    }
}

kernel void matmul_i8_nax_f16_m32_f32(
    device const half* x [[buffer(0)]],
    device const int8_t* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearI8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    matmul_i8_nax_f16_impl<32, 64>(x, w, scales, bias, out, params, tg_id);
}

// ---------------------------------------------------------------------------
// 7. HINT8 (`I8-H256-B256F`) Rotation, Fused Producer Quantizers, & Pre-Rotated
//    / Stacked / Inline Decode GEMVs (Apple7..Apple10)
// ---------------------------------------------------------------------------

// In-register normalized 256-point radix-2 Walsh-Hadamard transform (H_256 / 16):
// 1 SIMD-group (32 lanes x 8 floats/lane), 3 local butterfly stages + 5 simd_shuffle_xor
// stages, zero threadgroup memory and zero threadgroup barriers.
static inline void fwht256_in_register(thread float (&v)[8], uint simd_lane) {
    // Stage 0 (stride 1, local registers)
    {
        float t0 = v[0] + v[1], t1 = v[0] - v[1]; v[0] = t0; v[1] = t1;
        float t2 = v[2] + v[3], t3 = v[2] - v[3]; v[2] = t2; v[3] = t3;
        float t4 = v[4] + v[5], t5 = v[4] - v[5]; v[4] = t4; v[5] = t5;
        float t6 = v[6] + v[7], t7 = v[6] - v[7]; v[6] = t6; v[7] = t7;
    }
    // Stage 1 (stride 2, local registers)
    {
        float t0 = v[0] + v[2], t2 = v[0] - v[2]; v[0] = t0; v[2] = t2;
        float t1 = v[1] + v[3], t3 = v[1] - v[3]; v[1] = t1; v[3] = t3;
        float t4 = v[4] + v[6], t6 = v[4] - v[6]; v[4] = t4; v[6] = t6;
        float t5 = v[5] + v[7], t7 = v[5] - v[7]; v[5] = t5; v[7] = t7;
    }
    // Stage 2 (stride 4, local registers)
    {
        float t0 = v[0] + v[4], t4 = v[0] - v[4]; v[0] = t0; v[4] = t4;
        float t1 = v[1] + v[5], t5 = v[1] - v[5]; v[1] = t1; v[5] = t5;
        float t2 = v[2] + v[6], t6 = v[2] - v[6]; v[2] = t2; v[6] = t6;
        float t3 = v[3] + v[7], t7 = v[3] - v[7]; v[3] = t3; v[7] = t7;
    }

    // Stages 3..7 (strides 8, 16, 32, 64, 128 via simd_shuffle_xor across 32 lanes)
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

// Numerically hardened symmetric [-127, 127] block-256 quantization store:
// uses `precise::divide` + `1e-20f` scale floor so zero or subnormal blocks never emit NaN/Inf.
static inline void quantize_store_i8_b256(
    thread const float (&v)[8],
    device int8_t* dst_ptr,
    device float* out_scales,
    uint g,
    uint row,
    uint rows_total,
    uint simd_lane
) {
    float local_max = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        local_max = max(local_max, fabs(v[i]));
    }
    const float block_max = simd_max(local_max);
    const float scale = (block_max > 0.0f && isfinite(block_max)) ? precise::divide(block_max, 127.0f) : 0.0f;
    const float inv_scale = refract_safe_inv_scale_i8(block_max);

    const char4 q0 = char4(
        static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f))
    );
    const char4 q1 = char4(
        static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
        static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f))
    );

    *(device packed_char4*)(dst_ptr) = packed_char4(q0);
    *(device packed_char4*)(dst_ptr + 4u) = packed_char4(q1);

    if (simd_lane == 0u) {
        out_scales[(size_t)g * (size_t)rows_total + (size_t)row] = scale;
    }
}

// In-register 256-point signed FWHT rotation (FP32 -> FP32) for HINT8 M=1 decode.
// Rotates a shared activation vector ONCE and reuses it across Q/K/V, gate/up, and GDN in_proj_*.
kernel void rotate_hint8_b256_f32(
    device const float* x [[buffer(0)]],
    device float* out_rot [[buffer(1)]],
    constant LinearW8A8Params& params [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint g = tg_id.x;
    const uint row = tg_id.y * simd_groups + simd_id;
    if (g >= params.num_blocks || row >= params.m) {
        return;
    }

    const uint col_base = g * 256u + simd_lane * 8u;
    const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
    const float4 a4 = float4(*(device const packed_float4*)(x + off));
    const float4 b4 = float4(*(device const packed_float4*)(x + off + 4u));

    float v[8] = {
        a4.x * hadamard_sign_f32(col_base + 0u, params.seed),
        a4.y * hadamard_sign_f32(col_base + 1u, params.seed),
        a4.z * hadamard_sign_f32(col_base + 2u, params.seed),
        a4.w * hadamard_sign_f32(col_base + 3u, params.seed),
        b4.x * hadamard_sign_f32(col_base + 4u, params.seed),
        b4.y * hadamard_sign_f32(col_base + 5u, params.seed),
        b4.z * hadamard_sign_f32(col_base + 6u, params.seed),
        b4.w * hadamard_sign_f32(col_base + 7u, params.seed),
    };

    fwht256_in_register(v, simd_lane);

    *(device packed_float4*)(out_rot + off) = packed_float4(v[0], v[1], v[2], v[3]);
    *(device packed_float4*)(out_rot + off + 4u) = packed_float4(v[4], v[5], v[6], v[7]);
}

// Fused RMSNorm + signed 256-pt FWHT rotation (FP32 -> FP32) for single-dispatch M=1 HINT8 decode.
kernel void rmsnorm_rotate_hint8_b256_f32(
    device const float* x [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device float* out_rot [[buffer(2)]],
    constant RmsNormFwhtParams& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint row = tg_id;
    if (row >= params.m) {
        return;
    }

    threadgroup float sg_partials[32];
    device const float* x_row = x + (size_t)row * (size_t)params.k;
    device float* out_row = out_rot + (size_t)row * (size_t)params.k;

    float sum_sq = 0.0f;
    const uint k_vec4 = params.k >> 2;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
    for (uint i = tid; i < k_vec4; i += tg_size) {
        const float4 xv = x4[i];
        sum_sq += dot(xv, xv);
    }
    const float sg_sum = simd_sum(sum_sq);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        const float total_sq = simd_sum(lane_val);
        if (simd_lane == 0u) {
            const float mean_sq = precise::divide(total_sq, float(params.k));
            sg_partials[0] = precise::divide(1.0f, sqrt(mean_sq + params.eps));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_partials[0];
    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const float4 xa = float4(*(device const packed_float4*)(x_row + col_base));
        const float4 xb = float4(*(device const packed_float4*)(x_row + col_base + 4u));
        const float4 wa = float4(*(device const packed_float4*)(norm_w + col_base));
        const float4 wb = float4(*(device const packed_float4*)(norm_w + col_base + 4u));
        const float4 na = xa * inv_rms * wa;
        const float4 nb = xb * inv_rms * wb;

        float v[8] = {
            na.x * hadamard_sign_f32(col_base + 0u, params.seed),
            na.y * hadamard_sign_f32(col_base + 1u, params.seed),
            na.z * hadamard_sign_f32(col_base + 2u, params.seed),
            na.w * hadamard_sign_f32(col_base + 3u, params.seed),
            nb.x * hadamard_sign_f32(col_base + 4u, params.seed),
            nb.y * hadamard_sign_f32(col_base + 5u, params.seed),
            nb.z * hadamard_sign_f32(col_base + 6u, params.seed),
            nb.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
        fwht256_in_register(v, simd_lane);
        *(device packed_float4*)(out_row + col_base) = packed_float4(v[0], v[1], v[2], v[3]);
        *(device packed_float4*)(out_row + col_base + 4u) = packed_float4(v[4], v[5], v[6], v[7]);
    }
}

// Fused Residual-Add + RMSNorm + signed 256-pt FWHT rotation (FP32 -> FP32) for M=1 decode.
kernel void residual_add_rmsnorm_rotate_hint8_b256_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device float* residual_out [[buffer(3)]],
    device float* out_rot [[buffer(4)]],
    constant RmsNormFwhtParams& params [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint row = tg_id;
    if (row >= params.m) {
        return;
    }

    threadgroup float sg_partials[32];
    const size_t row_off = (size_t)row * (size_t)params.k;
    device const float* a_row = a + row_off;
    device const float* b_row = b + row_off;
    device float* res_row = residual_out + row_off;
    device float* out_row = out_rot + row_off;

    float sum_sq = 0.0f;
    const uint k_vec4 = params.k >> 2;
    device const float4* a4 = reinterpret_cast<device const float4*>(a_row);
    device const float4* b4 = reinterpret_cast<device const float4*>(b_row);
    device float4* r4 = reinterpret_cast<device float4*>(res_row);
    for (uint i = tid; i < k_vec4; i += tg_size) {
        const float4 hv = a4[i] + b4[i];
        r4[i] = hv;
        sum_sq += dot(hv, hv);
    }
    const float sg_sum = simd_sum(sum_sq);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        const float total_sq = simd_sum(lane_val);
        if (simd_lane == 0u) {
            const float mean_sq = precise::divide(total_sq, float(params.k));
            sg_partials[0] = precise::divide(1.0f, sqrt(mean_sq + params.eps));
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const float inv_rms = sg_partials[0];
    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const float4 xa = float4(*(device const packed_float4*)(res_row + col_base));
        const float4 xb = float4(*(device const packed_float4*)(res_row + col_base + 4u));
        const float4 wa = float4(*(device const packed_float4*)(norm_w + col_base));
        const float4 wb = float4(*(device const packed_float4*)(norm_w + col_base + 4u));
        const float4 na = xa * inv_rms * wa;
        const float4 nb = xb * inv_rms * wb;

        float v[8] = {
            na.x * hadamard_sign_f32(col_base + 0u, params.seed),
            na.y * hadamard_sign_f32(col_base + 1u, params.seed),
            na.z * hadamard_sign_f32(col_base + 2u, params.seed),
            na.w * hadamard_sign_f32(col_base + 3u, params.seed),
            nb.x * hadamard_sign_f32(col_base + 4u, params.seed),
            nb.y * hadamard_sign_f32(col_base + 5u, params.seed),
            nb.z * hadamard_sign_f32(col_base + 6u, params.seed),
            nb.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
        fwht256_in_register(v, simd_lane);
        *(device packed_float4*)(out_row + col_base) = packed_float4(v[0], v[1], v[2], v[3]);
        *(device packed_float4*)(out_row + col_base + 4u) = packed_float4(v[4], v[5], v[6], v[7]);
    }
}

// ---------------------------------------------------------------------------
// 7b. Dual-FP16 (hi + lo) Activation-Split Prep Kernels (M = 1..8)
//     Splits each FP32 value into two IEEE-754 half values (~22-bit mantissa):
//       x_hi = half(clamp(x, -65504, 65504))
//       x_lo = half((x_clamped - float(x_hi)) * 2048.0f)
//     Scaling the residual by 2^11 = 2048 keeps x_lo in the exact same normal
//     FP16 exponent range as x_hi across [2^-14, 65504], avoiding FP16 subnormal
//     precision loss and FTZ truncation with zero overflow risk.
//     Layout: out_dual [2*M, K] (recommended allocation [16, K] for static NAX
//     slices), with x_hi in rows 0..M-1 and x_lo in rows M..2*M-1.
// ---------------------------------------------------------------------------

static constant constexpr float DUAL_FP16_LO_SCALE = 2048.0f;
static constant constexpr float DUAL_FP16_LO_INV_SCALE = 0.00048828125f; // 2^-11 exact

static inline void split_dualfp16_f4(float4 v, thread half4& out_hi, thread half4& out_lo) {
    const float4 vc = clamp(v, -65504.0f, 65504.0f);
    const half4 hi = half4(vc);
    const float4 rem = vc - float4(hi);
    out_hi = hi;
    out_lo = half4(rem * DUAL_FP16_LO_SCALE);
}

static inline void store_dualfp16_v8(
    thread const float (&v)[8],
    device half* out_dual,
    uint row,
    uint m,
    uint k,
    uint col_base
) {
    half4 hi0, lo0, hi1, lo1;
    split_dualfp16_f4(float4(v[0], v[1], v[2], v[3]), hi0, lo0);
    split_dualfp16_f4(float4(v[4], v[5], v[6], v[7]), hi1, lo1);
    const size_t hi_off = (size_t)row * (size_t)k + (size_t)col_base;
    const size_t lo_off = (size_t)(m + row) * (size_t)k + (size_t)col_base;
    *(device packed_half4*)(out_dual + hi_off) = packed_half4(hi0);
    *(device packed_half4*)(out_dual + hi_off + 4u) = packed_half4(hi1);
    *(device packed_half4*)(out_dual + lo_off) = packed_half4(lo0);
    *(device packed_half4*)(out_dual + lo_off + 4u) = packed_half4(lo1);
}

// Pack FP32 activations [M, K] (pre-rotated or plain) into Dual-FP16 [2*M, K] (M = 1..8).
kernel void pack_dualfp16_f32(
    device const float* x [[buffer(0)]],
    device half* out_dual [[buffer(1)]],
    constant LinearW8A8Params& params [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint row = gid.y;
    if (row >= params.m || params.m > 8u) {
        return;
    }
    const uint col = gid.x * 4u;
    if (col >= params.k) {
        return;
    }
    const size_t src_off = (size_t)row * (size_t)params.k + (size_t)col;
    const size_t lo_off = (size_t)(params.m + row) * (size_t)params.k + (size_t)col;
    if (col + 4u <= params.k) {
        const float4 xv = float4(*(device const packed_float4*)(x + src_off));
        half4 hi, lo;
        split_dualfp16_f4(xv, hi, lo);
        *(device packed_half4*)(out_dual + src_off) = packed_half4(hi);
        *(device packed_half4*)(out_dual + lo_off) = packed_half4(lo);
    } else {
        for (uint j = 0u; col + j < params.k; ++j) {
            const float vc = clamp(x[src_off + j], -65504.0f, 65504.0f);
            const half hi = half(vc);
            const half lo = half((vc - float(hi)) * DUAL_FP16_LO_SCALE);
            out_dual[src_off + j] = hi;
            out_dual[lo_off + j] = lo;
        }
    }
}

// Fused signed 256-pt FWHT rotation + Dual-FP16 packing (FP32 -> [2*M, K] half) in ONE dispatch.
kernel void rotate_hint8_dualfp16_f32(
    device const float* x [[buffer(0)]],
    device half* out_dual [[buffer(1)]],
    constant LinearW8A8Params& params [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint g = tg_id.x;
    const uint row = tg_id.y * simd_groups + simd_id;
    if (g >= params.num_blocks || row >= params.m || params.m > 8u) {
        return;
    }

    const uint col_base = g * 256u + simd_lane * 8u;
    const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
    const float4 a4 = float4(*(device const packed_float4*)(x + off));
    const float4 b4 = float4(*(device const packed_float4*)(x + off + 4u));

    float v[8] = {
        a4.x * hadamard_sign_f32(col_base + 0u, params.seed),
        a4.y * hadamard_sign_f32(col_base + 1u, params.seed),
        a4.z * hadamard_sign_f32(col_base + 2u, params.seed),
        a4.w * hadamard_sign_f32(col_base + 3u, params.seed),
        b4.x * hadamard_sign_f32(col_base + 4u, params.seed),
        b4.y * hadamard_sign_f32(col_base + 5u, params.seed),
        b4.z * hadamard_sign_f32(col_base + 6u, params.seed),
        b4.w * hadamard_sign_f32(col_base + 7u, params.seed),
    };

    fwht256_in_register(v, simd_lane);
    store_dualfp16_v8(v, out_dual, row, params.m, params.k, col_base);
}

// Fused RMSNorm + signed 256-pt FWHT + Dual-FP16 packing (FP32 -> [2*M, K] half) in ONE dispatch.
kernel void rmsnorm_rotate_hint8_dualfp16_f32(
    device const float* x [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device half* out_dual [[buffer(2)]],
    constant RmsNormFwhtParams& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint row = tg_id;
    if (row >= params.m || params.m > 8u) {
        return;
    }

    threadgroup float sg_partials[32];
    device const float* x_row = x + (size_t)row * (size_t)params.k;

    float sum_sq = 0.0f;
    const uint k_vec4 = params.k >> 2;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
    for (uint i = tid; i < k_vec4; i += tg_size) {
        const float4 xv = x4[i];
        sum_sq += dot(xv, xv);
    }
    const float sg_sum = simd_sum(sum_sq);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        const float total_sq = simd_sum(lane_val);
        if (simd_lane == 0u) {
            const float mean_sq = precise::divide(total_sq, float(params.k));
            sg_partials[0] = precise::divide(1.0f, sqrt(mean_sq + params.eps));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_partials[0];
    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const float4 xa = float4(*(device const packed_float4*)(x_row + col_base));
        const float4 xb = float4(*(device const packed_float4*)(x_row + col_base + 4u));
        const float4 wa = float4(*(device const packed_float4*)(norm_w + col_base));
        const float4 wb = float4(*(device const packed_float4*)(norm_w + col_base + 4u));
        const float4 na = xa * inv_rms * wa;
        const float4 nb = xb * inv_rms * wb;

        float v[8] = {
            na.x * hadamard_sign_f32(col_base + 0u, params.seed),
            na.y * hadamard_sign_f32(col_base + 1u, params.seed),
            na.z * hadamard_sign_f32(col_base + 2u, params.seed),
            na.w * hadamard_sign_f32(col_base + 3u, params.seed),
            nb.x * hadamard_sign_f32(col_base + 4u, params.seed),
            nb.y * hadamard_sign_f32(col_base + 5u, params.seed),
            nb.z * hadamard_sign_f32(col_base + 6u, params.seed),
            nb.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
        fwht256_in_register(v, simd_lane);
        store_dualfp16_v8(v, out_dual, row, params.m, params.k, col_base);
    }
}

// Fused Residual-Add + RMSNorm + signed 256-pt FWHT + Dual-FP16 packing in ONE dispatch.
kernel void residual_add_rmsnorm_rotate_hint8_dualfp16_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device float* residual_out [[buffer(3)]],
    device half* out_dual [[buffer(4)]],
    constant RmsNormFwhtParams& params [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint row = tg_id;
    if (row >= params.m || params.m > 8u) {
        return;
    }

    threadgroup float sg_partials[32];
    const size_t row_off = (size_t)row * (size_t)params.k;
    device const float* a_row = a + row_off;
    device const float* b_row = b + row_off;
    device float* res_row = residual_out + row_off;

    float sum_sq = 0.0f;
    const uint k_vec4 = params.k >> 2;
    device const float4* a4 = reinterpret_cast<device const float4*>(a_row);
    device const float4* b4 = reinterpret_cast<device const float4*>(b_row);
    device float4* r4 = reinterpret_cast<device float4*>(res_row);
    for (uint i = tid; i < k_vec4; i += tg_size) {
        const float4 hv = a4[i] + b4[i];
        r4[i] = hv;
        sum_sq += dot(hv, hv);
    }
    const float sg_sum = simd_sum(sum_sq);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        const float total_sq = simd_sum(lane_val);
        if (simd_lane == 0u) {
            const float mean_sq = precise::divide(total_sq, float(params.k));
            sg_partials[0] = precise::divide(1.0f, sqrt(mean_sq + params.eps));
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const float inv_rms = sg_partials[0];
    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const float4 xa = float4(*(device const packed_float4*)(res_row + col_base));
        const float4 xb = float4(*(device const packed_float4*)(res_row + col_base + 4u));
        const float4 wa = float4(*(device const packed_float4*)(norm_w + col_base));
        const float4 wb = float4(*(device const packed_float4*)(norm_w + col_base + 4u));
        const float4 na = xa * inv_rms * wa;
        const float4 nb = xb * inv_rms * wb;

        float v[8] = {
            na.x * hadamard_sign_f32(col_base + 0u, params.seed),
            na.y * hadamard_sign_f32(col_base + 1u, params.seed),
            na.z * hadamard_sign_f32(col_base + 2u, params.seed),
            na.w * hadamard_sign_f32(col_base + 3u, params.seed),
            nb.x * hadamard_sign_f32(col_base + 4u, params.seed),
            nb.y * hadamard_sign_f32(col_base + 5u, params.seed),
            nb.z * hadamard_sign_f32(col_base + 6u, params.seed),
            nb.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
        fwht256_in_register(v, simd_lane);
        store_dualfp16_v8(v, out_dual, row, params.m, params.k, col_base);
    }
}

// Fused SiLU(gate) * up + signed 256-pt FWHT + Dual-FP16 packing in ONE dispatch.
kernel void silu_mul_rotate_hint8_dualfp16_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device half* out_dual [[buffer(2)]],
    constant LinearW8A8Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint g = tg_id.x;
    const uint row = tg_id.y * simd_groups + simd_id;
    const bool single = params.has_bias != 0u;
    if (g >= params.num_blocks || row >= params.m || params.m > (single ? 16u : 8u)) {
        return;
    }

    const uint col_base = g * 256u + simd_lane * 8u;
    const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
    const float4 g0 = *reinterpret_cast<device const float4*>(gate + off);
    const float4 g1 = *reinterpret_cast<device const float4*>(gate + off + 4u);
    const float4 u0 = *reinterpret_cast<device const float4*>(up + off);
    const float4 u1 = *reinterpret_cast<device const float4*>(up + off + 4u);

    const float4 s0 = (g0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F))) * u0;
    const float4 s1 = (g1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F))) * u1;

    float v[8] = {
        s0.x * hadamard_sign_f32(col_base + 0u, params.seed),
        s0.y * hadamard_sign_f32(col_base + 1u, params.seed),
        s0.z * hadamard_sign_f32(col_base + 2u, params.seed),
        s0.w * hadamard_sign_f32(col_base + 3u, params.seed),
        s1.x * hadamard_sign_f32(col_base + 4u, params.seed),
        s1.y * hadamard_sign_f32(col_base + 5u, params.seed),
        s1.z * hadamard_sign_f32(col_base + 6u, params.seed),
        s1.w * hadamard_sign_f32(col_base + 7u, params.seed),
    };

    fwht256_in_register(v, simd_lane);
    if (single) {
        *reinterpret_cast<device half4*>(out_dual + off) = half4(clamp(float4(v[0], v[1], v[2], v[3]), -65504.f, 65504.f));
        *reinterpret_cast<device half4*>(out_dual + off + 4u) = half4(clamp(float4(v[4], v[5], v[6], v[7]), -65504.f, 65504.f));
    } else {
        store_dualfp16_v8(v, out_dual, row, params.m, params.k, col_base);
    }
}

// Fused x * sigmoid(gate) + signed 256-pt FWHT + Dual-FP16 packing in ONE dispatch.
kernel void sigmoid_gate_rotate_hint8_dualfp16_f32(
    device const float* x [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device half* out_dual [[buffer(2)]],
    constant LinearW8A8Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint g = tg_id.x;
    const uint row = tg_id.y * simd_groups + simd_id;
    if (g >= params.num_blocks || row >= params.m || params.m > 8u) {
        return;
    }

    const uint col_base = g * 256u + simd_lane * 8u;
    const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
    const float4 x0 = *reinterpret_cast<device const float4*>(x + off);
    const float4 x1 = *reinterpret_cast<device const float4*>(x + off + 4u);
    const float4 g0 = *reinterpret_cast<device const float4*>(gate + off);
    const float4 g1 = *reinterpret_cast<device const float4*>(gate + off + 4u);
    const float4 s0 = x0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F));
    const float4 s1 = x1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F));

    float v[8] = {
        s0.x * hadamard_sign_f32(col_base + 0u, params.seed),
        s0.y * hadamard_sign_f32(col_base + 1u, params.seed),
        s0.z * hadamard_sign_f32(col_base + 2u, params.seed),
        s0.w * hadamard_sign_f32(col_base + 3u, params.seed),
        s1.x * hadamard_sign_f32(col_base + 4u, params.seed),
        s1.y * hadamard_sign_f32(col_base + 5u, params.seed),
        s1.z * hadamard_sign_f32(col_base + 6u, params.seed),
        s1.w * hadamard_sign_f32(col_base + 7u, params.seed),
    };

    fwht256_in_register(v, simd_lane);
    store_dualfp16_v8(v, out_dual, row, params.m, params.k, col_base);
}

// Hardened in-register 256-point signed FWHT + symmetric [-127, 127] block quantization.
kernel void fwht_quantize_i8_b256_f32(
    device const float* x [[buffer(0)]],
    device int8_t* out_i8 [[buffer(1)]],
    device float* out_scales [[buffer(2)]],
    constant LinearW8A8Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint g = tg_id.x;
    const uint row = tg_id.y * simd_groups + simd_id;
    if (g >= params.num_blocks || row >= params.m) {
        return;
    }

    const uint col_base = g * 256u + simd_lane * 8u;
    const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
    const float4 a4 = float4(*(device const packed_float4*)(x + off));
    const float4 b4 = float4(*(device const packed_float4*)(x + off + 4u));

    float v[8] = {
        a4.x * hadamard_sign_f32(col_base + 0u, params.seed),
        a4.y * hadamard_sign_f32(col_base + 1u, params.seed),
        a4.z * hadamard_sign_f32(col_base + 2u, params.seed),
        a4.w * hadamard_sign_f32(col_base + 3u, params.seed),
        b4.x * hadamard_sign_f32(col_base + 4u, params.seed),
        b4.y * hadamard_sign_f32(col_base + 5u, params.seed),
        b4.z * hadamard_sign_f32(col_base + 6u, params.seed),
        b4.w * hadamard_sign_f32(col_base + 7u, params.seed),
    };

    fwht256_in_register(v, simd_lane);
    quantize_store_i8_b256(v, out_i8 + off, out_scales, g, row, params.m, simd_lane);
}

// Per-channel (per-row) signed 256-pt FWHT + symmetric [-127, 127] INT8 quantization (HINT8-PC).
// 1 TG per row (up to 8 SGs), keeping all rotated values in registers (zero DRAM re-reads!)
// and writing the single per-row scale to `out_scales[g * M + row]` for `g = 0..num_blocks-1`.
kernel void fwht_quantize_i8_pc_f32(
    device const float* x [[buffer(0)]],
    device int8_t* out_i8 [[buffer(1)]],
    device float* out_scales [[buffer(2)]],
    constant LinearW8A8Params& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint row = tg_id;
    if (row >= params.m) return;

    threadgroup float sg_amax[32];
    if (params.num_blocks <= simd_groups) {
        float v[8];
        float local_amax = 0.0f;
        if (simd_id < params.num_blocks) {
            const uint col_base = simd_id * 256u + simd_lane * 8u;
            const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
            const float4 a4 = float4(*(device const packed_float4*)(x + off));
            const float4 b4 = float4(*(device const packed_float4*)(x + off + 4u));
            v[0] = a4.x * hadamard_sign_f32(col_base + 0u, params.seed);
            v[1] = a4.y * hadamard_sign_f32(col_base + 1u, params.seed);
            v[2] = a4.z * hadamard_sign_f32(col_base + 2u, params.seed);
            v[3] = a4.w * hadamard_sign_f32(col_base + 3u, params.seed);
            v[4] = b4.x * hadamard_sign_f32(col_base + 4u, params.seed);
            v[5] = b4.y * hadamard_sign_f32(col_base + 5u, params.seed);
            v[6] = b4.z * hadamard_sign_f32(col_base + 6u, params.seed);
            v[7] = b4.w * hadamard_sign_f32(col_base + 7u, params.seed);
            fwht256_in_register(v, simd_lane);
            const float m0 = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
            const float m1 = max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7])));
            local_amax = max(m0, m1);
        }
        local_amax = simd_max(local_amax);
        if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const float lv = (simd_lane < simd_groups) ? sg_amax[simd_lane] : 0.0f;
            const float gm = simd_max(lv);
            if (simd_lane == 0u) sg_amax[0] = gm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float row_amax = sg_amax[0];
        const float scale = row_amax / 127.0f;
        const float inv_scale = refract_safe_inv_scale_i8(row_amax);
        if (simd_id < params.num_blocks) {
            const uint col_base = simd_id * 256u + simd_lane * 8u;
            const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
            *(device packed_char4*)(out_i8 + off) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f)));
            *(device packed_char4*)(out_i8 + off + 4u) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f)));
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
            const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
            const float4 a4 = float4(*(device const packed_float4*)(x + off));
            const float4 b4 = float4(*(device const packed_float4*)(x + off + 4u));
            v[nb][0] = a4.x * hadamard_sign_f32(col_base + 0u, params.seed);
            v[nb][1] = a4.y * hadamard_sign_f32(col_base + 1u, params.seed);
            v[nb][2] = a4.z * hadamard_sign_f32(col_base + 2u, params.seed);
            v[nb][3] = a4.w * hadamard_sign_f32(col_base + 3u, params.seed);
            v[nb][4] = b4.x * hadamard_sign_f32(col_base + 4u, params.seed);
            v[nb][5] = b4.y * hadamard_sign_f32(col_base + 5u, params.seed);
            v[nb][6] = b4.z * hadamard_sign_f32(col_base + 6u, params.seed);
            v[nb][7] = b4.w * hadamard_sign_f32(col_base + 7u, params.seed);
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
        const float scale = row_amax / 127.0f;
        const float inv_scale = refract_safe_inv_scale_i8(row_amax);

        nb = 0u;
        for (uint g = simd_id; g < params.num_blocks; g += simd_groups, ++nb) {
            const uint col_base = g * 256u + simd_lane * 8u;
            const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
            *(device packed_char4*)(out_i8 + off) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[nb][0] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][1] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][2] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][3] * inv_scale), -127.0f, 127.0f)));
            *(device packed_char4*)(out_i8 + off + 4u) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[nb][4] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][5] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][6] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][7] * inv_scale), -127.0f, 127.0f)));
        }
        if (simd_id == 0u && simd_lane == 0u) {
            out_scales[row] = scale;
        }
        return;
    }

    // General 2-pass fallback for K > 8192
    float local_amax = 0.0f;
    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
        const float4 a4 = float4(*(device const packed_float4*)(x + off));
        const float4 b4 = float4(*(device const packed_float4*)(x + off + 4u));
        float v[8] = {
            a4.x * hadamard_sign_f32(col_base + 0u, params.seed),
            a4.y * hadamard_sign_f32(col_base + 1u, params.seed),
            a4.z * hadamard_sign_f32(col_base + 2u, params.seed),
            a4.w * hadamard_sign_f32(col_base + 3u, params.seed),
            b4.x * hadamard_sign_f32(col_base + 4u, params.seed),
            b4.y * hadamard_sign_f32(col_base + 5u, params.seed),
            b4.z * hadamard_sign_f32(col_base + 6u, params.seed),
            b4.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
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
    const float scale = row_amax / 127.0f;
    const float inv_scale = refract_safe_inv_scale_i8(row_amax);

    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
        const float4 a4 = float4(*(device const packed_float4*)(x + off));
        const float4 b4 = float4(*(device const packed_float4*)(x + off + 4u));
        float v[8] = {
            a4.x * hadamard_sign_f32(col_base + 0u, params.seed),
            a4.y * hadamard_sign_f32(col_base + 1u, params.seed),
            a4.z * hadamard_sign_f32(col_base + 2u, params.seed),
            a4.w * hadamard_sign_f32(col_base + 3u, params.seed),
            b4.x * hadamard_sign_f32(col_base + 4u, params.seed),
            b4.y * hadamard_sign_f32(col_base + 5u, params.seed),
            b4.z * hadamard_sign_f32(col_base + 6u, params.seed),
            b4.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
        fwht256_in_register(v, simd_lane);
        *(device packed_char4*)(out_i8 + off) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f)));
        *(device packed_char4*)(out_i8 + off + 4u) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f)));
        if (simd_id == 0u && simd_lane == 0u) out_scales[row] = scale;
    }
}

// Per-channel (per-row) signed 256-pt FWHT + symmetric [-127, 127] INT8 quantization from FP16 input (HINT8-PC).
kernel void fwht_quantize_i8_pc_f16(
    device const half* x [[buffer(0)]],
    device int8_t* out_i8 [[buffer(1)]],
    device float* out_scales [[buffer(2)]],
    constant LinearW8A8Params& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint row = tg_id;
    if (row >= params.m) return;

    threadgroup float sg_amax[32];
    if (params.num_blocks <= simd_groups) {
        float v[8];
        float local_amax = 0.0f;
        if (simd_id < params.num_blocks) {
            const uint col_base = simd_id * 256u + simd_lane * 8u;
            const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
            const float4 a4 = float4(*reinterpret_cast<device const half4*>(x + off));
            const float4 b4 = float4(*reinterpret_cast<device const half4*>(x + off + 4u));
            v[0] = a4.x * hadamard_sign_f32(col_base + 0u, params.seed);
            v[1] = a4.y * hadamard_sign_f32(col_base + 1u, params.seed);
            v[2] = a4.z * hadamard_sign_f32(col_base + 2u, params.seed);
            v[3] = a4.w * hadamard_sign_f32(col_base + 3u, params.seed);
            v[4] = b4.x * hadamard_sign_f32(col_base + 4u, params.seed);
            v[5] = b4.y * hadamard_sign_f32(col_base + 5u, params.seed);
            v[6] = b4.z * hadamard_sign_f32(col_base + 6u, params.seed);
            v[7] = b4.w * hadamard_sign_f32(col_base + 7u, params.seed);
            fwht256_in_register(v, simd_lane);
            const float m0 = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
            const float m1 = max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7])));
            local_amax = max(m0, m1);
        }
        local_amax = simd_max(local_amax);
        if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const float lv = (simd_lane < simd_groups) ? sg_amax[simd_lane] : 0.0f;
            const float gm = simd_max(lv);
            if (simd_lane == 0u) sg_amax[0] = gm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float row_amax = sg_amax[0];
        const float scale = row_amax / 127.0f;
        const float inv_scale = refract_safe_inv_scale_i8(row_amax);
        if (simd_id < params.num_blocks) {
            const uint col_base = simd_id * 256u + simd_lane * 8u;
            const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
            *(device packed_char4*)(out_i8 + off) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f)));
            *(device packed_char4*)(out_i8 + off + 4u) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f)));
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
            const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
            const float4 a4 = float4(*reinterpret_cast<device const half4*>(x + off));
            const float4 b4 = float4(*reinterpret_cast<device const half4*>(x + off + 4u));
            v[nb][0] = a4.x * hadamard_sign_f32(col_base + 0u, params.seed);
            v[nb][1] = a4.y * hadamard_sign_f32(col_base + 1u, params.seed);
            v[nb][2] = a4.z * hadamard_sign_f32(col_base + 2u, params.seed);
            v[nb][3] = a4.w * hadamard_sign_f32(col_base + 3u, params.seed);
            v[nb][4] = b4.x * hadamard_sign_f32(col_base + 4u, params.seed);
            v[nb][5] = b4.y * hadamard_sign_f32(col_base + 5u, params.seed);
            v[nb][6] = b4.z * hadamard_sign_f32(col_base + 6u, params.seed);
            v[nb][7] = b4.w * hadamard_sign_f32(col_base + 7u, params.seed);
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
        const float scale = row_amax / 127.0f;
        const float inv_scale = refract_safe_inv_scale_i8(row_amax);

        nb = 0u;
        for (uint g = simd_id; g < params.num_blocks; g += simd_groups, ++nb) {
            const uint col_base = g * 256u + simd_lane * 8u;
            const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
            *(device packed_char4*)(out_i8 + off) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[nb][0] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][1] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][2] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][3] * inv_scale), -127.0f, 127.0f)));
            *(device packed_char4*)(out_i8 + off + 4u) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[nb][4] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][5] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][6] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][7] * inv_scale), -127.0f, 127.0f)));
        }
        if (simd_id == 0u && simd_lane == 0u) {
            out_scales[row] = scale;
        }
        return;
    }

    float local_amax = 0.0f;
    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
        const float4 a4 = float4(*reinterpret_cast<device const half4*>(x + off));
        const float4 b4 = float4(*reinterpret_cast<device const half4*>(x + off + 4u));
        float v[8] = {
            a4.x * hadamard_sign_f32(col_base + 0u, params.seed),
            a4.y * hadamard_sign_f32(col_base + 1u, params.seed),
            a4.z * hadamard_sign_f32(col_base + 2u, params.seed),
            a4.w * hadamard_sign_f32(col_base + 3u, params.seed),
            b4.x * hadamard_sign_f32(col_base + 4u, params.seed),
            b4.y * hadamard_sign_f32(col_base + 5u, params.seed),
            b4.z * hadamard_sign_f32(col_base + 6u, params.seed),
            b4.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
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
    const float scale = row_amax / 127.0f;
    const float inv_scale = refract_safe_inv_scale_i8(row_amax);

    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
        const float4 a4 = float4(*reinterpret_cast<device const half4*>(x + off));
        const float4 b4 = float4(*reinterpret_cast<device const half4*>(x + off + 4u));
        float v[8] = {
            a4.x * hadamard_sign_f32(col_base + 0u, params.seed),
            a4.y * hadamard_sign_f32(col_base + 1u, params.seed),
            a4.z * hadamard_sign_f32(col_base + 2u, params.seed),
            a4.w * hadamard_sign_f32(col_base + 3u, params.seed),
            b4.x * hadamard_sign_f32(col_base + 4u, params.seed),
            b4.y * hadamard_sign_f32(col_base + 5u, params.seed),
            b4.z * hadamard_sign_f32(col_base + 6u, params.seed),
            b4.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
        fwht256_in_register(v, simd_lane);
        *(device packed_char4*)(out_i8 + off) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f)));
        *(device packed_char4*)(out_i8 + off + 4u) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f)));
        if (simd_id == 0u && simd_lane == 0u) out_scales[row] = scale;
    }
}

// Single-pass register-resident SiLU(gate) * up + signed 256-pt FWHT + symmetric INT8 quantization (HINT8-PC).
// Dedicated lean kernel (no 2-pass fallback code) keeps register pressure low so Metal permits >=24 SGs/TG,
// fitting up to 3 * max_sgs blocks (e.g. Qwen3.8 ff=17408 -> 68 blocks at 23 SGs) in ONE pass!
kernel void silu_mul_fwht_i8_pc_single3_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device int8_t* out_i8 [[buffer(2)]],
    device float* out_scales [[buffer(3)]],
    constant LinearW8A8Params& params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint row = tg_id;
    if (row >= params.m) return;
    const size_t row_base = (size_t)row * (size_t)params.k;

    float v[3][8];
    float local_amax = 0.0f;
    uint nb = 0u;
    for (uint g = simd_id; g < params.num_blocks && nb < 3u; g += simd_groups, ++nb) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const size_t off = row_base + (size_t)col_base;
        const float4 g0 = *reinterpret_cast<device const float4*>(gate + off);
        const float4 g1 = *reinterpret_cast<device const float4*>(gate + off + 4u);
        const float4 u0 = *reinterpret_cast<device const float4*>(up + off);
        const float4 u1 = *reinterpret_cast<device const float4*>(up + off + 4u);
        const float4 s0 = (g0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F))) * u0;
        const float4 s1 = (g1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F))) * u1;
        v[nb][0] = s0.x * hadamard_sign_f32(col_base + 0u, params.seed);
        v[nb][1] = s0.y * hadamard_sign_f32(col_base + 1u, params.seed);
        v[nb][2] = s0.z * hadamard_sign_f32(col_base + 2u, params.seed);
        v[nb][3] = s0.w * hadamard_sign_f32(col_base + 3u, params.seed);
        v[nb][4] = s1.x * hadamard_sign_f32(col_base + 4u, params.seed);
        v[nb][5] = s1.y * hadamard_sign_f32(col_base + 5u, params.seed);
        v[nb][6] = s1.z * hadamard_sign_f32(col_base + 6u, params.seed);
        v[nb][7] = s1.w * hadamard_sign_f32(col_base + 7u, params.seed);
        fwht256_in_register(v[nb], simd_lane);
        const float m0 = max(max(fabs(v[nb][0]), fabs(v[nb][1])), max(fabs(v[nb][2]), fabs(v[nb][3])));
        const float m1 = max(max(fabs(v[nb][4]), fabs(v[nb][5])), max(fabs(v[nb][6]), fabs(v[nb][7])));
        local_amax = max(local_amax, max(m0, m1));
    }

    const float sg_val = simd_max(local_amax);
    threadgroup float sg_amax[32];
    if (simd_lane == 0u) sg_amax[simd_id] = sg_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lv = (simd_lane < simd_groups) ? sg_amax[simd_lane] : 0.0f;
        const float gm = simd_max(lv);
        if (simd_lane == 0u) {
            out_scales[row] = gm / 127.0f;
            sg_amax[0] = refract_safe_inv_scale_i8(gm);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_scale = sg_amax[0];

    nb = 0u;
    for (uint g = simd_id; g < params.num_blocks && nb < 3u; g += simd_groups, ++nb) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const size_t off = row_base + (size_t)col_base;
        const float4 vf0 = float4(v[nb][0], v[nb][1], v[nb][2], v[nb][3]);
        const float4 vf1 = float4(v[nb][4], v[nb][5], v[nb][6], v[nb][7]);
        *reinterpret_cast<device char4*>(out_i8 + off) =
            char4(clamp(rint(vf0 * inv_scale), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device char4*>(out_i8 + off + 4u) =
            char4(clamp(rint(vf1 * inv_scale), float4(-127.0f), float4(127.0f)));
    }
}

// General 2-pass fallback for K > max_sgs * 768 (e.g. K > 24576).
kernel void silu_mul_fwht_i8_pc_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device int8_t* out_i8 [[buffer(2)]],
    device float* out_scales [[buffer(3)]],
    constant LinearW8A8Params& params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint row = tg_id;
    if (row >= params.m) return;

    threadgroup float sg_amax[32];
    float local_amax = 0.0f;
    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
        const float4 g0 = *reinterpret_cast<device const float4*>(gate + off);
        const float4 g1 = *reinterpret_cast<device const float4*>(gate + off + 4u);
        const float4 u0 = *reinterpret_cast<device const float4*>(up + off);
        const float4 u1 = *reinterpret_cast<device const float4*>(up + off + 4u);
        const float4 s0 = (g0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F))) * u0;
        const float4 s1 = (g1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F))) * u1;
        float v[8] = {
            s0.x * hadamard_sign_f32(col_base + 0u, params.seed),
            s0.y * hadamard_sign_f32(col_base + 1u, params.seed),
            s0.z * hadamard_sign_f32(col_base + 2u, params.seed),
            s0.w * hadamard_sign_f32(col_base + 3u, params.seed),
            s1.x * hadamard_sign_f32(col_base + 4u, params.seed),
            s1.y * hadamard_sign_f32(col_base + 5u, params.seed),
            s1.z * hadamard_sign_f32(col_base + 6u, params.seed),
            s1.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
        fwht256_in_register(v, simd_lane);
        const float m0 = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
        const float m1 = max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7])));
        local_amax = max(local_amax, max(m0, m1));
    }
    local_amax = simd_max(local_amax);
    if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lv = (simd_lane < simd_groups) ? sg_amax[simd_lane] : 0.0f;
        const float gm = simd_max(lv);
        if (simd_lane == 0u) {
            out_scales[row] = gm / 127.0f;
            sg_amax[0] = refract_safe_inv_scale_i8(gm);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_scale = sg_amax[0];

    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
        const float4 g0 = *reinterpret_cast<device const float4*>(gate + off);
        const float4 g1 = *reinterpret_cast<device const float4*>(gate + off + 4u);
        const float4 u0 = *reinterpret_cast<device const float4*>(up + off);
        const float4 u1 = *reinterpret_cast<device const float4*>(up + off + 4u);
        const float4 s0 = (g0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F))) * u0;
        const float4 s1 = (g1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F))) * u1;
        float v[8] = {
            s0.x * hadamard_sign_f32(col_base + 0u, params.seed),
            s0.y * hadamard_sign_f32(col_base + 1u, params.seed),
            s0.z * hadamard_sign_f32(col_base + 2u, params.seed),
            s0.w * hadamard_sign_f32(col_base + 3u, params.seed),
            s1.x * hadamard_sign_f32(col_base + 4u, params.seed),
            s1.y * hadamard_sign_f32(col_base + 5u, params.seed),
            s1.z * hadamard_sign_f32(col_base + 6u, params.seed),
            s1.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
        fwht256_in_register(v, simd_lane);
        const float4 vf0 = float4(v[0], v[1], v[2], v[3]);
        const float4 vf1 = float4(v[4], v[5], v[6], v[7]);
        *reinterpret_cast<device char4*>(out_i8 + off) =
            char4(clamp(rint(vf0 * inv_scale), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device char4*>(out_i8 + off + 4u) =
            char4(clamp(rint(vf1 * inv_scale), float4(-127.0f), float4(127.0f)));
    }
}

// Multi-TG 2-stage HINT8-PC SiLU(gate)*up + FWHT256 (Stage 1: grid = (num_tgs, M, 1), 4 SGs/TG).
// Eliminates both 2-pass recomputation on FF=17408 and grid=(M,1,1) core starvation!
// `rot_out` may alias `gate` in-place because each TG owns disjoint 256-col blocks.
kernel void silu_mul_fwht_rot_amax_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* rot_out [[buffer(2)]],
    device float* part_amax [[buffer(3)]], // [M, num_tgs]
    constant LinearW8A8Params& params [[buffer(4)]], // params.n = num_tgs
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint tg_x = tg_id.x;
    const uint row = tg_id.y;
    const uint num_tgs = params.n;
    if (row >= params.m || tg_x >= num_tgs) return;

    const uint g = tg_x * simd_groups + simd_id;
    float local_amax = 0.0f;
    if (g < params.num_blocks) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
        const float4 g0 = *reinterpret_cast<device const float4*>(gate + off);
        const float4 g1 = *reinterpret_cast<device const float4*>(gate + off + 4u);
        const float4 u0 = *reinterpret_cast<device const float4*>(up + off);
        const float4 u1 = *reinterpret_cast<device const float4*>(up + off + 4u);
        const float4 s0 = (g0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F))) * u0;
        const float4 s1 = (g1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F))) * u1;
        float v[8] = {
            s0.x * hadamard_sign_f32(col_base + 0u, params.seed),
            s0.y * hadamard_sign_f32(col_base + 1u, params.seed),
            s0.z * hadamard_sign_f32(col_base + 2u, params.seed),
            s0.w * hadamard_sign_f32(col_base + 3u, params.seed),
            s1.x * hadamard_sign_f32(col_base + 4u, params.seed),
            s1.y * hadamard_sign_f32(col_base + 5u, params.seed),
            s1.z * hadamard_sign_f32(col_base + 6u, params.seed),
            s1.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
        fwht256_in_register(v, simd_lane);
        *reinterpret_cast<device float4*>(rot_out + off) = float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<device float4*>(rot_out + off + 4u) = float4(v[4], v[5], v[6], v[7]);
        const float m0 = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
        const float m1 = max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7])));
        local_amax = max(m0, m1);
    }

    threadgroup float sg_amax[8];
    local_amax = simd_max(local_amax);
    if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lv = (simd_lane < simd_groups) ? sg_amax[simd_lane] : 0.0f;
        const float tg_max = simd_max(lv);
        if (simd_lane == 0u) {
            part_amax[(size_t)row * (size_t)num_tgs + (size_t)tg_x] = tg_max;
        }
    }
}

// Multi-TG Stage 2 quantizer: reduces `part_amax[row, 0..num_tgs)` and quantizes `rot_in` -> `out_i8`.
// Grid = (num_tgs, M, 1), 4 SGs/TG (matches Stage 1 block partitioning).
kernel void quantize_f32_pc_from_part_amax(
    device const float* rot_in [[buffer(0)]],
    device const float* part_amax [[buffer(1)]], // [M, num_tgs]
    device int8_t* out_i8 [[buffer(2)]],
    device float* out_scales [[buffer(3)]],
    constant LinearW8A8Params& params [[buffer(4)]], // params.n = num_tgs
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint tg_x = tg_id.x;
    const uint row = tg_id.y;
    const uint num_tgs = params.n;
    if (row >= params.m || tg_x >= num_tgs) return;

    const size_t p_base = (size_t)row * (size_t)num_tgs;
    float pmax = 0.0f;
    for (uint i = simd_lane; i < num_tgs; i += 32u) {
        pmax = max(pmax, part_amax[p_base + i]);
    }
    const float row_amax = simd_max(pmax);
    const float scale = row_amax / 127.0f;
    const float inv_scale = refract_safe_inv_scale_i8(row_amax);

    const uint g = tg_x * simd_groups + simd_id;
    if (g < params.num_blocks) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
        const float4 a4 = float4(*(device const packed_float4*)(rot_in + off));
        const float4 b4 = float4(*(device const packed_float4*)(rot_in + off + 4u));
        *(device packed_char4*)(out_i8 + off) = packed_char4(
            static_cast<int8_t>(clamp(rint(a4.x * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(a4.y * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(a4.z * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(a4.w * inv_scale), -127.0f, 127.0f)));
        *(device packed_char4*)(out_i8 + off + 4u) = packed_char4(
            static_cast<int8_t>(clamp(rint(b4.x * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(b4.y * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(b4.z * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(b4.w * inv_scale), -127.0f, 127.0f)));
    }
    if (tg_x == 0u && simd_id == 0u && simd_lane == 0u) {
        out_scales[row] = scale;
    }
}

// Fused attention output sigmoid gate + signed 256-pt FWHT -> symmetric INT8 (HINT8-PC).
// Eliminates separate `apply_sigmoid_gate` dispatch, barrier, and `attn_out` DRAM round-trip.
kernel void sigmoid_gate_fwht_quantize_i8_pc_f32(
    device const float* x [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device int8_t* out_i8 [[buffer(2)]],
    device float* out_scales [[buffer(3)]],
    constant LinearW8A8Params& params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint row = tg_id;
    if (row >= params.m) return;

    threadgroup float sg_amax[32];
    if (params.num_blocks <= simd_groups) {
        float v[8];
        float local_amax = 0.0f;
        if (simd_id < params.num_blocks) {
            const uint col_base = simd_id * 256u + simd_lane * 8u;
            const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
            const float4 x0 = float4(*(device const packed_float4*)(x + off));
            const float4 x1 = float4(*(device const packed_float4*)(x + off + 4u));
            const float4 g0 = float4(*(device const packed_float4*)(gate + off));
            const float4 g1 = float4(*(device const packed_float4*)(gate + off + 4u));
            const float4 s0 = x0 * precise::divide(1.0f, 1.0f + exp(-g0));
            const float4 s1 = x1 * precise::divide(1.0f, 1.0f + exp(-g1));
            v[0] = s0.x * hadamard_sign_f32(col_base + 0u, params.seed);
            v[1] = s0.y * hadamard_sign_f32(col_base + 1u, params.seed);
            v[2] = s0.z * hadamard_sign_f32(col_base + 2u, params.seed);
            v[3] = s0.w * hadamard_sign_f32(col_base + 3u, params.seed);
            v[4] = s1.x * hadamard_sign_f32(col_base + 4u, params.seed);
            v[5] = s1.y * hadamard_sign_f32(col_base + 5u, params.seed);
            v[6] = s1.z * hadamard_sign_f32(col_base + 6u, params.seed);
            v[7] = s1.w * hadamard_sign_f32(col_base + 7u, params.seed);
            fwht256_in_register(v, simd_lane);
            const float m0 = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
            const float m1 = max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7])));
            local_amax = max(m0, m1);
        }
        local_amax = simd_max(local_amax);
        if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float lv = (simd_lane < simd_groups) ? sg_amax[simd_lane] : 0.0f;
            const float gm = simd_max(lv);
            if (simd_lane == 0u) sg_amax[0] = gm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_amax = sg_amax[0];
        const float scale = row_amax / 127.0f;
        const float inv_scale = refract_safe_inv_scale_i8(row_amax);
        if (simd_id < params.num_blocks) {
            const uint col_base = simd_id * 256u + simd_lane * 8u;
            const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
            *(device packed_char4*)(out_i8 + off) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f)));
            *(device packed_char4*)(out_i8 + off + 4u) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f)));
        }
        if (simd_id == 0u && simd_lane == 0u) out_scales[row] = scale;
        return;
    }

    float v[4][8];
    float local_amax = 0.0f;
    uint nb = 0u;
    for (uint g = simd_id; g < params.num_blocks && nb < 4u; g += simd_groups, ++nb) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
        const float4 x0 = float4(*(device const packed_float4*)(x + off));
        const float4 x1 = float4(*(device const packed_float4*)(x + off + 4u));
        const float4 g0 = float4(*(device const packed_float4*)(gate + off));
        const float4 g1 = float4(*(device const packed_float4*)(gate + off + 4u));
        const float4 s0 = x0 * precise::divide(1.0f, 1.0f + exp(-g0));
        const float4 s1 = x1 * precise::divide(1.0f, 1.0f + exp(-g1));
        v[nb][0] = s0.x * hadamard_sign_f32(col_base + 0u, params.seed);
        v[nb][1] = s0.y * hadamard_sign_f32(col_base + 1u, params.seed);
        v[nb][2] = s0.z * hadamard_sign_f32(col_base + 2u, params.seed);
        v[nb][3] = s0.w * hadamard_sign_f32(col_base + 3u, params.seed);
        v[nb][4] = s1.x * hadamard_sign_f32(col_base + 4u, params.seed);
        v[nb][5] = s1.y * hadamard_sign_f32(col_base + 5u, params.seed);
        v[nb][6] = s1.z * hadamard_sign_f32(col_base + 6u, params.seed);
        v[nb][7] = s1.w * hadamard_sign_f32(col_base + 7u, params.seed);
        fwht256_in_register(v[nb], simd_lane);
        const float m0 = max(max(fabs(v[nb][0]), fabs(v[nb][1])), max(fabs(v[nb][2]), fabs(v[nb][3])));
        const float m1 = max(max(fabs(v[nb][4]), fabs(v[nb][5])), max(fabs(v[nb][6]), fabs(v[nb][7])));
        local_amax = max(local_amax, max(m0, m1));
    }
    local_amax = simd_max(local_amax);
    if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float lv = (simd_lane < simd_groups) ? sg_amax[simd_lane] : 0.0f;
        const float gm = simd_max(lv);
        if (simd_lane == 0u) sg_amax[0] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_amax = sg_amax[0];
    const float scale = row_amax / 127.0f;
    const float inv_scale = refract_safe_inv_scale_i8(row_amax);
    nb = 0u;
    for (uint g = simd_id; g < params.num_blocks && nb < 4u; g += simd_groups, ++nb) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
        *(device packed_char4*)(out_i8 + off) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[nb][0] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][1] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][2] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][3] * inv_scale), -127.0f, 127.0f)));
        *(device packed_char4*)(out_i8 + off + 4u) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[nb][4] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][5] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][6] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[nb][7] * inv_scale), -127.0f, 127.0f)));
    }
    if (simd_id == 0u && simd_lane == 0u) out_scales[row] = scale;
}

// Fused attention output sigmoid gate + signed 256-pt FWHT -> FP32 rotated buffer (for HINT8 M=1..2 decode).
// Grid = (num_blocks, M, 1), TG = (32, 1, 1).
kernel void sigmoid_gate_rotate_hint8_b256_f32(
    device const float* x [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* x_rot [[buffer(2)]],
    constant LinearW8A8Params& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    const uint g = tg_id.x;
    const uint row = tg_id.y;
    if (g >= params.num_blocks || row >= params.m) return;
    const uint col_base = g * 256u + simd_lane * 8u;
    const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
    const float4 x0 = *reinterpret_cast<device const float4*>(x + off);
    const float4 x1 = *reinterpret_cast<device const float4*>(x + off + 4u);
    const float4 g0 = *reinterpret_cast<device const float4*>(gate + off);
    const float4 g1 = *reinterpret_cast<device const float4*>(gate + off + 4u);
    const float4 s0 = x0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F));
    const float4 s1 = x1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F));
    float v[8] = {
        s0.x * hadamard_sign_f32(col_base + 0u, params.seed),
        s0.y * hadamard_sign_f32(col_base + 1u, params.seed),
        s0.z * hadamard_sign_f32(col_base + 2u, params.seed),
        s0.w * hadamard_sign_f32(col_base + 3u, params.seed),
        s1.x * hadamard_sign_f32(col_base + 4u, params.seed),
        s1.y * hadamard_sign_f32(col_base + 5u, params.seed),
        s1.z * hadamard_sign_f32(col_base + 6u, params.seed),
        s1.w * hadamard_sign_f32(col_base + 7u, params.seed),
    };
    fwht256_in_register(v, simd_lane);
    *(device packed_float4*)(x_rot + off) = packed_float4(v[0], v[1], v[2], v[3]);
    *(device packed_float4*)(x_rot + off + 4u) = packed_float4(v[4], v[5], v[6], v[7]);
}

// Hardened fused SiLU(gate) * up + signed 256-pt FWHT + symmetric INT8 quantization.
kernel void silu_mul_fwht_i8_b256_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device int8_t* out_i8 [[buffer(2)]],
    device float* out_scales [[buffer(3)]],
    constant LinearW8A8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint g = tg_id.x;
    const uint row = tg_id.y * simd_groups + simd_id;
    if (g >= params.num_blocks || row >= params.m) {
        return;
    }

    const uint col_base = g * 256u + simd_lane * 8u;
    const size_t off = (size_t)row * (size_t)params.k + (size_t)col_base;
    const float4 g0 = *reinterpret_cast<device const float4*>(gate + off);
    const float4 g1 = *reinterpret_cast<device const float4*>(gate + off + 4u);
    const float4 u0 = *reinterpret_cast<device const float4*>(up + off);
    const float4 u1 = *reinterpret_cast<device const float4*>(up + off + 4u);

    const float4 s0 = (g0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F))) * u0;
    const float4 s1 = (g1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F))) * u1;

    float v[8] = {
        s0.x * hadamard_sign_f32(col_base + 0u, params.seed),
        s0.y * hadamard_sign_f32(col_base + 1u, params.seed),
        s0.z * hadamard_sign_f32(col_base + 2u, params.seed),
        s0.w * hadamard_sign_f32(col_base + 3u, params.seed),
        s1.x * hadamard_sign_f32(col_base + 4u, params.seed),
        s1.y * hadamard_sign_f32(col_base + 5u, params.seed),
        s1.z * hadamard_sign_f32(col_base + 6u, params.seed),
        s1.w * hadamard_sign_f32(col_base + 7u, params.seed),
    };

    fwht256_in_register(v, simd_lane);
    quantize_store_i8_b256(v, out_i8 + off, out_scales, g, row, params.m, simd_lane);
}

// Fused RMSNorm(x, w, eps) -> signed 256-pt FWHT -> symmetric INT8 + block-major scales [K/256, M].
// Eliminates intermediate FP32 `normed` DRAM write + read before every prefill/verify W8A8 GEMM!
kernel void rmsnorm_fwht_quantize_i8_b256_f32(
    device const float* x [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device int8_t* out_i8 [[buffer(2)]],
    device float* out_scales [[buffer(3)]],
    constant RmsNormFwhtParams& params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint row = tg_id;
    if (row >= params.m) {
        return;
    }

    threadgroup float sg_partials[32];
    const size_t row_off = (size_t)row * (size_t)params.k;
    device const float* x_row = x + row_off;
    device int8_t* dst_row = out_i8 + row_off;

    float sum_sq = 0.0f;
    const uint k_vec4 = params.k >> 2;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
    for (uint i = tid; i < k_vec4; i += tg_size) {
        const float4 xv = x4[i];
        sum_sq += dot(xv, xv);
    }
    const float sg_sum = simd_sum(sum_sq);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        const float total_sq = simd_sum(lane_val);
        if (simd_lane == 0u) {
            const float mean_sq = precise::divide(total_sq, float(params.k));
            sg_partials[0] = precise::divide(1.0f, sqrt(mean_sq + params.eps));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_partials[0];
    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const float4 xa = float4(*(device const packed_float4*)(x_row + col_base));
        const float4 xb = float4(*(device const packed_float4*)(x_row + col_base + 4u));
        const float4 wa = float4(*(device const packed_float4*)(norm_w + col_base));
        const float4 wb = float4(*(device const packed_float4*)(norm_w + col_base + 4u));
        const float4 na = xa * inv_rms * wa;
        const float4 nb = xb * inv_rms * wb;

        float v[8] = {
            na.x * hadamard_sign_f32(col_base + 0u, params.seed),
            na.y * hadamard_sign_f32(col_base + 1u, params.seed),
            na.z * hadamard_sign_f32(col_base + 2u, params.seed),
            na.w * hadamard_sign_f32(col_base + 3u, params.seed),
            nb.x * hadamard_sign_f32(col_base + 4u, params.seed),
            nb.y * hadamard_sign_f32(col_base + 5u, params.seed),
            nb.z * hadamard_sign_f32(col_base + 6u, params.seed),
            nb.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
        fwht256_in_register(v, simd_lane);
        quantize_store_i8_b256(v, dst_row + col_base, out_scales, g, row, params.m, simd_lane);
    }
}

// Fused Residual-Add (res = a + b) + RMSNorm + signed 256-pt FWHT + symmetric INT8 quantization.
kernel void residual_add_rmsnorm_fwht_i8_b256_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device float* residual_out [[buffer(3)]],
    device int8_t* out_i8 [[buffer(4)]],
    device float* out_scales [[buffer(5)]],
    constant RmsNormFwhtParams& params [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint row = tg_id;
    if (row >= params.m) {
        return;
    }

    threadgroup float sg_partials[32];
    const size_t row_off = (size_t)row * (size_t)params.k;
    device const float* a_row = a + row_off;
    device const float* b_row = b + row_off;
    device float* res_row = residual_out + row_off;
    device int8_t* dst_row = out_i8 + row_off;

    float sum_sq = 0.0f;
    const uint k_vec4 = params.k >> 2;
    device const float4* a4 = reinterpret_cast<device const float4*>(a_row);
    device const float4* b4 = reinterpret_cast<device const float4*>(b_row);
    device float4* r4 = reinterpret_cast<device float4*>(res_row);
    for (uint i = tid; i < k_vec4; i += tg_size) {
        const float4 hv = a4[i] + b4[i];
        r4[i] = hv;
        sum_sq += dot(hv, hv);
    }
    const float sg_sum = simd_sum(sum_sq);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        const float total_sq = simd_sum(lane_val);
        if (simd_lane == 0u) {
            const float mean_sq = precise::divide(total_sq, float(params.k));
            sg_partials[0] = precise::divide(1.0f, sqrt(mean_sq + params.eps));
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const float inv_rms = sg_partials[0];
    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const float4 xa = float4(*(device const packed_float4*)(res_row + col_base));
        const float4 xb = float4(*(device const packed_float4*)(res_row + col_base + 4u));
        const float4 wa = float4(*(device const packed_float4*)(norm_w + col_base));
        const float4 wb = float4(*(device const packed_float4*)(norm_w + col_base + 4u));
        const float4 na = xa * inv_rms * wa;
        const float4 nb = xb * inv_rms * wb;

        float v[8] = {
            na.x * hadamard_sign_f32(col_base + 0u, params.seed),
            na.y * hadamard_sign_f32(col_base + 1u, params.seed),
            na.z * hadamard_sign_f32(col_base + 2u, params.seed),
            na.w * hadamard_sign_f32(col_base + 3u, params.seed),
            nb.x * hadamard_sign_f32(col_base + 4u, params.seed),
            nb.y * hadamard_sign_f32(col_base + 5u, params.seed),
            nb.z * hadamard_sign_f32(col_base + 6u, params.seed),
            nb.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
        fwht256_in_register(v, simd_lane);
        quantize_store_i8_b256(v, dst_row + col_base, out_scales, g, row, params.m, simd_lane);
    }
}

// Per-row fused RMSNorm(x, w, eps) -> signed 256-pt FWHT -> symmetric INT8 + scalar out_scales[M] (HINT8-PC).
kernel void rmsnorm_fwht_quantize_i8_pc_f32(
    device const float* x [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device int8_t* out_i8 [[buffer(2)]],
    device float* out_scales [[buffer(3)]],
    constant RmsNormFwhtParams& params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint row = tg_id;
    if (row >= params.m) return;

    threadgroup float sg_partials[32];
    threadgroup float sg_amax[32];
    const size_t row_off = (size_t)row * (size_t)params.k;
    device const float* x_row = x + row_off;
    device int8_t* dst_row = out_i8 + row_off;

    if (params.num_blocks <= simd_groups) {
        float v[8];
        float sum_sq = 0.0f;
        if (simd_id < params.num_blocks) {
            const uint col_base = simd_id * 256u + simd_lane * 8u;
            const float4 xa = float4(*(device const packed_float4*)(x_row + col_base));
            const float4 xb = float4(*(device const packed_float4*)(x_row + col_base + 4u));
            sum_sq = dot(xa, xa) + dot(xb, xb);
            v[0] = xa.x; v[1] = xa.y; v[2] = xa.z; v[3] = xa.w;
            v[4] = xb.x; v[5] = xb.y; v[6] = xb.z; v[7] = xb.w;
        }
        const float sg_sum = simd_sum(sum_sq);
        if (simd_lane == 0u) sg_partials[simd_id] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
            const float total_sq = simd_sum(lane_val);
            if (simd_lane == 0u) {
                const float mean_sq = precise::divide(total_sq, float(params.k));
                sg_partials[0] = precise::divide(1.0f, sqrt(mean_sq + params.eps));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = sg_partials[0];
        float local_amax = 0.0f;
        if (simd_id < params.num_blocks) {
            const uint col_base = simd_id * 256u + simd_lane * 8u;
            const float4 wa = float4(*(device const packed_float4*)(norm_w + col_base));
            const float4 wb = float4(*(device const packed_float4*)(norm_w + col_base + 4u));
            v[0] = (v[0] * inv_rms * wa.x) * hadamard_sign_f32(col_base + 0u, params.seed);
            v[1] = (v[1] * inv_rms * wa.y) * hadamard_sign_f32(col_base + 1u, params.seed);
            v[2] = (v[2] * inv_rms * wa.z) * hadamard_sign_f32(col_base + 2u, params.seed);
            v[3] = (v[3] * inv_rms * wa.w) * hadamard_sign_f32(col_base + 3u, params.seed);
            v[4] = (v[4] * inv_rms * wb.x) * hadamard_sign_f32(col_base + 4u, params.seed);
            v[5] = (v[5] * inv_rms * wb.y) * hadamard_sign_f32(col_base + 5u, params.seed);
            v[6] = (v[6] * inv_rms * wb.z) * hadamard_sign_f32(col_base + 6u, params.seed);
            v[7] = (v[7] * inv_rms * wb.w) * hadamard_sign_f32(col_base + 7u, params.seed);
            fwht256_in_register(v, simd_lane);
            const float m0 = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
            const float m1 = max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7])));
            local_amax = max(m0, m1);
        }
        local_amax = simd_max(local_amax);
        if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const float lv = (simd_lane < simd_groups) ? sg_amax[simd_lane] : 0.0f;
            const float gm = simd_max(lv);
            if (simd_lane == 0u) sg_amax[0] = gm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float row_amax = sg_amax[0];
        const float scale = row_amax / 127.0f;
        const float inv_scale = refract_safe_inv_scale_i8(row_amax);
        if (simd_id < params.num_blocks) {
            const uint col_base = simd_id * 256u + simd_lane * 8u;
            *(device packed_char4*)(dst_row + col_base) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f)));
            *(device packed_char4*)(dst_row + col_base + 4u) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f)));
        }
        if (simd_id == 0u && simd_lane == 0u) out_scales[row] = scale;
        return;
    }

    float sum_sq = 0.0f;
    const uint k_vec4 = params.k >> 2;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
    for (uint i = tid; i < k_vec4; i += tg_size) {
        const float4 xv = x4[i];
        sum_sq += dot(xv, xv);
    }
    const float sg_sum = simd_sum(sum_sq);
    if (simd_lane == 0u) sg_partials[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        const float total_sq = simd_sum(lane_val);
        if (simd_lane == 0u) {
            const float mean_sq = precise::divide(total_sq, float(params.k));
            sg_partials[0] = precise::divide(1.0f, sqrt(mean_sq + params.eps));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_partials[0];
    if (params.num_blocks <= simd_groups * 4u) {
        float v[4][8];
        float local_amax = 0.0f;
        uint nb = 0u;
        for (uint g = simd_id; g < params.num_blocks; g += simd_groups, ++nb) {
            const uint col_base = g * 256u + simd_lane * 8u;
            const float4 xa = float4(*(device const packed_float4*)(x_row + col_base));
            const float4 xb = float4(*(device const packed_float4*)(x_row + col_base + 4u));
            const float4 wa = float4(*(device const packed_float4*)(norm_w + col_base));
            const float4 wb = float4(*(device const packed_float4*)(norm_w + col_base + 4u));
            const float4 na = xa * inv_rms * wa;
            const float4 nbv = xb * inv_rms * wb;
            v[nb][0] = na.x * hadamard_sign_f32(col_base + 0u, params.seed);
            v[nb][1] = na.y * hadamard_sign_f32(col_base + 1u, params.seed);
            v[nb][2] = na.z * hadamard_sign_f32(col_base + 2u, params.seed);
            v[nb][3] = na.w * hadamard_sign_f32(col_base + 3u, params.seed);
            v[nb][4] = nbv.x * hadamard_sign_f32(col_base + 4u, params.seed);
            v[nb][5] = nbv.y * hadamard_sign_f32(col_base + 5u, params.seed);
            v[nb][6] = nbv.z * hadamard_sign_f32(col_base + 6u, params.seed);
            v[nb][7] = nbv.w * hadamard_sign_f32(col_base + 7u, params.seed);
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
        const float scale = row_amax / 127.0f;
        const float inv_scale = refract_safe_inv_scale_i8(row_amax);

        nb = 0u;
        for (uint g = simd_id; g < params.num_blocks; g += simd_groups, ++nb) {
            const uint col_base = g * 256u + simd_lane * 8u;
            *(device packed_char4*)(dst_row + col_base) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[nb][0] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][1] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][2] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][3] * inv_scale), -127.0f, 127.0f)));
            *(device packed_char4*)(dst_row + col_base + 4u) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[nb][4] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][5] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][6] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][7] * inv_scale), -127.0f, 127.0f)));
        }
        if (simd_id == 0u && simd_lane == 0u) out_scales[row] = scale;
        return;
    }

    float local_amax = 0.0f;
    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const float4 xa = float4(*(device const packed_float4*)(x_row + col_base));
        const float4 xb = float4(*(device const packed_float4*)(x_row + col_base + 4u));
        const float4 wa = float4(*(device const packed_float4*)(norm_w + col_base));
        const float4 wb = float4(*(device const packed_float4*)(norm_w + col_base + 4u));
        const float4 na = xa * inv_rms * wa;
        const float4 nbv = xb * inv_rms * wb;
        float v[8] = {
            na.x * hadamard_sign_f32(col_base + 0u, params.seed),
            na.y * hadamard_sign_f32(col_base + 1u, params.seed),
            na.z * hadamard_sign_f32(col_base + 2u, params.seed),
            na.w * hadamard_sign_f32(col_base + 3u, params.seed),
            nbv.x * hadamard_sign_f32(col_base + 4u, params.seed),
            nbv.y * hadamard_sign_f32(col_base + 5u, params.seed),
            nbv.z * hadamard_sign_f32(col_base + 6u, params.seed),
            nbv.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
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
    const float scale = row_amax / 127.0f;
    const float inv_scale = refract_safe_inv_scale_i8(row_amax);

    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const float4 xa = float4(*(device const packed_float4*)(x_row + col_base));
        const float4 xb = float4(*(device const packed_float4*)(x_row + col_base + 4u));
        const float4 wa = float4(*(device const packed_float4*)(norm_w + col_base));
        const float4 wb = float4(*(device const packed_float4*)(norm_w + col_base + 4u));
        const float4 na = xa * inv_rms * wa;
        const float4 nbv = xb * inv_rms * wb;
        float v[8] = {
            na.x * hadamard_sign_f32(col_base + 0u, params.seed),
            na.y * hadamard_sign_f32(col_base + 1u, params.seed),
            na.z * hadamard_sign_f32(col_base + 2u, params.seed),
            na.w * hadamard_sign_f32(col_base + 3u, params.seed),
            nbv.x * hadamard_sign_f32(col_base + 4u, params.seed),
            nbv.y * hadamard_sign_f32(col_base + 5u, params.seed),
            nbv.z * hadamard_sign_f32(col_base + 6u, params.seed),
            nbv.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
        fwht256_in_register(v, simd_lane);
        *(device packed_char4*)(dst_row + col_base) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f)));
        *(device packed_char4*)(dst_row + col_base + 4u) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f)));
    }
    if (simd_id == 0u && simd_lane == 0u) out_scales[row] = scale;
}

// Per-row fused Residual-Add (res = a + b) + RMSNorm + signed 256-pt FWHT + INT8 quantize (HINT8-PC).
kernel void residual_add_rmsnorm_fwht_i8_pc_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device float* residual_out [[buffer(3)]],
    device int8_t* out_i8 [[buffer(4)]],
    device float* out_scales [[buffer(5)]],
    constant RmsNormFwhtParams& params [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint row = tg_id;
    if (row >= params.m) return;

    threadgroup float sg_partials[32];
    threadgroup float sg_amax[32];
    const size_t row_off = (size_t)row * (size_t)params.k;
    device const float* a_row = a + row_off;
    device const float* b_row = b + row_off;
    device float* res_row = residual_out + row_off;
    device int8_t* dst_row = out_i8 + row_off;

    if (params.num_blocks <= simd_groups) {
        // Single-pass register-cached path: writes residual_out once, ZERO device barriers, ZERO re-reads!
        float v[8];
        float sum_sq = 0.0f;
        if (simd_id < params.num_blocks) {
            const uint col_base = simd_id * 256u + simd_lane * 8u;
            const float4 hv0 = float4(*(device const packed_float4*)(a_row + col_base)) +
                               float4(*(device const packed_float4*)(b_row + col_base));
            const float4 hv1 = float4(*(device const packed_float4*)(a_row + col_base + 4u)) +
                               float4(*(device const packed_float4*)(b_row + col_base + 4u));
            *(device packed_float4*)(res_row + col_base) = packed_float4(hv0.x, hv0.y, hv0.z, hv0.w);
            *(device packed_float4*)(res_row + col_base + 4u) = packed_float4(hv1.x, hv1.y, hv1.z, hv1.w);
            sum_sq = dot(hv0, hv0) + dot(hv1, hv1);
            v[0] = hv0.x; v[1] = hv0.y; v[2] = hv0.z; v[3] = hv0.w;
            v[4] = hv1.x; v[5] = hv1.y; v[6] = hv1.z; v[7] = hv1.w;
        }
        const float sg_sum = simd_sum(sum_sq);
        if (simd_lane == 0u) sg_partials[simd_id] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
            const float total_sq = simd_sum(lane_val);
            if (simd_lane == 0u) {
                const float mean_sq = precise::divide(total_sq, float(params.k));
                sg_partials[0] = precise::divide(1.0f, sqrt(mean_sq + params.eps));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = sg_partials[0];
        float local_amax = 0.0f;
        if (simd_id < params.num_blocks) {
            const uint col_base = simd_id * 256u + simd_lane * 8u;
            const float4 wa = float4(*(device const packed_float4*)(norm_w + col_base));
            const float4 wb = float4(*(device const packed_float4*)(norm_w + col_base + 4u));
            v[0] = (v[0] * inv_rms * wa.x) * hadamard_sign_f32(col_base + 0u, params.seed);
            v[1] = (v[1] * inv_rms * wa.y) * hadamard_sign_f32(col_base + 1u, params.seed);
            v[2] = (v[2] * inv_rms * wa.z) * hadamard_sign_f32(col_base + 2u, params.seed);
            v[3] = (v[3] * inv_rms * wa.w) * hadamard_sign_f32(col_base + 3u, params.seed);
            v[4] = (v[4] * inv_rms * wb.x) * hadamard_sign_f32(col_base + 4u, params.seed);
            v[5] = (v[5] * inv_rms * wb.y) * hadamard_sign_f32(col_base + 5u, params.seed);
            v[6] = (v[6] * inv_rms * wb.z) * hadamard_sign_f32(col_base + 6u, params.seed);
            v[7] = (v[7] * inv_rms * wb.w) * hadamard_sign_f32(col_base + 7u, params.seed);
            fwht256_in_register(v, simd_lane);
            const float m0 = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
            const float m1 = max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7])));
            local_amax = max(m0, m1);
        }
        local_amax = simd_max(local_amax);
        if (simd_lane == 0u) sg_amax[simd_id] = local_amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const float lv = (simd_lane < simd_groups) ? sg_amax[simd_lane] : 0.0f;
            const float gm = simd_max(lv);
            if (simd_lane == 0u) sg_amax[0] = gm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float row_amax = sg_amax[0];
        const float scale = row_amax / 127.0f;
        const float inv_scale = refract_safe_inv_scale_i8(row_amax);
        if (simd_id < params.num_blocks) {
            const uint col_base = simd_id * 256u + simd_lane * 8u;
            *(device packed_char4*)(dst_row + col_base) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f)));
            *(device packed_char4*)(dst_row + col_base + 4u) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f)));
        }
        if (simd_id == 0u && simd_lane == 0u) out_scales[row] = scale;
        return;
    }

    float sum_sq = 0.0f;
    const uint k_vec4 = params.k >> 2;
    device const float4* a4 = reinterpret_cast<device const float4*>(a_row);
    device const float4* b4 = reinterpret_cast<device const float4*>(b_row);
    device float4* r4 = reinterpret_cast<device float4*>(res_row);
    for (uint i = tid; i < k_vec4; i += tg_size) {
        const float4 hv = a4[i] + b4[i];
        r4[i] = hv;
        sum_sq += dot(hv, hv);
    }
    const float sg_sum = simd_sum(sum_sq);
    if (simd_lane == 0u) sg_partials[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        const float total_sq = simd_sum(lane_val);
        if (simd_lane == 0u) {
            const float mean_sq = precise::divide(total_sq, float(params.k));
            sg_partials[0] = precise::divide(1.0f, sqrt(mean_sq + params.eps));
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const float inv_rms = sg_partials[0];
    if (params.num_blocks <= simd_groups * 4u) {
        float v[4][8];
        float local_amax = 0.0f;
        uint nb = 0u;
        for (uint g = simd_id; g < params.num_blocks; g += simd_groups, ++nb) {
            const uint col_base = g * 256u + simd_lane * 8u;
            const float4 xa = float4(*(device const packed_float4*)(res_row + col_base));
            const float4 xb = float4(*(device const packed_float4*)(res_row + col_base + 4u));
            const float4 wa = float4(*(device const packed_float4*)(norm_w + col_base));
            const float4 wb = float4(*(device const packed_float4*)(norm_w + col_base + 4u));
            const float4 na = xa * inv_rms * wa;
            const float4 nbv = xb * inv_rms * wb;
            v[nb][0] = na.x * hadamard_sign_f32(col_base + 0u, params.seed);
            v[nb][1] = na.y * hadamard_sign_f32(col_base + 1u, params.seed);
            v[nb][2] = na.z * hadamard_sign_f32(col_base + 2u, params.seed);
            v[nb][3] = na.w * hadamard_sign_f32(col_base + 3u, params.seed);
            v[nb][4] = nbv.x * hadamard_sign_f32(col_base + 4u, params.seed);
            v[nb][5] = nbv.y * hadamard_sign_f32(col_base + 5u, params.seed);
            v[nb][6] = nbv.z * hadamard_sign_f32(col_base + 6u, params.seed);
            v[nb][7] = nbv.w * hadamard_sign_f32(col_base + 7u, params.seed);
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
        const float scale = row_amax / 127.0f;
        const float inv_scale = refract_safe_inv_scale_i8(row_amax);

        nb = 0u;
        for (uint g = simd_id; g < params.num_blocks; g += simd_groups, ++nb) {
            const uint col_base = g * 256u + simd_lane * 8u;
            *(device packed_char4*)(dst_row + col_base) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[nb][0] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][1] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][2] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][3] * inv_scale), -127.0f, 127.0f)));
            *(device packed_char4*)(dst_row + col_base + 4u) = packed_char4(
                static_cast<int8_t>(clamp(rint(v[nb][4] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][5] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][6] * inv_scale), -127.0f, 127.0f)),
                static_cast<int8_t>(clamp(rint(v[nb][7] * inv_scale), -127.0f, 127.0f)));
        }
        if (simd_id == 0u && simd_lane == 0u) out_scales[row] = scale;
        return;
    }

    float local_amax = 0.0f;
    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const float4 xa = float4(*(device const packed_float4*)(res_row + col_base));
        const float4 xb = float4(*(device const packed_float4*)(res_row + col_base + 4u));
        const float4 wa = float4(*(device const packed_float4*)(norm_w + col_base));
        const float4 wb = float4(*(device const packed_float4*)(norm_w + col_base + 4u));
        const float4 na = xa * inv_rms * wa;
        const float4 nbv = xb * inv_rms * wb;
        float v[8] = {
            na.x * hadamard_sign_f32(col_base + 0u, params.seed),
            na.y * hadamard_sign_f32(col_base + 1u, params.seed),
            na.z * hadamard_sign_f32(col_base + 2u, params.seed),
            na.w * hadamard_sign_f32(col_base + 3u, params.seed),
            nbv.x * hadamard_sign_f32(col_base + 4u, params.seed),
            nbv.y * hadamard_sign_f32(col_base + 5u, params.seed),
            nbv.z * hadamard_sign_f32(col_base + 6u, params.seed),
            nbv.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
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
    const float scale = row_amax / 127.0f;
    const float inv_scale = refract_safe_inv_scale_i8(row_amax);

    for (uint g = simd_id; g < params.num_blocks; g += simd_groups) {
        const uint col_base = g * 256u + simd_lane * 8u;
        const float4 xa = float4(*(device const packed_float4*)(res_row + col_base));
        const float4 xb = float4(*(device const packed_float4*)(res_row + col_base + 4u));
        const float4 wa = float4(*(device const packed_float4*)(norm_w + col_base));
        const float4 wb = float4(*(device const packed_float4*)(norm_w + col_base + 4u));
        const float4 na = xa * inv_rms * wa;
        const float4 nbv = xb * inv_rms * wb;
        float v[8] = {
            na.x * hadamard_sign_f32(col_base + 0u, params.seed),
            na.y * hadamard_sign_f32(col_base + 1u, params.seed),
            na.z * hadamard_sign_f32(col_base + 2u, params.seed),
            na.w * hadamard_sign_f32(col_base + 3u, params.seed),
            nbv.x * hadamard_sign_f32(col_base + 4u, params.seed),
            nbv.y * hadamard_sign_f32(col_base + 5u, params.seed),
            nbv.z * hadamard_sign_f32(col_base + 6u, params.seed),
            nbv.w * hadamard_sign_f32(col_base + 7u, params.seed),
        };
        fwht256_in_register(v, simd_lane);
        *(device packed_char4*)(dst_row + col_base) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[0] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[1] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[2] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[3] * inv_scale), -127.0f, 127.0f)));
        *(device packed_char4*)(dst_row + col_base + 4u) = packed_char4(
            static_cast<int8_t>(clamp(rint(v[4] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[5] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[6] * inv_scale), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(v[7] * inv_scale), -127.0f, 127.0f)));
    }
    if (simd_id == 0u && simd_lane == 0u) out_scales[row] = scale;
}

// ---------------------------------------------------------------------------
// 7b. Bandwidth-Optimal Pre-Rotated HINT8 Decode GEMVs (M=1)
//     16-byte `uint4` coalesced weight loads (512B/SG/step across 2 x 256-blocks),
//     block-major `[K/256, N]` scales folded via FMA per half-warp, zero TG memory,
//     zero threadgroup barriers -> saturates M5 Max LPDDR bandwidth!
// ---------------------------------------------------------------------------

static inline void dot_hint8_prerotated_2rows(
    device const float* x_rot_row,
    device const char* w_row0,
    device const char* w_row1,
    device const float* s_base0,
    device const float* s_base1,
    uint s_stride0,
    uint s_stride1,
    bool has_n1,
    uint num_blocks,
    uint simd_lane,
    thread float& acc0,
    thread float& acc1
) {
    acc0 = 0.0f;
    acc1 = 0.0f;
    const uint lane_in_blk = simd_lane & 15u; // 16 lanes x 16 bytes = 256 bytes (1 block)
    const uint blk_half = simd_lane >> 4;     // 0 -> block g, 1 -> block g + 1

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
            acc0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_u4[w_idx]), s0, acc0);

            if (has_n1) {
                const float s1 = s_base1[(size_t)bg * (size_t)s_stride1];
                acc1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_u4[w_idx]), s1, acc1);
            }
        }
    }
}

kernel void gemv_hint8_prerotated_f32(
    device const float* x_rot [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearW8A8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m = tg_id.y;
    if (n0 >= params.n || m >= params.m) {
        return;
    }

    const bool has_n1 = (n1 < params.n);
    device const float* x_row = x_rot + (size_t)m * (size_t)params.k;
    device const char* w_row0 = w_i8 + (size_t)n0 * (size_t)params.k;
    device const char* w_row1 = has_n1 ? (w_i8 + (size_t)n1 * (size_t)params.k) : w_row0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    dot_hint8_prerotated_2rows(
        x_row,
        w_row0,
        w_row1,
        w_scales + n0,
        has_n1 ? (w_scales + n1) : (w_scales + n0),
        params.n,
        params.n,
        has_n1,
        params.num_blocks,
        simd_lane,
        acc0,
        acc1
    );

    float total0 = simd_reduce_sum_xor(acc0);
    if (simd_lane == 0u) {
        if (params.has_bias != 0u) total0 += bias[n0];
        out[(size_t)m * (size_t)params.n + (size_t)n0] = total0;
    }
    if (has_n1) {
        float total1 = simd_reduce_sum_xor(acc1);
        if (simd_lane == 0u) {
            if (params.has_bias != 0u) total1 += bias[n1];
            out[(size_t)m * (size_t)params.n + (size_t)n1] = total1;
        }
    }
}

kernel void gemv_hint8_prerotated_add_residual_f32(
    device const float* x_rot [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* residual [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m = tg_id.y;
    if (n0 >= params.n || m >= params.m) {
        return;
    }

    const bool has_n1 = (n1 < params.n);
    device const float* x_row = x_rot + (size_t)m * (size_t)params.k;
    device const char* w_row0 = w_i8 + (size_t)n0 * (size_t)params.k;
    device const char* w_row1 = has_n1 ? (w_i8 + (size_t)n1 * (size_t)params.k) : w_row0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    dot_hint8_prerotated_2rows(
        x_row,
        w_row0,
        w_row1,
        w_scales + n0,
        has_n1 ? (w_scales + n1) : (w_scales + n0),
        params.n,
        params.n,
        has_n1,
        params.num_blocks,
        simd_lane,
        acc0,
        acc1
    );

    const size_t row_off = (size_t)m * (size_t)params.n;
    float total0 = simd_reduce_sum_xor(acc0);
    if (simd_lane == 0u) {
        if (params.has_bias != 0u) total0 += bias[n0];
        out[row_off + (size_t)n0] = residual[row_off + (size_t)n0] + total0;
    }
    if (has_n1) {
        float total1 = simd_reduce_sum_xor(acc1);
        if (simd_lane == 0u) {
            if (params.has_bias != 0u) total1 += bias[n1];
            out[row_off + (size_t)n1] = residual[row_off + (size_t)n1] + total1;
        }
    }
}

// Fused SwiGLU pre-rotated HINT8 decode GEMV: reads x_rot ONCE across gate & up rows!
kernel void gemv_hint8_prerotated_swiglu_f32(
    device const float* x_rot [[buffer(0)]],
    device const char* w_gate [[buffer(1)]],
    device const float* s_gate [[buffer(2)]],
    device const char* w_up [[buffer(3)]],
    device const float* s_up [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m = tg_id.y;
    if (n0 >= params.n || m >= params.m) {
        return;
    }

    const bool has_n1 = (n1 < params.n);
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    const size_t k_stride = (size_t)params.k;

    device const float4* x4 = reinterpret_cast<device const float4*>(x_rot + (size_t)m * k_stride);
    device const uint4* wg0_u4 = reinterpret_cast<device const uint4*>(w_gate + (size_t)n0 * k_stride);
    device const uint4* wu0_u4 = reinterpret_cast<device const uint4*>(w_up + (size_t)n0 * k_stride);
    device const uint4* wg1_u4 = reinterpret_cast<device const uint4*>(has_n1 ? (w_gate + (size_t)n1 * k_stride) : (w_gate + (size_t)n0 * k_stride));
    device const uint4* wu1_u4 = reinterpret_cast<device const uint4*>(has_n1 ? (w_up + (size_t)n1 * k_stride) : (w_up + (size_t)n0 * k_stride));

    float ag0 = 0.0f, au0 = 0.0f;
    float ag1 = 0.0f, au1 = 0.0f;

    for (uint g = 0u; g < params.num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < params.num_blocks) {
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
            const float4 xv0 = x4[x_off + 0u];
            const float4 xv1 = x4[x_off + 1u];
            const float4 xv2 = x4[x_off + 2u];
            const float4 xv3 = x4[x_off + 3u];

            const uint w_idx = (bg << 4) + lane_in_blk;
            const size_t s_off = (size_t)bg * (size_t)params.n;
            ag0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wg0_u4[w_idx]), s_gate[s_off + n0], ag0);
            au0 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wu0_u4[w_idx]), s_up[s_off + n0], au0);
            if (has_n1) {
                ag1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wg1_u4[w_idx]), s_gate[s_off + n1], ag1);
                au1 = fma(dot_f32x16_u4(xv0, xv1, xv2, xv3, wu1_u4[w_idx]), s_up[s_off + n1], au1);
            }
        }
    }

    const float g0 = simd_reduce_sum_xor(ag0);
    const float u0 = simd_reduce_sum_xor(au0);
    if (simd_lane == 0u) {
        out[(size_t)m * (size_t)params.n + (size_t)n0] = precise::divide(g0, 1.0f + exp(-g0)) * u0;
    }
    if (has_n1) {
        const float g1 = simd_reduce_sum_xor(ag1);
        const float u1 = simd_reduce_sum_xor(au1);
        if (simd_lane == 0u) {
            out[(size_t)m * (size_t)params.n + (size_t)n1] = precise::divide(g1, 1.0f + exp(-g1)) * u1;
        }
    }
}

// Single-dispatch Stacked HINT8 Pre-Rotated GEMV for [gate; up], [q; k; v], or [qkv; z; a; b].
// Reads ONE contiguous stacked weight buffer + ONE stacked scales buffer (zero extra VRAM) and
// writes directly into out0..out3 (out_mode == 0) or contiguous out0 (out_mode == 1).
kernel void gemv_hint8_prerotated_stacked_f32(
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
    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);

    const uint r0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint r1 = r0 + 1u;
    const uint m = tg_id.y;
    if (r0 >= total_n || m >= params.m) {
        return;
    }
    const bool has_r1 = (r1 < total_n);

    // Resolve slice metadata for r0
    uint s_idx0 = 0u, local_r0 = r0;
    if (r0 < n0_lim) {
        s_idx0 = 0u; local_r0 = r0;
    } else if (r0 < n1_lim) {
        s_idx0 = 1u; local_r0 = r0 - n0_lim;
    } else if (r0 < n2_lim) {
        s_idx0 = 2u; local_r0 = r0 - n1_lim;
    } else {
        s_idx0 = 3u; local_r0 = r0 - n2_lim;
    }
    const uint s_stride0 = params.slice_rows[s_idx0];
    device const float* s_base0 = s_stacked + (size_t)params.scale_offsets[s_idx0] + (size_t)local_r0;

    uint s_idx1 = s_idx0, local_r1 = local_r0;
    if (has_r1) {
        if (r1 < n0_lim) {
            s_idx1 = 0u; local_r1 = r1;
        } else if (r1 < n1_lim) {
            s_idx1 = 1u; local_r1 = r1 - n0_lim;
        } else if (r1 < n2_lim) {
            s_idx1 = 2u; local_r1 = r1 - n1_lim;
        } else {
            s_idx1 = 3u; local_r1 = r1 - n2_lim;
        }
    }
    const uint s_stride1 = params.slice_rows[s_idx1];
    device const float* s_base1 = s_stacked + (size_t)params.scale_offsets[s_idx1] + (size_t)local_r1;

    device const float* x_row = x_rot + (size_t)m * (size_t)params.k;
    device const char* w_row0 = w_stacked + (size_t)r0 * (size_t)params.k;
    device const char* w_row1 = has_r1 ? (w_stacked + (size_t)r1 * (size_t)params.k) : w_row0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    dot_hint8_prerotated_2rows(
        x_row,
        w_row0,
        w_row1,
        s_base0,
        s_base1,
        s_stride0,
        s_stride1,
        has_r1,
        params.num_blocks,
        simd_lane,
        acc0,
        acc1
    );

    const float total0 = simd_reduce_sum_xor(acc0);
    if (simd_lane == 0u) {
        if (params.out_mode != 0u) {
            out0[(size_t)m * (size_t)total_n + (size_t)r0] = total0;
        } else {
            device float* dst0 = (s_idx0 == 0u) ? out0 : ((s_idx0 == 1u) ? out1 : ((s_idx0 == 2u) ? out2 : out3));
            dst0[(size_t)m * (size_t)s_stride0 + (size_t)local_r0] = total0;
        }
    }
    if (has_r1) {
        const float total1 = simd_reduce_sum_xor(acc1);
        if (simd_lane == 0u) {
            if (params.out_mode != 0u) {
                out0[(size_t)m * (size_t)total_n + (size_t)r1] = total1;
            } else {
                device float* dst1 = (s_idx1 == 0u) ? out0 : ((s_idx1 == 1u) ? out1 : ((s_idx1 == 2u) ? out2 : out3));
                dst1[(size_t)m * (size_t)s_stride1 + (size_t)local_r1] = total1;
            }
        }
    }
}

// Per-channel (HINT8-PC) Pre-Rotated Decode GEMVs: single scale load + single multiply per row!
static inline void dot_hint8_pc_prerotated_2rows(
    device const float* x_rot_row,
    device const char* w_row0,
    device const char* w_row1,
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
            acc0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w0_u4[w_idx]);
            if (has_n1) acc1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, w1_u4[w_idx]);
        }
    }
}

kernel void gemv_hint8_pc_prerotated_f32(
    device const float* x_rot [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearW8A8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m = tg_id.y;
    if (n0 >= params.n || m >= params.m) return;

    const bool has_n1 = (n1 < params.n);
    float acc0 = 0.0f, acc1 = 0.0f;
    dot_hint8_pc_prerotated_2rows(
        x_rot + (size_t)m * (size_t)params.k,
        w_i8 + (size_t)n0 * (size_t)params.k,
        has_n1 ? (w_i8 + (size_t)n1 * (size_t)params.k) : (w_i8 + (size_t)n0 * (size_t)params.k),
        has_n1,
        params.num_blocks,
        simd_lane,
        acc0,
        acc1);

    float total0 = simd_reduce_sum_xor(acc0) * w_scales[n0];
    if (simd_lane == 0u) {
        if (params.has_bias != 0u) total0 += bias[n0];
        out[(size_t)m * (size_t)params.n + (size_t)n0] = total0;
    }
    if (has_n1) {
        float total1 = simd_reduce_sum_xor(acc1) * w_scales[n1];
        if (simd_lane == 0u) {
            if (params.has_bias != 0u) total1 += bias[n1];
            out[(size_t)m * (size_t)params.n + (size_t)n1] = total1;
        }
    }
}

kernel void gemv_hint8_pc_prerotated_small_m_f32(
    device const float* x_rot [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearW8A8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = tg_id.x * simd_groups + simd_id;
    const uint m_base = tg_id.y * 8u;
    if (n0 >= params.n || m_base >= params.m) return;
    const uint m_cnt = min(8u, params.m - m_base);
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w_i8 + (size_t)n0 * (size_t)params.k);
    const size_t k_f4 = (size_t)(params.k >> 2);
    device const float4* x4_base = reinterpret_cast<device const float4*>(x_rot + (size_t)m_base * (size_t)params.k);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = 0u; g < params.num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < params.num_blocks) {
            const uint4 wv = w0_u4[(bg << 4) + lane_in_blk];
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define H8PC_SM(COND, MI, AV) \
            if (COND) { \
                device const float4* xm = x4_base + (size_t)(MI) * k_f4 + x_off; \
                AV += dot_f32x16_u4(xm[0], xm[1], xm[2], xm[3], wv); \
            }
            H8PC_SM(true,      0u, a0); H8PC_SM(m_cnt > 1u, 1u, a1);
            H8PC_SM(m_cnt > 2u, 2u, a2); H8PC_SM(m_cnt > 3u, 3u, a3);
            H8PC_SM(m_cnt > 4u, 4u, a4); H8PC_SM(m_cnt > 5u, 5u, a5);
            H8PC_SM(m_cnt > 6u, 6u, a6); H8PC_SM(m_cnt > 7u, 7u, a7);
#undef H8PC_SM
        }
    }
    const float sc = w_scales[n0];
    const float bv = (params.has_bias != 0u) ? bias[n0] : 0.0f;
    const size_t n_u = (size_t)params.n;
#define H8PC_SM_WR(COND, MI, AV) \
    if (COND) { \
        const float v = simd_reduce_sum_xor(AV) * sc + bv; \
        if (simd_lane == 0u) out[(size_t)(m_base + (MI)) * n_u + (size_t)n0] = v; \
    }
    H8PC_SM_WR(true,      0u, a0); H8PC_SM_WR(m_cnt > 1u, 1u, a1);
    H8PC_SM_WR(m_cnt > 2u, 2u, a2); H8PC_SM_WR(m_cnt > 3u, 3u, a3);
    H8PC_SM_WR(m_cnt > 4u, 4u, a4); H8PC_SM_WR(m_cnt > 5u, 5u, a5);
    H8PC_SM_WR(m_cnt > 6u, 6u, a6); H8PC_SM_WR(m_cnt > 7u, 7u, a7);
#undef H8PC_SM_WR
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
    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);

    const uint r0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint r1 = r0 + 1u;
    const uint m = tg_id.y;
    if (r0 >= total_n || m >= params.m) return;
    const bool has_r1 = (r1 < total_n);

    uint s_idx0 = 0u, local_r0 = r0;
    if (r0 < n0_lim) { s_idx0 = 0u; local_r0 = r0; }
    else if (r0 < n1_lim) { s_idx0 = 1u; local_r0 = r0 - n0_lim; }
    else if (r0 < n2_lim) { s_idx0 = 2u; local_r0 = r0 - n1_lim; }
    else { s_idx0 = 3u; local_r0 = r0 - n2_lim; }
    const uint s_stride0 = params.slice_rows[s_idx0];
    const float sc0 = s_stacked[(size_t)params.scale_offsets[s_idx0] + (size_t)local_r0];

    uint s_idx1 = s_idx0, local_r1 = local_r0;
    if (has_r1) {
        if (r1 < n0_lim) { s_idx1 = 0u; local_r1 = r1; }
        else if (r1 < n1_lim) { s_idx1 = 1u; local_r1 = r1 - n0_lim; }
        else if (r1 < n2_lim) { s_idx1 = 2u; local_r1 = r1 - n1_lim; }
        else { s_idx1 = 3u; local_r1 = r1 - n2_lim; }
    }
    const uint s_stride1 = params.slice_rows[s_idx1];
    const float sc1 = has_r1 ? s_stacked[(size_t)params.scale_offsets[s_idx1] + (size_t)local_r1] : 0.0f;

    float acc0 = 0.0f, acc1 = 0.0f;
    dot_hint8_pc_prerotated_2rows(
        x_rot + (size_t)m * (size_t)params.k,
        w_stacked + (size_t)r0 * (size_t)params.k,
        has_r1 ? (w_stacked + (size_t)r1 * (size_t)params.k) : (w_stacked + (size_t)r0 * (size_t)params.k),
        has_r1,
        params.num_blocks,
        simd_lane,
        acc0,
        acc1);

    const float total0 = simd_reduce_sum_xor(acc0) * sc0;
    if (simd_lane == 0u) {
        if (params.out_mode != 0u) out0[(size_t)m * (size_t)total_n + (size_t)r0] = total0;
        else {
            device float* dst0 = (s_idx0 == 0u) ? out0 : ((s_idx0 == 1u) ? out1 : ((s_idx0 == 2u) ? out2 : out3));
            dst0[(size_t)m * (size_t)s_stride0 + (size_t)local_r0] = total0;
        }
    }
    if (has_r1) {
        const float total1 = simd_reduce_sum_xor(acc1) * sc1;
        if (simd_lane == 0u) {
            if (params.out_mode != 0u) out0[(size_t)m * (size_t)total_n + (size_t)r1] = total1;
            else {
                device float* dst1 = (s_idx1 == 0u) ? out0 : ((s_idx1 == 1u) ? out1 : ((s_idx1 == 2u) ? out2 : out3));
                dst1[(size_t)m * (size_t)s_stride1 + (size_t)local_r1] = total1;
            }
        }
    }
}

kernel void gemv_hint8_pc_prerotated_stacked_small_m_f32(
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
    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);

    const uint r0 = tg_id.x * simd_groups + simd_id;
    const uint m_base = tg_id.y * 8u;
    if (r0 >= total_n || m_base >= params.m) return;
    const uint m_cnt = min(8u, params.m - m_base);

    uint s_idx = 0u, local_r = r0;
    if (r0 < n0_lim) { s_idx = 0u; local_r = r0; }
    else if (r0 < n1_lim) { s_idx = 1u; local_r = r0 - n0_lim; }
    else if (r0 < n2_lim) { s_idx = 2u; local_r = r0 - n1_lim; }
    else { s_idx = 3u; local_r = r0 - n2_lim; }
    const uint s_stride = params.slice_rows[s_idx];
    const float sc = s_stacked[(size_t)params.scale_offsets[s_idx] + (size_t)local_r];

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w_stacked + (size_t)r0 * (size_t)params.k);
    const size_t k_f4 = (size_t)(params.k >> 2);
    device const float4* x4_base = reinterpret_cast<device const float4*>(x_rot + (size_t)m_base * (size_t)params.k);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = 0u; g < params.num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < params.num_blocks) {
            const uint4 wv = w0_u4[(bg << 4) + lane_in_blk];
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define H8PC_SSM(COND, MI, AV) \
            if (COND) { \
                device const float4* xm = x4_base + (size_t)(MI) * k_f4 + x_off; \
                AV += dot_f32x16_u4(xm[0], xm[1], xm[2], xm[3], wv); \
            }
            H8PC_SSM(true,      0u, a0); H8PC_SSM(m_cnt > 1u, 1u, a1);
            H8PC_SSM(m_cnt > 2u, 2u, a2); H8PC_SSM(m_cnt > 3u, 3u, a3);
            H8PC_SSM(m_cnt > 4u, 4u, a4); H8PC_SSM(m_cnt > 5u, 5u, a5);
            H8PC_SSM(m_cnt > 6u, 6u, a6); H8PC_SSM(m_cnt > 7u, 7u, a7);
#undef H8PC_SSM
        }
    }

    device float* dst = (params.out_mode != 0u)
        ? out0
        : ((s_idx == 0u) ? out0 : ((s_idx == 1u) ? out1 : ((s_idx == 2u) ? out2 : out3)));
    const size_t dst_stride = (size_t)((params.out_mode != 0u) ? total_n : s_stride);
    const size_t dst_col = (size_t)((params.out_mode != 0u) ? r0 : local_r);
#define H8PC_SSM_WR(COND, MI, AV) \
    if (COND) { \
        const float v = simd_reduce_sum_xor(AV) * sc; \
        if (simd_lane == 0u) dst[(size_t)(m_base + (MI)) * dst_stride + dst_col] = v; \
    }
    H8PC_SSM_WR(true,      0u, a0); H8PC_SSM_WR(m_cnt > 1u, 1u, a1);
    H8PC_SSM_WR(m_cnt > 2u, 2u, a2); H8PC_SSM_WR(m_cnt > 3u, 3u, a3);
    H8PC_SSM_WR(m_cnt > 4u, 4u, a4); H8PC_SSM_WR(m_cnt > 5u, 5u, a5);
    H8PC_SSM_WR(m_cnt > 6u, 6u, a6); H8PC_SSM_WR(m_cnt > 7u, 7u, a7);
#undef H8PC_SSM_WR
}

kernel void gemv_hint8_pc_prerotated_add_residual_f32(
    device const float* x_rot [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* residual [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m = tg_id.y;
    if (n0 >= params.n || m >= params.m) return;

    const bool has_n1 = (n1 < params.n);
    float acc0 = 0.0f, acc1 = 0.0f;
    dot_hint8_pc_prerotated_2rows(
        x_rot + (size_t)m * (size_t)params.k,
        w_i8 + (size_t)n0 * (size_t)params.k,
        has_n1 ? (w_i8 + (size_t)n1 * (size_t)params.k) : (w_i8 + (size_t)n0 * (size_t)params.k),
        has_n1,
        params.num_blocks,
        simd_lane,
        acc0,
        acc1);

    const size_t row_off = (size_t)m * (size_t)params.n;
    float total0 = simd_reduce_sum_xor(acc0) * w_scales[n0];
    if (simd_lane == 0u) {
        if (params.has_bias != 0u) total0 += bias[n0];
        out[row_off + (size_t)n0] = residual[row_off + (size_t)n0] + total0;
    }
    if (has_n1) {
        float total1 = simd_reduce_sum_xor(acc1) * w_scales[n1];
        if (simd_lane == 0u) {
            if (params.has_bias != 0u) total1 += bias[n1];
            out[row_off + (size_t)n1] = residual[row_off + (size_t)n1] + total1;
        }
    }
}

kernel void gemv_hint8_pc_prerotated_add_residual_small_m_f32(
    device const float* x_rot [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* residual [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = tg_id.x * simd_groups + simd_id;
    const uint m_base = tg_id.y * 8u;
    if (n0 >= params.n || m_base >= params.m) return;
    const uint m_cnt = min(8u, params.m - m_base);
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w_i8 + (size_t)n0 * (size_t)params.k);
    const size_t k_f4 = (size_t)(params.k >> 2);
    device const float4* x4_base = reinterpret_cast<device const float4*>(x_rot + (size_t)m_base * (size_t)params.k);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = 0u; g < params.num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < params.num_blocks) {
            const uint4 wv = w0_u4[(bg << 4) + lane_in_blk];
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define H8PC_AR(COND, MI, AV) \
            if (COND) { \
                device const float4* xm = x4_base + (size_t)(MI) * k_f4 + x_off; \
                AV += dot_f32x16_u4(xm[0], xm[1], xm[2], xm[3], wv); \
            }
            H8PC_AR(true,      0u, a0); H8PC_AR(m_cnt > 1u, 1u, a1);
            H8PC_AR(m_cnt > 2u, 2u, a2); H8PC_AR(m_cnt > 3u, 3u, a3);
            H8PC_AR(m_cnt > 4u, 4u, a4); H8PC_AR(m_cnt > 5u, 5u, a5);
            H8PC_AR(m_cnt > 6u, 6u, a6); H8PC_AR(m_cnt > 7u, 7u, a7);
#undef H8PC_AR
        }
    }
    const float sc = w_scales[n0];
    const float bv = (params.has_bias != 0u) ? bias[n0] : 0.0f;
    const size_t n_u = (size_t)params.n;
#define H8PC_AR_WR(COND, MI, AV) \
    if (COND) { \
        const float v = simd_reduce_sum_xor(AV) * sc + bv; \
        if (simd_lane == 0u) { \
            const size_t idx = (size_t)(m_base + (MI)) * n_u + (size_t)n0; \
            out[idx] = residual[idx] + v; \
        } \
    }
    H8PC_AR_WR(true,      0u, a0); H8PC_AR_WR(m_cnt > 1u, 1u, a1);
    H8PC_AR_WR(m_cnt > 2u, 2u, a2); H8PC_AR_WR(m_cnt > 3u, 3u, a3);
    H8PC_AR_WR(m_cnt > 4u, 4u, a4); H8PC_AR_WR(m_cnt > 5u, 5u, a5);
    H8PC_AR_WR(m_cnt > 6u, 6u, a6); H8PC_AR_WR(m_cnt > 7u, 7u, a7);
#undef H8PC_AR_WR
}

kernel void gemv_hint8_pc_prerotated_swiglu_f32(
    device const float* x_rot [[buffer(0)]],
    device const char* w_gate [[buffer(1)]],
    device const float* s_gate [[buffer(2)]],
    device const char* w_up [[buffer(3)]],
    device const float* s_up [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m = tg_id.y;
    if (n0 >= params.n || m >= params.m) return;

    const bool has_n1 = (n1 < params.n);
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    const size_t k_stride = (size_t)params.k;

    device const float4* x4 = reinterpret_cast<device const float4*>(x_rot + (size_t)m * k_stride);
    device const uint4* wg0_u4 = reinterpret_cast<device const uint4*>(w_gate + (size_t)n0 * k_stride);
    device const uint4* wu0_u4 = reinterpret_cast<device const uint4*>(w_up + (size_t)n0 * k_stride);
    device const uint4* wg1_u4 = reinterpret_cast<device const uint4*>(has_n1 ? (w_gate + (size_t)n1 * k_stride) : (w_gate + (size_t)n0 * k_stride));
    device const uint4* wu1_u4 = reinterpret_cast<device const uint4*>(has_n1 ? (w_up + (size_t)n1 * k_stride) : (w_up + (size_t)n0 * k_stride));

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint g = 0u; g < params.num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < params.num_blocks) {
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
            const float4 xv0 = x4[x_off + 0u];
            const float4 xv1 = x4[x_off + 1u];
            const float4 xv2 = x4[x_off + 2u];
            const float4 xv3 = x4[x_off + 3u];
            const uint w_idx = (bg << 4) + lane_in_blk;
            ag0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg0_u4[w_idx]);
            au0 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu0_u4[w_idx]);
            if (has_n1) {
                ag1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wg1_u4[w_idx]);
                au1 += dot_f32x16_u4(xv0, xv1, xv2, xv3, wu1_u4[w_idx]);
            }
        }
    }

    const float g0 = simd_reduce_sum_xor(ag0) * s_gate[n0];
    const float u0 = simd_reduce_sum_xor(au0) * s_up[n0];
    if (simd_lane == 0u) {
        out[(size_t)m * (size_t)params.n + (size_t)n0] = precise::divide(g0, 1.0f + exp(-g0)) * u0;
    }
    if (has_n1) {
        const float g1 = simd_reduce_sum_xor(ag1) * s_gate[n1];
        const float u1 = simd_reduce_sum_xor(au1) * s_up[n1];
        if (simd_lane == 0u) {
            out[(size_t)m * (size_t)params.n + (size_t)n1] = precise::divide(g1, 1.0f + exp(-g1)) * u1;
        }
    }
}

kernel void gemv_hint8_pc_prerotated_swiglu_small_m_f32(
    device const float* x_rot [[buffer(0)]],
    device const char* w_gate [[buffer(1)]],
    device const float* s_gate [[buffer(2)]],
    device const char* w_up [[buffer(3)]],
    device const float* s_up [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = tg_id.x * simd_groups + simd_id;
    const uint m_base = tg_id.y * 8u;
    if (n0 >= params.n || m_base >= params.m) return;
    const uint m_cnt = min(8u, params.m - m_base);
    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    const size_t k_f4 = (size_t)(params.k >> 2);
    device const uint4* wg_u4 = reinterpret_cast<device const uint4*>(w_gate + (size_t)n0 * (size_t)params.k);
    device const uint4* wu_u4 = reinterpret_cast<device const uint4*>(w_up + (size_t)n0 * (size_t)params.k);
    device const float4* x4_base = reinterpret_cast<device const float4*>(x_rot + (size_t)m_base * (size_t)params.k);

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    float au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;
    for (uint g = 0u; g < params.num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < params.num_blocks) {
            const uint w_idx = (bg << 4) + lane_in_blk;
            const uint4 wgv = wg_u4[w_idx];
            const uint4 wuv = wu_u4[w_idx];
            const uint x_off = (bg << 6) + (lane_in_blk << 2);
#define H8PC_SG(COND, MI, AG, AU) \
            if (COND) { \
                device const float4* xm = x4_base + (size_t)(MI) * k_f4 + x_off; \
                AG += dot_f32x16_u4(xm[0], xm[1], xm[2], xm[3], wgv); \
                AU += dot_f32x16_u4(xm[0], xm[1], xm[2], xm[3], wuv); \
            }
            H8PC_SG(true,      0u, ag0, au0); H8PC_SG(m_cnt > 1u, 1u, ag1, au1);
            H8PC_SG(m_cnt > 2u, 2u, ag2, au2); H8PC_SG(m_cnt > 3u, 3u, ag3, au3);
            H8PC_SG(m_cnt > 4u, 4u, ag4, au4); H8PC_SG(m_cnt > 5u, 5u, ag5, au5);
            H8PC_SG(m_cnt > 6u, 6u, ag6, au6); H8PC_SG(m_cnt > 7u, 7u, ag7, au7);
#undef H8PC_SG
        }
    }
    const float sg = s_gate[n0];
    const float su = s_up[n0];
    const size_t n_u = (size_t)params.n;
#define H8PC_SG_WR(COND, MI, AG, AU) \
    if (COND) { \
        const float gv = simd_reduce_sum_xor(AG) * sg; \
        const float uv = simd_reduce_sum_xor(AU) * su; \
        if (simd_lane == 0u) out[(size_t)(m_base + (MI)) * n_u + (size_t)n0] = precise::divide(gv, 1.0f + exp(-gv)) * uv; \
    }
    H8PC_SG_WR(true,      0u, ag0, au0); H8PC_SG_WR(m_cnt > 1u, 1u, ag1, au1);
    H8PC_SG_WR(m_cnt > 2u, 2u, ag2, au2); H8PC_SG_WR(m_cnt > 3u, 3u, ag3, au3);
    H8PC_SG_WR(m_cnt > 4u, 4u, ag4, au4); H8PC_SG_WR(m_cnt > 5u, 5u, ag5, au5);
    H8PC_SG_WR(m_cnt > 6u, 6u, ag6, au6); H8PC_SG_WR(m_cnt > 7u, 7u, ag7, au7);
#undef H8PC_SG_WR
}

// ---------------------------------------------------------------------------
// 7b-2. Register-Tiled Small-M (`2 <= M <= 8`) Pre-Rotated HINT8 GEMVs
//       Reads each `uint4` of `W_i8` ONCE per 256-block across all M rows in
//       registers, ZERO Split-K TG reduction barrier, ZERO extra VRAM, and
//       exact FP32 pre-rotated activation parity with M=1 decode!
// ---------------------------------------------------------------------------

template <uint M_CAP, bool EXACT_M>
static inline void dot_hint8_prerotated_2rows_m(
    device const float* x_rot,
    device const char* w_row0,
    device const char* w_row1,
    device const float* s_base0,
    device const float* s_base1,
    uint s_stride0,
    uint s_stride1,
    bool has_n1,
    uint m_cnt,
    uint k_dim,
    uint num_blocks,
    uint simd_lane,
    thread float (&acc0)[M_CAP],
    thread float (&acc1)[M_CAP]
) {
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < M_CAP; ++r) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }

    const uint lane_in_blk = simd_lane & 15u;
    const uint blk_half = simd_lane >> 4;
    const size_t k_vec4 = (size_t)k_dim >> 2;

    device const float4* x4 = reinterpret_cast<device const float4*>(x_rot);
    device const uint4* w0_u4 = reinterpret_cast<device const uint4*>(w_row0);
    device const uint4* w1_u4 = reinterpret_cast<device const uint4*>(w_row1);

    for (uint g = 0u; g < num_blocks; g += 2u) {
        const uint bg = g + blk_half;
        if (bg < num_blocks) {
            const uint w_idx = (bg << 4) + lane_in_blk;
            const uint4 w0_16 = w0_u4[w_idx];
            const float4 w0_a = float4(as_type<char4>(w0_16.x));
            const float4 w0_b = float4(as_type<char4>(w0_16.y));
            const float4 w0_c = float4(as_type<char4>(w0_16.z));
            const float4 w0_d = float4(as_type<char4>(w0_16.w));
            const float s0 = s_base0[(size_t)bg * (size_t)s_stride0];

            float4 w1_a = float4(0.0f), w1_b = float4(0.0f), w1_c = float4(0.0f), w1_d = float4(0.0f);
            float s1 = 0.0f;
            if (has_n1) {
                const uint4 w1_16 = w1_u4[w_idx];
                w1_a = float4(as_type<char4>(w1_16.x));
                w1_b = float4(as_type<char4>(w1_16.y));
                w1_c = float4(as_type<char4>(w1_16.z));
                w1_d = float4(as_type<char4>(w1_16.w));
                s1 = s_base1[(size_t)bg * (size_t)s_stride1];
            }

            const size_t x_off = (size_t)((bg << 6) + (lane_in_blk << 2));
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < M_CAP; ++r) {
                if (EXACT_M || r < m_cnt) {
                    device const float4* xr = x4 + (size_t)r * k_vec4 + x_off;
                    const float4 xv0 = xr[0];
                    float d0 = dot(xv0, w0_a);
                    float d1 = has_n1 ? dot(xv0, w1_a) : 0.0f;
                    const float4 xv1 = xr[1];
                    d0 += dot(xv1, w0_b);
                    if (has_n1) d1 += dot(xv1, w1_b);
                    const float4 xv2 = xr[2];
                    d0 += dot(xv2, w0_c);
                    if (has_n1) d1 += dot(xv2, w1_c);
                    const float4 xv3 = xr[3];
                    d0 += dot(xv3, w0_d);
                    if (has_n1) d1 += dot(xv3, w1_d);
                    acc0[r] = fma(d0, s0, acc0[r]);
                    if (has_n1) acc1[r] = fma(d1, s1, acc1[r]);
                }
            }
        }
    }
}

kernel void gemv_hint8_prerotated_small_m_f32(
    device const float* x_rot [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearW8A8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m_cnt = params.m;
    if (n0 >= params.n || m_cnt == 0u || m_cnt > 8u) return;

    const bool has_n1 = (n1 < params.n);
    device const char* w_row0 = w_i8 + (size_t)n0 * (size_t)params.k;
    device const char* w_row1 = has_n1 ? (w_i8 + (size_t)n1 * (size_t)params.k) : w_row0;
    const float b0 = (params.has_bias != 0u) ? bias[n0] : 0.0f;
    const float b1 = (has_n1 && params.has_bias != 0u) ? bias[n1] : 0.0f;
    const size_t n_stride = (size_t)params.n;

    if (m_cnt == 2u) {
        float acc0[2], acc1[2];
        dot_hint8_prerotated_2rows_m<2, true>(
            x_rot, w_row0, w_row1, w_scales + n0, has_n1 ? (w_scales + n1) : (w_scales + n0),
            params.n, params.n, has_n1, 2u, params.k, params.num_blocks, simd_lane, acc0, acc1);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const float t0 = simd_reduce_sum_xor(acc0[r]);
            if (simd_lane == 0u) out[(size_t)r * n_stride + (size_t)n0] = t0 + b0;
            if (has_n1) {
                const float t1 = simd_reduce_sum_xor(acc1[r]);
                if (simd_lane == 0u) out[(size_t)r * n_stride + (size_t)n1] = t1 + b1;
            }
        }
    } else if (m_cnt <= 4u) {
        float acc0[4], acc1[4];
        dot_hint8_prerotated_2rows_m<4, false>(
            x_rot, w_row0, w_row1, w_scales + n0, has_n1 ? (w_scales + n1) : (w_scales + n0),
            params.n, params.n, has_n1, m_cnt, params.k, params.num_blocks, simd_lane, acc0, acc1);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            if (r < m_cnt) {
                const float t0 = simd_reduce_sum_xor(acc0[r]);
                if (simd_lane == 0u) out[(size_t)r * n_stride + (size_t)n0] = t0 + b0;
                if (has_n1) {
                    const float t1 = simd_reduce_sum_xor(acc1[r]);
                    if (simd_lane == 0u) out[(size_t)r * n_stride + (size_t)n1] = t1 + b1;
                }
            }
        }
    } else if (m_cnt == 8u) {
        float acc0[8], acc1[8];
        dot_hint8_prerotated_2rows_m<8, true>(
            x_rot, w_row0, w_row1, w_scales + n0, has_n1 ? (w_scales + n1) : (w_scales + n0),
            params.n, params.n, has_n1, 8u, params.k, params.num_blocks, simd_lane, acc0, acc1);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            const float t0 = simd_reduce_sum_xor(acc0[r]);
            if (simd_lane == 0u) out[(size_t)r * n_stride + (size_t)n0] = t0 + b0;
            if (has_n1) {
                const float t1 = simd_reduce_sum_xor(acc1[r]);
                if (simd_lane == 0u) out[(size_t)r * n_stride + (size_t)n1] = t1 + b1;
            }
        }
    } else {
        float acc0[8], acc1[8];
        dot_hint8_prerotated_2rows_m<8, false>(
            x_rot, w_row0, w_row1, w_scales + n0, has_n1 ? (w_scales + n1) : (w_scales + n0),
            params.n, params.n, has_n1, m_cnt, params.k, params.num_blocks, simd_lane, acc0, acc1);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            if (r < m_cnt) {
                const float t0 = simd_reduce_sum_xor(acc0[r]);
                if (simd_lane == 0u) out[(size_t)r * n_stride + (size_t)n0] = t0 + b0;
                if (has_n1) {
                    const float t1 = simd_reduce_sum_xor(acc1[r]);
                    if (simd_lane == 0u) out[(size_t)r * n_stride + (size_t)n1] = t1 + b1;
                }
            }
        }
    }
}

kernel void gemv_hint8_prerotated_add_residual_small_m_f32(
    device const float* x_rot [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* residual [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m_cnt = params.m;
    if (n0 >= params.n || m_cnt == 0u || m_cnt > 8u) return;

    const bool has_n1 = (n1 < params.n);
    device const char* w_row0 = w_i8 + (size_t)n0 * (size_t)params.k;
    device const char* w_row1 = has_n1 ? (w_i8 + (size_t)n1 * (size_t)params.k) : w_row0;
    const float b0 = (params.has_bias != 0u) ? bias[n0] : 0.0f;
    const float b1 = (has_n1 && params.has_bias != 0u) ? bias[n1] : 0.0f;
    const size_t n_stride = (size_t)params.n;

    if (m_cnt == 2u) {
        float acc0[2], acc1[2];
        dot_hint8_prerotated_2rows_m<2, true>(
            x_rot, w_row0, w_row1, w_scales + n0, has_n1 ? (w_scales + n1) : (w_scales + n0),
            params.n, params.n, has_n1, 2u, params.k, params.num_blocks, simd_lane, acc0, acc1);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const size_t row_off = (size_t)r * n_stride;
            const float t0 = simd_reduce_sum_xor(acc0[r]) + b0;
            if (simd_lane == 0u) out[row_off + (size_t)n0] = residual[row_off + (size_t)n0] + t0;
            if (has_n1) {
                const float t1 = simd_reduce_sum_xor(acc1[r]) + b1;
                if (simd_lane == 0u) out[row_off + (size_t)n1] = residual[row_off + (size_t)n1] + t1;
            }
        }
    } else if (m_cnt <= 4u) {
        float acc0[4], acc1[4];
        dot_hint8_prerotated_2rows_m<4, false>(
            x_rot, w_row0, w_row1, w_scales + n0, has_n1 ? (w_scales + n1) : (w_scales + n0),
            params.n, params.n, has_n1, m_cnt, params.k, params.num_blocks, simd_lane, acc0, acc1);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            if (r < m_cnt) {
                const size_t row_off = (size_t)r * n_stride;
                const float t0 = simd_reduce_sum_xor(acc0[r]) + b0;
                if (simd_lane == 0u) out[row_off + (size_t)n0] = residual[row_off + (size_t)n0] + t0;
                if (has_n1) {
                    const float t1 = simd_reduce_sum_xor(acc1[r]) + b1;
                    if (simd_lane == 0u) out[row_off + (size_t)n1] = residual[row_off + (size_t)n1] + t1;
                }
            }
        }
    } else if (m_cnt == 8u) {
        float acc0[8], acc1[8];
        dot_hint8_prerotated_2rows_m<8, true>(
            x_rot, w_row0, w_row1, w_scales + n0, has_n1 ? (w_scales + n1) : (w_scales + n0),
            params.n, params.n, has_n1, 8u, params.k, params.num_blocks, simd_lane, acc0, acc1);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            const size_t row_off = (size_t)r * n_stride;
            const float t0 = simd_reduce_sum_xor(acc0[r]) + b0;
            if (simd_lane == 0u) out[row_off + (size_t)n0] = residual[row_off + (size_t)n0] + t0;
            if (has_n1) {
                const float t1 = simd_reduce_sum_xor(acc1[r]) + b1;
                if (simd_lane == 0u) out[row_off + (size_t)n1] = residual[row_off + (size_t)n1] + t1;
            }
        }
    } else {
        float acc0[8], acc1[8];
        dot_hint8_prerotated_2rows_m<8, false>(
            x_rot, w_row0, w_row1, w_scales + n0, has_n1 ? (w_scales + n1) : (w_scales + n0),
            params.n, params.n, has_n1, m_cnt, params.k, params.num_blocks, simd_lane, acc0, acc1);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            if (r < m_cnt) {
                const size_t row_off = (size_t)r * n_stride;
                const float t0 = simd_reduce_sum_xor(acc0[r]) + b0;
                if (simd_lane == 0u) out[row_off + (size_t)n0] = residual[row_off + (size_t)n0] + t0;
                if (has_n1) {
                    const float t1 = simd_reduce_sum_xor(acc1[r]) + b1;
                    if (simd_lane == 0u) out[row_off + (size_t)n1] = residual[row_off + (size_t)n1] + t1;
                }
            }
        }
    }
}

kernel void gemv_hint8_prerotated_swiglu_small_m_f32(
    device const float* x_rot [[buffer(0)]],
    device const char* w_gate [[buffer(1)]],
    device const float* s_gate [[buffer(2)]],
    device const char* w_up [[buffer(3)]],
    device const float* s_up [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    // 1 output row per SG = 2 weight rows (w_gate[n], w_up[n]) sharing x_rot loads in registers!
    const uint n0 = tg_id.x * simd_groups + simd_id;
    const uint m_cnt = params.m;
    if (n0 >= params.n || m_cnt == 0u || m_cnt > 8u) return;

    const size_t k_stride = (size_t)params.k;
    const size_t n_stride = (size_t)params.n;
    device const char* wg = w_gate + (size_t)n0 * k_stride;
    device const char* wu = w_up + (size_t)n0 * k_stride;

    if (m_cnt == 2u) {
        float ag[2], au[2];
        dot_hint8_prerotated_2rows_m<2, true>(
            x_rot, wg, wu, s_gate + n0, s_up + n0,
            params.n, params.n, true, 2u, params.k, params.num_blocks, simd_lane, ag, au);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const float g0 = simd_reduce_sum_xor(ag[r]);
            const float u0 = simd_reduce_sum_xor(au[r]);
            if (simd_lane == 0u) {
                out[(size_t)r * n_stride + (size_t)n0] = precise::divide(g0, 1.0f + exp(-g0)) * u0;
            }
        }
    } else if (m_cnt <= 4u) {
        float ag[4], au[4];
        dot_hint8_prerotated_2rows_m<4, false>(
            x_rot, wg, wu, s_gate + n0, s_up + n0,
            params.n, params.n, true, m_cnt, params.k, params.num_blocks, simd_lane, ag, au);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            if (r < m_cnt) {
                const float g0 = simd_reduce_sum_xor(ag[r]);
                const float u0 = simd_reduce_sum_xor(au[r]);
                if (simd_lane == 0u) {
                    out[(size_t)r * n_stride + (size_t)n0] = precise::divide(g0, 1.0f + exp(-g0)) * u0;
                }
            }
        }
    } else if (m_cnt == 8u) {
        float ag[8], au[8];
        dot_hint8_prerotated_2rows_m<8, true>(
            x_rot, wg, wu, s_gate + n0, s_up + n0,
            params.n, params.n, true, 8u, params.k, params.num_blocks, simd_lane, ag, au);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            const float g0 = simd_reduce_sum_xor(ag[r]);
            const float u0 = simd_reduce_sum_xor(au[r]);
            if (simd_lane == 0u) {
                out[(size_t)r * n_stride + (size_t)n0] = precise::divide(g0, 1.0f + exp(-g0)) * u0;
            }
        }
    } else {
        float ag[8], au[8];
        dot_hint8_prerotated_2rows_m<8, false>(
            x_rot, wg, wu, s_gate + n0, s_up + n0,
            params.n, params.n, true, m_cnt, params.k, params.num_blocks, simd_lane, ag, au);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            if (r < m_cnt) {
                const float g0 = simd_reduce_sum_xor(ag[r]);
                const float u0 = simd_reduce_sum_xor(au[r]);
                if (simd_lane == 0u) {
                    out[(size_t)r * n_stride + (size_t)n0] = precise::divide(g0, 1.0f + exp(-g0)) * u0;
                }
            }
        }
    }
}

kernel void gemv_hint8_prerotated_stacked_small_m_f32(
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
    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);

    const uint r0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint r1 = r0 + 1u;
    const uint m_cnt = params.m;
    if (r0 >= total_n || m_cnt == 0u || m_cnt > 8u) return;
    const bool has_r1 = (r1 < total_n);

    uint s_idx0 = 0u, local_r0 = r0;
    if (r0 < n0_lim) {
        s_idx0 = 0u; local_r0 = r0;
    } else if (r0 < n1_lim) {
        s_idx0 = 1u; local_r0 = r0 - n0_lim;
    } else if (r0 < n2_lim) {
        s_idx0 = 2u; local_r0 = r0 - n1_lim;
    } else {
        s_idx0 = 3u; local_r0 = r0 - n2_lim;
    }
    const uint s_stride0 = params.slice_rows[s_idx0];
    device const float* s_base0 = s_stacked + (size_t)params.scale_offsets[s_idx0] + (size_t)local_r0;
    device float* dst_base0 = (params.out_mode != 0u)
        ? (out0 + (size_t)r0)
        : (((s_idx0 == 0u) ? out0 : ((s_idx0 == 1u) ? out1 : ((s_idx0 == 2u) ? out2 : out3))) + (size_t)local_r0);
    const size_t dst_stride0 = (params.out_mode != 0u) ? (size_t)total_n : (size_t)s_stride0;

    uint s_idx1 = s_idx0, local_r1 = local_r0;
    if (has_r1) {
        if (r1 < n0_lim) {
            s_idx1 = 0u; local_r1 = r1;
        } else if (r1 < n1_lim) {
            s_idx1 = 1u; local_r1 = r1 - n0_lim;
        } else if (r1 < n2_lim) {
            s_idx1 = 2u; local_r1 = r1 - n1_lim;
        } else {
            s_idx1 = 3u; local_r1 = r1 - n2_lim;
        }
    }
    const uint s_stride1 = params.slice_rows[s_idx1];
    device const float* s_base1 = s_stacked + (size_t)params.scale_offsets[s_idx1] + (size_t)local_r1;
    device float* dst_base1 = (params.out_mode != 0u)
        ? (out0 + (size_t)r1)
        : (((s_idx1 == 0u) ? out0 : ((s_idx1 == 1u) ? out1 : ((s_idx1 == 2u) ? out2 : out3))) + (size_t)local_r1);
    const size_t dst_stride1 = (params.out_mode != 0u) ? (size_t)total_n : (size_t)s_stride1;

    device const char* w_row0 = w_stacked + (size_t)r0 * (size_t)params.k;
    device const char* w_row1 = has_r1 ? (w_stacked + (size_t)r1 * (size_t)params.k) : w_row0;

    if (m_cnt == 2u) {
        float acc0[2], acc1[2];
        dot_hint8_prerotated_2rows_m<2, true>(
            x_rot, w_row0, w_row1, s_base0, s_base1, s_stride0, s_stride1,
            has_r1, 2u, params.k, params.num_blocks, simd_lane, acc0, acc1);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const float t0 = simd_reduce_sum_xor(acc0[r]);
            if (simd_lane == 0u) dst_base0[(size_t)r * dst_stride0] = t0;
            if (has_r1) {
                const float t1 = simd_reduce_sum_xor(acc1[r]);
                if (simd_lane == 0u) dst_base1[(size_t)r * dst_stride1] = t1;
            }
        }
    } else if (m_cnt <= 4u) {
        float acc0[4], acc1[4];
        dot_hint8_prerotated_2rows_m<4, false>(
            x_rot, w_row0, w_row1, s_base0, s_base1, s_stride0, s_stride1,
            has_r1, m_cnt, params.k, params.num_blocks, simd_lane, acc0, acc1);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            if (r < m_cnt) {
                const float t0 = simd_reduce_sum_xor(acc0[r]);
                if (simd_lane == 0u) dst_base0[(size_t)r * dst_stride0] = t0;
                if (has_r1) {
                    const float t1 = simd_reduce_sum_xor(acc1[r]);
                    if (simd_lane == 0u) dst_base1[(size_t)r * dst_stride1] = t1;
                }
            }
        }
    } else if (m_cnt == 8u) {
        float acc0[8], acc1[8];
        dot_hint8_prerotated_2rows_m<8, true>(
            x_rot, w_row0, w_row1, s_base0, s_base1, s_stride0, s_stride1,
            has_r1, 8u, params.k, params.num_blocks, simd_lane, acc0, acc1);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            const float t0 = simd_reduce_sum_xor(acc0[r]);
            if (simd_lane == 0u) dst_base0[(size_t)r * dst_stride0] = t0;
            if (has_r1) {
                const float t1 = simd_reduce_sum_xor(acc1[r]);
                if (simd_lane == 0u) dst_base1[(size_t)r * dst_stride1] = t1;
            }
        }
    } else {
        float acc0[8], acc1[8];
        dot_hint8_prerotated_2rows_m<8, false>(
            x_rot, w_row0, w_row1, s_base0, s_base1, s_stride0, s_stride1,
            has_r1, m_cnt, params.k, params.num_blocks, simd_lane, acc0, acc1);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            if (r < m_cnt) {
                const float t0 = simd_reduce_sum_xor(acc0[r]);
                if (simd_lane == 0u) dst_base0[(size_t)r * dst_stride0] = t0;
                if (has_r1) {
                    const float t1 = simd_reduce_sum_xor(acc1[r]);
                    if (simd_lane == 0u) dst_base1[(size_t)r * dst_stride1] = t1;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7c. Inline-FWHT HINT8 GEMVs (zero scratch buffer required — seamless drop-in
//     for callers passing unrotated FP32 or FP16 activations directly to HINT8!)
// ---------------------------------------------------------------------------

static inline float dot_f32x8_u2(thread const float (&x)[8], uint2 w8) {
    const float4 w0 = float4(as_type<char4>(w8.x));
    const float4 w1 = float4(as_type<char4>(w8.y));
    return dot(float4(x[0], x[1], x[2], x[3]), w0) + dot(float4(x[4], x[5], x[6], x[7]), w1);
}

template <typename ActT, bool PER_CHANNEL = false>
static inline void dot_hint8_inline_2rows(
    device const ActT* x_row,
    device const char* w_row0,
    device const char* w_row1,
    device const float* w_scales,
    uint n_dim,
    uint n0,
    uint n1,
    bool has_n1,
    uint num_blocks,
    uint seed,
    uint simd_lane,
    thread float& acc0,
    thread float& acc1
) {
    acc0 = 0.0f;
    acc1 = 0.0f;
    device const uint2* w0_u2 = reinterpret_cast<device const uint2*>(w_row0);
    device const uint2* w1_u2 = reinterpret_cast<device const uint2*>(w_row1);

    for (uint g = 0u; g < num_blocks; ++g) {
        const uint col_base = g * 256u + simd_lane * 8u;
        float v[8];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            v[i] = float(x_row[col_base + i]) * hadamard_sign_f32(col_base + i, seed);
        }
        fwht256_in_register(v, simd_lane);

        const uint w_idx = (g << 5) + simd_lane; // 32 lanes x 8 bytes = 256 bytes coalesced!
        if (PER_CHANNEL) {
            acc0 += dot_f32x8_u2(v, w0_u2[w_idx]);
            if (has_n1) {
                acc1 += dot_f32x8_u2(v, w1_u2[w_idx]);
            }
        } else {
            const size_t s_off = (size_t)g * (size_t)n_dim;
            acc0 = fma(dot_f32x8_u2(v, w0_u2[w_idx]), w_scales[s_off + n0], acc0);
            if (has_n1) {
                acc1 = fma(dot_f32x8_u2(v, w1_u2[w_idx]), w_scales[s_off + n1], acc1);
            }
        }
    }
}

kernel void gemv_hint8_pc_inline_f32(
    device const float* x [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearW8A8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m = tg_id.y;
    if (n0 >= params.n || m >= params.m) return;

    const bool has_n1 = (n1 < params.n);
    device const float* x_row = x + (size_t)m * (size_t)params.k;
    device const char* w_row0 = w_i8 + (size_t)n0 * (size_t)params.k;
    device const char* w_row1 = has_n1 ? (w_i8 + (size_t)n1 * (size_t)params.k) : w_row0;

    float acc0 = 0.0f, acc1 = 0.0f;
    dot_hint8_inline_2rows<float, true>(x_row, w_row0, w_row1, w_scales, params.n, n0, n1, has_n1, params.num_blocks, params.seed, simd_lane, acc0, acc1);

    float total0 = simd_reduce_sum_xor(acc0) * w_scales[n0];
    if (simd_lane == 0u) {
        if (params.has_bias != 0u) total0 += bias[n0];
        out[(size_t)m * (size_t)params.n + (size_t)n0] = total0;
    }
    if (has_n1) {
        float total1 = simd_reduce_sum_xor(acc1) * w_scales[n1];
        if (simd_lane == 0u) {
            if (params.has_bias != 0u) total1 += bias[n1];
            out[(size_t)m * (size_t)params.n + (size_t)n1] = total1;
        }
    }
}

kernel void gemv_hint8_inline_f32(
    device const float* x [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearW8A8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m = tg_id.y;
    if (n0 >= params.n || m >= params.m) return;

    const bool has_n1 = (n1 < params.n);
    device const float* x_row = x + (size_t)m * (size_t)params.k;
    device const char* w_row0 = w_i8 + (size_t)n0 * (size_t)params.k;
    device const char* w_row1 = has_n1 ? (w_i8 + (size_t)n1 * (size_t)params.k) : w_row0;

    float acc0 = 0.0f, acc1 = 0.0f;
    dot_hint8_inline_2rows<float>(x_row, w_row0, w_row1, w_scales, params.n, n0, n1, has_n1, params.num_blocks, params.seed, simd_lane, acc0, acc1);

    float total0 = simd_reduce_sum_xor(acc0);
    if (simd_lane == 0u) {
        if (params.has_bias != 0u) total0 += bias[n0];
        out[(size_t)m * (size_t)params.n + (size_t)n0] = total0;
    }
    if (has_n1) {
        float total1 = simd_reduce_sum_xor(acc1);
        if (simd_lane == 0u) {
            if (params.has_bias != 0u) total1 += bias[n1];
            out[(size_t)m * (size_t)params.n + (size_t)n1] = total1;
        }
    }
}

kernel void gemv_hint8_inline_f16in_f32(
    device const half* x [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearW8A8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m = tg_id.y;
    if (n0 >= params.n || m >= params.m) return;

    const bool has_n1 = (n1 < params.n);
    device const half* x_row = x + (size_t)m * (size_t)params.k;
    device const char* w_row0 = w_i8 + (size_t)n0 * (size_t)params.k;
    device const char* w_row1 = has_n1 ? (w_i8 + (size_t)n1 * (size_t)params.k) : w_row0;

    float acc0 = 0.0f, acc1 = 0.0f;
    dot_hint8_inline_2rows<half>(x_row, w_row0, w_row1, w_scales, params.n, n0, n1, has_n1, params.num_blocks, params.seed, simd_lane, acc0, acc1);

    float total0 = simd_reduce_sum_xor(acc0);
    if (simd_lane == 0u) {
        if (params.has_bias != 0u) total0 += bias[n0];
        out[(size_t)m * (size_t)params.n + (size_t)n0] = total0;
    }
    if (has_n1) {
        float total1 = simd_reduce_sum_xor(acc1);
        if (simd_lane == 0u) {
            if (params.has_bias != 0u) total1 += bias[n1];
            out[(size_t)m * (size_t)params.n + (size_t)n1] = total1;
        }
    }
}

kernel void gemv_hint8_inline_add_residual_f32(
    device const float* x [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* residual [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m = tg_id.y;
    if (n0 >= params.n || m >= params.m) return;

    const bool has_n1 = (n1 < params.n);
    device const float* x_row = x + (size_t)m * (size_t)params.k;
    device const char* w_row0 = w_i8 + (size_t)n0 * (size_t)params.k;
    device const char* w_row1 = has_n1 ? (w_i8 + (size_t)n1 * (size_t)params.k) : w_row0;

    float acc0 = 0.0f, acc1 = 0.0f;
    dot_hint8_inline_2rows<float>(x_row, w_row0, w_row1, w_scales, params.n, n0, n1, has_n1, params.num_blocks, params.seed, simd_lane, acc0, acc1);

    const size_t row_off = (size_t)m * (size_t)params.n;
    float total0 = simd_reduce_sum_xor(acc0);
    if (simd_lane == 0u) {
        if (params.has_bias != 0u) total0 += bias[n0];
        out[row_off + (size_t)n0] = residual[row_off + (size_t)n0] + total0;
    }
    if (has_n1) {
        float total1 = simd_reduce_sum_xor(acc1);
        if (simd_lane == 0u) {
            if (params.has_bias != 0u) total1 += bias[n1];
            out[row_off + (size_t)n1] = residual[row_off + (size_t)n1] + total1;
        }
    }
}

kernel void gemv_hint8_inline_swiglu_f32(
    device const float* x [[buffer(0)]],
    device const char* w_gate [[buffer(1)]],
    device const float* s_gate [[buffer(2)]],
    device const char* w_up [[buffer(3)]],
    device const float* s_up [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m = tg_id.y;
    if (n0 >= params.n || m >= params.m) return;

    const bool has_n1 = (n1 < params.n);
    const size_t k_stride = (size_t)params.k;
    device const float* x_row = x + (size_t)m * k_stride;
    device const uint2* wg0_u2 = reinterpret_cast<device const uint2*>(w_gate + (size_t)n0 * k_stride);
    device const uint2* wu0_u2 = reinterpret_cast<device const uint2*>(w_up + (size_t)n0 * k_stride);
    device const uint2* wg1_u2 = reinterpret_cast<device const uint2*>(has_n1 ? (w_gate + (size_t)n1 * k_stride) : (w_gate + (size_t)n0 * k_stride));
    device const uint2* wu1_u2 = reinterpret_cast<device const uint2*>(has_n1 ? (w_up + (size_t)n1 * k_stride) : (w_up + (size_t)n0 * k_stride));

    float ag0 = 0.0f, au0 = 0.0f;
    float ag1 = 0.0f, au1 = 0.0f;
    for (uint g = 0u; g < params.num_blocks; ++g) {
        const uint col_base = g * 256u + simd_lane * 8u;
        float v[8];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            v[i] = x_row[col_base + i] * hadamard_sign_f32(col_base + i, params.seed);
        }
        fwht256_in_register(v, simd_lane);

        const uint w_idx = (g << 5) + simd_lane;
        const size_t s_off = (size_t)g * (size_t)params.n;
        ag0 = fma(dot_f32x8_u2(v, wg0_u2[w_idx]), s_gate[s_off + n0], ag0);
        au0 = fma(dot_f32x8_u2(v, wu0_u2[w_idx]), s_up[s_off + n0], au0);
        if (has_n1) {
            ag1 = fma(dot_f32x8_u2(v, wg1_u2[w_idx]), s_gate[s_off + n1], ag1);
            au1 = fma(dot_f32x8_u2(v, wu1_u2[w_idx]), s_up[s_off + n1], au1);
        }
    }

    const float g0 = simd_reduce_sum_xor(ag0);
    const float u0 = simd_reduce_sum_xor(au0);
    if (simd_lane == 0u) {
        out[(size_t)m * (size_t)params.n + (size_t)n0] = precise::divide(g0, 1.0f + exp(-g0)) * u0;
    }
    if (has_n1) {
        const float g1 = simd_reduce_sum_xor(ag1);
        const float u1 = simd_reduce_sum_xor(au1);
        if (simd_lane == 0u) {
            out[(size_t)m * (size_t)params.n + (size_t)n1] = precise::divide(g1, 1.0f + exp(-g1)) * u1;
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Native W8A8 (`int8_t x int8_t -> int32_t`) Block-Hadamard (b = 256) NAX GEMMs
//    - Layout-S (`matmul_i8_w8a8_nax_b256_layouts_f32`): 4 independent per-SG
//      32x64 tiles (zero per-block TG barriers!) + 8x8 L2 swizzle
//    - Narrow Split-K (`matmul_i8_w8a8_nax_b256_narrow_f32`, M=2..63):
//      4-SG per-SG Split-K 16x64 native int8xint8->int32 NAX for speculative verify!
//    - Inline-FWHT Narrow (`matmul_i8_hint8_inline_{f32,f16in}_f32`):
//      in-TG FWHT+i8 quantize + native W8A8 NAX with zero external scratch buffer!
// ---------------------------------------------------------------------------

// Apple10 NAX cooperative_tensor canonical layout check for `execution_simdgroup` (SG_M in {16, 32}, SG_N in {32, 64}).
// Verified once before the K-loop so Metal JIT constant-folds to `true` on M5 while keeping a 100% portable fallback.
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

static inline float4 load_scale_f4(device const float* p) {
    return float4(p[0], p[1], p[2], p[3]);
}

static inline void store_f4_aligned(device float* p, float4 v) {
    *reinterpret_cast<device float4*>(p) = v;
}

static inline void store_f4_unaligned(device float* p, float4 v) {
    p[0] = v.x;
    p[1] = v.y;
    p[2] = v.z;
    p[3] = v.w;
}

template <typename CoopT>
static inline void nax_accum_32x64_canonical(
    thread float (&acc)[64],
    thread const CoopT& cT,
    float xs_lane,
    float ws_lo,
    float ws_hi,
    ushort r0,
    ushort c0
) {
    const float xs0 = simd_shuffle(xs_lane, r0);
    const float xs1 = simd_shuffle(xs_lane, r0 + 8u);
    const float xs2 = simd_shuffle(xs_lane, r0 + 16u);
    const float xs3 = simd_shuffle(xs_lane, r0 + 24u);

    #pragma clang loop unroll(full)
    for (uint16_t nc = 0u; nc < 4u; ++nc) {
        const float ws_src = (nc < 2u) ? ws_lo : ws_hi;
        const ushort col_base = c0 + static_cast<ushort>((nc & 1u) * 16u);
        const uint16_t b0 = nc * 8u;
        const uint16_t b1 = 32u + nc * 8u;
        #pragma clang loop unroll(full)
        for (uint16_t q = 0u; q < 4u; ++q) {
            const float w = simd_shuffle(ws_src, col_base + q);
            acc[b0 + q]      = fma(float(cT[b0 + q]),      xs0 * w, acc[b0 + q]);
            acc[b0 + 4u + q] = fma(float(cT[b0 + 4u + q]), xs1 * w, acc[b0 + 4u + q]);
            acc[b1 + q]      = fma(float(cT[b1 + q]),      xs2 * w, acc[b1 + q]);
            acc[b1 + 4u + q] = fma(float(cT[b1 + 4u + q]), xs3 * w, acc[b1 + 4u + q]);
        }
    }
}

// Layout-S Native W8A8 (`int8_t x int8_t -> int32_t`) Block-256 NAX GEMM:
//   Tile: 64x128 across 4 independent SIMD-groups (2x2 grid of 32x64 per-SG `execution_simdgroup`
//   `matmul2d` tiles with static K=256 `mode::multiply`) + 8x8 L2 tile swizzle.
//   ZERO threadgroup memory, ZERO barriers, and hoisted canonical Apple10 cooperative-tensor
//   dequant (reducing 192 -> 20 `simd_shuffle`s and eliminating inner-loop coordinate queries).
kernel void matmul_i8_w8a8_nax_b256_layouts_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 128;
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;
    constexpr int BLOCK_K = 256;
    constexpr uint16_t MAX_COOP_CAP = 64u;

    const uint tiles_x = (params.n + 127u) >> 7;
    const uint tiles_y = (params.m + 63u) >> 6;
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) {
        return;
    }
    const uint2 tile = swizzle_tile_8x8(tg_id, tiles_x, tiles_y);

    const uint sg_m_idx = simd_id >> 1; // 0..1
    const uint sg_n_idx = simd_id & 1u; // 0..1
    const int block_m = static_cast<int>(tile.y) * TILE_M + static_cast<int>(sg_m_idx) * SG_M;
    const int block_n = static_cast<int>(tile.x) * TILE_N + static_cast<int>(sg_n_idx) * SG_N;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) {
        return;
    }

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        SG_M,
        SG_N,
        BLOCK_K,
        false, // transpose_left: X_i8 is [M, K]
        true,  // transpose_right: W_i8 is [N, K]
        false, // relaxed_precision
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));

    float acc[MAX_COOP_CAP];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < MAX_COOP_CAP; ++i) {
        acc[i] = 0.0f;
    }

    const bool is_interior = (block_m + SG_M <= M && block_n + SG_N <= N);

    if (is_interior) {
        auto sA0 = tA.template slice<BLOCK_K, SG_M>(0, block_m);
        auto sB0 = tB.template slice<BLOCK_K, SG_N>(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();

        if (nax_is_canonical_ct_layout<2, 4>(cT, simd_lane)) {
            const ushort r0 = static_cast<ushort>(((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u));
            const ushort c0 = static_cast<ushort>(((simd_lane & 1u) << 2) | (simd_lane & 8u));
            const size_t x_stride = (size_t)params.m;
            const size_t w_stride = (size_t)params.n;
            device const float* xs_lane_ptr = x_scales + (size_t)(block_m + static_cast<int>(simd_lane));
            device const float* ws_lane_ptr = w_scales + (size_t)(block_n + static_cast<int>(simd_lane));

            for (uint g = 0u; g < params.num_blocks; ++g) {
                const float xs_lane = *xs_lane_ptr;
                const float ws_lo = ws_lane_ptr[0];
                const float ws_hi = ws_lane_ptr[32];
                xs_lane_ptr += x_stride;
                ws_lane_ptr += w_stride;

                const int k0 = static_cast<int>(g * static_cast<uint>(BLOCK_K));
                auto sA = tA.template slice<BLOCK_K, SG_M>(k0, block_m);
                auto sB = tB.template slice<BLOCK_K, SG_N>(k0, block_n);
                op.run(sA, sB, cT);

                nax_accum_32x64_canonical(acc, cT, xs_lane, ws_lo, ws_hi, r0, c0);
            }

            float4 b0 = float4(0.0f), b1 = float4(0.0f), b2 = float4(0.0f), b3 = float4(0.0f);
            if (params.has_bias != 0u) {
                device const float* bp = bias + (size_t)(block_n + static_cast<int>(c0));
                b0 = load_scale_f4(bp);
                b1 = load_scale_f4(bp + 16);
                b2 = load_scale_f4(bp + 32);
                b3 = load_scale_f4(bp + 48);
            }
            const size_t n_u = (size_t)params.n;
            device float* out_r0 = out + (size_t)(block_m + static_cast<int>(r0)) * n_u + (size_t)(block_n + static_cast<int>(c0));
            device float* out_r1 = out_r0 + 8u * n_u;
            device float* out_r2 = out_r0 + 16u * n_u;
            device float* out_r3 = out_r0 + 24u * n_u;
            if ((params.n & 3u) == 0u) {
                store_f4_aligned(out_r0,      float4(acc[ 0], acc[ 1], acc[ 2], acc[ 3]) + b0);
                store_f4_aligned(out_r1,      float4(acc[ 4], acc[ 5], acc[ 6], acc[ 7]) + b0);
                store_f4_aligned(out_r0 + 16, float4(acc[ 8], acc[ 9], acc[10], acc[11]) + b1);
                store_f4_aligned(out_r1 + 16, float4(acc[12], acc[13], acc[14], acc[15]) + b1);
                store_f4_aligned(out_r0 + 32, float4(acc[16], acc[17], acc[18], acc[19]) + b2);
                store_f4_aligned(out_r1 + 32, float4(acc[20], acc[21], acc[22], acc[23]) + b2);
                store_f4_aligned(out_r0 + 48, float4(acc[24], acc[25], acc[26], acc[27]) + b3);
                store_f4_aligned(out_r1 + 48, float4(acc[28], acc[29], acc[30], acc[31]) + b3);
                store_f4_aligned(out_r2,      float4(acc[32], acc[33], acc[34], acc[35]) + b0);
                store_f4_aligned(out_r3,      float4(acc[36], acc[37], acc[38], acc[39]) + b0);
                store_f4_aligned(out_r2 + 16, float4(acc[40], acc[41], acc[42], acc[43]) + b1);
                store_f4_aligned(out_r3 + 16, float4(acc[44], acc[45], acc[46], acc[47]) + b1);
                store_f4_aligned(out_r2 + 32, float4(acc[48], acc[49], acc[50], acc[51]) + b2);
                store_f4_aligned(out_r3 + 32, float4(acc[52], acc[53], acc[54], acc[55]) + b2);
                store_f4_aligned(out_r2 + 48, float4(acc[56], acc[57], acc[58], acc[59]) + b3);
                store_f4_aligned(out_r3 + 48, float4(acc[60], acc[61], acc[62], acc[63]) + b3);
            } else {
                store_f4_unaligned(out_r0,      float4(acc[ 0], acc[ 1], acc[ 2], acc[ 3]) + b0);
                store_f4_unaligned(out_r1,      float4(acc[ 4], acc[ 5], acc[ 6], acc[ 7]) + b0);
                store_f4_unaligned(out_r0 + 16, float4(acc[ 8], acc[ 9], acc[10], acc[11]) + b1);
                store_f4_unaligned(out_r1 + 16, float4(acc[12], acc[13], acc[14], acc[15]) + b1);
                store_f4_unaligned(out_r0 + 32, float4(acc[16], acc[17], acc[18], acc[19]) + b2);
                store_f4_unaligned(out_r1 + 32, float4(acc[20], acc[21], acc[22], acc[23]) + b2);
                store_f4_unaligned(out_r0 + 48, float4(acc[24], acc[25], acc[26], acc[27]) + b3);
                store_f4_unaligned(out_r1 + 48, float4(acc[28], acc[29], acc[30], acc[31]) + b3);
                store_f4_unaligned(out_r2,      float4(acc[32], acc[33], acc[34], acc[35]) + b0);
                store_f4_unaligned(out_r3,      float4(acc[36], acc[37], acc[38], acc[39]) + b0);
                store_f4_unaligned(out_r2 + 16, float4(acc[40], acc[41], acc[42], acc[43]) + b1);
                store_f4_unaligned(out_r3 + 16, float4(acc[44], acc[45], acc[46], acc[47]) + b1);
                store_f4_unaligned(out_r2 + 32, float4(acc[48], acc[49], acc[50], acc[51]) + b2);
                store_f4_unaligned(out_r3 + 32, float4(acc[52], acc[53], acc[54], acc[55]) + b2);
                store_f4_unaligned(out_r2 + 48, float4(acc[56], acc[57], acc[58], acc[59]) + b3);
                store_f4_unaligned(out_r3 + 48, float4(acc[60], acc[61], acc[62], acc[63]) + b3);
            }
            return;
        }

        const uint16_t cap = cT.get_capacity();
        const uint16_t fast_cap = min(cap, MAX_COOP_CAP);

        for (uint g = 0u; g < params.num_blocks; ++g) {
            const float xs_lane = x_scales[(size_t)g * (size_t)params.m + (size_t)(block_m + static_cast<int>(simd_lane))];
            const size_t ws_base = (size_t)g * (size_t)params.n + (size_t)block_n;
            const float ws_lo = w_scales[ws_base + (size_t)simd_lane];
            const float ws_hi = w_scales[ws_base + (size_t)(simd_lane + 32u)];

            const int k0 = static_cast<int>(g * static_cast<uint>(BLOCK_K));
            auto sA = tA.template slice<BLOCK_K, SG_M>(k0, block_m);
            auto sB = tB.template slice<BLOCK_K, SG_N>(k0, block_n);
            op.run(sA, sB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < fast_cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v0 = simd_shuffle(ws_lo, c & 31u);
                const float ws_v1 = simd_shuffle(ws_hi, c & 31u);
                const float ws_v = (c < 32u) ? ws_v0 : ws_v1;
                if (valid) {
                    acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
                }
            }
            if (cap > MAX_COOP_CAP) {
                for (uint16_t i = MAX_COOP_CAP; i < cap; ++i) {
                    const bool valid = cT.is_valid_element(i);
                    auto idx = cT.get_multidimensional_index(i);
                    const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                    const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                    const float xs_v = simd_shuffle(xs_lane, r);
                    const float ws_v0 = simd_shuffle(ws_lo, c & 31u);
                    const float ws_v1 = simd_shuffle(ws_hi, c & 31u);
                    const float ws_v = (c < 32u) ? ws_v0 : ws_v1;
                    if (valid) {
                        const size_t oidx = (size_t)(block_m + idx[1]) * (size_t)params.n + (size_t)(block_n + idx[0]);
                        const float prev = (g == 0u) ? 0.0f : out[oidx];
                        out[oidx] = fma(float(cT[i]), xs_v * ws_v, prev);
                    }
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < fast_cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn = static_cast<uint>(block_n + idx[0]);
                const uint gm = static_cast<uint>(block_m + idx[1]);
                float val = acc[i];
                if (params.has_bias != 0u) {
                    val += bias[gn];
                }
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = val;
            }
        }
        if (cap > MAX_COOP_CAP && params.has_bias != 0u) {
            for (uint16_t i = MAX_COOP_CAP; i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint gn = static_cast<uint>(block_n + idx[0]);
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    out[(size_t)gm * (size_t)params.n + (size_t)gn] += bias[gn];
                }
            }
        }
    } else {
        auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8),
            dextents<int32_t, 2>(BLOCK_K, M),
            array<int32_t, 2>{1, K});
        auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8),
            dextents<int32_t, 2>(BLOCK_K, N),
            array<int32_t, 2>{1, K});
        auto mA0 = tA0.slice(0, block_m);
        auto mB0 = tB0.slice(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
        const uint16_t cap = cT.get_capacity();
        const uint16_t fast_cap = min(cap, MAX_COOP_CAP);

        const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
        const uint lane_gn_lo = static_cast<uint>(block_n) + simd_lane;
        const uint lane_gn_hi = static_cast<uint>(block_n) + simd_lane + 32u;

        for (uint g = 0u; g < params.num_blocks; ++g) {
            const float xs_lane = (lane_gm < params.m) ? x_scales[(size_t)g * (size_t)params.m + (size_t)lane_gm] : 0.0f;
            const size_t ws_row = (size_t)g * (size_t)params.n;
            const float ws_lo = (lane_gn_lo < params.n) ? w_scales[ws_row + (size_t)lane_gn_lo] : 0.0f;
            const float ws_hi = (lane_gn_hi < params.n) ? w_scales[ws_row + (size_t)lane_gn_hi] : 0.0f;

            const size_t k0 = (size_t)g * (size_t)BLOCK_K;
            auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8 + k0),
                dextents<int32_t, 2>(BLOCK_K, M),
                array<int32_t, 2>{1, K});
            auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_i8 + k0),
                dextents<int32_t, 2>(BLOCK_K, N),
                array<int32_t, 2>{1, K});
            auto mA = tAg.slice(0, block_m);
            auto mB = tBg.slice(0, block_n);
            op.run(mA, mB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < fast_cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v0 = simd_shuffle(ws_lo, c & 31u);
                const float ws_v1 = simd_shuffle(ws_hi, c & 31u);
                const float ws_v = (c < 32u) ? ws_v0 : ws_v1;
                if (valid) {
                    const uint gn = static_cast<uint>(block_n + idx[0]);
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    if (gn < params.n && gm < params.m) {
                        acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
                    }
                }
            }
            if (cap > MAX_COOP_CAP) {
                for (uint16_t i = MAX_COOP_CAP; i < cap; ++i) {
                    const bool valid = cT.is_valid_element(i);
                    auto idx = cT.get_multidimensional_index(i);
                    const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                    const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                    const float xs_v = simd_shuffle(xs_lane, r);
                    const float ws_v0 = simd_shuffle(ws_lo, c & 31u);
                    const float ws_v1 = simd_shuffle(ws_hi, c & 31u);
                    const float ws_v = (c < 32u) ? ws_v0 : ws_v1;
                    if (valid) {
                        const uint gn = static_cast<uint>(block_n + idx[0]);
                        const uint gm = static_cast<uint>(block_m + idx[1]);
                        if (gn < params.n && gm < params.m) {
                            const size_t oidx = (size_t)gm * (size_t)params.n + (size_t)gn;
                            const float prev = (g == 0u) ? 0.0f : out[oidx];
                            out[oidx] = fma(float(cT[i]), xs_v * ws_v, prev);
                        }
                    }
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < fast_cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn = static_cast<uint>(block_n + idx[0]);
                const uint gm = static_cast<uint>(block_m + idx[1]);
                if (gn < params.n && gm < params.m) {
                    float val = acc[i];
                    if (params.has_bias != 0u) {
                        val += bias[gn];
                    }
                    out[(size_t)gm * (size_t)params.n + (size_t)gn] = val;
                }
            }
        }
        if (cap > MAX_COOP_CAP && params.has_bias != 0u) {
            for (uint16_t i = MAX_COOP_CAP; i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint gn = static_cast<uint>(block_n + idx[0]);
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    if (gn < params.n && gm < params.m) {
                        out[(size_t)gm * (size_t)params.n + (size_t)gn] += bias[gn];
                    }
                }
            }
        }
    }
}

// Narrow Split-K Native W8A8 (`int8_t x int8_t -> int32_t`) NAX GEMM (M = 2..63):
//   Tile: 16x64, 4 SIMD-groups (128 threads) splitting `K/256` blocks (`g = simd_id; g += 4`)
//   with static K=256 `mode::multiply`, register `simd_shuffle` scale prefetch, ZERO barriers
//   in the K-loop, 1 deterministic final reduction across the 4 SGs, and zero external scratch!
kernel void matmul_i8_w8a8_nax_b256_narrow_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 64;
    constexpr int BLOCK_K = 256;
    constexpr uint TILE_ELEMS = 16u * 64u;
    constexpr uint16_t MAX_COOP_CAP = 64u;

    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) {
        return;
    }

    threadgroup float tg_partials[4u * TILE_ELEMS];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M,
        TILE_N,
        BLOCK_K,
        false,
        true,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    const bool has_bias_flag = ((params.has_bias & 1u) != 0u);
    const bool x_padded = ((params.has_bias & 2u) != 0u);
    const int M_tensor = x_padded ? ((M + 15) & ~15) : M;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_tensor));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));

    float acc[MAX_COOP_CAP];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < MAX_COOP_CAP; ++i) {
        acc[i] = 0.0f;
    }

    const bool is_interior = (block_m + TILE_M <= M_tensor && block_n + TILE_N <= N);

    if (is_interior) {
        auto sA0 = tA.template slice<BLOCK_K, TILE_M>(0, block_m);
        auto sB0 = tB.template slice<BLOCK_K, TILE_N>(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
        const uint16_t cap = cT.get_capacity();
        const uint16_t fast_cap = min(cap, MAX_COOP_CAP);
        const uint lane_gm = static_cast<uint>(block_m) + simd_lane;

        for (uint g = simd_id; g < params.num_blocks; g += 4u) {
            const float xs_lane = (simd_lane < 16u && lane_gm < params.m)
                ? x_scales[(size_t)g * (size_t)params.m + (size_t)lane_gm]
                : 0.0f;
            const float ws_lo = w_scales[(size_t)g * (size_t)params.n + (size_t)(block_n + static_cast<int>(simd_lane))];
            const float ws_hi = w_scales[(size_t)g * (size_t)params.n + (size_t)(block_n + static_cast<int>(simd_lane + 32u))];

            const int k0 = static_cast<int>(g * static_cast<uint>(BLOCK_K));
            auto sA = tA.template slice<BLOCK_K, TILE_M>(k0, block_m);
            auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
            op.run(sA, sB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < fast_cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v0 = simd_shuffle(ws_lo, c & 31u);
                const float ws_v1 = simd_shuffle(ws_hi, c & 31u);
                const float ws_v = (c < 32u) ? ws_v0 : ws_v1;
                if (valid) {
                    acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
                }
            }
        }

        threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < fast_cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                sg_dst[(uint)idx[1] * 64u + (uint)idx[0]] = acc[i];
            }
        }
    } else if (block_n + TILE_N <= N) {
        auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8),
            dextents<int32_t, 2>(BLOCK_K, M),
            array<int32_t, 2>{1, K});
        auto mA0 = tA0.slice(0, block_m);
        auto sB0 = tB.template slice<BLOCK_K, TILE_N>(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(sB0), int32_t>();
        const uint16_t cap = cT.get_capacity();
        const uint16_t fast_cap = min(cap, MAX_COOP_CAP);

        const uint lane_gm = static_cast<uint>(block_m) + simd_lane;

        for (uint g = simd_id; g < params.num_blocks; g += 4u) {
            const float xs_lane = (simd_lane < 16u && lane_gm < params.m)
                ? x_scales[(size_t)g * (size_t)params.m + (size_t)lane_gm]
                : 0.0f;
            const float ws_lo = w_scales[(size_t)g * (size_t)params.n + (size_t)(block_n + static_cast<int>(simd_lane))];
            const float ws_hi = w_scales[(size_t)g * (size_t)params.n + (size_t)(block_n + static_cast<int>(simd_lane + 32u))];

            const int k0 = static_cast<int>(g * static_cast<uint>(BLOCK_K));
            auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8 + (size_t)k0),
                dextents<int32_t, 2>(BLOCK_K, M),
                array<int32_t, 2>{1, K});
            auto mA = tAg.slice(0, block_m);
            auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
            op.run(mA, sB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < fast_cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v0 = simd_shuffle(ws_lo, c & 31u);
                const float ws_v1 = simd_shuffle(ws_hi, c & 31u);
                const float ws_v = (c < 32u) ? ws_v0 : ws_v1;
                if (valid) {
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    if (gm < params.m) {
                        acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
                    }
                }
            }
        }

        threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < fast_cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint r = static_cast<uint>(idx[1]);
                const uint c = static_cast<uint>(idx[0]);
                if (r < static_cast<uint>(TILE_M) && c < static_cast<uint>(TILE_N)) {
                    sg_dst[r * 64u + c] = acc[i];
                }
            }
        }
    } else {
        auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8),
            dextents<int32_t, 2>(BLOCK_K, M),
            array<int32_t, 2>{1, K});
        auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8),
            dextents<int32_t, 2>(BLOCK_K, N),
            array<int32_t, 2>{1, K});
        auto mA0 = tA0.slice(0, block_m);
        auto mB0 = tB0.slice(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
        const uint16_t cap = cT.get_capacity();
        const uint16_t fast_cap = min(cap, MAX_COOP_CAP);

        const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
        const uint lane_gn0 = static_cast<uint>(block_n) + simd_lane;
        const uint lane_gn1 = lane_gn0 + 32u;

        for (uint g = simd_id; g < params.num_blocks; g += 4u) {
            const float xs_lane = (simd_lane < 16u && lane_gm < params.m)
                ? x_scales[(size_t)g * (size_t)params.m + (size_t)lane_gm]
                : 0.0f;
            const float ws_lo = (lane_gn0 < params.n) ? w_scales[(size_t)g * (size_t)params.n + (size_t)lane_gn0] : 0.0f;
            const float ws_hi = (lane_gn1 < params.n) ? w_scales[(size_t)g * (size_t)params.n + (size_t)lane_gn1] : 0.0f;

            const size_t k0 = (size_t)g * (size_t)BLOCK_K;
            auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8 + k0),
                dextents<int32_t, 2>(BLOCK_K, M),
                array<int32_t, 2>{1, K});
            auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_i8 + k0),
                dextents<int32_t, 2>(BLOCK_K, N),
                array<int32_t, 2>{1, K});
            auto mA = tAg.slice(0, block_m);
            auto mB = tBg.slice(0, block_n);
            op.run(mA, mB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < fast_cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v0 = simd_shuffle(ws_lo, c & 31u);
                const float ws_v1 = simd_shuffle(ws_hi, c & 31u);
                const float ws_v = (c < 32u) ? ws_v0 : ws_v1;
                if (valid) {
                    const uint gn = static_cast<uint>(block_n + idx[0]);
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    if (gn < params.n && gm < params.m) {
                        acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
                    }
                }
            }
        }

        threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < fast_cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint r = static_cast<uint>(idx[1]);
                const uint c = static_cast<uint>(idx[0]);
                if (r < static_cast<uint>(TILE_M) && c < static_cast<uint>(TILE_N)) {
                    sg_dst[r * 64u + c] = acc[i];
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Deterministic fixed-order reduction across the 4 SIMD-groups (128 threads -> 8 outputs/thread).
    const uint col = tid & 63u;
    const uint row_half = tid >> 6;
    const uint gn = static_cast<uint>(block_n) + col;
    if (gn < params.n) {
        const float b = has_bias_flag ? bias[gn] : 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = row_half * 8u + i;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const uint off = r * 64u + col;
                const float total =
                    (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                    (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = total + b;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8b. Stacked Multi-Output Native W8A8 NAX GEMMs (zero extra VRAM!)
//     Operates directly on contiguous `StackedHint8Bank` (`[qkv; z; a; b]`,
//     `[q; k; v]`, `[gate; up]`), sharing activation reads & eliminating tiny
//     `N=48` launches on M5 Max! Handles arbitrary slice sizes (including
//     sub-tile splits like N=48) via per-lane scale resolution & store routing.
// ---------------------------------------------------------------------------

static inline void resolve_stacked_scale_lane(
    device const float* s_stacked,
    constant StackedHint8Params& params,
    uint n0_lim,
    uint n1_lim,
    uint n2_lim,
    uint total_n,
    uint gn,
    thread device const float*& base_out,
    thread uint& stride_out
) {
    if (gn >= total_n) {
        base_out = s_stacked;
        stride_out = 0u;
        return;
    }
    uint s_idx = 0u;
    uint local_n = gn;
    if (gn < n0_lim) {
        s_idx = 0u;
        local_n = gn;
    } else if (gn < n1_lim) {
        s_idx = 1u;
        local_n = gn - n0_lim;
    } else if (gn < n2_lim) {
        s_idx = 2u;
        local_n = gn - n1_lim;
    } else {
        s_idx = 3u;
        local_n = gn - n2_lim;
    }
    stride_out = params.slice_rows[s_idx];
    base_out = s_stacked + (size_t)params.scale_offsets[s_idx] + (size_t)local_n;
}

static inline device float* stacked_out_ptr(
    device float* out0,
    device float* out1,
    device float* out2,
    device float* out3,
    constant StackedHint8Params& params,
    uint n0_lim,
    uint n1_lim,
    uint n2_lim,
    uint total_n,
    uint gm,
    uint gn
) {
    if ((params.out_mode & 1u) != 0u) {
        return out0 + (size_t)gm * (size_t)total_n + (size_t)gn;
    }
    if (gn < n0_lim) {
        return out0 + (size_t)gm * (size_t)params.slice_rows[0] + (size_t)gn;
    } else if (gn < n1_lim) {
        return out1 + (size_t)gm * (size_t)params.slice_rows[1] + (size_t)(gn - n0_lim);
    } else if (gn < n2_lim) {
        return out2 + (size_t)gm * (size_t)params.slice_rows[2] + (size_t)(gn - n1_lim);
    } else {
        return out3 + (size_t)gm * (size_t)params.slice_rows[3] + (size_t)(gn - n2_lim);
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
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 128;
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;
    constexpr int BLOCK_K = 256;
    constexpr uint16_t MAX_COOP_CAP = 64u;

    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);

    const uint tiles_x = (total_n + 127u) >> 7;
    const uint tiles_y = (params.m + 63u) >> 6;
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) {
        return;
    }
    const uint2 tile = swizzle_tile_8x8(tg_id, tiles_x, tiles_y);

    const uint sg_m_idx = simd_id >> 1;
    const uint sg_n_idx = simd_id & 1u;
    const int block_m = static_cast<int>(tile.y) * TILE_M + static_cast<int>(sg_m_idx) * SG_M;
    const int block_n = static_cast<int>(tile.x) * TILE_N + static_cast<int>(sg_n_idx) * SG_N;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(total_n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) {
        return;
    }

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        SG_M,
        SG_N,
        BLOCK_K,
        false,
        true,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N));

    float acc[MAX_COOP_CAP];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < MAX_COOP_CAP; ++i) {
        acc[i] = 0.0f;
    }

    // Fast path: 99%+ of 32x64 SG tiles lie wholly inside one slice (matches unstacked Layout-S register footprint!).
    const uint u_block_n = static_cast<uint>(block_n);
    uint s_idx = 0u;
    uint slice_start = 0u;
    if (u_block_n < n0_lim) {
        s_idx = 0u;
        slice_start = 0u;
    } else if (u_block_n < n1_lim) {
        s_idx = 1u;
        slice_start = n0_lim;
    } else if (u_block_n < n2_lim) {
        s_idx = 2u;
        slice_start = n1_lim;
    } else {
        s_idx = 3u;
        slice_start = n2_lim;
    }
    const uint slice_n = params.slice_rows[s_idx];
    const uint local_block_n = u_block_n - slice_start;
    const bool single_slice_interior = (block_m + SG_M <= M) && (local_block_n + static_cast<uint>(SG_N) <= slice_n);

    if (single_slice_interior) {
        device const float* ws_slice = s_stacked + (size_t)params.scale_offsets[s_idx] + (size_t)local_block_n;
        auto sA0 = tA.template slice<BLOCK_K, SG_M>(0, block_m);
        auto sB0 = tB.template slice<BLOCK_K, SG_N>(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();

        if (nax_is_canonical_ct_layout<2, 4>(cT, simd_lane)) {
            const ushort r0 = static_cast<ushort>(((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u));
            const ushort c0 = static_cast<ushort>(((simd_lane & 1u) << 2) | (simd_lane & 8u));
            const size_t x_stride = (size_t)params.m;
            const size_t w_stride = (size_t)slice_n;
            device const float* xs_lane_ptr = x_scales + (size_t)(block_m + static_cast<int>(simd_lane));
            device const float* ws_lane_ptr = ws_slice + (size_t)simd_lane;

            for (uint g = 0u; g < params.num_blocks; ++g) {
                const float xs_lane = *xs_lane_ptr;
                const float ws_lo = ws_lane_ptr[0];
                const float ws_hi = ws_lane_ptr[32];
                xs_lane_ptr += x_stride;
                ws_lane_ptr += w_stride;

                const int k0 = static_cast<int>(g * static_cast<uint>(BLOCK_K));
                auto sA = tA.template slice<BLOCK_K, SG_M>(k0, block_m);
                auto sB = tB.template slice<BLOCK_K, SG_N>(k0, block_n);
                op.run(sA, sB, cT);

                nax_accum_32x64_canonical(acc, cT, xs_lane, ws_lo, ws_hi, r0, c0);
            }

            device float* dst = (params.out_mode != 0u)
                ? out0
                : ((s_idx == 0u) ? out0 : ((s_idx == 1u) ? out1 : ((s_idx == 2u) ? out2 : out3)));
            const uint dst_col_base = (params.out_mode != 0u) ? u_block_n : local_block_n;
            const size_t dst_stride = (size_t)((params.out_mode != 0u) ? total_n : slice_n);
            device float* out_r0 = dst + (size_t)(block_m + static_cast<int>(r0)) * dst_stride + (size_t)(dst_col_base + (uint)c0);
            device float* out_r1 = out_r0 + 8u * dst_stride;
            device float* out_r2 = out_r0 + 16u * dst_stride;
            device float* out_r3 = out_r0 + 24u * dst_stride;
            if ((dst_stride & 3u) == 0u && ((dst_col_base & 3u) == 0u)) {
                store_f4_aligned(out_r0,      float4(acc[ 0], acc[ 1], acc[ 2], acc[ 3]));
                store_f4_aligned(out_r1,      float4(acc[ 4], acc[ 5], acc[ 6], acc[ 7]));
                store_f4_aligned(out_r0 + 16, float4(acc[ 8], acc[ 9], acc[10], acc[11]));
                store_f4_aligned(out_r1 + 16, float4(acc[12], acc[13], acc[14], acc[15]));
                store_f4_aligned(out_r0 + 32, float4(acc[16], acc[17], acc[18], acc[19]));
                store_f4_aligned(out_r1 + 32, float4(acc[20], acc[21], acc[22], acc[23]));
                store_f4_aligned(out_r0 + 48, float4(acc[24], acc[25], acc[26], acc[27]));
                store_f4_aligned(out_r1 + 48, float4(acc[28], acc[29], acc[30], acc[31]));
                store_f4_aligned(out_r2,      float4(acc[32], acc[33], acc[34], acc[35]));
                store_f4_aligned(out_r3,      float4(acc[36], acc[37], acc[38], acc[39]));
                store_f4_aligned(out_r2 + 16, float4(acc[40], acc[41], acc[42], acc[43]));
                store_f4_aligned(out_r3 + 16, float4(acc[44], acc[45], acc[46], acc[47]));
                store_f4_aligned(out_r2 + 32, float4(acc[48], acc[49], acc[50], acc[51]));
                store_f4_aligned(out_r3 + 32, float4(acc[52], acc[53], acc[54], acc[55]));
                store_f4_aligned(out_r2 + 48, float4(acc[56], acc[57], acc[58], acc[59]));
                store_f4_aligned(out_r3 + 48, float4(acc[60], acc[61], acc[62], acc[63]));
            } else {
                store_f4_unaligned(out_r0,      float4(acc[ 0], acc[ 1], acc[ 2], acc[ 3]));
                store_f4_unaligned(out_r1,      float4(acc[ 4], acc[ 5], acc[ 6], acc[ 7]));
                store_f4_unaligned(out_r0 + 16, float4(acc[ 8], acc[ 9], acc[10], acc[11]));
                store_f4_unaligned(out_r1 + 16, float4(acc[12], acc[13], acc[14], acc[15]));
                store_f4_unaligned(out_r0 + 32, float4(acc[16], acc[17], acc[18], acc[19]));
                store_f4_unaligned(out_r1 + 32, float4(acc[20], acc[21], acc[22], acc[23]));
                store_f4_unaligned(out_r0 + 48, float4(acc[24], acc[25], acc[26], acc[27]));
                store_f4_unaligned(out_r1 + 48, float4(acc[28], acc[29], acc[30], acc[31]));
                store_f4_unaligned(out_r2,      float4(acc[32], acc[33], acc[34], acc[35]));
                store_f4_unaligned(out_r3,      float4(acc[36], acc[37], acc[38], acc[39]));
                store_f4_unaligned(out_r2 + 16, float4(acc[40], acc[41], acc[42], acc[43]));
                store_f4_unaligned(out_r3 + 16, float4(acc[44], acc[45], acc[46], acc[47]));
                store_f4_unaligned(out_r2 + 32, float4(acc[48], acc[49], acc[50], acc[51]));
                store_f4_unaligned(out_r3 + 32, float4(acc[52], acc[53], acc[54], acc[55]));
                store_f4_unaligned(out_r2 + 48, float4(acc[56], acc[57], acc[58], acc[59]));
                store_f4_unaligned(out_r3 + 48, float4(acc[60], acc[61], acc[62], acc[63]));
            }
            return;
        }

        const uint16_t cap = cT.get_capacity();
        const uint16_t fast_cap = min(cap, MAX_COOP_CAP);

        for (uint g = 0u; g < params.num_blocks; ++g) {
            const float xs_lane = x_scales[(size_t)g * (size_t)params.m + (size_t)(block_m + static_cast<int>(simd_lane))];
            const size_t ws_base = (size_t)g * (size_t)slice_n;
            const float ws_lo = ws_slice[ws_base + (size_t)simd_lane];
            const float ws_hi = ws_slice[ws_base + (size_t)(simd_lane + 32u)];

            const int k0 = static_cast<int>(g * static_cast<uint>(BLOCK_K));
            auto sA = tA.template slice<BLOCK_K, SG_M>(k0, block_m);
            auto sB = tB.template slice<BLOCK_K, SG_N>(k0, block_n);
            op.run(sA, sB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < fast_cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v0 = simd_shuffle(ws_lo, c & 31u);
                const float ws_v1 = simd_shuffle(ws_hi, c & 31u);
                const float ws_v = (c < 32u) ? ws_v0 : ws_v1;
                if (valid) {
                    acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
                }
            }
            if (cap > MAX_COOP_CAP) {
                device float* dst_fb = (params.out_mode != 0u)
                    ? out0
                    : ((s_idx == 0u) ? out0 : ((s_idx == 1u) ? out1 : ((s_idx == 2u) ? out2 : out3)));
                const uint dst_col0 = (params.out_mode != 0u) ? u_block_n : local_block_n;
                const uint dst_str = (params.out_mode != 0u) ? total_n : slice_n;
                for (uint16_t i = MAX_COOP_CAP; i < cap; ++i) {
                    const bool valid = cT.is_valid_element(i);
                    auto idx = cT.get_multidimensional_index(i);
                    const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                    const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                    const float xs_v = simd_shuffle(xs_lane, r);
                    const float ws_v0 = simd_shuffle(ws_lo, c & 31u);
                    const float ws_v1 = simd_shuffle(ws_hi, c & 31u);
                    const float ws_v = (c < 32u) ? ws_v0 : ws_v1;
                    if (valid) {
                        const size_t oidx = (size_t)(block_m + idx[1]) * (size_t)dst_str + (size_t)(dst_col0 + static_cast<uint>(idx[0]));
                        const float prev = (g == 0u) ? 0.0f : dst_fb[oidx];
                        dst_fb[oidx] = fma(float(cT[i]), xs_v * ws_v, prev);
                    }
                }
            }
        }

        device float* dst = (params.out_mode != 0u)
            ? out0
            : ((s_idx == 0u) ? out0 : ((s_idx == 1u) ? out1 : ((s_idx == 2u) ? out2 : out3)));
        const uint dst_col_base = (params.out_mode != 0u) ? u_block_n : local_block_n;
        const uint dst_stride = (params.out_mode != 0u) ? total_n : slice_n;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < fast_cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn_out = dst_col_base + static_cast<uint>(idx[0]);
                const uint gm = static_cast<uint>(block_m + idx[1]);
                dst[(size_t)gm * (size_t)dst_stride + (size_t)gn_out] = acc[i];
            }
        }
    } else {
        const uint lane_gn_lo = u_block_n + simd_lane;
        const uint lane_gn_hi = lane_gn_lo + 32u;
        device const float* ws_base_lo = s_stacked;
        device const float* ws_base_hi = s_stacked;
        uint ws_stride_lo = 0u;
        uint ws_stride_hi = 0u;
        resolve_stacked_scale_lane(s_stacked, params, n0_lim, n1_lim, n2_lim, total_n, lane_gn_lo, ws_base_lo, ws_stride_lo);
        resolve_stacked_scale_lane(s_stacked, params, n0_lim, n1_lim, n2_lim, total_n, lane_gn_hi, ws_base_hi, ws_stride_hi);

        auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8),
            dextents<int32_t, 2>(BLOCK_K, M),
            array<int32_t, 2>{1, K});
        auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_stacked),
            dextents<int32_t, 2>(BLOCK_K, N),
            array<int32_t, 2>{1, K});
        auto mA0 = tA0.slice(0, block_m);
        auto mB0 = tB0.slice(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
        const uint16_t cap = cT.get_capacity();
        const uint16_t fast_cap = min(cap, MAX_COOP_CAP);

        const uint lane_gm = static_cast<uint>(block_m) + simd_lane;

        for (uint g = 0u; g < params.num_blocks; ++g) {
            const float xs_lane = (lane_gm < params.m) ? x_scales[(size_t)g * (size_t)params.m + (size_t)lane_gm] : 0.0f;
            const float ws_lo = (lane_gn_lo < total_n) ? ws_base_lo[(size_t)g * (size_t)ws_stride_lo] : 0.0f;
            const float ws_hi = (lane_gn_hi < total_n) ? ws_base_hi[(size_t)g * (size_t)ws_stride_hi] : 0.0f;

            const size_t k0 = (size_t)g * (size_t)BLOCK_K;
            auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8 + k0),
                dextents<int32_t, 2>(BLOCK_K, M),
                array<int32_t, 2>{1, K});
            auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_stacked + k0),
                dextents<int32_t, 2>(BLOCK_K, N),
                array<int32_t, 2>{1, K});
            auto mA = tAg.slice(0, block_m);
            auto mB = tBg.slice(0, block_n);
            op.run(mA, mB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < fast_cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v0 = simd_shuffle(ws_lo, c & 31u);
                const float ws_v1 = simd_shuffle(ws_hi, c & 31u);
                const float ws_v = (c < 32u) ? ws_v0 : ws_v1;
                if (valid) {
                    const uint gn = static_cast<uint>(block_n + idx[0]);
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    if (gn < total_n && gm < params.m) {
                        acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
                    }
                }
            }
            if (cap > MAX_COOP_CAP) {
                for (uint16_t i = MAX_COOP_CAP; i < cap; ++i) {
                    const bool valid = cT.is_valid_element(i);
                    auto idx = cT.get_multidimensional_index(i);
                    const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                    const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                    const float xs_v = simd_shuffle(xs_lane, r);
                    const float ws_v0 = simd_shuffle(ws_lo, c & 31u);
                    const float ws_v1 = simd_shuffle(ws_hi, c & 31u);
                    const float ws_v = (c < 32u) ? ws_v0 : ws_v1;
                    if (valid) {
                        const uint gn = static_cast<uint>(block_n + idx[0]);
                        const uint gm = static_cast<uint>(block_m + idx[1]);
                        if (gn < total_n && gm < params.m) {
                            device float* dst = stacked_out_ptr(out0, out1, out2, out3, params, n0_lim, n1_lim, n2_lim, total_n, gm, gn);
                            const float prev = (g == 0u) ? 0.0f : *dst;
                            *dst = fma(float(cT[i]), xs_v * ws_v, prev);
                        }
                    }
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < fast_cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn = static_cast<uint>(block_n + idx[0]);
                const uint gm = static_cast<uint>(block_m + idx[1]);
                if (gn < total_n && gm < params.m) {
                    *stacked_out_ptr(out0, out1, out2, out3, params, n0_lim, n1_lim, n2_lim, total_n, gm, gn) = acc[i];
                }
            }
        }
    }
}

kernel void matmul_i8_w8a8_nax_b256_narrow_stacked4_f32(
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
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = 256;
    constexpr uint NUM_SGS = 8u;
    constexpr uint TILE_ELEMS = 16u * 32u;
    constexpr uint16_t MAX_COOP_CAP = 32u;

    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);

    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(total_n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) {
        return;
    }

    const uint lane_gn_lo = static_cast<uint>(block_n) + simd_lane;
    device const float* ws_base_lo = s_stacked;
    uint ws_stride_lo = 0u;
    resolve_stacked_scale_lane(s_stacked, params, n0_lim, n1_lim, n2_lim, total_n, lane_gn_lo, ws_base_lo, ws_stride_lo);

    threadgroup float tg_partials[NUM_SGS * TILE_ELEMS];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M,
        TILE_N,
        BLOCK_K,
        false,
        true,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    const bool x_padded = ((params.out_mode & 2u) != 0u);
    const int M_tensor = x_padded ? ((M + 15) & ~15) : M;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_tensor));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N));

    float acc[MAX_COOP_CAP];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < MAX_COOP_CAP; ++i) {
        acc[i] = 0.0f;
    }

    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const bool is_interior = (block_m + TILE_M <= M_tensor && block_n + TILE_N <= N);

    if (is_interior) {
        auto sA0 = tA.template slice<BLOCK_K, TILE_M>(0, block_m);
        auto sB0 = tB.template slice<BLOCK_K, TILE_N>(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
        const uint16_t fast_cap = min(cT.get_capacity(), MAX_COOP_CAP);

        for (uint g = simd_id; g < params.num_blocks; g += NUM_SGS) {
            const float xs_lane = (simd_lane < 16u && lane_gm < params.m)
                ? x_scales[(size_t)g * (size_t)params.m + (size_t)lane_gm]
                : 0.0f;
            const float ws_lo = ws_base_lo[(size_t)g * (size_t)ws_stride_lo];

            const int k0 = static_cast<int>(g * static_cast<uint>(BLOCK_K));
            auto sA = tA.template slice<BLOCK_K, TILE_M>(k0, block_m);
            auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
            op.run(sA, sB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < fast_cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v = simd_shuffle(ws_lo, c);
                if (valid) {
                    acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
                }
            }
        }

        threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < fast_cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                sg_dst[(uint)idx[1] * 32u + (uint)idx[0]] = acc[i];
            }
        }
    } else if (block_n + TILE_N <= N) {
        auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8),
            dextents<int32_t, 2>(BLOCK_K, M),
            array<int32_t, 2>{1, K});
        auto mA0 = tA0.slice(0, block_m);
        auto sB0 = tB.template slice<BLOCK_K, TILE_N>(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(sB0), int32_t>();
        const uint16_t fast_cap = min(cT.get_capacity(), MAX_COOP_CAP);

        for (uint g = simd_id; g < params.num_blocks; g += NUM_SGS) {
            const float xs_lane = (simd_lane < 16u && lane_gm < params.m)
                ? x_scales[(size_t)g * (size_t)params.m + (size_t)lane_gm]
                : 0.0f;
            const float ws_lo = ws_base_lo[(size_t)g * (size_t)ws_stride_lo];

            const int k0 = static_cast<int>(g * static_cast<uint>(BLOCK_K));
            auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8 + (size_t)k0),
                dextents<int32_t, 2>(BLOCK_K, M),
                array<int32_t, 2>{1, K});
            auto mA = tAg.slice(0, block_m);
            auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
            op.run(mA, sB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < fast_cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v = simd_shuffle(ws_lo, c);
                if (valid) {
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    if (gm < params.m) {
                        acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
                    }
                }
            }
        }

        threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < fast_cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint r = static_cast<uint>(idx[1]);
                const uint c = static_cast<uint>(idx[0]);
                if (r < 16u && c < 32u) {
                    sg_dst[r * 32u + c] = acc[i];
                }
            }
        }
    } else {
        auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8),
            dextents<int32_t, 2>(BLOCK_K, M),
            array<int32_t, 2>{1, K});
        auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_stacked),
            dextents<int32_t, 2>(BLOCK_K, N),
            array<int32_t, 2>{1, K});
        auto mA0 = tA0.slice(0, block_m);
        auto mB0 = tB0.slice(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
        const uint16_t fast_cap = min(cT.get_capacity(), MAX_COOP_CAP);

        for (uint g = simd_id; g < params.num_blocks; g += NUM_SGS) {
            const float xs_lane = (simd_lane < 16u && lane_gm < params.m)
                ? x_scales[(size_t)g * (size_t)params.m + (size_t)lane_gm]
                : 0.0f;
            const float ws_lo = (lane_gn_lo < total_n) ? ws_base_lo[(size_t)g * (size_t)ws_stride_lo] : 0.0f;

            const size_t k0 = (size_t)g * (size_t)BLOCK_K;
            auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8 + k0),
                dextents<int32_t, 2>(BLOCK_K, M),
                array<int32_t, 2>{1, K});
            auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_stacked + k0),
                dextents<int32_t, 2>(BLOCK_K, N),
                array<int32_t, 2>{1, K});
            auto mA = tAg.slice(0, block_m);
            auto mB = tBg.slice(0, block_n);
            op.run(mA, mB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < fast_cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v = simd_shuffle(ws_lo, c);
                if (valid) {
                    const uint gn = static_cast<uint>(block_n + idx[0]);
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    if (gn < total_n && gm < params.m) {
                        acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
                    }
                }
            }
        }

        threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < fast_cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint r = static_cast<uint>(idx[1]);
                const uint c = static_cast<uint>(idx[0]);
                if (r < 16u && c < 32u) {
                    sg_dst[r * 32u + c] = acc[i];
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Deterministic tree reduction across 8 SIMD-groups (256 threads -> 2 outputs/thread).
    const uint col = tid & 31u;
    const uint row0 = tid >> 5;
    const uint gn = static_cast<uint>(block_n) + col;
    if (gn < total_n) {
        device float* dst_col_base;
        uint dst_stride;
        if ((params.out_mode & 1u) != 0u) {
            dst_col_base = out0 + (size_t)gn;
            dst_stride = total_n;
        } else if (gn < n0_lim) {
            dst_col_base = out0 + (size_t)gn;
            dst_stride = params.slice_rows[0];
        } else if (gn < n1_lim) {
            dst_col_base = out1 + (size_t)(gn - n0_lim);
            dst_stride = params.slice_rows[1];
        } else if (gn < n2_lim) {
            dst_col_base = out2 + (size_t)(gn - n1_lim);
            dst_stride = params.slice_rows[2];
        } else {
            dst_col_base = out3 + (size_t)(gn - n2_lim);
            dst_stride = params.slice_rows[3];
        }
        #pragma clang loop unroll(full)
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            const uint r = row0 + half_i * 8u;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const uint off = r * 32u + col;
                const float s03 = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                                  (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                const float s47 = (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                                  (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                dst_col_base[(size_t)gm * (size_t)dst_stride] = s03 + s47;
            }
        }
    }
}

// 8-SG Split-K 16x32 Narrow W8A8 NAX GEMM (2x TG count on N=5120 projections like mlp_down/out_proj/o_proj)
// with optional fused residual add and static-slice padded-M fast path (`has_bias & 2u`).
template <bool ADD_RESIDUAL>
static inline void matmul_i8_w8a8_nax_b256_narrow_16x32_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* w_i8,
    device const float* w_scales,
    device const float* bias,
    device const float* residual,
    device float* out,
    constant LinearW8A8Params& params,
    threadgroup float* tg_partials,
    uint2 tg_id,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = 256;
    constexpr uint NUM_SGS = 8u;
    constexpr uint TILE_ELEMS = 16u * 32u;
    constexpr uint16_t MAX_COOP_CAP = 32u;

    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) {
        return;
    }

    const bool has_bias_flag = ((params.has_bias & 1u) != 0u);
    const bool x_padded = ((params.has_bias & 2u) != 0u);
    const int M_tensor = x_padded ? ((M + 15) & ~15) : M;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M,
        TILE_N,
        BLOCK_K,
        false,
        true,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_tensor));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));

    float acc[MAX_COOP_CAP];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < MAX_COOP_CAP; ++i) {
        acc[i] = 0.0f;
    }

    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const bool is_interior = (block_m + TILE_M <= M_tensor && block_n + TILE_N <= N);

    if (is_interior) {
        auto sA0 = tA.template slice<BLOCK_K, TILE_M>(0, block_m);
        auto sB0 = tB.template slice<BLOCK_K, TILE_N>(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
        const uint16_t fast_cap = min(cT.get_capacity(), MAX_COOP_CAP);

        for (uint g = simd_id; g < params.num_blocks; g += NUM_SGS) {
            const float xs_lane = (simd_lane < 16u && lane_gm < params.m)
                ? x_scales[(size_t)g * (size_t)params.m + (size_t)lane_gm]
                : 0.0f;
            const float ws_lo = w_scales[(size_t)g * (size_t)params.n + (size_t)(block_n + static_cast<int>(simd_lane))];

            const int k0 = static_cast<int>(g * static_cast<uint>(BLOCK_K));
            auto sA = tA.template slice<BLOCK_K, TILE_M>(k0, block_m);
            auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
            op.run(sA, sB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < fast_cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v = simd_shuffle(ws_lo, c);
                if (valid) {
                    acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
                }
            }
        }

        threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < fast_cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                sg_dst[(uint)idx[1] * 32u + (uint)idx[0]] = acc[i];
            }
        }
    } else if (block_n + TILE_N <= N) {
        auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8),
            dextents<int32_t, 2>(BLOCK_K, M),
            array<int32_t, 2>{1, K});
        auto mA0 = tA0.slice(0, block_m);
        auto sB0 = tB.template slice<BLOCK_K, TILE_N>(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(sB0), int32_t>();
        const uint16_t fast_cap = min(cT.get_capacity(), MAX_COOP_CAP);

        for (uint g = simd_id; g < params.num_blocks; g += NUM_SGS) {
            const float xs_lane = (simd_lane < 16u && lane_gm < params.m)
                ? x_scales[(size_t)g * (size_t)params.m + (size_t)lane_gm]
                : 0.0f;
            const float ws_lo = w_scales[(size_t)g * (size_t)params.n + (size_t)(block_n + static_cast<int>(simd_lane))];

            const int k0 = static_cast<int>(g * static_cast<uint>(BLOCK_K));
            auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8 + (size_t)k0),
                dextents<int32_t, 2>(BLOCK_K, M),
                array<int32_t, 2>{1, K});
            auto mA = tAg.slice(0, block_m);
            auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
            op.run(mA, sB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < fast_cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v = simd_shuffle(ws_lo, c);
                if (valid) {
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    if (gm < params.m) {
                        acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
                    }
                }
            }
        }

        threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < fast_cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint r = static_cast<uint>(idx[1]);
                const uint c = static_cast<uint>(idx[0]);
                if (r < 16u && c < 32u) {
                    sg_dst[r * 32u + c] = acc[i];
                }
            }
        }
    } else {
        auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8),
            dextents<int32_t, 2>(BLOCK_K, M),
            array<int32_t, 2>{1, K});
        auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8),
            dextents<int32_t, 2>(BLOCK_K, N),
            array<int32_t, 2>{1, K});
        auto mA0 = tA0.slice(0, block_m);
        auto mB0 = tB0.slice(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
        const uint16_t fast_cap = min(cT.get_capacity(), MAX_COOP_CAP);
        const uint lane_gn = static_cast<uint>(block_n) + simd_lane;

        for (uint g = simd_id; g < params.num_blocks; g += NUM_SGS) {
            const float xs_lane = (simd_lane < 16u && lane_gm < params.m)
                ? x_scales[(size_t)g * (size_t)params.m + (size_t)lane_gm]
                : 0.0f;
            const float ws_lo = (lane_gn < params.n)
                ? w_scales[(size_t)g * (size_t)params.n + (size_t)lane_gn]
                : 0.0f;

            const size_t k0 = (size_t)g * (size_t)BLOCK_K;
            auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8 + k0),
                dextents<int32_t, 2>(BLOCK_K, M),
                array<int32_t, 2>{1, K});
            auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_i8 + k0),
                dextents<int32_t, 2>(BLOCK_K, N),
                array<int32_t, 2>{1, K});
            auto mA = tAg.slice(0, block_m);
            auto mB = tBg.slice(0, block_n);
            op.run(mA, mB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < fast_cap; ++i) {
                const bool valid = cT.is_valid_element(i);
                auto idx = cT.get_multidimensional_index(i);
                const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v = simd_shuffle(ws_lo, c);
                if (valid) {
                    const uint gn = static_cast<uint>(block_n + idx[0]);
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    if (gn < params.n && gm < params.m) {
                        acc[i] = fma(float(cT[i]), xs_v * ws_v, acc[i]);
                    }
                }
            }
        }

        threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < fast_cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint r = static_cast<uint>(idx[1]);
                const uint c = static_cast<uint>(idx[0]);
                if (r < 16u && c < 32u) {
                    sg_dst[r * 32u + c] = acc[i];
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 256 threads reduce 512 elements (2 outputs/thread) in deterministic tree order.
    const uint col = tid & 31u;
    const uint row0 = tid >> 5; // 0..7
    const uint gn = static_cast<uint>(block_n) + col;
    if (gn < params.n) {
        const float b = has_bias_flag ? bias[gn] : 0.0f;
        #pragma clang loop unroll(full)
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            const uint r = row0 + half_i * 8u;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const uint off = r * 32u + col;
                const float s03 = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                                  (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                const float s47 = (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                                  (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                const size_t out_idx = (size_t)gm * (size_t)params.n + (size_t)gn;
                float val = (s03 + s47) + b;
                if (ADD_RESIDUAL) {
                    val += residual[out_idx];
                }
                out[out_idx] = val;
            }
        }
    }
}

kernel void matmul_i8_w8a8_nax_b256_narrow_16x32_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 16u * 32u];
    matmul_i8_w8a8_nax_b256_narrow_16x32_impl<false>(
        x_i8, x_scales, w_i8, w_scales, bias, out, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_w8a8_nax_b256_narrow_add_residual_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device const float* residual [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant LinearW8A8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 16u * 32u];
    matmul_i8_w8a8_nax_b256_narrow_16x32_impl<true>(
        x_i8, x_scales, w_i8, w_scales, bias, residual, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

// Inline-FWHT Native W8A8 NAX GEMM (zero external scratch buffer!):
// Cooperatively rotates & quantizes each [16, 256] activation tile (from FP32 or FP16) into
// 4 KB of threadgroup memory, then executes native int8xint8->int32 NAX matmul2d against HINT8 weights.
template <typename ActT>
static inline void hint8_inline_rotate(device const ActT* row, uint col, uint seed, uint lane, thread float (&v)[8]) {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) v[i] = float(row[col + i]) * hadamard_sign_f32(col + i, seed);
    fwht256_in_register(v, lane);
}

template <typename ActT, bool PER_CHANNEL = false, typename Acc = float>
static inline void matmul_i8_hint8_inline_impl(
    device const ActT* x,
    device const int8_t* w_i8,
    device const float* w_scales,
    device const float* bias,
    device float* out,
    constant LinearW8A8Params& params,
    threadgroup int8_t* tx_i8,
    threadgroup float* xs_tg,
    threadgroup float* ws_tg,
    uint2 tg_id,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 64;
    constexpr int BLOCK_K = 256;
    constexpr uint16_t MAX_COOP_CAP = 64u;

    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) {
        return;
    }

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M,
        TILE_N,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<threadgroup int8_t, extents<int32_t, BLOCK_K, TILE_M>, tensor_inline>(
        tx_i8, extents<int32_t, BLOCK_K, TILE_M>());

    // PC has one activation scale over all K. Compute it once per tile, including the N tail.
    float row_inv[4];
    if (PER_CHANNEL) {
        for (uint r = simd_id; r < 16u; r += 4u) {
            const uint gm = uint(block_m) + r;
            float peak = 0.0f;
            if (gm < params.m) {
                for (uint g = 0u; g < params.num_blocks; ++g) {
                    float v[8];
                    hint8_inline_rotate(x + size_t(gm) * params.k, g * 256u + simd_lane * 8u, params.seed, simd_lane, v);
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 8u; ++i) peak = max(peak, fabs(v[i]));
                }
            }
            peak = simd_max(peak);
            row_inv[r / 4u] = refract_safe_inv_scale_i8(peak);
            if (simd_lane == 0u) xs_tg[r] = peak / 127.0f;
        }
    }

    Acc acc[MAX_COOP_CAP];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < MAX_COOP_CAP; ++i) {
        acc[i] = 0.0f;
    }

    const bool n_interior = (block_n + TILE_N <= N);
    auto tB_full = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));

    if (n_interior) {
        auto sB0 = tB_full.template slice<BLOCK_K, TILE_N>(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(sB0), int32_t>();
        const uint16_t cap = cT.get_capacity();
        const uint16_t fast_cap = min(cap, MAX_COOP_CAP);

        if (PER_CHANNEL && tid < static_cast<uint>(TILE_N)) {
            ws_tg[tid] = w_scales[(size_t)(block_n + static_cast<int>(tid))];
        }
        for (uint g = 0u; g < params.num_blocks; ++g) {
            if (!PER_CHANNEL && tid < static_cast<uint>(TILE_N)) {
                ws_tg[tid] = w_scales[(size_t)g * (size_t)params.n + (size_t)(block_n + static_cast<int>(tid))];
            }
            // 4 SGs each rotate & quantize 4 rows of the 16-row tile
            for (uint r = simd_id; r < static_cast<uint>(TILE_M); r += 4u) {
                const uint gm = static_cast<uint>(block_m) + r;
                const uint col_base = g * 256u + simd_lane * 8u;
                float v[8];
                if (gm < params.m) {
                    hint8_inline_rotate(x + size_t(gm) * params.k, col_base, params.seed, simd_lane, v);
                    float local_max = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 8u; ++i) local_max = max(local_max, fabs(v[i]));
                    const float block_max = simd_max(local_max);
                    const float scale = (block_max > 0.0f) ? precise::divide(block_max, 127.0f) : 0.0f;
                    const float inv_scale = PER_CHANNEL ? row_inv[r / 4u] : refract_safe_inv_scale_i8(block_max);
                    if (!PER_CHANNEL && simd_lane == 0u) xs_tg[r] = scale;
                    const uint dst_off = r * 256u + simd_lane * 8u;
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 8u; ++i) {
                        tx_i8[dst_off + i] = static_cast<int8_t>(clamp(rint(v[i] * inv_scale), -127.0f, 127.0f));
                    }
                } else {
                    if (simd_lane == 0u) xs_tg[r] = 0.0f;
                    const uint dst_off = r * 256u + simd_lane * 8u;
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 8u; ++i) tx_i8[dst_off + i] = 0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int k0 = static_cast<int>(g * static_cast<uint>(BLOCK_K));
            auto sB = tB_full.template slice<BLOCK_K, TILE_N>(k0, block_n);
            op.run(tA, sB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < fast_cap; ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    if (gm < params.m) {
                        if (PER_CHANNEL) {
                            acc[i] += cT[i];
                        } else {
                            acc[i] = fma(float(cT[i]), xs_tg[idx[1]] * ws_tg[idx[0]], acc[i]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < fast_cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn = static_cast<uint>(block_n + idx[0]);
                const uint gm = static_cast<uint>(block_m + idx[1]);
                if (gm < params.m) {
                    float val = PER_CHANNEL ? (float(acc[i]) * (xs_tg[idx[1]] * ws_tg[idx[0]])) : acc[i];
                    if (params.has_bias != 0u) val += bias[gn];
                    out[(size_t)gm * (size_t)params.n + (size_t)gn] = val;
                }
            }
        }
    } else {
        auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8),
            dextents<int32_t, 2>(BLOCK_K, N),
            array<int32_t, 2>{1, K});
        auto mB0 = tB0.slice(0, block_n);
        auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(mB0), int32_t>();
        const uint16_t cap = cT.get_capacity();
        const uint16_t fast_cap = min(cap, MAX_COOP_CAP);

        if (PER_CHANNEL && tid < static_cast<uint>(TILE_N)) {
            const uint gn = static_cast<uint>(block_n) + tid;
            ws_tg[tid] = (gn < params.n) ? w_scales[(size_t)gn] : 0.0f;
        }
        for (uint g = 0u; g < params.num_blocks; ++g) {
            if (!PER_CHANNEL && tid < static_cast<uint>(TILE_N)) {
                const uint gn = static_cast<uint>(block_n) + tid;
                ws_tg[tid] = (gn < params.n) ? w_scales[(size_t)g * (size_t)params.n + (size_t)gn] : 0.0f;
            }
            for (uint r = simd_id; r < static_cast<uint>(TILE_M); r += 4u) {
                const uint gm = static_cast<uint>(block_m) + r;
                const uint col_base = g * 256u + simd_lane * 8u;
                float v[8];
                if (gm < params.m) {
                    hint8_inline_rotate(x + size_t(gm) * params.k, col_base, params.seed, simd_lane, v);
                    float local_max = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 8u; ++i) local_max = max(local_max, fabs(v[i]));
                    const float block_max = simd_max(local_max);
                    const float scale = (block_max > 0.0f) ? precise::divide(block_max, 127.0f) : 0.0f;
                    const float inv_scale = PER_CHANNEL ? row_inv[r / 4u] : refract_safe_inv_scale_i8(block_max);
                    if (!PER_CHANNEL && simd_lane == 0u) xs_tg[r] = scale;
                    const uint dst_off = r * 256u + simd_lane * 8u;
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 8u; ++i) {
                        tx_i8[dst_off + i] = static_cast<int8_t>(clamp(rint(v[i] * inv_scale), -127.0f, 127.0f));
                    }
                } else {
                    if (simd_lane == 0u) xs_tg[r] = 0.0f;
                    const uint dst_off = r * 256u + simd_lane * 8u;
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 8u; ++i) tx_i8[dst_off + i] = 0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const size_t k0 = (size_t)g * (size_t)BLOCK_K;
            auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_i8 + k0),
                dextents<int32_t, 2>(BLOCK_K, N),
                array<int32_t, 2>{1, K});
            auto mB = tBg.slice(0, block_n);
            op.run(tA, mB, cT);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < fast_cap; ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint gn = static_cast<uint>(block_n + idx[0]);
                    const uint gm = static_cast<uint>(block_m + idx[1]);
                    if (gn < params.n && gm < params.m) {
                        if (PER_CHANNEL) {
                            acc[i] += cT[i];
                        } else {
                            acc[i] = fma(float(cT[i]), xs_tg[idx[1]] * ws_tg[idx[0]], acc[i]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < fast_cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn = static_cast<uint>(block_n + idx[0]);
                const uint gm = static_cast<uint>(block_m + idx[1]);
                if (gn < params.n && gm < params.m) {
                    float val = PER_CHANNEL ? (float(acc[i]) * (xs_tg[idx[1]] * ws_tg[idx[0]])) : acc[i];
                    if (params.has_bias != 0u) val += bias[gn];
                    out[(size_t)gm * (size_t)params.n + (size_t)gn] = val;
                }
            }
        }
    }
}

kernel void matmul_i8_hint8_inline_f32(
    device const float* x [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearW8A8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int8_t tx_i8[16 * 256];
    threadgroup float xs_tg[16];
    threadgroup float ws_tg[64];
    matmul_i8_hint8_inline_impl<float, false>(x, w_i8, w_scales, bias, out, params, tx_i8, xs_tg, ws_tg, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_hint8_inline_f16in_f32(
    device const half* x [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearW8A8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int8_t tx_i8[16 * 256];
    threadgroup float xs_tg[16];
    threadgroup float ws_tg[64];
    matmul_i8_hint8_inline_impl<half, false>(x, w_i8, w_scales, bias, out, params, tx_i8, xs_tg, ws_tg, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_hint8_pc_inline_f32(
    device const float* x [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearW8A8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int8_t tx_i8[16 * 256];
    threadgroup float xs_tg[16];
    threadgroup float ws_tg[64];
    matmul_i8_hint8_inline_impl<float, true, int32_t>(x, w_i8, w_scales, bias, out, params, tx_i8, xs_tg, ws_tg, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_hint8_pc_inline_f16in_f32(
    device const half* x [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearW8A8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int8_t tx_i8[16 * 256];
    threadgroup float xs_tg[16];
    threadgroup float ws_tg[64];
    matmul_i8_hint8_inline_impl<half, true, int32_t>(x, w_i8, w_scales, bias, out, params, tx_i8, xs_tg, ws_tg, tg_id, tid, simd_lane, simd_id);
}

// ---------------------------------------------------------------------------
// 9. HINT8-PC Native W8A8 (`int8_t x int8_t -> int32_t`) Full-K Epilogue-Only NAX GEMMs
//    Single full-K integer accumulation (`dynamic_extent` for K > 512, static `BLOCK_K=256`
//    `multiply_accumulate` for K <= 512), ZERO `float acc[64]` register array,
//    single epilogue per-channel scale multiply (`x_scales[m] * w_scales[n]`).
// ---------------------------------------------------------------------------

template <typename CoopT>
static inline void nax_store_pc_32x64_interior(
    thread const CoopT& cT,
    device const float* x_scales,
    device const float* w_scales,
    device const float* bias,
    device float* out,
    uint n_stride,
    uint has_bias,
    int block_m,
    int block_n,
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
        device float* out_r0 = out + (size_t)(block_m + static_cast<int>(r0)) * n_u + (size_t)(dst_col_base + static_cast<uint>(c0));
        device float* out_r1 = out_r0 + 8u * n_u;
        device float* out_r2 = out_r0 + 16u * n_u;
        device float* out_r3 = out_r0 + 24u * n_u;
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
            const float4 bv = (has_bias != 0u)
                ? load_scale_f4(bias + (size_t)(block_n + static_cast<int>(c0) + static_cast<int>(nc * 16u)))
                : float4(0.0f);
            const float4 v0 = float4(float(cT[b0 + 0u]), float(cT[b0 + 1u]), float(cT[b0 + 2u]), float(cT[b0 + 3u])) * (xs0 * wv) + bv;
            const float4 v1 = float4(float(cT[b0 + 4u]), float(cT[b0 + 5u]), float(cT[b0 + 6u]), float(cT[b0 + 7u])) * (xs1 * wv) + bv;
            const float4 v2 = float4(float(cT[b1 + 0u]), float(cT[b1 + 1u]), float(cT[b1 + 2u]), float(cT[b1 + 3u])) * (xs2 * wv) + bv;
            const float4 v3 = float4(float(cT[b1 + 4u]), float(cT[b1 + 5u]), float(cT[b1 + 6u]), float(cT[b1 + 7u])) * (xs3 * wv) + bv;
            const uint co = (uint)nc * 16u;
            if (aligned4) {
                store_f4_aligned(out_r0 + co, v0);
                store_f4_aligned(out_r1 + co, v1);
                store_f4_aligned(out_r2 + co, v2);
                store_f4_aligned(out_r3 + co, v3);
            } else {
                store_f4_unaligned(out_r0 + co, v0);
                store_f4_unaligned(out_r1 + co, v1);
                store_f4_unaligned(out_r2 + co, v2);
                store_f4_unaligned(out_r3 + co, v3);
            }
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
            const uint gn = static_cast<uint>(block_n + idx[0]);
            const uint gm = static_cast<uint>(block_m + idx[1]);
            float val = float(cT[i]) * (xs_v * ws_v);
            if (has_bias != 0u) val += bias[gn];
            out[(size_t)gm * (size_t)n_stride + (size_t)(dst_col_base + static_cast<uint>(idx[0]))] = val;
        }
    }
}

kernel void matmul_i8_w8a8_nax_pc_layouts_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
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

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));

    if (block_m + SG_M <= M && block_n + SG_N <= N) {
        if (params.num_blocks <= 2u) {
            constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
                SG_M, SG_N, BLOCK_K, false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
            constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
                SG_M, SG_N, BLOCK_K, false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
            mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

            auto sA0 = tA.template slice<BLOCK_K, SG_M>(0, block_m);
            auto sB0 = tB.template slice<BLOCK_K, SG_N>(0, block_n);
            auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
            op_mul.run(sA0, sB0, cT);
            for (uint g = 1u; g < params.num_blocks; ++g) {
                const int k0 = static_cast<int>(g * static_cast<uint>(BLOCK_K));
                auto sA = tA.template slice<BLOCK_K, SG_M>(k0, block_m);
                auto sB = tB.template slice<BLOCK_K, SG_N>(k0, block_n);
                op_mac.run(sA, sB, cT);
            }
            nax_store_pc_32x64_interior(cT, x_scales, w_scales + (size_t)block_n, bias, out, params.n, params.has_bias, block_m, block_n, static_cast<uint>(block_n), simd_lane);
        } else {
            constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
                SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
            mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

            auto sA = tA.template slice<dynamic_extent, SG_M>(0, block_m);
            auto sB = tB.template slice<dynamic_extent, SG_N>(0, block_n);
            auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
            op_full.run(sA, sB, cT);
            nax_store_pc_32x64_interior(cT, x_scales, w_scales + (size_t)block_n, bias, out, params.n, params.has_bias, block_m, block_n, static_cast<uint>(block_n), simd_lane);
        }
        return;
    }

    // Boundary tile
    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;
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
                float val = float(cT[i]) * (xs_v * ws_v);
                if (params.has_bias != 0u) val += bias[gn];
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = val;
            }
        }
    }
}

kernel void matmul_i8_w8a8_nax_pc_layouts_stacked4_f32(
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
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 128;
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;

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

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N));

    const uint u_block_n = static_cast<uint>(block_n);
    uint s_idx = 0u;
    uint slice_start = 0u;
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
        device float* dst = (params.out_mode != 0u)
            ? out0
            : ((s_idx == 0u) ? out0 : ((s_idx == 1u) ? out1 : ((s_idx == 2u) ? out2 : out3)));
        const uint dst_col_base = (params.out_mode != 0u) ? u_block_n : local_block_n;
        const uint dst_stride = (params.out_mode != 0u) ? total_n : slice_n;
        nax_store_pc_32x64_interior(cT, x_scales, ws_slice, out0, dst, dst_stride, 0u, block_m, block_n, dst_col_base, simd_lane);
        return;
    }

    const uint lane_gn_lo = u_block_n + simd_lane;
    const uint lane_gn_hi = lane_gn_lo + 32u;
    device const float* ws_base_lo = s_stacked;
    device const float* ws_base_hi = s_stacked;
    uint ws_stride_lo = 0u;
    uint ws_stride_hi = 0u;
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
                *stacked_out_ptr(out0, out1, out2, out3, params, n0_lim, n1_lim, n2_lim, total_n, gm, gn) = float(cT[i]) * (xs_v * ws_v);
            }
        }
    }
}

// High-throughput 128x128 8-SG (4x2 SGs, each 32x64, 0 SRAM, 0 barriers) W8A8-PC NAX Prefill GEMM
// (+ Stacked4) with 8x8 tile swizzling for 2.0x weight L2 reuse across M >= 128.
kernel void matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 128;
    constexpr int TILE_N = 128;
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;

    const uint tiles_x = (params.n + 127u) >> 7;
    const uint tiles_y = (params.m + 127u) >> 7;
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) return;
    const uint2 tile = swizzle_tile_prefill(tg_id, tiles_x, tiles_y, params.n, params.m);

    const int block_m = static_cast<int>(tile.y) * TILE_M + static_cast<int>(simd_id >> 1) * SG_M;
    const int block_n = static_cast<int>(tile.x) * TILE_N + static_cast<int>(simd_id & 1u) * SG_N;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const uint has_bias = params.has_bias & 1u;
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
        nax_store_pc_32x64_interior(cT, x_scales, w_scales + (size_t)block_n, bias, out, params.n, has_bias, block_m, block_n, static_cast<uint>(block_n), simd_lane);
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
                float val = float(cT[i]) * (xs_v * ws_v);
                if (has_bias != 0u) val += bias[gn];
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = val;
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
    constexpr int TILE_M = 128;
    constexpr int TILE_N = 128;
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;

    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);

    const uint tiles_x = (total_n + 127u) >> 7;
    const uint tiles_y = (params.m + 127u) >> 7;
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) return;
    const uint2 tile = swizzle_tile_prefill(tg_id, tiles_x, tiles_y, total_n, params.m);

    const int block_m = static_cast<int>(tile.y) * TILE_M + static_cast<int>(simd_id >> 1) * SG_M;
    const int block_n = static_cast<int>(tile.x) * TILE_N + static_cast<int>(simd_id & 1u) * SG_N;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(total_n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const bool contiguous_out = (params.out_mode & 1u) != 0u;
    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N));

    const uint u_block_n = static_cast<uint>(block_n);
    uint s_idx = 0u;
    uint slice_start = 0u;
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
        device float* dst = contiguous_out
            ? out0
            : ((s_idx == 0u) ? out0 : ((s_idx == 1u) ? out1 : ((s_idx == 2u) ? out2 : out3)));
        const uint dst_col_base = contiguous_out ? u_block_n : local_block_n;
        const uint dst_stride = contiguous_out ? total_n : slice_n;
        nax_store_pc_32x64_interior(cT, x_scales, ws_slice, out0, dst, dst_stride, 0u, block_m, block_n, dst_col_base, simd_lane);
        return;
    }

    const uint lane_gn_lo = u_block_n + simd_lane;
    const uint lane_gn_hi = lane_gn_lo + 32u;
    device const float* ws_base_lo = s_stacked;
    device const float* ws_base_hi = s_stacked;
    uint ws_stride_lo = 0u;
    uint ws_stride_hi = 0u;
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
                *stacked_out_ptr(out0, out1, out2, out3, params, n0_lim, n1_lim, n2_lim, total_n, gm, gn) = float(cT[i]) * (xs_v * ws_v);
            }
        }
    }
}

// HINT8-PC Narrow Split-K (`M = 2..63`, `16x32` 4-SG or 8-SG Split-K, BLOCK_K = 256 or 128):
// Pure `int32_t` Split-K accumulation (`mode::multiply` + `mode::multiply_accumulate`),
// ZERO K-loop dequant, ZERO `simd_shuffle`s, single epilogue `x_scales[gm] * w_scales[gn]`!
// NUM_SGS=4 (8 KiB SRAM = 2x TG residency on Apple10!) covers both K%1024==0&K%2048!=0 (BLOCK_K=256)
// and K=6144 (24 blocks -> 48 K128 tiles = 12 balanced iters/SG with BLOCK_K=128).
template <bool ADD_RESIDUAL, uint NUM_SGS, int BLOCK_K = 256>
static inline void matmul_i8_w8a8_nax_pc_narrow_16x32_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* w_i8,
    device const float* w_scales,
    device const float* bias,
    device const float* residual,
    device float* out,
    constant LinearW8A8Params& params,
    threadgroup int32_t* tg_partials,
    uint2 tg_id,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr uint TILE_ELEMS = 16u * 32u;

    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const bool has_bias_flag = (params.has_bias & 1u) != 0u;
    const bool x_padded_flag = (params.has_bias & 2u) != 0u;
    const int M_eff = x_padded_flag ? ((M + 15) & ~15) : M;
    const uint num_k_tiles = params.k / static_cast<uint>(BLOCK_K);
    const uint stride_bytes = NUM_SGS * static_cast<uint>(BLOCK_K);
    const uint full_rounds = params.k / stride_bytes;
    const uint rem_bytes = params.k - full_rounds * stride_bytes;
    const bool has_balanced_half_tail = (BLOCK_K == 256) && (NUM_SGS == 8u) && (full_rounds > 0u) && (rem_bytes == 1024u);

    threadgroup int32_t* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    if (simd_id < num_k_tiles) {
        constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
        mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

        if (block_m + TILE_M <= M_eff && block_n + TILE_N <= N) {
            auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
            auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
            auto sA0 = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(simd_id * static_cast<uint>(BLOCK_K)), block_m);
            auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(simd_id * static_cast<uint>(BLOCK_K)), block_n);
            auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
            op_mul.run(sA0, sB0, cT);
            const uint k_tile_limit = has_balanced_half_tail ? (full_rounds * NUM_SGS) : num_k_tiles;
            for (uint g = simd_id + NUM_SGS; g < k_tile_limit; g += NUM_SGS) {
                const int k0 = static_cast<int>(g * static_cast<uint>(BLOCK_K));
                auto sA = tA.template slice<BLOCK_K, TILE_M>(k0, block_m);
                auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
                op_mac.run(sA, sB, cT);
            }
            if (has_balanced_half_tail) {
                constexpr auto desc_tail = mpp::tensor_ops::matmul2d_descriptor(
                    TILE_M, TILE_N, 128, false, true, false,
                    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
                mpp::tensor_ops::matmul2d<desc_tail, execution_simdgroup> op_tail;
                const int k_tail = static_cast<int>(full_rounds * stride_bytes + simd_id * 128u);
                auto sAt = tA.template slice<128, TILE_M>(k_tail, block_m);
                auto sBt = tB.template slice<128, TILE_N>(k_tail, block_n);
                op_tail.run(sAt, sBt, cT);
            }
            auto tPart = tensor<threadgroup int32_t, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
                sg_dst, extents<int32_t, TILE_N, TILE_M>());
            cT.store(tPart);
        } else {
            const size_t k0_init = (size_t)simd_id * (size_t)BLOCK_K;
            auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
            auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
            auto mA0 = tA0.slice(0, block_m);
            auto mB0 = tB0.slice(0, block_n);
            auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
            op_mul.run(mA0, mB0, cT);
            const uint k_tile_limit = has_balanced_half_tail ? (full_rounds * NUM_SGS) : num_k_tiles;
            for (uint g = simd_id + NUM_SGS; g < k_tile_limit; g += NUM_SGS) {
                const size_t k0 = (size_t)g * (size_t)BLOCK_K;
                auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(x_i8 + k0), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
                auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_i8 + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
                auto mA = tAg.slice(0, block_m);
                auto mB = tBg.slice(0, block_n);
                op_mac.run(mA, mB, cT);
            }
            if (has_balanced_half_tail) {
                constexpr auto desc_tail = mpp::tensor_ops::matmul2d_descriptor(
                    TILE_M, TILE_N, 128, false, true, false,
                    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
                mpp::tensor_ops::matmul2d<desc_tail, execution_simdgroup> op_tail;
                const size_t k_tail = (size_t)(full_rounds * stride_bytes + simd_id * 128u);
                auto tAt = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(x_i8 + k_tail), dextents<int32_t, 2>(128, M), array<int32_t, 2>{1, K});
                auto tBt = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_i8 + k_tail), dextents<int32_t, 2>(128, N), array<int32_t, 2>{1, K});
                auto mAt = tAt.slice(0, block_m);
                auto mBt = tBt.slice(0, block_n);
                op_tail.run(mAt, mBt, cT);
            }
            const uint16_t cap = cT.get_capacity();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint r = static_cast<uint>(idx[1]);
                    const uint c = static_cast<uint>(idx[0]);
                    if (r < 16u && c < 32u) sg_dst[r * 32u + c] = cT[i];
                }
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = tid & 31u;
    const uint row0 = tid >> 5;
    const uint gn = static_cast<uint>(block_n) + col;
    if (gn < params.n) {
        const float ws = w_scales[gn];
        const float b = has_bias_flag ? bias[gn] : 0.0f;
        constexpr uint ROW_ITERS = 16u / NUM_SGS;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < ROW_ITERS; ++it) {
            const uint r = row0 + it * NUM_SGS;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const uint off = r * 32u + col;
                int32_t total = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                                (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                if (NUM_SGS == 8u) {
                    total += (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                             (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                }
                const size_t out_idx = (size_t)gm * (size_t)params.n + (size_t)gn;
                const float val = float(total) * (x_scales[gm] * ws) + b;
                out[out_idx] = ADD_RESIDUAL ? (residual[out_idx] + val) : val;
            }
        }
    }
}

kernel void matmul_i8_w8a8_nax_pc_narrow_16x32_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int32_t tg_partials[8u * 16u * 32u];
    matmul_i8_w8a8_nax_pc_narrow_16x32_impl<false, 8u, 256>(
        x_i8, x_scales, w_i8, w_scales, bias, out, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_w8a8_nax_pc_narrow_16x32_sg4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int32_t tg_partials[4u * 16u * 32u];
    matmul_i8_w8a8_nax_pc_narrow_16x32_impl<false, 4u, 256>(
        x_i8, x_scales, w_i8, w_scales, bias, out, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_w8a8_nax_pc_narrow_add_residual_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device const float* residual [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant LinearW8A8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int32_t tg_partials[8u * 16u * 32u];
    matmul_i8_w8a8_nax_pc_narrow_16x32_impl<true, 8u, 256>(
        x_i8, x_scales, w_i8, w_scales, bias, residual, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_w8a8_nax_pc_narrow_add_residual_sg4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device const float* residual [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant LinearW8A8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int32_t tg_partials[4u * 16u * 32u];
    matmul_i8_w8a8_nax_pc_narrow_16x32_impl<true, 4u, 256>(
        x_i8, x_scales, w_i8, w_scales, bias, residual, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

// Zero-SRAM, Zero-Barrier dynamic_extent W8A8-PC NAX for M < 48 & large N (>= 8192).
// 4 SGs x 16x32 = 16x128 output tile per TG; avoids Split-K SRAM + barrier overhead on lm_head / d_ff.
kernel void matmul_i8_w8a8_nax_pc_narrow_nosram_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 128;
    constexpr int SG_N = 32;

    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int block_n = static_cast<int>(tg_id.x) * TILE_N + static_cast<int>(simd_id) * SG_N;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const bool has_bias_flag = (params.has_bias & 1u) != 0u;
    const bool x_padded_flag = (params.has_bias & 2u) != 0u;
    const int M_eff = x_padded_flag ? ((M + 15) & ~15) : M;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    const uint u_block_n = static_cast<uint>(block_n);
    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const float xs_lane = (simd_lane < 16u && lane_gm < params.m) ? x_scales[lane_gm] : 0.0f;
    const uint lane_gn = u_block_n + simd_lane;
    const float ws_lane = (lane_gn < params.n) ? w_scales[lane_gn] : 0.0f;
    const float b_lane = (has_bias_flag && lane_gn < params.n) ? bias[lane_gn] : 0.0f;

    if (block_m + TILE_M <= M_eff && block_n + SG_N <= N) {
        auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
        auto sA = tA.template slice<dynamic_extent, TILE_M>(0, block_m);
        auto sB = tB.template slice<dynamic_extent, SG_N>(0, block_n);
        auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
        op_full.run(sA, sB, cT);

        const uint16_t cap = cT.get_capacity();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cT.is_valid_element(i);
            auto idx = cT.get_multidimensional_index(i);
            const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
            const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
            const float xs_v = simd_shuffle(xs_lane, r);
            const float ws_v = simd_shuffle(ws_lane, c);
            const float b_v = has_bias_flag ? simd_shuffle(b_lane, c) : 0.0f;
            if (valid) {
                const uint gm = static_cast<uint>(block_m) + static_cast<uint>(r);
                if (gm < params.m) {
                    out[(size_t)gm * (size_t)params.n + (size_t)(u_block_n + static_cast<uint>(c))] =
                        float(cT[i]) * (xs_v * ws_v) + b_v;
                }
            }
        }
        return;
    }

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
    auto mA = tA.slice(0, block_m);
    auto mB = tB.slice(0, block_n);
    auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op_full.run(mA, mB, cT);

    const uint16_t cap = cT.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        const bool valid = cT.is_valid_element(i);
        auto idx = cT.get_multidimensional_index(i);
        const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
        const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
        const float xs_v = simd_shuffle(xs_lane, r);
        const float ws_v = simd_shuffle(ws_lane, c);
        const float b_v = has_bias_flag ? simd_shuffle(b_lane, c) : 0.0f;
        if (valid) {
            const uint gn = u_block_n + static_cast<uint>(c);
            const uint gm = static_cast<uint>(block_m) + static_cast<uint>(r);
            if (gn < params.n && gm < params.m) {
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = float(cT[i]) * (xs_v * ws_v) + b_v;
            }
        }
    }
}

template <uint NUM_SGS, int BLOCK_K = 256>
static inline void matmul_i8_w8a8_nax_pc_narrow_stacked4_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* w_stacked,
    device const float* s_stacked,
    device float* out0,
    device float* out1,
    device float* out2,
    device float* out3,
    constant StackedHint8Params& params,
    threadgroup int32_t* tg_partials,
    uint2 tg_id,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr uint TILE_ELEMS = 16u * 32u;

    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);

    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(total_n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const bool contiguous_out = (params.out_mode & 1u) != 0u;
    const bool x_padded_flag = (params.out_mode & 2u) != 0u;
    const int M_eff = x_padded_flag ? ((M + 15) & ~15) : M;
    const uint num_k_tiles = params.k / static_cast<uint>(BLOCK_K);

    threadgroup int32_t* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    if (simd_id < num_k_tiles) {
        constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
        mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

        if (block_m + TILE_M <= M_eff && block_n + TILE_N <= N) {
            auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
            auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N));
            auto sA0 = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(simd_id * static_cast<uint>(BLOCK_K)), block_m);
            auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(simd_id * static_cast<uint>(BLOCK_K)), block_n);
            auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
            op_mul.run(sA0, sB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k_tiles; g += NUM_SGS) {
                const int k0 = static_cast<int>(g * static_cast<uint>(BLOCK_K));
                auto sA = tA.template slice<BLOCK_K, TILE_M>(k0, block_m);
                auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
                op_mac.run(sA, sB, cT);
            }
            auto tPart = tensor<threadgroup int32_t, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
                sg_dst, extents<int32_t, TILE_N, TILE_M>());
            cT.store(tPart);
        } else {
            const size_t k0_init = (size_t)simd_id * (size_t)BLOCK_K;
            auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
            auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_stacked + k0_init), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
            auto mA0 = tA0.slice(0, block_m);
            auto mB0 = tB0.slice(0, block_n);
            auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
            op_mul.run(mA0, mB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k_tiles; g += NUM_SGS) {
                const size_t k0 = (size_t)g * (size_t)BLOCK_K;
                auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(x_i8 + k0), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
                auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_stacked + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
                auto mA = tAg.slice(0, block_m);
                auto mB = tBg.slice(0, block_n);
                op_mac.run(mA, mB, cT);
            }
            const uint16_t cap = cT.get_capacity();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint r = static_cast<uint>(idx[1]);
                    const uint c = static_cast<uint>(idx[0]);
                    if (r < 16u && c < 32u) sg_dst[r * 32u + c] = cT[i];
                }
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = tid & 31u;
    const uint row0 = tid >> 5;
    const uint u_block_n = static_cast<uint>(block_n);
    const uint gn = u_block_n + col;
    constexpr uint ROW_ITERS = 16u / NUM_SGS;

    uint s_idx = 0u;
    uint slice_start = 0u;
    if (u_block_n < n0_lim) { s_idx = 0u; slice_start = 0u; }
    else if (u_block_n < n1_lim) { s_idx = 1u; slice_start = n0_lim; }
    else if (u_block_n < n2_lim) { s_idx = 2u; slice_start = n1_lim; }
    else { s_idx = 3u; slice_start = n2_lim; }
    const uint slice_n = params.slice_rows[s_idx];
    const uint local_block_n = u_block_n - slice_start;
    const bool single_slice_interior = (local_block_n + static_cast<uint>(TILE_N) <= slice_n);

    if (single_slice_interior) {
        const float ws = s_stacked[(size_t)params.scale_offsets[s_idx] + (size_t)(local_block_n + col)];
        device float* dst = contiguous_out
            ? out0
            : ((s_idx == 0u) ? out0 : ((s_idx == 1u) ? out1 : ((s_idx == 2u) ? out2 : out3)));
        const uint dst_col = contiguous_out ? gn : (local_block_n + col);
        const uint dst_stride = contiguous_out ? total_n : slice_n;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < ROW_ITERS; ++it) {
            const uint r = row0 + it * NUM_SGS;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const uint off = r * 32u + col;
                int32_t total = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                                (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                if (NUM_SGS == 8u) {
                    total += (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                             (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                }
                dst[(size_t)gm * (size_t)dst_stride + (size_t)dst_col] = float(total) * (x_scales[gm] * ws);
            }
        }
        return;
    }

    if (gn < total_n) {
        device const float* ws_base = s_stacked;
        uint ws_stride = 0u;
        resolve_stacked_scale_lane(s_stacked, params, n0_lim, n1_lim, n2_lim, total_n, gn, ws_base, ws_stride);
        const float ws = ws_base[0];
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < ROW_ITERS; ++it) {
            const uint r = row0 + it * NUM_SGS;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const uint off = r * 32u + col;
                int32_t total = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                                (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                if (NUM_SGS == 8u) {
                    total += (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                             (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                }
                *stacked_out_ptr(out0, out1, out2, out3, params, n0_lim, n1_lim, n2_lim, total_n, gm, gn) =
                    float(total) * (x_scales[gm] * ws);
            }
        }
    }
}

kernel void matmul_i8_w8a8_nax_pc_narrow_stacked4_f32(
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
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int32_t tg_partials[8u * 16u * 32u];
    matmul_i8_w8a8_nax_pc_narrow_stacked4_impl<8u, 256>(
        x_i8, x_scales, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_w8a8_nax_pc_narrow_stacked4_sg4_f32(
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
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int32_t tg_partials[4u * 16u * 32u];
    matmul_i8_w8a8_nax_pc_narrow_stacked4_impl<4u, 256>(
        x_i8, x_scales, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

// Zero-SRAM, Zero-Barrier dynamic_extent Stacked4 W8A8-PC NAX for M=3..47 & large N (>= 8192).
// SG_N=32 (4 SGs x 16x32 = 16x128) for in_proj/qkv; SG_N=64 (2 SGs x 16x64 = 16x128) for mlp_gate_up (2x X_i8 reuse!).
template <int SG_N>
static inline void matmul_i8_w8a8_nax_pc_narrow_stacked4_nosram_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* w_stacked,
    device const float* s_stacked,
    device float* out0,
    device float* out1,
    device float* out2,
    device float* out3,
    constant StackedHint8Params& params,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 128;

    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);

    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int block_n = static_cast<int>(tg_id.x) * TILE_N + static_cast<int>(simd_id) * SG_N;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(total_n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const bool contiguous_out = (params.out_mode & 1u) != 0u;
    const bool x_padded_flag = (params.out_mode & 2u) != 0u;
    const int M_eff = x_padded_flag ? ((M + 15) & ~15) : M;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    const uint u_block_n = static_cast<uint>(block_n);
    uint s_idx = 0u;
    uint slice_start = 0u;
    if (u_block_n < n0_lim) { s_idx = 0u; slice_start = 0u; }
    else if (u_block_n < n1_lim) { s_idx = 1u; slice_start = n0_lim; }
    else if (u_block_n < n2_lim) { s_idx = 2u; slice_start = n1_lim; }
    else { s_idx = 3u; slice_start = n2_lim; }
    const uint slice_n = params.slice_rows[s_idx];
    const uint local_block_n = u_block_n - slice_start;
    const bool single_slice_interior = (block_m + TILE_M <= M_eff) && (local_block_n + static_cast<uint>(SG_N) <= slice_n);

    if (single_slice_interior) {
        auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N));
        auto sA = tA.template slice<dynamic_extent, TILE_M>(0, block_m);
        auto sB = tB.template slice<dynamic_extent, SG_N>(0, block_n);
        auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
        op_full.run(sA, sB, cT);

        device const float* ws_slice = s_stacked + (size_t)params.scale_offsets[s_idx] + (size_t)local_block_n;
        device float* dst = contiguous_out
            ? out0
            : ((s_idx == 0u) ? out0 : ((s_idx == 1u) ? out1 : ((s_idx == 2u) ? out2 : out3)));
        const uint dst_col_base = contiguous_out ? u_block_n : local_block_n;
        const uint dst_stride = contiguous_out ? total_n : slice_n;

        const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
        const float xs_lane = (simd_lane < 16u && lane_gm < params.m) ? x_scales[lane_gm] : 0.0f;
        const float ws_lo = ws_slice[simd_lane];
        const float ws_hi = (SG_N == 64) ? ws_slice[32u + simd_lane] : 0.0f;

        const uint16_t cap = cT.get_capacity();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cT.is_valid_element(i);
            auto idx = cT.get_multidimensional_index(i);
            const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
            const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
            const float xs_v = simd_shuffle(xs_lane, r);
            const float ws_v0 = simd_shuffle(ws_lo, c & 31u);
            const float ws_v1 = (SG_N == 64) ? simd_shuffle(ws_hi, c & 31u) : ws_v0;
            const float ws_v = (SG_N == 64 && c >= 32u) ? ws_v1 : ws_v0;
            if (valid) {
                const uint gm = static_cast<uint>(block_m) + static_cast<uint>(r);
                if (gm < params.m) {
                    dst[(size_t)gm * (size_t)dst_stride + (size_t)(dst_col_base + static_cast<uint>(c))] =
                        float(cT[i]) * (xs_v * ws_v);
                }
            }
        }
        return;
    }

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N));
    auto mA = tA.slice(0, block_m);
    auto mB = tB.slice(0, block_n);
    auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op_full.run(mA, mB, cT);

    const uint lane_gn0 = u_block_n + simd_lane;
    device const float* ws_base0 = s_stacked;
    uint ws_stride0 = 0u;
    resolve_stacked_scale_lane(s_stacked, params, n0_lim, n1_lim, n2_lim, total_n, lane_gn0, ws_base0, ws_stride0);
    const float ws_lo = (lane_gn0 < total_n) ? ws_base0[0] : 0.0f;
    float ws_hi = 0.0f;
    if (SG_N == 64) {
        const uint lane_gn1 = u_block_n + 32u + simd_lane;
        device const float* ws_base1 = s_stacked;
        uint ws_stride1 = 0u;
        resolve_stacked_scale_lane(s_stacked, params, n0_lim, n1_lim, n2_lim, total_n, lane_gn1, ws_base1, ws_stride1);
        ws_hi = (lane_gn1 < total_n) ? ws_base1[0] : 0.0f;
    }
    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const float xs_lane = (simd_lane < 16u && lane_gm < params.m) ? x_scales[lane_gm] : 0.0f;

    const uint16_t cap = cT.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        const bool valid = cT.is_valid_element(i);
        auto idx = cT.get_multidimensional_index(i);
        const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
        const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
        const float xs_v = simd_shuffle(xs_lane, r);
        const float ws_v0 = simd_shuffle(ws_lo, c & 31u);
        const float ws_v1 = (SG_N == 64) ? simd_shuffle(ws_hi, c & 31u) : ws_v0;
        const float ws_v = (SG_N == 64 && c >= 32u) ? ws_v1 : ws_v0;
        if (valid) {
            const uint gn = u_block_n + static_cast<uint>(c);
            const uint gm = static_cast<uint>(block_m) + static_cast<uint>(r);
            if (gn < total_n && gm < params.m) {
                *stacked_out_ptr(out0, out1, out2, out3, params, n0_lim, n1_lim, n2_lim, total_n, gm, gn) =
                    float(cT[i]) * (xs_v * ws_v);
            }
        }
    }
}

kernel void matmul_i8_w8a8_nax_pc_narrow_stacked4_nosram_f32(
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
    matmul_i8_w8a8_nax_pc_narrow_stacked4_nosram_impl<32>(
        x_i8, x_scales, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_id, simd_lane, simd_id);
}

// ---------------------------------------------------------------------------
// 9. Dual-FP16 (M = 1..8) and FP16 (M = 9..16) HINT8-PC / Per-Row INT8 NAX
//    Packs x_hi in rows 0..M-1 and scaled x_lo in rows M..2*M-1 inside a single
//    TILE_M = 16 half x int8 -> float matmul2d tile:
//      - 0% extra weight DRAM reads (weights read once)
//      - 0% extra NAX tiles (x_lo rides in unused rows M..15)
//      - 0% extra VRAM weight duplication (consumes existing HINT8-PC int8)
//      - FP32-grade (~1e-7 relative error) activation accuracy on M = 1..8
// ---------------------------------------------------------------------------

template <uint NUM_SGS, bool DUAL>
static inline float reduce_f16_nax_pc_16x32(
    threadgroup const float* parts, uint row, uint col, uint m
) {
    constexpr uint stride = 16u * 32u;
    const uint hi = row * 32u + col;
    float y_hi = (parts[hi] + parts[stride + hi]) +
                 (parts[2u * stride + hi] + parts[3u * stride + hi]);
    if (NUM_SGS == 8u) {
        y_hi += (parts[4u * stride + hi] + parts[5u * stride + hi]) +
                (parts[6u * stride + hi] + parts[7u * stride + hi]);
    }
    if (!DUAL) return y_hi;
    const uint lo = (row + m) * 32u + col;
    float y_lo = (parts[lo] + parts[stride + lo]) +
                 (parts[2u * stride + lo] + parts[3u * stride + lo]);
    if (NUM_SGS == 8u) {
        y_lo += (parts[4u * stride + lo] + parts[5u * stride + lo]) +
                (parts[6u * stride + lo] + parts[7u * stride + lo]);
    }
    return fma(y_lo, DUAL_FP16_LO_INV_SCALE, y_hi);
}

template <bool ADD_RESIDUAL, uint NUM_SGS, int BLOCK_K = 128, bool DUAL = true>
static inline void matmul_i8_dualfp16_nax_pc_16x32_impl(
    device const half* x_dual,
    device const int8_t* w_i8,
    device const float* w_scales,
    device const float* bias,
    device const float* residual,
    device float* out,
    constant LinearW8A8Params& params,
    threadgroup float* tg_partials,
    uint2 tg_id,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr uint TILE_ELEMS = 16u * 32u;

    const uint m_u = params.m;
    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    constexpr uint MAX_ROWS = DUAL ? 8u : 16u;
    if (m_u == 0u || m_u > MAX_ROWS || block_n >= N || K <= 0) {
        return;
    }

    const bool has_bias_flag = (params.has_bias & 1u) != 0u;
    const bool x_padded_flag = (params.has_bias & 2u) != 0u;
    const int M_in = static_cast<int>(DUAL ? m_u * 2u : m_u);
    const int M_eff = x_padded_flag ? TILE_M : M_in;

    const uint num_full = params.k / static_cast<uint>(BLOCK_K);
    const uint k_rem = params.k - num_full * static_cast<uint>(BLOCK_K);
    const bool sg_has_tail = (k_rem > 0u) && (simd_id == (num_full % NUM_SGS));
    const bool sg_active = (simd_id < num_full) || sg_has_tail;

    threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    if (sg_active) {
        constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
        mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

        if (M_eff == TILE_M && block_n + TILE_N <= N && k_rem == 0u) {
            auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device half*>(x_dual), dextents<int32_t, 2>(K, TILE_M));
            auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
            auto sA0 = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(simd_id * static_cast<uint>(BLOCK_K)), 0);
            auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(simd_id * static_cast<uint>(BLOCK_K)), block_n);
            auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
            op_mul.run(sA0, sB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_full; g += NUM_SGS) {
                const int k0 = static_cast<int>(g * static_cast<uint>(BLOCK_K));
                auto sA = tA.template slice<BLOCK_K, TILE_M>(k0, 0);
                auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
                op_mac.run(sA, sB, cT);
            }
            auto tPart = tensor<threadgroup float, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
                sg_dst, extents<int32_t, TILE_N, TILE_M>());
            cT.store(tPart);
        } else {
            constexpr auto desc_dyn_mul = mpp::tensor_ops::matmul2d_descriptor(
                TILE_M, TILE_N, static_cast<int>(dynamic_extent), false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
            constexpr auto desc_dyn_mac = mpp::tensor_ops::matmul2d_descriptor(
                TILE_M, TILE_N, static_cast<int>(dynamic_extent), false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            mpp::tensor_ops::matmul2d<desc_dyn_mul, execution_simdgroup> op_dyn_mul;
            mpp::tensor_ops::matmul2d<desc_dyn_mac, execution_simdgroup> op_dyn_mac;

            if (simd_id < num_full) {
                const size_t k0_init = (size_t)simd_id * (size_t)BLOCK_K;
                auto tA0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device half*>(x_dual + k0_init), dextents<int32_t, 2>(BLOCK_K, M_in), array<int32_t, 2>{1, K});
                auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
                auto mA0 = tA0.slice(0, 0);
                auto mB0 = tB0.slice(0, block_n);
                auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
                op_mul.run(mA0, mB0, cT);
                for (uint g = simd_id + NUM_SGS; g < num_full; g += NUM_SGS) {
                    const size_t k0 = (size_t)g * (size_t)BLOCK_K;
                    auto tAg = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                        const_cast<device half*>(x_dual + k0), dextents<int32_t, 2>(BLOCK_K, M_in), array<int32_t, 2>{1, K});
                    auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                        const_cast<device int8_t*>(w_i8 + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
                    auto mA = tAg.slice(0, 0);
                    auto mB = tBg.slice(0, block_n);
                    op_mac.run(mA, mB, cT);
                }
                if (sg_has_tail) {
                    const size_t k_tail = (size_t)num_full * (size_t)BLOCK_K;
                    auto tAt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                        const_cast<device half*>(x_dual + k_tail), dextents<int32_t, 2>(static_cast<int>(k_rem), M_in), array<int32_t, 2>{1, K});
                    auto tBt = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                        const_cast<device int8_t*>(w_i8 + k_tail), dextents<int32_t, 2>(static_cast<int>(k_rem), N), array<int32_t, 2>{1, K});
                    auto mAt = tAt.slice(0, 0);
                    auto mBt = tBt.slice(0, block_n);
                    op_dyn_mac.run(mAt, mBt, cT);
                }
                const uint16_t cap = cT.get_capacity();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cap; ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const uint r = static_cast<uint>(idx[1]);
                        const uint c = static_cast<uint>(idx[0]);
                        if (r < 16u && c < 32u) sg_dst[r * 32u + c] = cT[i];
                    }
                }
            } else {
                const size_t k_tail = (size_t)num_full * (size_t)BLOCK_K;
                auto tAt = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device half*>(x_dual + k_tail), dextents<int32_t, 2>(static_cast<int>(k_rem), M_in), array<int32_t, 2>{1, K});
                auto tBt = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_i8 + k_tail), dextents<int32_t, 2>(static_cast<int>(k_rem), N), array<int32_t, 2>{1, K});
                auto mAt = tAt.slice(0, 0);
                auto mBt = tBt.slice(0, block_n);
                auto cT = op_dyn_mul.template get_destination_cooperative_tensor<decltype(mAt), decltype(mBt), float>();
                op_dyn_mul.run(mAt, mBt, cT);
                const uint16_t cap = cT.get_capacity();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cap; ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const uint r = static_cast<uint>(idx[1]);
                        const uint c = static_cast<uint>(idx[0]);
                        if (r < 16u && c < 32u) sg_dst[r * 32u + c] = cT[i];
                    }
                }
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) {
            sg_dst[i] = 0.0f;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = tid & 31u;
    const uint row0 = tid >> 5;
    const uint gn = static_cast<uint>(block_n) + col;
    if (gn < params.n) {
        const float ws = w_scales[gn];
        const float b = has_bias_flag ? bias[gn] : 0.0f;
        constexpr uint ROW_ITERS = MAX_ROWS / NUM_SGS;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < ROW_ITERS; ++it) {
            const uint r = row0 + it * NUM_SGS;
            if (r < m_u) {
                const float y = reduce_f16_nax_pc_16x32<NUM_SGS, DUAL>(tg_partials, r, col, m_u);
                const size_t out_idx = (size_t)r * (size_t)params.n + (size_t)gn;
                const float val = y * ws + b;
                out[out_idx] = ADD_RESIDUAL ? (residual[out_idx] + val) : val;
            }
        }
    }
}

kernel void matmul_i8_dualfp16_nax_pc_16x32_sg8_f32(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearW8A8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 16u * 32u];
    matmul_i8_dualfp16_nax_pc_16x32_impl<false, 8u, 64>(
        x_dual, w_i8, w_scales, bias, out, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_f16in_nax_pc_16x32_sg8_f32(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearW8A8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 16u * 32u];
    matmul_i8_dualfp16_nax_pc_16x32_impl<false, 8u, 64, false>(
        x_f16, w_i8, w_scales, bias, out, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_f16in_nax_pc_16x32_add_residual_sg8_f32(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* residual [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 16u * 32u];
    matmul_i8_dualfp16_nax_pc_16x32_impl<true, 8u, 64, false>(
        x_f16, w_i8, w_scales, bias, residual, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_dualfp16_nax_pc_16x32_sg4_f32(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearW8A8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 16u * 32u];
    matmul_i8_dualfp16_nax_pc_16x32_impl<false, 4u, 64>(
        x_dual, w_i8, w_scales, bias, out, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_dualfp16_nax_pc_16x32_add_residual_sg8_f32(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* residual [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 16u * 32u];
    matmul_i8_dualfp16_nax_pc_16x32_impl<true, 8u, 64>(
        x_dual, w_i8, w_scales, bias, residual, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_dualfp16_nax_pc_16x32_add_residual_sg4_f32(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* residual [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LinearW8A8Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 16u * 32u];
    matmul_i8_dualfp16_nax_pc_16x32_impl<true, 4u, 64>(
        x_dual, w_i8, w_scales, bias, residual, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

// Per-SG dynamic_extent 16x128 (4 SGs x 16x32) Dual-FP16 NAX with ZERO cross-SG barriers.
// Each SG pipelines the full K loop natively inside MPP and combines (hi, lo) in its private
// 2 KiB threadgroup slice using only a local simdgroup_barrier + coalesced 128B float stores.
kernel void matmul_i8_dualfp16_nax_pc_16x128_f32(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearW8A8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 128;
    constexpr int SG_N = 32;
    constexpr uint SG_ELEMS = 16u * 32u;

    const uint m_u = params.m;
    const int block_n = static_cast<int>(tg_id.x) * TILE_N + static_cast<int>(simd_id) * SG_N;
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (m_u == 0u || m_u > 8u || block_n >= N || K <= 0) {
        return;
    }

    const bool has_bias_flag = (params.has_bias & 1u) != 0u;
    const bool x_padded_flag = (params.has_bias & 2u) != 0u;
    const int M_dual = static_cast<int>(m_u * 2u);
    const int M_eff = x_padded_flag ? TILE_M : M_dual;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    threadgroup float tg_stage[4u * SG_ELEMS];
    threadgroup float* sg_dst = tg_stage + simd_id * SG_ELEMS;

    if (M_eff == TILE_M && block_n + SG_N <= N) {
        auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(x_dual), dextents<int32_t, 2>(K, TILE_M));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
        auto sA = tA.template slice<dynamic_extent, TILE_M>(0, 0);
        auto sB = tB.template slice<dynamic_extent, SG_N>(0, block_n);
        auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
        op_full.run(sA, sB, cT);
        auto tSG = tensor<threadgroup float, extents<int32_t, SG_N, TILE_M>, tensor_inline>(
            sg_dst, extents<int32_t, SG_N, TILE_M>());
        cT.store(tSG);
    } else {
        auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(x_dual), dextents<int32_t, 2>(K, M_dual));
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
                if (r < 16u && c < 32u) sg_dst[r * 32u + c] = cT[i];
            }
        }
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint gn = static_cast<uint>(block_n) + simd_lane;
    if (gn < params.n) {
        const float ws = w_scales[gn];
        const float b = has_bias_flag ? bias[gn] : 0.0f;
        for (uint r = 0u; r < m_u; ++r) {
            const float y_hi = sg_dst[r * 32u + simd_lane];
            const float y_lo = sg_dst[(r + m_u) * 32u + simd_lane];
            out[(size_t)r * (size_t)params.n + (size_t)gn] =
                fma(y_lo, DUAL_FP16_LO_INV_SCALE, y_hi) * ws + b;
        }
    }
}

// Stacked-4 FP16 and Dual-FP16 NAX (`[q; k; v]`, `[gate; up]`, `[qkv; z; a; b]`): 16x32 Split-K
template <uint NUM_SGS, int BLOCK_K = 128, bool DUAL = true>
static inline void matmul_i8_dualfp16_nax_pc_stacked4_16x32_impl(
    device const half* x_dual,
    device const int8_t* w_stacked,
    device const float* s_stacked,
    device float* out0,
    device float* out1,
    device float* out2,
    device float* out3,
    constant StackedHint8Params& params,
    threadgroup float* tg_partials,
    uint2 tg_id,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr uint TILE_ELEMS = 16u * 32u;

    const uint m_u = params.m;
    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);

    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int N = static_cast<int>(total_n);
    const int K = static_cast<int>(params.k);
    constexpr uint MAX_ROWS = DUAL ? 8u : 16u;
    if (m_u == 0u || m_u > MAX_ROWS || block_n >= N || K <= 0) {
        return;
    }

    const bool contiguous_out = (params.out_mode & 1u) != 0u;
    const bool x_padded_flag = (params.out_mode & 2u) != 0u;
    const int M_in = static_cast<int>(DUAL ? m_u * 2u : m_u);
    const int M_eff = x_padded_flag ? TILE_M : M_in;
    const uint num_k_tiles = params.k / static_cast<uint>(BLOCK_K);

    threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    if (simd_id < num_k_tiles) {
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
                const_cast<device half*>(x_dual), dextents<int32_t, 2>(K, TILE_M));
            auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N));
            auto sA0 = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(simd_id * static_cast<uint>(BLOCK_K)), 0);
            auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(simd_id * static_cast<uint>(BLOCK_K)), block_n);
            auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
            op_mul.run(sA0, sB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k_tiles; g += NUM_SGS) {
                const int k0 = static_cast<int>(g * static_cast<uint>(BLOCK_K));
                auto sA = tA.template slice<BLOCK_K, TILE_M>(k0, 0);
                auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
                op_mac.run(sA, sB, cT);
            }
            auto tPart = tensor<threadgroup float, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
                sg_dst, extents<int32_t, TILE_N, TILE_M>());
            cT.store(tPart);
        } else {
            const size_t k0_init = (size_t)simd_id * (size_t)BLOCK_K;
            auto tA0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device half*>(x_dual + k0_init), dextents<int32_t, 2>(BLOCK_K, M_in), array<int32_t, 2>{1, K});
            auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_stacked + k0_init), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
            auto mA0 = tA0.slice(0, 0);
            auto mB0 = tB0.slice(0, block_n);
            auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
            op_mul.run(mA0, mB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k_tiles; g += NUM_SGS) {
                const size_t k0 = (size_t)g * (size_t)BLOCK_K;
                auto tAg = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device half*>(x_dual + k0), dextents<int32_t, 2>(BLOCK_K, M_in), array<int32_t, 2>{1, K});
                auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_stacked + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
                auto mA = tAg.slice(0, 0);
                auto mB = tBg.slice(0, block_n);
                op_mac.run(mA, mB, cT);
            }
            const uint16_t cap = cT.get_capacity();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint r = static_cast<uint>(idx[1]);
                    const uint c = static_cast<uint>(idx[0]);
                    if (r < 16u && c < 32u) sg_dst[r * 32u + c] = cT[i];
                }
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) {
            sg_dst[i] = 0.0f;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = tid & 31u;
    const uint row0 = tid >> 5;
    const uint u_block_n = static_cast<uint>(block_n);
    const uint gn = u_block_n + col;
    constexpr uint ROW_ITERS = MAX_ROWS / NUM_SGS;

    uint s_idx = 0u;
    uint slice_start = 0u;
    if (u_block_n < n0_lim) { s_idx = 0u; slice_start = 0u; }
    else if (u_block_n < n1_lim) { s_idx = 1u; slice_start = n0_lim; }
    else if (u_block_n < n2_lim) { s_idx = 2u; slice_start = n1_lim; }
    else { s_idx = 3u; slice_start = n2_lim; }
    const uint slice_n = params.slice_rows[s_idx];
    const uint local_block_n = u_block_n - slice_start;
    const bool single_slice_interior = (local_block_n + static_cast<uint>(TILE_N) <= slice_n);

    if (single_slice_interior) {
        const float ws = s_stacked[(size_t)params.scale_offsets[s_idx] + (size_t)(local_block_n + col)];
        device float* dst = contiguous_out
            ? out0
            : ((s_idx == 0u) ? out0 : ((s_idx == 1u) ? out1 : ((s_idx == 2u) ? out2 : out3)));
        const uint dst_col = contiguous_out ? gn : (local_block_n + col);
        const uint dst_stride = contiguous_out ? total_n : slice_n;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < ROW_ITERS; ++it) {
            const uint r = row0 + it * NUM_SGS;
            if (r < m_u) {
                const float y = reduce_f16_nax_pc_16x32<NUM_SGS, DUAL>(tg_partials, r, col, m_u);
                dst[(size_t)r * (size_t)dst_stride + (size_t)dst_col] = y * ws;
            }
        }
        return;
    }

    if (gn < total_n) {
        device const float* ws_base = s_stacked;
        uint ws_stride = 0u;
        resolve_stacked_scale_lane(s_stacked, params, n0_lim, n1_lim, n2_lim, total_n, gn, ws_base, ws_stride);
        const float ws = ws_base[0];
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < ROW_ITERS; ++it) {
            const uint r = row0 + it * NUM_SGS;
            if (r < m_u) {
                const float y = reduce_f16_nax_pc_16x32<NUM_SGS, DUAL>(tg_partials, r, col, m_u);
                *stacked_out_ptr(out0, out1, out2, out3, params, n0_lim, n1_lim, n2_lim, total_n, r, gn) = y * ws;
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
    threadgroup float tg_partials[8u * 16u * 32u];
    matmul_i8_dualfp16_nax_pc_stacked4_16x32_impl<8u, 64>(
        x_dual, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void matmul_i8_f16in_nax_pc_stacked4_16x32_sg8_f32(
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
    matmul_i8_dualfp16_nax_pc_stacked4_16x32_impl<8u, 64, false>(
        x_f16, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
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
    threadgroup float tg_partials[4u * 16u * 32u];
    matmul_i8_dualfp16_nax_pc_stacked4_16x32_impl<4u, 64>(
        x_dual, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

#endif // REFRACT_HAS_MPP_NAX
