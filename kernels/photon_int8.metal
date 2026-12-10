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

    float total0 = simd_sum(acc0) * scales[n0];
    if (simd_lane == 0u) {
        if (params.has_bias != 0u) {
            total0 += bias[n0];
        }
        out[(size_t)m * (size_t)params.n + (size_t)n0] = total0;
    }

    if (has_n1) {
        float total1 = simd_sum(acc1) * scales[n1];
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
    float total0 = simd_sum(acc0) * scales[n0];
    if (simd_lane == 0u) {
        if (params.has_bias != 0u) {
            total0 += bias[n0];
        }
        out[row_off + (size_t)n0] = residual[row_off + (size_t)n0] + total0;
    }

    if (has_n1) {
        float total1 = simd_sum(acc1) * scales[n1];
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

    const float total0 = simd_sum(acc0) * scale0 + bias0;
    if (simd_lane == 0u) {
        *dst0 = total0;
    }
    if (has_r1) {
        const float total1 = simd_sum(acc1) * scale1 + bias1;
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

    const float g0 = simd_sum(ag0) * scales_gate[n0];
    const float u0 = simd_sum(au0) * scales_up[n0];
    if (simd_lane == 0u) {
        out[(size_t)m * (size_t)params.n + (size_t)n0] = (g0 / (1.0f + exp(-g0))) * u0;
    }

    if (has_n1) {
        const float g1 = simd_sum(ag1) * scales_gate[n1];
        const float u1 = simd_sum(au1) * scales_up[n1];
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

    const size_t n_stride = (size_t)params.n;
    const float s0 = scales[n0];
    const float b0 = (params.has_bias != 0u) ? bias[n0] : 0.0f;

    {
        float t0 = simd_sum(acc0_0) * s0;
        if (simd_lane == 0u) out[(size_t)n0] = t0 + b0;
        if (m_cnt > 1u) {
            float t1 = simd_sum(acc0_1) * s0;
            if (simd_lane == 0u) out[n_stride + (size_t)n0] = t1 + b0;
        }
        if (m_cnt > 2u) {
            float t2 = simd_sum(acc0_2) * s0;
            if (simd_lane == 0u) out[2u * n_stride + (size_t)n0] = t2 + b0;
        }
        if (m_cnt > 3u) {
            float t3 = simd_sum(acc0_3) * s0;
            if (simd_lane == 0u) out[3u * n_stride + (size_t)n0] = t3 + b0;
        }
    }

    if (has_n1) {
        const float s1 = scales[n1];
        const float b1 = (params.has_bias != 0u) ? bias[n1] : 0.0f;
        float t0 = simd_sum(acc1_0) * s1;
        if (simd_lane == 0u) out[(size_t)n1] = t0 + b1;
        if (m_cnt > 1u) {
            float t1 = simd_sum(acc1_1) * s1;
            if (simd_lane == 0u) out[n_stride + (size_t)n1] = t1 + b1;
        }
        if (m_cnt > 2u) {
            float t2 = simd_sum(acc1_2) * s1;
            if (simd_lane == 0u) out[2u * n_stride + (size_t)n1] = t2 + b1;
        }
        if (m_cnt > 3u) {
            float t3 = simd_sum(acc1_3) * s1;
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
                if (params.has_bias != 0u) {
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
                    if (params.has_bias != 0u) {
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
        dst[gid] = half(src[gid]);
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

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(K, M));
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
                if (params.has_bias != 0u) {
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
                    if (params.has_bias != 0u) {
                        val += bias[gn];
                    }
                    cT[i] = val;
                }
            }
        }
        cT.store(mC);
    }
}

kernel void matmul_i8_nax_f16_f32(
    device const half* x [[buffer(0)]],
    device const int8_t* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearI8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    matmul_i8_nax_f16_impl<64, 64>(x, w, scales, bias, out, params, tg_id);
}

kernel void matmul_i8_nax_f16_m16_f32(
    device const half* x [[buffer(0)]],
    device const int8_t* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearI8Params& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    matmul_i8_nax_f16_impl<16, 64>(x, w, scales, bias, out, params, tg_id);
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

#endif // REFRACT_HAS_MPP_NAX
