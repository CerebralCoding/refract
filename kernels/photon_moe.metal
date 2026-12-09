#include <metal_stdlib>

using namespace metal;

// ---------------------------------------------------------------------------
// ABI Parameter Structs (matching src/metal/photon_kernels.zig exactly)
// ---------------------------------------------------------------------------

struct MoeRouterParams {
    uint m;
    uint d_model;
    uint num_experts;
    uint top_k;
    uint norm_topk_prob;
    uint _pad0;
};

struct MoeExpertParams {
    uint m;
    uint d_model;
    uint d_exp;
    uint num_experts;
    uint top_k;
    uint accumulate;
    uint _pad0;
    uint _pad1;
};

// ---------------------------------------------------------------------------
// 1. Router Projection + Softmax + Deterministic Top-K + Optional Renorm (FP32)
//    logits[m, e] = dot(x_norm[m], w_router[e])
//    probs = softmax(logits)
//    deterministic top_k with lowest-expert-index tie-breaking
//    Zero CPU/GPU sync for both prefill (M >= 1) and decode (M == 1).
// ---------------------------------------------------------------------------

kernel void moe_router_topk_f32(
    device const float* x_norm [[buffer(0)]],
    device const float* w_router [[buffer(1)]],
    device uint* topk_ids [[buffer(2)]],
    device float* topk_weights [[buffer(3)]],
    constant MoeRouterParams& params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint row = tg_id;
    if (row >= params.m) return;

    const uint d = params.d_model;
    const uint E = params.num_experts;
    const uint K = params.top_k;
    device const float* x_row = x_norm + (size_t)row * (size_t)d;

    threadgroup float tg_logits[256];

    for (uint e = simd_id; e < E; e += simd_groups) {
        device const float* w_row = w_router + (size_t)e * (size_t)d;
        float acc = 0.0f;
        for (uint k = simd_lane; k < d; k += 32u) {
            acc += x_row[k] * w_row[k];
        }
        float sum = simd_sum(acc);
        if (simd_lane == 0u) {
            tg_logits[e] = sum;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float max_val = -INFINITY;
        for (uint e = 0u; e < E; ++e) {
            float v = tg_logits[e];
            if (v > max_val) max_val = v;
        }

        float sum_exp = 0.0f;
        for (uint e = 0u; e < E; ++e) {
            float ex = exp(tg_logits[e] - max_val);
            tg_logits[e] = ex;
            sum_exp += ex;
        }
        float inv_sum = 1.0f / sum_exp;
        for (uint e = 0u; e < E; ++e) {
            tg_logits[e] *= inv_sum;
        }

        bool used[256];
        for (uint e = 0u; e < E; ++e) used[e] = false;

        float w_sum = 0.0f;
        device uint* dst_ids = topk_ids + (size_t)row * (size_t)K;
        device float* dst_w = topk_weights + (size_t)row * (size_t)K;

        for (uint ki = 0u; ki < K; ++ki) {
            uint best_e = 0u;
            float best_p = -INFINITY;
            bool found = false;
            for (uint e = 0u; e < E; ++e) {
                if (used[e]) continue;
                float p = tg_logits[e];
                if (!found || p > best_p) {
                    best_e = e;
                    best_p = p;
                    found = true;
                }
            }
            used[best_e] = true;
            dst_ids[ki] = best_e;
            dst_w[ki] = best_p;
            w_sum += best_p;
        }

        if (params.norm_topk_prob != 0u && w_sum > 0.0f) {
            float inv_w = 1.0f / w_sum;
            for (uint ki = 0u; ki < K; ++ki) {
                dst_w[ki] *= inv_w;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. FP32 Routed Expert Gate + Up + SiLU*Mul (Exact CPU Parity)
//    hidden[m, ki, h] = SiLU(dot(x[m], W_gate[e, h])) * dot(x[m], W_up[e, h])
//    where e = topk_ids[m, ki].
// ---------------------------------------------------------------------------

kernel void moe_routed_gate_up_silu_f32(
    device const float* x_norm [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* w_gate [[buffer(2)]],
    device const float* w_up [[buffer(3)]],
    device float* hidden [[buffer(4)]],
    constant MoeExpertParams& params [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint h0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint h1 = h0 + 1u;
    const uint ki = tg_id.y;
    const uint m = tg_id.z;
    if (h0 >= params.d_exp || ki >= params.top_k || m >= params.m) return;

    const bool has_h1 = (h1 < params.d_exp);
    const uint e = topk_ids[(size_t)m * (size_t)params.top_k + (size_t)ki];
    const size_t d = (size_t)params.d_model;
    const size_t exp_stride = (size_t)params.d_exp * d;

    device const float* x_row = x_norm + (size_t)m * d;
    device const float* wg0 = w_gate + (size_t)e * exp_stride + (size_t)h0 * d;
    device const float* wg1 = has_h1 ? (wg0 + d) : wg0;
    device const float* wu0 = w_up + (size_t)e * exp_stride + (size_t)h0 * d;
    device const float* wu1 = has_h1 ? (wu0 + d) : wu0;

    float g0 = 0.0f, g1 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f;

    const uint d_vec = params.d_model & ~3u;
    for (uint k = simd_lane * 4u; k < d_vec; k += 128u) {
        const float4 xv = float4(*(device const packed_float4*)(x_row + k));
        g0 += dot(xv, float4(*(device const packed_float4*)(wg0 + k)));
        u0 += dot(xv, float4(*(device const packed_float4*)(wu0 + k)));
        if (has_h1) {
            g1 += dot(xv, float4(*(device const packed_float4*)(wg1 + k)));
            u1 += dot(xv, float4(*(device const packed_float4*)(wu1 + k)));
        }
    }
    const uint k_tail = d_vec + simd_lane;
    if (k_tail < params.d_model) {
        const float xv = x_row[k_tail];
        g0 += xv * wg0[k_tail];
        u0 += xv * wu0[k_tail];
        if (has_h1) {
            g1 += xv * wg1[k_tail];
            u1 += xv * wu1[k_tail];
        }
    }

    const float sg0 = simd_sum(g0);
    const float su0 = simd_sum(u0);
    const size_t out_base = ((size_t)m * (size_t)params.top_k + (size_t)ki) * (size_t)params.d_exp;
    if (simd_lane == 0u) {
        hidden[out_base + (size_t)h0] = (sg0 / (1.0f + exp(-sg0))) * su0;
    }
    if (has_h1) {
        const float sg1 = simd_sum(g1);
        const float su1 = simd_sum(u1);
        if (simd_lane == 0u) {
            hidden[out_base + (size_t)h1] = (sg1 / (1.0f + exp(-sg1))) * su1;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. FP32 Routed Expert Down Projection + Deterministic Weighted Accumulate
//    out[m, o] = sum_{ki=0..K-1} w[m, ki] * dot(hidden[m, ki], W_down[e, o])
// ---------------------------------------------------------------------------

kernel void moe_routed_down_accum_f32(
    device const float* hidden [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const float* w_down [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant MoeExpertParams& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint o0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint o1 = o0 + 1u;
    const uint m = tg_id.y;
    if (o0 >= params.d_model || m >= params.m) return;

    const bool has_o1 = (o1 < params.d_model);
    const size_t d_exp = (size_t)params.d_exp;
    const size_t exp_stride = (size_t)params.d_model * d_exp;
    const uint de_vec = params.d_exp & ~3u;

    float total0 = 0.0f;
    float total1 = 0.0f;

    for (uint ki = 0u; ki < params.top_k; ++ki) {
        const size_t slot = (size_t)m * (size_t)params.top_k + (size_t)ki;
        const uint e = topk_ids[slot];
        const float w_i = topk_weights[slot];

        device const float* h_row = hidden + slot * d_exp;
        device const float* wd0 = w_down + (size_t)e * exp_stride + (size_t)o0 * d_exp;
        device const float* wd1 = has_o1 ? (wd0 + d_exp) : wd0;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint k = simd_lane * 4u; k < de_vec; k += 128u) {
            const float4 hv = float4(*(device const packed_float4*)(h_row + k));
            acc0 += dot(hv, float4(*(device const packed_float4*)(wd0 + k)));
            if (has_o1) {
                acc1 += dot(hv, float4(*(device const packed_float4*)(wd1 + k)));
            }
        }
        const uint k_tail = de_vec + simd_lane;
        if (k_tail < params.d_exp) {
            const float hv = h_row[k_tail];
            acc0 += hv * wd0[k_tail];
            if (has_o1) acc1 += hv * wd1[k_tail];
        }

        const float s0 = simd_sum(acc0);
        if (simd_lane == 0u) total0 += w_i * s0;
        if (has_o1) {
            const float s1 = simd_sum(acc1);
            if (simd_lane == 0u) total1 += w_i * s1;
        }
    }

    if (simd_lane == 0u) {
        const size_t dst = (size_t)m * (size_t)params.d_model;
        if (params.accumulate != 0u) {
            out[dst + (size_t)o0] += total0;
            if (has_o1) out[dst + (size_t)o1] += total1;
        } else {
            out[dst + (size_t)o0] = total0;
            if (has_o1) out[dst + (size_t)o1] = total1;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Per-Row INT8 Routed Expert Gate + Up + SiLU*Mul (Decode M=1 & Small-M)
//    Reads ONLY the K_e selected experts in coalesced packed_char4!
// ---------------------------------------------------------------------------

kernel void moe_routed_gate_up_silu_i8_f32(
    device const float* x_norm [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const char* w_gate [[buffer(2)]],
    device const float* s_gate [[buffer(3)]],
    device const char* w_up [[buffer(4)]],
    device const float* s_up [[buffer(5)]],
    device float* hidden [[buffer(6)]],
    constant MoeExpertParams& params [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint h0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint h1 = h0 + 1u;
    const uint ki = tg_id.y;
    const uint m = tg_id.z;
    if (h0 >= params.d_exp || ki >= params.top_k || m >= params.m) return;

    const bool has_h1 = (h1 < params.d_exp);
    const uint e = topk_ids[(size_t)m * (size_t)params.top_k + (size_t)ki];
    const size_t d = (size_t)params.d_model;
    const size_t exp_stride = (size_t)params.d_exp * d;
    const size_t scale_base = (size_t)e * (size_t)params.d_exp;

    device const float* x_row = x_norm + (size_t)m * d;
    device const char* wg0 = w_gate + (size_t)e * exp_stride + (size_t)h0 * d;
    device const char* wg1 = has_h1 ? (wg0 + d) : wg0;
    device const char* wu0 = w_up + (size_t)e * exp_stride + (size_t)h0 * d;
    device const char* wu1 = has_h1 ? (wu0 + d) : wu0;

    float g0 = 0.0f, g1 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f;

    const uint d_vec = params.d_model & ~3u;
    uint k = simd_lane * 4u;
    for (; k + 128u < d_vec; k += 256u) {
        const float4 xv0 = float4(*(device const packed_float4*)(x_row + k));
        g0 += dot(xv0, float4(char4(*(device const packed_char4*)(wg0 + k))));
        u0 += dot(xv0, float4(char4(*(device const packed_char4*)(wu0 + k))));
        if (has_h1) {
            g1 += dot(xv0, float4(char4(*(device const packed_char4*)(wg1 + k))));
            u1 += dot(xv0, float4(char4(*(device const packed_char4*)(wu1 + k))));
        }

        const uint k2 = k + 128u;
        const float4 xv1 = float4(*(device const packed_float4*)(x_row + k2));
        g0 += dot(xv1, float4(char4(*(device const packed_char4*)(wg0 + k2))));
        u0 += dot(xv1, float4(char4(*(device const packed_char4*)(wu0 + k2))));
        if (has_h1) {
            g1 += dot(xv1, float4(char4(*(device const packed_char4*)(wg1 + k2))));
            u1 += dot(xv1, float4(char4(*(device const packed_char4*)(wu1 + k2))));
        }
    }
    for (; k < d_vec; k += 128u) {
        const float4 xv = float4(*(device const packed_float4*)(x_row + k));
        g0 += dot(xv, float4(char4(*(device const packed_char4*)(wg0 + k))));
        u0 += dot(xv, float4(char4(*(device const packed_char4*)(wu0 + k))));
        if (has_h1) {
            g1 += dot(xv, float4(char4(*(device const packed_char4*)(wg1 + k))));
            u1 += dot(xv, float4(char4(*(device const packed_char4*)(wu1 + k))));
        }
    }
    const uint k_tail = d_vec + simd_lane;
    if (k_tail < params.d_model) {
        const float xv = x_row[k_tail];
        g0 += xv * float(wg0[k_tail]);
        u0 += xv * float(wu0[k_tail]);
        if (has_h1) {
            g1 += xv * float(wg1[k_tail]);
            u1 += xv * float(wu1[k_tail]);
        }
    }

    const float sg0 = simd_sum(g0) * s_gate[scale_base + (size_t)h0];
    const float su0 = simd_sum(u0) * s_up[scale_base + (size_t)h0];
    const size_t out_base = ((size_t)m * (size_t)params.top_k + (size_t)ki) * (size_t)params.d_exp;
    if (simd_lane == 0u) {
        hidden[out_base + (size_t)h0] = (sg0 / (1.0f + exp(-sg0))) * su0;
    }
    if (has_h1) {
        const float sg1 = simd_sum(g1) * s_gate[scale_base + (size_t)h1];
        const float su1 = simd_sum(u1) * s_up[scale_base + (size_t)h1];
        if (simd_lane == 0u) {
            hidden[out_base + (size_t)h1] = (sg1 / (1.0f + exp(-sg1))) * su1;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Per-Row INT8 Routed Expert Down Projection + Deterministic Accumulate
// ---------------------------------------------------------------------------

kernel void moe_routed_down_accum_i8_f32(
    device const float* hidden [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const char* w_down [[buffer(3)]],
    device const float* s_down [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant MoeExpertParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint o0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint o1 = o0 + 1u;
    const uint m = tg_id.y;
    if (o0 >= params.d_model || m >= params.m) return;

    const bool has_o1 = (o1 < params.d_model);
    const size_t d_exp = (size_t)params.d_exp;
    const size_t exp_stride = (size_t)params.d_model * d_exp;
    const uint de_vec = params.d_exp & ~3u;

    float total0 = 0.0f;
    float total1 = 0.0f;

    for (uint ki = 0u; ki < params.top_k; ++ki) {
        const size_t slot = (size_t)m * (size_t)params.top_k + (size_t)ki;
        const uint e = topk_ids[slot];
        const float w_i = topk_weights[slot];
        const size_t scale_base = (size_t)e * (size_t)params.d_model;

        device const float* h_row = hidden + slot * d_exp;
        device const char* wd0 = w_down + (size_t)e * exp_stride + (size_t)o0 * d_exp;
        device const char* wd1 = has_o1 ? (wd0 + d_exp) : wd0;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        uint k = simd_lane * 4u;
        for (; k + 128u < de_vec; k += 256u) {
            const float4 hv0 = float4(*(device const packed_float4*)(h_row + k));
            acc0 += dot(hv0, float4(char4(*(device const packed_char4*)(wd0 + k))));
            if (has_o1) acc1 += dot(hv0, float4(char4(*(device const packed_char4*)(wd1 + k))));

            const uint k2 = k + 128u;
            const float4 hv1 = float4(*(device const packed_float4*)(h_row + k2));
            acc0 += dot(hv1, float4(char4(*(device const packed_char4*)(wd0 + k2))));
            if (has_o1) acc1 += dot(hv1, float4(char4(*(device const packed_char4*)(wd1 + k2))));
        }
        for (; k < de_vec; k += 128u) {
            const float4 hv = float4(*(device const packed_float4*)(h_row + k));
            acc0 += dot(hv, float4(char4(*(device const packed_char4*)(wd0 + k))));
            if (has_o1) acc1 += dot(hv, float4(char4(*(device const packed_char4*)(wd1 + k))));
        }
        const uint k_tail = de_vec + simd_lane;
        if (k_tail < params.d_exp) {
            const float hv = h_row[k_tail];
            acc0 += hv * float(wd0[k_tail]);
            if (has_o1) acc1 += hv * float(wd1[k_tail]);
        }

        const float s0 = simd_sum(acc0) * s_down[scale_base + (size_t)o0];
        if (simd_lane == 0u) total0 += w_i * s0;
        if (has_o1) {
            const float s1 = simd_sum(acc1) * s_down[scale_base + (size_t)o1];
            if (simd_lane == 0u) total1 += w_i * s1;
        }
    }

    if (simd_lane == 0u) {
        const size_t dst = (size_t)m * (size_t)params.d_model;
        if (params.accumulate != 0u) {
            out[dst + (size_t)o0] += total0;
            if (has_o1) out[dst + (size_t)o1] += total1;
        } else {
            out[dst + (size_t)o0] = total0;
            if (has_o1) out[dst + (size_t)o1] = total1;
        }
    }
}

// ---------------------------------------------------------------------------
// 6. GPU-Side Expert Bucketing + 4-Token Amortized INT8 Prefill Kernels (M > 4)
//    Zero CPU/GPU sync: groups routed (m, ki) slots by expert ID on GPU so
//    each expert's INT8 weights are read ONCE per 4 routed tokens during prefill!
// ---------------------------------------------------------------------------

kernel void moe_build_expert_buckets_u32(
    device const uint* topk_ids [[buffer(0)]],
    device uint* expert_offsets [[buffer(1)]],
    device uint* bucket_slots [[buffer(2)]],
    constant MoeExpertParams& params [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid != 0u) return;
    const uint E = params.num_experts;
    const uint total_slots = params.m * params.top_k;

    uint counts[256];
    uint cursors[256];
    for (uint e = 0u; e < E; ++e) counts[e] = 0u;
    for (uint s = 0u; s < total_slots; ++s) {
        uint e = topk_ids[s];
        if (e < E) counts[e] += 1u;
    }

    uint run = 0u;
    for (uint e = 0u; e < E; ++e) {
        expert_offsets[e] = run;
        cursors[e] = run;
        run += counts[e];
    }
    expert_offsets[E] = run;

    for (uint s = 0u; s < total_slots; ++s) {
        uint e = topk_ids[s];
        if (e < E) {
            bucket_slots[cursors[e]] = s;
            cursors[e] += 1u;
        }
    }
}

kernel void moe_bucket_gate_up_silu_i8_f32(
    device const float* x_norm [[buffer(0)]],
    device const uint* expert_offsets [[buffer(1)]],
    device const uint* bucket_slots [[buffer(2)]],
    device const char* w_gate [[buffer(3)]],
    device const float* s_gate [[buffer(4)]],
    device const char* w_up [[buffer(5)]],
    device const float* s_up [[buffer(6)]],
    device float* hidden [[buffer(7)]],
    constant MoeExpertParams& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint h0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint h1 = h0 + 1u;
    const uint e = tg_id.y;
    if (h0 >= params.d_exp || e >= params.num_experts) return;

    const uint b_start = expert_offsets[e];
    const uint b_end = expert_offsets[e + 1u];
    if (b_start >= b_end) return;

    const bool has_h1 = (h1 < params.d_exp);
    const size_t d = (size_t)params.d_model;
    const size_t d_exp = (size_t)params.d_exp;
    const size_t exp_stride = d_exp * d;
    const size_t scale_base = (size_t)e * d_exp;
    const float sg_scale0 = s_gate[scale_base + (size_t)h0];
    const float su_scale0 = s_up[scale_base + (size_t)h0];
    const float sg_scale1 = has_h1 ? s_gate[scale_base + (size_t)h1] : 0.0f;
    const float su_scale1 = has_h1 ? s_up[scale_base + (size_t)h1] : 0.0f;

    device const char* wg0 = w_gate + (size_t)e * exp_stride + (size_t)h0 * d;
    device const char* wg1 = has_h1 ? (wg0 + d) : wg0;
    device const char* wu0 = w_up + (size_t)e * exp_stride + (size_t)h0 * d;
    device const char* wu1 = has_h1 ? (wu0 + d) : wu0;
    const uint d_vec = params.d_model & ~3u;

    for (uint bi = b_start; bi < b_end; bi += 4u) {
        const uint cnt = min(4u, b_end - bi);
        const uint sl0 = bucket_slots[bi];
        const uint sl1 = (cnt > 1u) ? bucket_slots[bi + 1u] : sl0;
        const uint sl2 = (cnt > 2u) ? bucket_slots[bi + 2u] : sl0;
        const uint sl3 = (cnt > 3u) ? bucket_slots[bi + 3u] : sl0;

        device const float* x0 = x_norm + (size_t)(sl0 / params.top_k) * d;
        device const float* x1 = x_norm + (size_t)(sl1 / params.top_k) * d;
        device const float* x2 = x_norm + (size_t)(sl2 / params.top_k) * d;
        device const float* x3 = x_norm + (size_t)(sl3 / params.top_k) * d;

        float g0_0 = 0.0f, g0_1 = 0.0f, g0_2 = 0.0f, g0_3 = 0.0f;
        float u0_0 = 0.0f, u0_1 = 0.0f, u0_2 = 0.0f, u0_3 = 0.0f;
        float g1_0 = 0.0f, g1_1 = 0.0f, g1_2 = 0.0f, g1_3 = 0.0f;
        float u1_0 = 0.0f, u1_1 = 0.0f, u1_2 = 0.0f, u1_3 = 0.0f;

        for (uint k = simd_lane * 4u; k < d_vec; k += 128u) {
            const float4 wg0v = float4(char4(*(device const packed_char4*)(wg0 + k)));
            const float4 wu0v = float4(char4(*(device const packed_char4*)(wu0 + k)));
            const float4 wg1v = has_h1 ? float4(char4(*(device const packed_char4*)(wg1 + k))) : float4(0.0f);
            const float4 wu1v = has_h1 ? float4(char4(*(device const packed_char4*)(wu1 + k))) : float4(0.0f);

            const float4 xv0 = float4(*(device const packed_float4*)(x0 + k));
            g0_0 += dot(xv0, wg0v); u0_0 += dot(xv0, wu0v);
            if (has_h1) { g1_0 += dot(xv0, wg1v); u1_0 += dot(xv0, wu1v); }

            if (cnt > 1u) {
                const float4 xv1 = float4(*(device const packed_float4*)(x1 + k));
                g0_1 += dot(xv1, wg0v); u0_1 += dot(xv1, wu0v);
                if (has_h1) { g1_1 += dot(xv1, wg1v); u1_1 += dot(xv1, wu1v); }
            }
            if (cnt > 2u) {
                const float4 xv2 = float4(*(device const packed_float4*)(x2 + k));
                g0_2 += dot(xv2, wg0v); u0_2 += dot(xv2, wu0v);
                if (has_h1) { g1_2 += dot(xv2, wg1v); u1_2 += dot(xv2, wu1v); }
            }
            if (cnt > 3u) {
                const float4 xv3 = float4(*(device const packed_float4*)(x3 + k));
                g0_3 += dot(xv3, wg0v); u0_3 += dot(xv3, wu0v);
                if (has_h1) { g1_3 += dot(xv3, wg1v); u1_3 += dot(xv3, wu1v); }
            }
        }
        const uint k_tail = d_vec + simd_lane;
        if (k_tail < params.d_model) {
            const float wg0t = float(wg0[k_tail]);
            const float wu0t = float(wu0[k_tail]);
            const float wg1t = has_h1 ? float(wg1[k_tail]) : 0.0f;
            const float wu1t = has_h1 ? float(wu1[k_tail]) : 0.0f;

            g0_0 += x0[k_tail] * wg0t; u0_0 += x0[k_tail] * wu0t;
            if (has_h1) { g1_0 += x0[k_tail] * wg1t; u1_0 += x0[k_tail] * wu1t; }
            if (cnt > 1u) {
                g0_1 += x1[k_tail] * wg0t; u0_1 += x1[k_tail] * wu0t;
                if (has_h1) { g1_1 += x1[k_tail] * wg1t; u1_1 += x1[k_tail] * wu1t; }
            }
            if (cnt > 2u) {
                g0_2 += x2[k_tail] * wg0t; u0_2 += x2[k_tail] * wu0t;
                if (has_h1) { g1_2 += x2[k_tail] * wg1t; u1_2 += x2[k_tail] * wu1t; }
            }
            if (cnt > 3u) {
                g0_3 += x3[k_tail] * wg0t; u0_3 += x3[k_tail] * wu0t;
                if (has_h1) { g1_3 += x3[k_tail] * wg1t; u1_3 += x3[k_tail] * wu1t; }
            }
        }

        const float r_g0_0 = simd_sum(g0_0) * sg_scale0;
        const float r_u0_0 = simd_sum(u0_0) * su_scale0;
        if (simd_lane == 0u) hidden[(size_t)sl0 * d_exp + (size_t)h0] = (r_g0_0 / (1.0f + exp(-r_g0_0))) * r_u0_0;
        if (cnt > 1u) {
            const float r_g0_1 = simd_sum(g0_1) * sg_scale0;
            const float r_u0_1 = simd_sum(u0_1) * su_scale0;
            if (simd_lane == 0u) hidden[(size_t)sl1 * d_exp + (size_t)h0] = (r_g0_1 / (1.0f + exp(-r_g0_1))) * r_u0_1;
        }
        if (cnt > 2u) {
            const float r_g0_2 = simd_sum(g0_2) * sg_scale0;
            const float r_u0_2 = simd_sum(u0_2) * su_scale0;
            if (simd_lane == 0u) hidden[(size_t)sl2 * d_exp + (size_t)h0] = (r_g0_2 / (1.0f + exp(-r_g0_2))) * r_u0_2;
        }
        if (cnt > 3u) {
            const float r_g0_3 = simd_sum(g0_3) * sg_scale0;
            const float r_u0_3 = simd_sum(u0_3) * su_scale0;
            if (simd_lane == 0u) hidden[(size_t)sl3 * d_exp + (size_t)h0] = (r_g0_3 / (1.0f + exp(-r_g0_3))) * r_u0_3;
        }

        if (has_h1) {
            const float r_g1_0 = simd_sum(g1_0) * sg_scale1;
            const float r_u1_0 = simd_sum(u1_0) * su_scale1;
            if (simd_lane == 0u) hidden[(size_t)sl0 * d_exp + (size_t)h1] = (r_g1_0 / (1.0f + exp(-r_g1_0))) * r_u1_0;
            if (cnt > 1u) {
                const float r_g1_1 = simd_sum(g1_1) * sg_scale1;
                const float r_u1_1 = simd_sum(u1_1) * su_scale1;
                if (simd_lane == 0u) hidden[(size_t)sl1 * d_exp + (size_t)h1] = (r_g1_1 / (1.0f + exp(-r_g1_1))) * r_u1_1;
            }
            if (cnt > 2u) {
                const float r_g1_2 = simd_sum(g1_2) * sg_scale1;
                const float r_u1_2 = simd_sum(u1_2) * su_scale1;
                if (simd_lane == 0u) hidden[(size_t)sl2 * d_exp + (size_t)h1] = (r_g1_2 / (1.0f + exp(-r_g1_2))) * r_u1_2;
            }
            if (cnt > 3u) {
                const float r_g1_3 = simd_sum(g1_3) * sg_scale1;
                const float r_u1_3 = simd_sum(u1_3) * su_scale1;
                if (simd_lane == 0u) hidden[(size_t)sl3 * d_exp + (size_t)h1] = (r_g1_3 / (1.0f + exp(-r_g1_3))) * r_u1_3;
            }
        }
    }
}

kernel void moe_bucket_down_i8_f32(
    device const float* hidden [[buffer(0)]],
    device const uint* expert_offsets [[buffer(1)]],
    device const uint* bucket_slots [[buffer(2)]],
    device const char* w_down [[buffer(3)]],
    device const float* s_down [[buffer(4)]],
    device float* expert_out [[buffer(5)]],
    constant MoeExpertParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint o0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint o1 = o0 + 1u;
    const uint e = tg_id.y;
    if (o0 >= params.d_model || e >= params.num_experts) return;

    const uint b_start = expert_offsets[e];
    const uint b_end = expert_offsets[e + 1u];
    if (b_start >= b_end) return;

    const bool has_o1 = (o1 < params.d_model);
    const size_t d = (size_t)params.d_model;
    const size_t d_exp = (size_t)params.d_exp;
    const size_t exp_stride = d * d_exp;
    const size_t scale_base = (size_t)e * d;
    const float sd0 = s_down[scale_base + (size_t)o0];
    const float sd1 = has_o1 ? s_down[scale_base + (size_t)o1] : 0.0f;

    device const char* wd0 = w_down + (size_t)e * exp_stride + (size_t)o0 * d_exp;
    device const char* wd1 = has_o1 ? (wd0 + d_exp) : wd0;
    const uint de_vec = params.d_exp & ~3u;

    for (uint bi = b_start; bi < b_end; bi += 4u) {
        const uint cnt = min(4u, b_end - bi);
        const uint sl0 = bucket_slots[bi];
        const uint sl1 = (cnt > 1u) ? bucket_slots[bi + 1u] : sl0;
        const uint sl2 = (cnt > 2u) ? bucket_slots[bi + 2u] : sl0;
        const uint sl3 = (cnt > 3u) ? bucket_slots[bi + 3u] : sl0;

        device const float* h0 = hidden + (size_t)sl0 * d_exp;
        device const float* h1 = hidden + (size_t)sl1 * d_exp;
        device const float* h2 = hidden + (size_t)sl2 * d_exp;
        device const float* h3 = hidden + (size_t)sl3 * d_exp;

        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

        for (uint k = simd_lane * 4u; k < de_vec; k += 128u) {
            const float4 wd0v = float4(char4(*(device const packed_char4*)(wd0 + k)));
            const float4 wd1v = has_o1 ? float4(char4(*(device const packed_char4*)(wd1 + k))) : float4(0.0f);

            const float4 hv0 = float4(*(device const packed_float4*)(h0 + k));
            a0_0 += dot(hv0, wd0v);
            if (has_o1) a1_0 += dot(hv0, wd1v);
            if (cnt > 1u) {
                const float4 hv1 = float4(*(device const packed_float4*)(h1 + k));
                a0_1 += dot(hv1, wd0v);
                if (has_o1) a1_1 += dot(hv1, wd1v);
            }
            if (cnt > 2u) {
                const float4 hv2 = float4(*(device const packed_float4*)(h2 + k));
                a0_2 += dot(hv2, wd0v);
                if (has_o1) a1_2 += dot(hv2, wd1v);
            }
            if (cnt > 3u) {
                const float4 hv3 = float4(*(device const packed_float4*)(h3 + k));
                a0_3 += dot(hv3, wd0v);
                if (has_o1) a1_3 += dot(hv3, wd1v);
            }
        }
        const uint k_tail = de_vec + simd_lane;
        if (k_tail < params.d_exp) {
            const float wd0t = float(wd0[k_tail]);
            const float wd1t = has_o1 ? float(wd1[k_tail]) : 0.0f;
            a0_0 += h0[k_tail] * wd0t;
            if (has_o1) a1_0 += h0[k_tail] * wd1t;
            if (cnt > 1u) { a0_1 += h1[k_tail] * wd0t; if (has_o1) a1_1 += h1[k_tail] * wd1t; }
            if (cnt > 2u) { a0_2 += h2[k_tail] * wd0t; if (has_o1) a1_2 += h2[k_tail] * wd1t; }
            if (cnt > 3u) { a0_3 += h3[k_tail] * wd0t; if (has_o1) a1_3 += h3[k_tail] * wd1t; }
        }

        const float r0_0 = simd_sum(a0_0) * sd0;
        if (simd_lane == 0u) expert_out[(size_t)sl0 * d + (size_t)o0] = r0_0;
        if (cnt > 1u) { const float r = simd_sum(a0_1) * sd0; if (simd_lane == 0u) expert_out[(size_t)sl1 * d + (size_t)o0] = r; }
        if (cnt > 2u) { const float r = simd_sum(a0_2) * sd0; if (simd_lane == 0u) expert_out[(size_t)sl2 * d + (size_t)o0] = r; }
        if (cnt > 3u) { const float r = simd_sum(a0_3) * sd0; if (simd_lane == 0u) expert_out[(size_t)sl3 * d + (size_t)o0] = r; }

        if (has_o1) {
            const float r1_0 = simd_sum(a1_0) * sd1;
            if (simd_lane == 0u) expert_out[(size_t)sl0 * d + (size_t)o1] = r1_0;
            if (cnt > 1u) { const float r = simd_sum(a1_1) * sd1; if (simd_lane == 0u) expert_out[(size_t)sl1 * d + (size_t)o1] = r; }
            if (cnt > 2u) { const float r = simd_sum(a1_2) * sd1; if (simd_lane == 0u) expert_out[(size_t)sl2 * d + (size_t)o1] = r; }
            if (cnt > 3u) { const float r = simd_sum(a1_3) * sd1; if (simd_lane == 0u) expert_out[(size_t)sl3 * d + (size_t)o1] = r; }
        }
    }
}

kernel void moe_weighted_reduce_f32(
    device const float* expert_out [[buffer(0)]],
    device const float* topk_weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MoeExpertParams& params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= params.d_model || m >= params.m) return;

    const size_t d = (size_t)params.d_model;
    float acc = 0.0f;
    for (uint ki = 0u; ki < params.top_k; ++ki) {
        const size_t slot = (size_t)m * (size_t)params.top_k + (size_t)ki;
        acc += topk_weights[slot] * expert_out[slot * d + (size_t)col];
    }
    const size_t dst = (size_t)m * d + (size_t)col;
    if (params.accumulate != 0u) {
        out[dst] += acc;
    } else {
        out[dst] = acc;
    }
}
