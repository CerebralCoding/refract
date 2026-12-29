#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

inline float4 bf16x4_to_f32x4(ushort4 bits) {
    return as_type<float4>(uint4(bits) << 16u);
}

inline ushort f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16u) | 0x0040u);
    uint rounding_bias = 0x7FFFu + ((u >> 16u) & 1u);
    return ushort((u + rounding_bias) >> 16u);
}

inline bool is_nonfinite_bits(float x) {
    return (as_type<uint>(x) & 0x7F800000u) == 0x7F800000u;
}

inline float tanh_safe(float x) {
    return tanh(clamp(x, -10.0f, 10.0f));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-clamp(x, -80.0f, 80.0f)));
}

inline float apply_softcap(float x, float cap) {
    if (cap <= 0.0f) return x;
    return tanh_safe(x / cap) * cap;
}

// ============================================================================
// 1. Concat target taps [tap_count, tap_m_stride, H] F32 -> [m, tap_count * H] F32
// Grid: tg_grid = ((tap_count * H / 4 + 255) / 256, m, 1), tg = (256, 1, 1)
// ============================================================================

struct DFlash2ConcatTapsParams {
    uint m;
    uint hidden;
    uint tap_count;
    uint tap_stride_elems; // tap_m_stride * hidden
};

kernel void dflash2_concat_taps(
    device const float* taps [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant DFlash2ConcatTapsParams& p [[buffer(2)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint tok = tg_id.y;
    if (tok >= p.m) return;

    uint total_h = p.tap_count * p.hidden;
    if ((p.hidden & 3u) == 0u) {
        uint total_v4 = total_h >> 2;
        uint v4 = tg_id.x * 256u + tid;
        if (v4 >= total_v4) return;
        uint h_v4 = p.hidden >> 2;
        uint t = v4 / h_v4;
        uint d_v4 = v4 - t * h_v4;
        ulong src_off = ulong(t) * ulong(p.tap_stride_elems) + ulong(tok) * p.hidden + ulong(d_v4) * 4ul;
        ulong dst_off = ulong(tok) * total_h + ulong(v4) * 4ul;
        *reinterpret_cast<device float4*>(out + dst_off) = *reinterpret_cast<device const float4*>(taps + src_off);
        return;
    }

    uint idx = tg_id.x * 256u + tid;
    if (idx >= total_h) return;
    uint t = idx / p.hidden;
    uint d = idx - t * p.hidden;
    out[ulong(tok) * total_h + idx] = taps[ulong(t) * ulong(p.tap_stride_elems) + ulong(tok) * p.hidden + d];
}

// ============================================================================
// 2. Block Init: row 0 = embed[anchor_tok], rows 1..B-1 = embed[mask_token_id]
//    Optionally fuses target `embed_norm` RMSNorm (0=none, 1=anchor only, 2=all).
// Grid: tg_grid = (block_size, 1, 1), tg = (256, 1, 1)
// ============================================================================

struct DFlash2BlockInitParams {
    uint block_size;
    uint hidden;
    uint anchor_tok;
    uint mask_token_id;
    uint norm_mode; // 0 = raw embed, 1 = norm anchor only, 2 = norm all rows
    float eps;
};

kernel void dflash2_init_block(
    device const ushort* embed_table [[buffer(0)]],
    device const ushort* embed_norm_w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant DFlash2BlockInitParams& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint b = tg_id.x;
    if (b >= p.block_size) return;

    uint tok = (b == 0u) ? p.anchor_tok : p.mask_token_id;
    bool do_norm = (p.norm_mode == 2u) || (p.norm_mode == 1u && b == 0u);
    device const ushort* src = embed_table + ulong(tok) * p.hidden;
    device float* dst = out + ulong(b) * p.hidden;

    if (!do_norm) {
        for (uint d = tid; d < p.hidden; d += 256u) {
            dst[d] = bf16_to_f32(src[d]);
        }
        return;
    }

    threadgroup float tg_sum[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    if ((p.hidden & 3u) == 0u && p.hidden <= 4096u) {
        uint d4 = p.hidden >> 2;
        float4 r0 = (tid < d4) ? bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(src + ulong(tid) * 4ul)) : float4(0.0f);
        float4 r1 = (tid + 256u < d4) ? bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(src + ulong(tid + 256u) * 4ul)) : float4(0.0f);
        float4 r2 = (tid + 512u < d4) ? bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(src + ulong(tid + 512u) * 4ul)) : float4(0.0f);
        float4 r3 = (tid + 768u < d4) ? bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(src + ulong(tid + 768u) * 4ul)) : float4(0.0f);
        float ss = (dot(r0, r0) + dot(r1, r1)) + (dot(r2, r2) + dot(r3, r3));
        float sg_ss = simd_sum(ss);
        if (lane == 0u) tg_sum[sg] = sg_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = ((tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3])) +
                    ((tg_sum[4] + tg_sum[5]) + (tg_sum[6] + tg_sum[7]));
        float inv = rsqrt(tot * (1.0f / float(p.hidden)) + p.eps);
        if (tid < d4) *reinterpret_cast<device float4*>(dst + ulong(tid) * 4ul) = r0 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid) * 4ul)));
        if (tid + 256u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 256u) * 4ul) = r1 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 256u) * 4ul)));
        if (tid + 512u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 512u) * 4ul) = r2 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 512u) * 4ul)));
        if (tid + 768u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 768u) * 4ul) = r3 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 768u) * 4ul)));
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < p.hidden; d += 256u) {
        float v = bf16_to_f32(src[d]);
        dst[d] = v;
        ss = fma(v, v, ss);
    }
    float sg_ss = simd_sum(ss);
    if (lane == 0u) tg_sum[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = ((tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3])) +
                    ((tg_sum[4] + tg_sum[5]) + (tg_sum[6] + tg_sum[7]));
        tg_sum[0] = rsqrt(tot / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_sum[0];
    for (uint d = tid; d < p.hidden; d += 256u) {
        dst[d] = dst[d] * inv * bf16_to_f32(embed_norm_w[d]);
    }
}

inline float4 df2_load_a8g64_f32x4(
    device const uchar* e_row,
    device const ushort* s_row,
    device const ushort* b_row,
    uint q
) {
    uint g = q >> 4u;
    float s = bf16_to_f32(s_row[g]);
    float b = bf16_to_f32(b_row[g]);
    uchar4 w4 = *reinterpret_cast<device const uchar4*>(e_row + ulong(q) * 4ul);
    return fma(float4(w4), float4(s), float4(b));
}

kernel void dflash2_init_block_a8g64(
    device const uchar* embed_w [[buffer(0)]],
    device const ushort* embed_norm_w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant DFlash2BlockInitParams& p [[buffer(3)]],
    device const ushort* embed_scales [[buffer(4)]],
    device const ushort* embed_biases [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint b = tg_id.x;
    if (b >= p.block_size) return;

    uint tok = (b == 0u) ? p.anchor_tok : p.mask_token_id;
    bool do_norm = (p.norm_mode == 2u) || (p.norm_mode == 1u && b == 0u);
    uint groups = p.hidden >> 6;
    device const uchar* e_row = embed_w + ulong(tok) * p.hidden;
    device const ushort* s_row = embed_scales + ulong(tok) * groups;
    device const ushort* b_row = embed_biases + ulong(tok) * groups;
    device float* dst = out + ulong(b) * p.hidden;

    if (!do_norm) {
        for (uint d = tid; d < p.hidden; d += 256u) {
            uint g = d >> 6;
            dst[d] = fma(float(e_row[d]), bf16_to_f32(s_row[g]), bf16_to_f32(b_row[g]));
        }
        return;
    }

    threadgroup float tg_sum[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    if ((p.hidden & 63u) == 0u && p.hidden <= 4096u) {
        uint d4 = p.hidden >> 2;
        float4 r0 = (tid < d4) ? df2_load_a8g64_f32x4(e_row, s_row, b_row, tid) : float4(0.0f);
        float4 r1 = (tid + 256u < d4) ? df2_load_a8g64_f32x4(e_row, s_row, b_row, tid + 256u) : float4(0.0f);
        float4 r2 = (tid + 512u < d4) ? df2_load_a8g64_f32x4(e_row, s_row, b_row, tid + 512u) : float4(0.0f);
        float4 r3 = (tid + 768u < d4) ? df2_load_a8g64_f32x4(e_row, s_row, b_row, tid + 768u) : float4(0.0f);
        float ss = (dot(r0, r0) + dot(r1, r1)) + (dot(r2, r2) + dot(r3, r3));
        float sg_ss = simd_sum(ss);
        if (lane == 0u) tg_sum[sg] = sg_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = ((tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3])) +
                    ((tg_sum[4] + tg_sum[5]) + (tg_sum[6] + tg_sum[7]));
        float inv = rsqrt(tot * (1.0f / float(p.hidden)) + p.eps);
        if (tid < d4) *reinterpret_cast<device float4*>(dst + ulong(tid) * 4ul) = r0 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid) * 4ul)));
        if (tid + 256u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 256u) * 4ul) = r1 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 256u) * 4ul)));
        if (tid + 512u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 512u) * 4ul) = r2 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 512u) * 4ul)));
        if (tid + 768u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 768u) * 4ul) = r3 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 768u) * 4ul)));
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < p.hidden; d += 256u) {
        uint g = d >> 6;
        float v = fma(float(e_row[d]), bf16_to_f32(s_row[g]), bf16_to_f32(b_row[g]));
        dst[d] = v;
        ss = fma(v, v, ss);
    }
    float sg_ss = simd_sum(ss);
    if (lane == 0u) tg_sum[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = ((tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3])) +
                    ((tg_sum[4] + tg_sum[5]) + (tg_sum[6] + tg_sum[7]));
        tg_sum[0] = rsqrt(tot / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_sum[0];
    for (uint d = tid; d < p.hidden; d += 256u) {
        dst[d] = dst[d] * inv * bf16_to_f32(embed_norm_w[d]);
    }
}

// ============================================================================
// 3. GroupedDynamicCausalConv (`prepare` side=0, `finish` side=1 + optional residual)
//    base_kernel: [2, kernel_size, hidden] BF16
//    delta:       [m, 2, kernel_size, num_groups] F32
//    out[t, c] = sum_{tap=0..K-1, t>=tap} (base_kernel[side, tap, c] + delta[t, side, tap, c/group_size]) * x[t - tap, c]
//                (+ residual[t, c] if add_residual != 0)
// Grid: threads = (hidden, m, 1), tg = (min(256, hidden), 1, 1)
// ============================================================================

struct DFlash2DynConvParams {
    uint m;
    uint hidden;
    uint group_size;
    uint kernel_size;
    uint side;         // 0 = prepare, 1 = finish
    uint add_residual; // 0 = overwrite, 1 = add residual[t, c]
};

kernel void dflash2_grouped_dyn_conv(
    device const float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const ushort* base_kernel [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant DFlash2DynConvParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= p.hidden || t >= p.m) return;

    uint num_groups = p.hidden / p.group_size;
    uint g = c / p.group_size;
    uint ks = p.kernel_size;

    ulong base_side_off = ulong(p.side) * ulong(ks) * p.hidden;
    ulong delta_side_off = (ulong(t) * 2ul + ulong(p.side)) * ulong(ks) * num_groups;

    float acc = 0.0f;
    for (uint tap = 0u; tap < ks; ++tap) {
        if (t >= tap) {
            float k_static = bf16_to_f32(base_kernel[base_side_off + ulong(tap) * p.hidden + c]);
            float k_dyn = delta[delta_side_off + ulong(tap) * num_groups + g];
            acc = fma(k_static + k_dyn, x[ulong(t - tap) * p.hidden + c], acc);
        }
    }
    if (p.add_residual != 0u) {
        acc += residual[ulong(t) * p.hidden + c];
    }
    out[ulong(t) * p.hidden + c] = acc;
}

// ============================================================================
// 4. Per-head RMSNorm + NeoX RoPE + optional write to BF16 KV ring cache
// Grid: tg_grid = (num_heads, m, 1), tg = (128, 1, 1)
// ============================================================================

struct DFlash2RopeParams {
    uint m;
    uint num_heads;
    uint head_dim;
    uint start_pos;
    uint cache_cap;
    uint write_to_cache;
    float rope_theta;
    float eps;
};

kernel void dflash2_head_norm_rope(
    device float* x [[buffer(0)]],
    device const ushort* norm_w [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device ushort* k_cache [[buffer(3)]],
    device ushort* v_cache [[buffer(4)]],
    constant DFlash2RopeParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tg_id.x;
    uint tok = tg_id.y;
    if (h >= p.num_heads || tok >= p.m) return;

    threadgroup float tg_sum[4];
    threadgroup float tmp[256];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    ulong base = (ulong(tok) * p.num_heads + h) * p.head_dim;
    float ss = 0.0f;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        float val = x[base + d];
        tmp[d] = val;
        ss = fma(val, val, ss);
    }
    float sg_ss = simd_sum(ss);
    if (lane == 0u) tg_sum[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3]);
        tg_sum[0] = rsqrt(tot * (1.0f / float(p.head_dim)) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_sum[0];

    for (uint d = tid; d < p.head_dim; d += 128u) {
        tmp[d] = tmp[d] * inv * bf16_to_f32(norm_w[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_hd = p.head_dim >> 1;
    float pos = float(p.start_pos + tok);
    uint slot = (p.start_pos + tok) % p.cache_cap;
    ulong cache_base = (ulong(slot) * p.num_heads + h) * p.head_dim;
    float inv_hd = 1.0f / float(p.head_dim);

    for (uint d = tid; d < half_hd; d += 128u) {
        float inv_freq = pow(p.rope_theta, -float(2u * d) * inv_hd);
        float angle = pos * inv_freq;
        float c = cos(angle);
        float s = sin(angle);
        float a = tmp[d];
        float b = tmp[d + half_hd];
        float ra = a * c - b * s;
        float rb = a * s + b * c;
        if (p.write_to_cache != 0u) {
            k_cache[cache_base + d] = f32_to_bf16(ra);
            k_cache[cache_base + d + half_hd] = f32_to_bf16(rb);
            v_cache[cache_base + d] = f32_to_bf16(v_in[base + d]);
            v_cache[cache_base + d + half_hd] = f32_to_bf16(v_in[base + d + half_hd]);
        } else {
            x[base + d] = ra;
            x[base + d + half_hd] = rb;
        }
    }
}

// ============================================================================
// 5. Non-causal Sliding-Window GQA FlashAttention (BF16 context KV + F32 block KV)
// Grid: tg_grid = (num_heads, q_active_m, 1), tg = (128, 1, 1)
// ============================================================================

struct DFlash2SdpaParams {
    uint block_size;
    uint ctx_len;
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    uint window_size;
    uint is_sliding;
    uint cache_cap;
};

kernel void dflash2_sdpa(
    device const float* q [[buffer(0)]],
    device const ushort* k_ctx_cache [[buffer(1)]],
    device const ushort* v_ctx_cache [[buffer(2)]],
    device const float* k_blk [[buffer(3)]],
    device const float* v_blk [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant DFlash2SdpaParams& p [[buffer(6)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tg_id.x;
    uint tok = tg_id.y;
    if (h >= p.num_heads || tok >= p.block_size) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint gqa_ratio = p.num_heads / p.num_kv_heads;
    uint kh = h / gqa_ratio;
    constexpr float LOG2E = 1.4426950408889634f;
    float sm_scale_l2 = rsqrt(float(p.head_dim)) * LOG2E;

    uint ctx_start = 0u;
    if (p.is_sliding != 0u && p.ctx_len > p.window_size) {
        ctx_start = p.ctx_len - p.window_size;
    }
    uint ctx_count = p.ctx_len - ctx_start;
    ulong q_base = (ulong(tok) * p.num_heads + h) * p.head_dim;

    if (p.head_dim == 128u) {
        float4 q_reg = (*reinterpret_cast<device const float4*>(q + q_base + ulong(lane) * 4ul)) * sm_scale_l2;
        float4 acc = float4(0.0f);
        float m_sg = -FLT_MAX;
        float l_sg = 0.0f;

        ulong kv_stride = ulong(p.num_kv_heads) * 128ul;
        ulong kh_off = ulong(kh) * 128ul + ulong(lane) * 4ul;

        // 1. Context KV (BF16 cache) in 4-token blocks
        for (uint idx = sg * 4u; idx < ctx_count; idx += 16u) {
            uint n_valid = min(4u, ctx_count - idx);
            uint pos0 = (ctx_start + idx) % p.cache_cap;
            if (n_valid == 4u) {
                uint p1 = (pos0 + 1u < p.cache_cap) ? (pos0 + 1u) : (pos0 + 1u - p.cache_cap);
                uint p2 = (pos0 + 2u < p.cache_cap) ? (pos0 + 2u) : (pos0 + 2u - p.cache_cap);
                uint p3 = (pos0 + 3u < p.cache_cap) ? (pos0 + 3u) : (pos0 + 3u - p.cache_cap);
                ulong o0 = ulong(pos0) * kv_stride + kh_off;
                ulong o1 = ulong(p1) * kv_stride + kh_off;
                ulong o2 = ulong(p2) * kv_stride + kh_off;
                ulong o3 = ulong(p3) * kv_stride + kh_off;

                float sc0 = simd_sum(dot(q_reg, bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(k_ctx_cache + o0))));
                float sc1 = simd_sum(dot(q_reg, bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(k_ctx_cache + o1))));
                float sc2 = simd_sum(dot(q_reg, bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(k_ctx_cache + o2))));
                float sc3 = simd_sum(dot(q_reg, bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(k_ctx_cache + o3))));

                float m_new = max(m_sg, max(max(sc0, sc1), max(sc2, sc3)));
                float alpha = (l_sg > 0.0f) ? exp2(m_sg - m_new) : 0.0f;
                float w0 = exp2(sc0 - m_new);
                float w1 = exp2(sc1 - m_new);
                float w2 = exp2(sc2 - m_new);
                float w3 = exp2(sc3 - m_new);
                l_sg = l_sg * alpha + ((w0 + w1) + (w2 + w3));
                m_sg = m_new;

                acc = acc * alpha;
                acc = fma(float4(w0), bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(v_ctx_cache + o0)), acc);
                acc = fma(float4(w1), bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(v_ctx_cache + o1)), acc);
                acc = fma(float4(w2), bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(v_ctx_cache + o2)), acc);
                acc = fma(float4(w3), bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(v_ctx_cache + o3)), acc);
            } else {
                for (uint j = 0u; j < n_valid; ++j) {
                    uint pj = (pos0 + j < p.cache_cap) ? (pos0 + j) : (pos0 + j - p.cache_cap);
                    ulong oj = ulong(pj) * kv_stride + kh_off;
                    float score = simd_sum(dot(q_reg, bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(k_ctx_cache + oj))));
                    float m_new = max(m_sg, score);
                    float alpha = (l_sg > 0.0f) ? exp2(m_sg - m_new) : 0.0f;
                    float beta = exp2(score - m_new);
                    l_sg = l_sg * alpha + beta;
                    m_sg = m_new;
                    acc = fma(float4(beta), bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(v_ctx_cache + oj)), acc * alpha);
                }
            }
        }

        // 2. Block KV (F32, non-causal bidirectional within block)
        for (uint b_idx = sg; b_idx < p.block_size; b_idx += 4u) {
            ulong oj = ulong(b_idx) * kv_stride + kh_off;
            float score = simd_sum(dot(q_reg, *reinterpret_cast<device const float4*>(k_blk + oj)));
            float m_new = max(m_sg, score);
            float alpha = (l_sg > 0.0f) ? exp2(m_sg - m_new) : 0.0f;
            float beta = exp2(score - m_new);
            l_sg = l_sg * alpha + beta;
            m_sg = m_new;
            acc = fma(float4(beta), *reinterpret_cast<device const float4*>(v_blk + oj), acc * alpha);
        }

        threadgroup float tg_m[4];
        threadgroup float tg_l[4];
        threadgroup float tg_acc[4 * 128];
        if (lane == 0u) { tg_m[sg] = m_sg; tg_l[sg] = l_sg; }
        *reinterpret_cast<threadgroup float4*>(tg_acc + sg * 128u + lane * 4u) = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float w0 = (tg_l[0] > 0.0f) ? exp2(tg_m[0] - m_all) : 0.0f;
        float w1 = (tg_l[1] > 0.0f) ? exp2(tg_m[1] - m_all) : 0.0f;
        float w2 = (tg_l[2] > 0.0f) ? exp2(tg_m[2] - m_all) : 0.0f;
        float w3 = (tg_l[3] > 0.0f) ? exp2(tg_m[3] - m_all) : 0.0f;
        float l_all = (tg_l[0] * w0 + tg_l[1] * w1) + (tg_l[2] * w2 + tg_l[3] * w3);
        float v_all = (tg_acc[0u * 128u + tid] * w0 + tg_acc[1u * 128u + tid] * w1) +
                      (tg_acc[2u * 128u + tid] * w2 + tg_acc[3u * 128u + tid] * w3);
        out[q_base + tid] = (l_all > 0.0f) ? (v_all / l_all) : 0.0f;
        return;
    }

    uint d_iters = (p.head_dim + 31u) >> 5;
    float q_reg[8];
    float acc[8];
    for (uint i = 0u; i < d_iters; ++i) {
        uint d = lane + i * 32u;
        q_reg[i] = (d < p.head_dim) ? (q[q_base + d] * sm_scale_l2) : 0.0f;
        acc[i] = 0.0f;
    }

    uint total_kv = ctx_count + p.block_size;
    float m_sg = -FLT_MAX;
    float l_sg = 0.0f;

    for (uint idx = sg; idx < total_kv; idx += 4u) {
        float qk = 0.0f;
        if (idx < ctx_count) {
            uint pos = (ctx_start + idx) % p.cache_cap;
            ulong kv_base = (ulong(pos) * p.num_kv_heads + kh) * p.head_dim;
            for (uint i = 0u; i < d_iters; ++i) {
                uint d = lane + i * 32u;
                if (d < p.head_dim) qk = fma(q_reg[i], bf16_to_f32(k_ctx_cache[kv_base + d]), qk);
            }
            float score = simd_sum(qk);
            float m_new = max(m_sg, score);
            float alpha = (l_sg > 0.0f) ? exp2(m_sg - m_new) : 0.0f;
            float beta = exp2(score - m_new);
            l_sg = l_sg * alpha + beta;
            m_sg = m_new;
            for (uint i = 0u; i < d_iters; ++i) {
                uint d = lane + i * 32u;
                if (d < p.head_dim) acc[i] = fma(beta, bf16_to_f32(v_ctx_cache[kv_base + d]), acc[i] * alpha);
            }
        } else {
            uint b_idx = idx - ctx_count;
            ulong kv_base = (ulong(b_idx) * p.num_kv_heads + kh) * p.head_dim;
            for (uint i = 0u; i < d_iters; ++i) {
                uint d = lane + i * 32u;
                if (d < p.head_dim) qk = fma(q_reg[i], k_blk[kv_base + d], qk);
            }
            float score = simd_sum(qk);
            float m_new = max(m_sg, score);
            float alpha = (l_sg > 0.0f) ? exp2(m_sg - m_new) : 0.0f;
            float beta = exp2(score - m_new);
            l_sg = l_sg * alpha + beta;
            m_sg = m_new;
            for (uint i = 0u; i < d_iters; ++i) {
                uint d = lane + i * 32u;
                if (d < p.head_dim) acc[i] = fma(beta, v_blk[kv_base + d], acc[i] * alpha);
            }
        }
    }

    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_acc[4 * 256];
    if (lane == 0u) { tg_m[sg] = m_sg; tg_l[sg] = l_sg; }
    for (uint i = 0u; i < d_iters; ++i) {
        uint d = lane + i * 32u;
        if (d < p.head_dim) tg_acc[sg * 256u + d] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.head_dim) {
        float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float w0 = (tg_l[0] > 0.0f) ? exp2(tg_m[0] - m_all) : 0.0f;
        float w1 = (tg_l[1] > 0.0f) ? exp2(tg_m[1] - m_all) : 0.0f;
        float w2 = (tg_l[2] > 0.0f) ? exp2(tg_m[2] - m_all) : 0.0f;
        float w3 = (tg_l[3] > 0.0f) ? exp2(tg_m[3] - m_all) : 0.0f;
        float l_all = (tg_l[0] * w0 + tg_l[1] * w1) + (tg_l[2] * w2 + tg_l[3] * w3);
        float v_all = (tg_acc[0u * 256u + tid] * w0 + tg_acc[1u * 256u + tid] * w1) +
                      (tg_acc[2u * 256u + tid] * w2 + tg_acc[3u * 256u + tid] * w3);
        out[q_base + tid] = (l_all > 0.0f) ? (v_all / l_all) : 0.0f;
    }
}

// ============================================================================
// 6. Parallel Multi-Row (m <= 8) Unembed + Fused Top-K (top_k <= 16) Stage 1 & 2
//    Reads unembed matrix ONCE across all m <= 7 draft positions via Apple10 NAX!
//    Supports BOTH Q8_0 (474 MB, ~0.85 ms) and BF16 (922 MB, ~1.6 ms, 0 extra VRAM).
// ============================================================================

struct DFlash2UnembedTopKParams {
    uint m;               // 1..8
    uint vocab_size;      // e.g. 200058
    uint k;               // hidden_size (2304)
    uint num_tgs_per_row; // (vocab_size + 63) / 64
    uint top_k;           // <= 16
    uint _pad;
};

// Stage 1 (Q8_0): 8x64x64 Apple10 NAX (9 KB TG memory -> 4 TGs/core, 1 exact Q8_0 group/thread!)
// Grid: tg_grid = ((vocab_size + 63) / 64, 1, 1), tg = (128, 1, 1)
kernel void dflash2_unembed_topk_q8_0_stage1(
    device const float* x [[buffer(0)]],
    device const char* q8_packed [[buffer(1)]],
    device const half* q8_scales [[buffer(2)]],
    device float* partial_vals [[buffer(3)]],
    device uint* partial_ids [[buffer(4)]],
    constant DFlash2UnembedTopKParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint n0 = tg_id.x * 64u;
    if (n0 >= p.vocab_size || p.m == 0u) return;

    threadgroup half X_tile[8u * 64u];  // 1 KB
    threadgroup half W_tile[64u * 64u]; // 8 KB (also reused for 8x64 float scores!)

    uint xr = tid >> 4;        // 0..7
    uint xc = (tid & 15u) * 4u; // 0, 4, ..., 60
    uint wr = tid >> 1;        // 0..63
    uint wg = tid & 1u;        // 0..1 (32 elems each -> 64 total!)
    bool ok_row = (n0 + wr < p.vocab_size);
    uint num_groups = p.k >> 5;

    device const float* xp = (xr < p.m) ? (x + ulong(xr) * p.k) : nullptr;
    device const char* q8_row = ok_row ? (q8_packed + ulong(n0 + wr) * p.k) : q8_packed;
    device const half* s_row = ok_row ? (q8_scales + ulong(n0 + wr) * num_groups) : q8_scales;

    auto tX = tensor(X_tile, extents<int, 64, 8>());
    auto tW = tensor(W_tile, extents<int, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(8, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    if (p.k > 0u) {
        // Prologue load k0 = 0
        *reinterpret_cast<threadgroup half4*>(X_tile + xr * 64u + xc) =
            (xp != nullptr && xc < p.k) ? half4(*reinterpret_cast<device const float4*>(xp + xc)) : half4(0.0h);
        {
            uint gk = wg * 32u;
            bool vw = (ok_row && gk < p.k);
            uint4 w4a = vw ? *reinterpret_cast<device const uint4*>(q8_row + gk) : uint4(0u);
            uint4 w4b = vw ? *reinterpret_cast<device const uint4*>(q8_row + gk + 16u) : uint4(0u);
            half sc = vw ? s_row[gk >> 5] : half(0.0h);
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(W_tile + wr * 64u + wg * 32u);
            dst[0] = half4(as_type<char4>(w4a.x)) * sc;
            dst[1] = half4(as_type<char4>(w4a.y)) * sc;
            dst[2] = half4(as_type<char4>(w4a.z)) * sc;
            dst[3] = half4(as_type<char4>(w4a.w)) * sc;
            dst[4] = half4(as_type<char4>(w4b.x)) * sc;
            dst[5] = half4(as_type<char4>(w4b.y)) * sc;
            dst[6] = half4(as_type<char4>(w4b.z)) * sc;
            dst[7] = half4(as_type<char4>(w4b.w)) * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n0 + 64u <= p.vocab_size && (p.k & 63u) == 0u) {
            for (uint k0 = 0u; k0 + 64u < p.k; k0 += 64u) {
                uint kn = k0 + 64u;
                half4 nx = (xp != nullptr) ? half4(*reinterpret_cast<device const float4*>(xp + kn + xc)) : half4(0.0h);
                uint gk = kn + wg * 32u;
                uint4 nw4a = *reinterpret_cast<device const uint4*>(q8_row + gk);
                uint4 nw4b = *reinterpret_cast<device const uint4*>(q8_row + gk + 16u);
                half nsc = s_row[gk >> 5];
                mm.run(tX, tW, cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                *reinterpret_cast<threadgroup half4*>(X_tile + xr * 64u + xc) = nx;
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(W_tile + wr * 64u + wg * 32u);
                dst[0] = half4(as_type<char4>(nw4a.x)) * nsc;
                dst[1] = half4(as_type<char4>(nw4a.y)) * nsc;
                dst[2] = half4(as_type<char4>(nw4a.z)) * nsc;
                dst[3] = half4(as_type<char4>(nw4a.w)) * nsc;
                dst[4] = half4(as_type<char4>(nw4b.x)) * nsc;
                dst[5] = half4(as_type<char4>(nw4b.y)) * nsc;
                dst[6] = half4(as_type<char4>(nw4b.z)) * nsc;
                dst[7] = half4(as_type<char4>(nw4b.w)) * nsc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (uint k0 = 0u; k0 + 64u < p.k; k0 += 64u) {
                uint kn = k0 + 64u;
                uint gk_x = kn + xc;
                uint gk = kn + wg * 32u;
                bool vw = (ok_row && gk < p.k);
                half4 nx = (xp != nullptr && gk_x < p.k) ? half4(*reinterpret_cast<device const float4*>(xp + gk_x)) : half4(0.0h);
                uint4 nw4a = vw ? *reinterpret_cast<device const uint4*>(q8_row + gk) : uint4(0u);
                uint4 nw4b = vw ? *reinterpret_cast<device const uint4*>(q8_row + gk + 16u) : uint4(0u);
                half nsc = vw ? s_row[gk >> 5] : half(0.0h);
                mm.run(tX, tW, cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                *reinterpret_cast<threadgroup half4*>(X_tile + xr * 64u + xc) = nx;
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(W_tile + wr * 64u + wg * 32u);
                dst[0] = half4(as_type<char4>(nw4a.x)) * nsc;
                dst[1] = half4(as_type<char4>(nw4a.y)) * nsc;
                dst[2] = half4(as_type<char4>(nw4a.z)) * nsc;
                dst[3] = half4(as_type<char4>(nw4a.w)) * nsc;
                dst[4] = half4(as_type<char4>(nw4b.x)) * nsc;
                dst[5] = half4(as_type<char4>(nw4b.y)) * nsc;
                dst[6] = half4(as_type<char4>(nw4b.z)) * nsc;
                dst[7] = half4(as_type<char4>(nw4b.w)) * nsc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        mm.run(tX, tW, cT);
    }

    // Reuse W_tile (8 KB) as `float S_tile[8 * 64]` (2 KB) to peel exact Top-K per row!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* S_tile = reinterpret_cast<threadgroup float*>(W_tile);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint ln = uint(idx[0]);
            uint lm = uint(idx[1]);
            if (lm < 8u && ln < 64u) {
                float v = cT[i];
                S_tile[lm * 64u + ln] = is_nonfinite_bits(v) ? -FLT_MAX : v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint tk = min(p.top_k, 16u);
    for (uint row = sg; row < p.m; row += 4u) {
        uint id0 = n0 + lane;
        uint id1 = n0 + lane + 32u;
        float v0 = (id0 < p.vocab_size) ? S_tile[row * 64u + lane] : -FLT_MAX;
        float v1 = (id1 < p.vocab_size) ? S_tile[row * 64u + lane + 32u] : -FLT_MAX;
        ulong base_out = (ulong(row) * p.num_tgs_per_row + tg_id.x) * ulong(tk);
        for (uint rank = 0u; rank < tk; ++rank) {
            bool pick0 = (v0 >= v1);
            float my_v = pick0 ? v0 : v1;
            uint my_id = pick0 ? id0 : id1;
            float mv = simd_max(my_v);
            uint best_id = simd_min((my_v == mv) ? my_id : 0xFFFFFFFFu);
            if (lane == 0u) {
                partial_vals[base_out + rank] = mv;
                partial_ids[base_out + rank] = best_id;
            }
            if (id0 == best_id) v0 = -FLT_MAX;
            if (id1 == best_id) v1 = -FLT_MAX;
        }
    }
}

// Stage 1 (BF16): Zero-SRAM direct device-tensor 8x64 Apple10 NAX (exact BF16 unembed, 2 KB TG!)
// Grid: tg_grid = ((vocab_size + 63) / 64, 1, 1), tg = (128, 1, 1)
kernel void dflash2_unembed_topk_bf16_stage1(
    device const float* x [[buffer(0)]],
    device const ushort* weight_bf16 [[buffer(1)]],
    device float* partial_vals [[buffer(2)]],
    device uint* partial_ids [[buffer(3)]],
    constant DFlash2UnembedTopKParams& p [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint n0 = tg_id.x * 64u;
    if (n0 >= p.vocab_size || p.m == 0u) return;

    device float* x_nc = const_cast<device float*>(x);
    device bfloat* w_bf = reinterpret_cast<device bfloat*>(const_cast<device ushort*>(weight_bf16));

    threadgroup float S_tile[8u * 64u];
    auto tA = tensor(x_nc, dextents<int, 2>(int(p.k), int(p.m)));
    auto tB = tensor(w_bf, dextents<int, 2>(int(p.k), int(p.vocab_size)));
    auto tOut = tensor(S_tile, extents<int, 64, 8>());
    constexpr auto desc = matmul2d_descriptor(8, 64, static_cast<int>(dynamic_extent), false, true, true);
    matmul2d<desc, execution_simdgroups<4>> mm;
    if (p.m == 8u && n0 + 64u <= p.vocab_size) {
        auto sA = tA.slice<dynamic_extent, 8>(0, 0);
        auto sB = tB.slice<dynamic_extent, 64>(0, int(n0));
        mm.run(sA, sB, tOut);
    } else {
        auto sA = tA.slice(0, 0);
        auto sB = tB.slice(0, int(n0));
        mm.run(sA, sB, tOut);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint tk = min(p.top_k, 16u);
    for (uint row = sg; row < p.m; row += 4u) {
        uint id0 = n0 + lane;
        uint id1 = n0 + lane + 32u;
        float raw0 = (id0 < p.vocab_size) ? S_tile[row * 64u + lane] : -FLT_MAX;
        float raw1 = (id1 < p.vocab_size) ? S_tile[row * 64u + lane + 32u] : -FLT_MAX;
        float v0 = is_nonfinite_bits(raw0) ? -FLT_MAX : raw0;
        float v1 = is_nonfinite_bits(raw1) ? -FLT_MAX : raw1;
        ulong base_out = (ulong(row) * p.num_tgs_per_row + tg_id.x) * ulong(tk);
        for (uint rank = 0u; rank < tk; ++rank) {
            bool pick0 = (v0 >= v1);
            float my_v = pick0 ? v0 : v1;
            uint my_id = pick0 ? id0 : id1;
            float mv = simd_max(my_v);
            uint best_id = simd_min((my_v == mv) ? my_id : 0xFFFFFFFFu);
            if (lane == 0u) {
                partial_vals[base_out + rank] = mv;
                partial_ids[base_out + rank] = best_id;
            }
            if (id0 == best_id) v0 = -FLT_MAX;
            if (id1 == best_id) v1 = -FLT_MAX;
        }
    }
}

// Stage 2: Exact Top-K reduction across all `num_tgs_per_row * top_k` partials per row.
// Grid: tg_grid = (m, 1, 1), tg = (256, 1, 1)
kernel void dflash2_unembed_topk_stage2(
    device const float* partial_vals [[buffer(0)]],
    device const uint* partial_ids [[buffer(1)]],
    device float* out_vals [[buffer(2)]],
    device uint* out_ids [[buffer(3)]],
    constant DFlash2UnembedTopKParams& p [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tg_id.x;
    if (row >= p.m) return;

    uint tk = min(p.top_k, 16u);
    uint total = p.num_tgs_per_row * tk;
    ulong row_off = ulong(row) * ulong(total);

    float top_v[16];
    uint top_id[16];
    for (uint k = 0u; k < 16u; ++k) {
        top_v[k] = -FLT_MAX;
        top_id[k] = 0xFFFFFFFFu;
    }
    float min_v = -FLT_MAX;
    uint min_slot = 0u;

    for (uint idx = tid; idx < total; idx += 256u) {
        float v = partial_vals[row_off + idx];
        if (v > min_v) {
            uint id = partial_ids[row_off + idx];
            top_v[min_slot] = v;
            top_id[min_slot] = id;
            min_v = top_v[0];
            min_slot = 0u;
            for (uint k = 1u; k < tk; ++k) {
                if (top_v[k] < min_v || (top_v[k] == min_v && top_id[k] > top_id[min_slot])) {
                    min_v = top_v[k];
                    min_slot = k;
                }
            }
        }
    }

    threadgroup float tg_v[8];
    threadgroup uint tg_id_arr[8];
    threadgroup uint tg_best_id;
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    for (uint rank = 0u; rank < tk; ++rank) {
        // Local best among thread's remaining slots
        float lv = -FLT_MAX;
        uint lid = 0xFFFFFFFFu;
        uint lslot = 0u;
        for (uint k = 0u; k < tk; ++k) {
            if (top_v[k] > lv || (top_v[k] == lv && top_id[k] < lid)) {
                lv = top_v[k];
                lid = top_id[k];
                lslot = k;
            }
        }
        float sg_v = simd_max(lv);
        uint sg_id = simd_min((lv == sg_v) ? lid : 0xFFFFFFFFu);
        if (lane == 0u) {
            tg_v[sg] = sg_v;
            tg_id_arr[sg] = sg_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float bv = tg_v[0];
            uint bid = tg_id_arr[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (tg_v[s] > bv || (tg_v[s] == bv && tg_id_arr[s] < bid)) {
                    bv = tg_v[s];
                    bid = tg_id_arr[s];
                }
            }
            tg_best_id = bid;
            out_vals[ulong(row) * tk + rank] = bv;
            out_ids[ulong(row) * tk + rank] = bid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == tg_best_id && lid != 0xFFFFFFFFu) {
            top_v[lslot] = -FLT_MAX;
            top_id[lslot] = 0xFFFFFFFFu;
        }
    }
}

// ============================================================================
// 7. GPU-Resident Bilinear CandidateSelector (Greedy Walk or Viterbi DP)
//    Score_t(a, b) = softcap(U_t(b) + <pred_cb[a] * h_proj[t], succ_cb[b]>, cap)
// Grid: tg_grid = (1, 1, 1), tg = (256, 1, 1)
// ============================================================================

struct DFlash2SelectorParams {
    uint n_draft;        // 1..7
    uint top_k;          // <= 16
    uint rank;           // 256
    uint use_viterbi;    // 0 = greedy walk (default), 1 = Viterbi DP
    float softcap;       // 30.0
    uint softcap_before; // 0 = after_correction (default), 1 = before_correction
};

kernel void dflash2_candidate_select(
    device const float* h_proj [[buffer(0)]],
    device const uint* cand_ids [[buffer(1)]],
    device const float* cand_vals [[buffer(2)]],
    device const ushort* pred_cb [[buffer(3)]],
    device const ushort* succ_cb [[buffer(4)]],
    device uint* draft_toks [[buffer(5)]],
    constant DFlash2SelectorParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint tk = min(p.top_k, 16u);
    uint n = min(p.n_draft, 15u);
    if (n == 0u || tk == 0u) return;

    threadgroup float tg_p[512]; // supports rank <= 512
    threadgroup float tg_scores[16];
    threadgroup uint tg_prev_tok;

    if (p.use_viterbi == 0u) {
        if (tid == 0u) tg_prev_tok = draft_toks[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = 0u; s < n; ++s) {
            uint prev_tok = tg_prev_tok;
            device const ushort* pcb = pred_cb + ulong(prev_tok) * p.rank;
            device const float* hp = h_proj + ulong(s) * p.rank;
            for (uint r = tid; r < p.rank; r += 256u) {
                tg_p[r] = bf16_to_f32(pcb[r]) * hp[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0u; pass < 2u; ++pass) {
                uint c = pass * 8u + sg;
                if (c < tk) {
                    uint tok = cand_ids[ulong(s) * tk + c];
                    float base_u = cand_vals[ulong(s) * tk + c];
                    float score = -FLT_MAX;
                    if (tok != 0xFFFFFFFFu) {
                        device const ushort* scb = succ_cb + ulong(tok) * p.rank;
                        float dot_acc = 0.0f;
                        for (uint r = lane; r < p.rank; r += 32u) {
                            dot_acc = fma(tg_p[r], bf16_to_f32(scb[r]), dot_acc);
                        }
                        float corr = simd_sum(dot_acc);
                        if (lane == 0u) {
                            score = (p.softcap_before != 0u)
                                ? (apply_softcap(base_u, p.softcap) + corr)
                                : apply_softcap(base_u + corr, p.softcap);
                        }
                    }
                    if (lane == 0u) tg_scores[c] = score;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                float best_s = -FLT_MAX;
                uint best_tok = cand_ids[ulong(s) * tk];
                for (uint c = 0u; c < tk; ++c) {
                    if (tg_scores[c] > best_s) {
                        best_s = tg_scores[c];
                        best_tok = cand_ids[ulong(s) * tk + c];
                    }
                }
                draft_toks[s + 1u] = best_tok;
                tg_prev_tok = best_tok;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // Optional Viterbi DP over top-K lattice (log-softmax transition probabilities)
    threadgroup float dp_prev[16];
    threadgroup float dp_curr[16];
    threadgroup uchar backptr[16 * 16];

    {
        uint anchor = draft_toks[0];
        device const ushort* pcb = pred_cb + ulong(anchor) * p.rank;
        for (uint r = tid; r < p.rank; r += 256u) {
            tg_p[r] = bf16_to_f32(pcb[r]) * h_proj[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 2u; ++pass) {
            uint c = pass * 8u + sg;
            if (c < tk) {
                uint tok = cand_ids[c];
                float base_u = cand_vals[c];
                float score = -FLT_MAX;
                if (tok != 0xFFFFFFFFu) {
                    device const ushort* scb = succ_cb + ulong(tok) * p.rank;
                    float dot_acc = 0.0f;
                    for (uint r = lane; r < p.rank; r += 32u) {
                        dot_acc = fma(tg_p[r], bf16_to_f32(scb[r]), dot_acc);
                    }
                    float corr = simd_sum(dot_acc);
                    if (lane == 0u) {
                        score = (p.softcap_before != 0u)
                            ? (apply_softcap(base_u, p.softcap) + corr)
                            : apply_softcap(base_u + corr, p.softcap);
                    }
                }
                if (lane == 0u) tg_scores[c] = score;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float m_val = -FLT_MAX;
            for (uint c = 0u; c < tk; ++c) m_val = max(m_val, tg_scores[c]);
            float lse = 0.0f;
            for (uint c = 0u; c < tk; ++c) lse += exp(tg_scores[c] - m_val);
            float log_z = m_val + log(max(lse, 1e-30f));
            for (uint c = 0u; c < tk; ++c) dp_prev[c] = tg_scores[c] - log_z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint s = 1u; s < n; ++s) {
        if (tid < tk) dp_curr[tid] = -FLT_MAX;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* hp = h_proj + ulong(s) * p.rank;
        for (uint a = 0u; a < tk; ++a) {
            uint prev_tok = cand_ids[ulong(s - 1u) * tk + a];
            if (prev_tok == 0xFFFFFFFFu) continue;
            device const ushort* pcb = pred_cb + ulong(prev_tok) * p.rank;
            for (uint r = tid; r < p.rank; r += 256u) {
                tg_p[r] = bf16_to_f32(pcb[r]) * hp[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0u; pass < 2u; ++pass) {
                uint c = pass * 8u + sg;
                if (c < tk) {
                    uint tok = cand_ids[ulong(s) * tk + c];
                    float base_u = cand_vals[ulong(s) * tk + c];
                    float score = -FLT_MAX;
                    if (tok != 0xFFFFFFFFu) {
                        device const ushort* scb = succ_cb + ulong(tok) * p.rank;
                        float dot_acc = 0.0f;
                        for (uint r = lane; r < p.rank; r += 32u) {
                            dot_acc = fma(tg_p[r], bf16_to_f32(scb[r]), dot_acc);
                        }
                        float corr = simd_sum(dot_acc);
                        if (lane == 0u) {
                            score = (p.softcap_before != 0u)
                                ? (apply_softcap(base_u, p.softcap) + corr)
                                : apply_softcap(base_u + corr, p.softcap);
                        }
                    }
                    if (lane == 0u) tg_scores[c] = score;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                float m_val = -FLT_MAX;
                for (uint c = 0u; c < tk; ++c) m_val = max(m_val, tg_scores[c]);
                float lse = 0.0f;
                for (uint c = 0u; c < tk; ++c) lse += exp(tg_scores[c] - m_val);
                float log_z = m_val + log(max(lse, 1e-30f));
                float prev_dp = dp_prev[a];
                for (uint c = 0u; c < tk; ++c) {
                    float cand_dp = prev_dp + (tg_scores[c] - log_z);
                    if (cand_dp > dp_curr[c]) {
                        dp_curr[c] = cand_dp;
                        backptr[s * 16u + c] = uchar(a);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid < tk) dp_prev[tid] = dp_curr[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint best_c = 0u;
        float best_dp = dp_prev[0];
        for (uint c = 1u; c < tk; ++c) {
            if (dp_prev[c] > best_dp) {
                best_dp = dp_prev[c];
                best_c = c;
            }
        }
        uint cur = best_c;
        for (int s = int(n) - 1; s >= 0; --s) {
            draft_toks[uint(s) + 1u] = cand_ids[ulong(s) * tk + cur];
            if (s > 0) cur = uint(backptr[uint(s) * 16u + cur]);
        }
    }
}

// ============================================================================
// 8. Per-Row INT8 Codebook Quantizer & CandidateSelector (-102 MB on DFlash2!)
// ============================================================================

struct DFlash2QuantI8Params {
    uint rows;
    uint cols;
};

// Grid: tg_grid = ((rows + 3) / 4, 1, 1), tg = (128, 1, 1) (1 SG per row)
kernel void dflash2_quantize_bf16_to_i8_per_row(
    device const ushort* src_bf16 [[buffer(0)]],
    device int8_t* dst_i8 [[buffer(1)]],
    device float* dst_scales [[buffer(2)]],
    constant DFlash2QuantI8Params& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint row = tg_id.x * 4u + sg;
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.cols);

    float amax = 0.0f;
    for (uint c = lane; c < p.cols; c += 32u) {
        amax = max(amax, fabs(bf16_to_f32(src_bf16[base + c])));
    }
    amax = simd_max(amax);
    float scale = (amax > 0.0f && isfinite(amax)) ? (amax / 127.0f) : 0.0f;
    float inv_scale = (amax > 1e-20f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) dst_scales[row] = scale;

    for (uint c = lane; c < p.cols; c += 32u) {
        float v = bf16_to_f32(src_bf16[base + c]) * inv_scale;
        int q = int(rint(clamp(v, -127.0f, 127.0f)));
        dst_i8[base + c] = int8_t(q);
    }
}

kernel void dflash2_candidate_select_i8(
    device const float* h_proj [[buffer(0)]],
    device const uint* cand_ids [[buffer(1)]],
    device const float* cand_vals [[buffer(2)]],
    device const int8_t* pred_cb [[buffer(3)]],
    device const float* pred_scales [[buffer(4)]],
    device const int8_t* succ_cb [[buffer(5)]],
    device const float* succ_scales [[buffer(6)]],
    device uint* draft_toks [[buffer(7)]],
    constant DFlash2SelectorParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint tk = min(p.top_k, 16u);
    uint n = min(p.n_draft, 15u);
    if (n == 0u || tk == 0u) return;

    threadgroup float tg_p[512];
    threadgroup float tg_scores[16];
    threadgroup uint tg_prev_tok;

    if (p.use_viterbi == 0u) {
        if (tid == 0u) tg_prev_tok = draft_toks[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = 0u; s < n; ++s) {
            uint prev_tok = tg_prev_tok;
            device const int8_t* pcb = pred_cb + ulong(prev_tok) * p.rank;
            float psc = pred_scales[prev_tok];
            device const float* hp = h_proj + ulong(s) * p.rank;
            for (uint r = tid; r < p.rank; r += 256u) {
                tg_p[r] = (float(pcb[r]) * psc) * hp[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0u; pass < 2u; ++pass) {
                uint c = pass * 8u + sg;
                if (c < tk) {
                    uint tok = cand_ids[ulong(s) * tk + c];
                    float base_u = cand_vals[ulong(s) * tk + c];
                    float score = -FLT_MAX;
                    if (tok != 0xFFFFFFFFu) {
                        device const int8_t* scb = succ_cb + ulong(tok) * p.rank;
                        float ssc = succ_scales[tok];
                        float dot_acc = 0.0f;
                        for (uint r = lane; r < p.rank; r += 32u) {
                            dot_acc = fma(tg_p[r], float(scb[r]), dot_acc);
                        }
                        float corr = simd_sum(dot_acc) * ssc;
                        if (lane == 0u) {
                            score = (p.softcap_before != 0u)
                                ? (apply_softcap(base_u, p.softcap) + corr)
                                : apply_softcap(base_u + corr, p.softcap);
                        }
                    }
                    if (lane == 0u) tg_scores[c] = score;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                float best_s = -FLT_MAX;
                uint best_tok = cand_ids[ulong(s) * tk];
                for (uint c = 0u; c < tk; ++c) {
                    if (tg_scores[c] > best_s) {
                        best_s = tg_scores[c];
                        best_tok = cand_ids[ulong(s) * tk + c];
                    }
                }
                draft_toks[s + 1u] = best_tok;
                tg_prev_tok = best_tok;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    threadgroup float dp_prev[16];
    threadgroup float dp_curr[16];
    threadgroup uchar backptr[16 * 16];

    {
        uint anchor = draft_toks[0];
        device const int8_t* pcb = pred_cb + ulong(anchor) * p.rank;
        float psc = pred_scales[anchor];
        for (uint r = tid; r < p.rank; r += 256u) {
            tg_p[r] = (float(pcb[r]) * psc) * h_proj[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 2u; ++pass) {
            uint c = pass * 8u + sg;
            if (c < tk) {
                uint tok = cand_ids[c];
                float base_u = cand_vals[c];
                float score = -FLT_MAX;
                if (tok != 0xFFFFFFFFu) {
                    device const int8_t* scb = succ_cb + ulong(tok) * p.rank;
                    float ssc = succ_scales[tok];
                    float dot_acc = 0.0f;
                    for (uint r = lane; r < p.rank; r += 32u) {
                        dot_acc = fma(tg_p[r], float(scb[r]), dot_acc);
                    }
                    float corr = simd_sum(dot_acc) * ssc;
                    if (lane == 0u) {
                        score = (p.softcap_before != 0u)
                            ? (apply_softcap(base_u, p.softcap) + corr)
                            : apply_softcap(base_u + corr, p.softcap);
                    }
                }
                if (lane == 0u) tg_scores[c] = score;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float m_val = -FLT_MAX;
            for (uint c = 0u; c < tk; ++c) m_val = max(m_val, tg_scores[c]);
            float lse = 0.0f;
            for (uint c = 0u; c < tk; ++c) lse += exp(tg_scores[c] - m_val);
            float log_z = m_val + log(max(lse, 1e-30f));
            for (uint c = 0u; c < tk; ++c) dp_prev[c] = tg_scores[c] - log_z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint s = 1u; s < n; ++s) {
        if (tid < tk) dp_curr[tid] = -FLT_MAX;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* hp = h_proj + ulong(s) * p.rank;
        for (uint a = 0u; a < tk; ++a) {
            uint prev_tok = cand_ids[ulong(s - 1u) * tk + a];
            if (prev_tok == 0xFFFFFFFFu) continue;
            device const int8_t* pcb = pred_cb + ulong(prev_tok) * p.rank;
            float psc = pred_scales[prev_tok];
            for (uint r = tid; r < p.rank; r += 256u) {
                tg_p[r] = (float(pcb[r]) * psc) * hp[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0u; pass < 2u; ++pass) {
                uint c = pass * 8u + sg;
                if (c < tk) {
                    uint tok = cand_ids[ulong(s) * tk + c];
                    float base_u = cand_vals[ulong(s) * tk + c];
                    float score = -FLT_MAX;
                    if (tok != 0xFFFFFFFFu) {
                        device const int8_t* scb = succ_cb + ulong(tok) * p.rank;
                        float ssc = succ_scales[tok];
                        float dot_acc = 0.0f;
                        for (uint r = lane; r < p.rank; r += 32u) {
                            dot_acc = fma(tg_p[r], float(scb[r]), dot_acc);
                        }
                        float corr = simd_sum(dot_acc) * ssc;
                        if (lane == 0u) {
                            score = (p.softcap_before != 0u)
                                ? (apply_softcap(base_u, p.softcap) + corr)
                                : apply_softcap(base_u + corr, p.softcap);
                        }
                    }
                    if (lane == 0u) tg_scores[c] = score;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                float m_val = -FLT_MAX;
                for (uint c = 0u; c < tk; ++c) m_val = max(m_val, tg_scores[c]);
                float lse = 0.0f;
                for (uint c = 0u; c < tk; ++c) lse += exp(tg_scores[c] - m_val);
                float log_z = m_val + log(max(lse, 1e-30f));
                float prev_dp = dp_prev[a];
                for (uint c = 0u; c < tk; ++c) {
                    float cand_dp = prev_dp + (tg_scores[c] - log_z);
                    if (cand_dp > dp_curr[c]) {
                        dp_curr[c] = cand_dp;
                        backptr[s * 16u + c] = uchar(a);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid < tk) dp_prev[tid] = dp_curr[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint best_c = 0u;
        float best_dp = dp_prev[0];
        for (uint c = 1u; c < tk; ++c) {
            if (dp_prev[c] > best_dp) {
                best_dp = dp_prev[c];
                best_c = c;
            }
        }
        uint cur = best_c;
        for (int s = int(n) - 1; s >= 0; --s) {
            draft_toks[uint(s) + 1u] = cand_ids[ulong(s) * tk + cur];
            if (s > 0) cur = uint(backptr[uint(s) * 16u + cur]);
        }
    }
}


// ============================================================================
// 9. Fused GroupedDynamicCausalConv(finish, side=1) + Residual + RMSNorm
//    Eliminates 10 dispatches and 10 full GPU memory barriers across 5 layers!
// Grid: tg_grid = (m, 1, 1), tg = (256, 1, 1)
// ============================================================================

struct DFlash2DynConvFinishNormParams {
    uint m;
    uint hidden;
    uint group_size;
    uint kernel_size;
    float eps;
    uint block_size; // 0 = single block (t_local = t), > 0 = batched (t_local = t % block_size)
};

kernel void dflash2_dyn_conv_finish_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const ushort* base_kernel [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device const ushort* norm_w [[buffer(4)]],
    device float* out_res [[buffer(5)]],
    device float* out_norm [[buffer(6)]],
    constant DFlash2DynConvFinishNormParams& p [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint t = tg_id.x;
    if (t >= p.m) return;

    uint t_local = (p.block_size != 0u) ? (t % p.block_size) : t;
    uint num_groups = p.hidden / p.group_size;
    uint ks = p.kernel_size;
    ulong base_side_off = ulong(ks) * p.hidden; // side = 1
    ulong delta_side_off = (ulong(t) * 2ul + 1ul) * ulong(ks) * num_groups;
    ulong row_off = ulong(t) * p.hidden;

    threadgroup float tg_sum[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    float vals[16];
    float ss = 0.0f;
    uint n_it = 0u;
    for (uint c = tid; c < p.hidden; c += 256u) {
        uint g = c / p.group_size;
        float acc = residual[row_off + c];
        for (uint tap = 0u; tap < ks; ++tap) {
            if (t_local >= tap) {
                float k_static = bf16_to_f32(base_kernel[base_side_off + ulong(tap) * p.hidden + c]);
                float k_dyn = delta[delta_side_off + ulong(tap) * num_groups + g];
                acc = fma(k_static + k_dyn, x[ulong(t - tap) * p.hidden + c], acc);
            }
        }
        out_res[row_off + c] = acc;
        if (n_it < 16u) vals[n_it] = acc;
        n_it += 1u;
        ss = fma(acc, acc, ss);
    }

    float sg_ss = simd_sum(ss);
    if (lane == 0u) tg_sum[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = ((tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3])) +
                ((tg_sum[4] + tg_sum[5]) + (tg_sum[6] + tg_sum[7]));
    float inv = rsqrt(tot * (1.0f / float(p.hidden)) + p.eps);

    uint idx = 0u;
    for (uint c = tid; c < p.hidden; c += 256u) {
        float v = (idx < 16u) ? vals[idx] : out_res[row_off + c];
        out_norm[row_off + c] = v * inv * bf16_to_f32(norm_w[c]);
        idx += 1u;
    }
}

// ============================================================================
// 10. Multi-Query Shared-KV Split-K Non-Causal SWA SDPA (head_dim == 128, B <= 8)
//     1 TG per (q_head, split) handles ALL q_active_m <= 8 block queries together,
//     cooperatively staging 4 KV tokens in 4 KB TG memory -> 8x fewer KV reads!
// Grid: tg_grid = (num_heads, num_splits, 1), tg = (128, 1, 1)
// ============================================================================

struct DFlash2SdpaSplitKParams {
    uint block_size;
    uint q_active_m;
    uint ctx_len;
    uint num_heads;
    uint num_kv_heads;
    uint window_size;
    uint is_sliding;
    uint cache_cap;
    uint num_splits;
    uint _pad;
};

kernel void dflash2_sdpa_hd128_splitk(
    device const float* q [[buffer(0)]],
    device const ushort* k_ctx_cache [[buffer(1)]],
    device const ushort* v_ctx_cache [[buffer(2)]],
    device const float* k_blk [[buffer(3)]],
    device const float* v_blk [[buffer(4)]],
    device float* out [[buffer(5)]],
    device float* partial_ml [[buffer(6)]],
    device float* partial_acc [[buffer(7)]],
    constant DFlash2SdpaSplitKParams& p [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tg_id.x;
    uint split = tg_id.y;
    if (h >= p.num_heads || split >= p.num_splits) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint kh = h / (p.num_heads / p.num_kv_heads);
    constexpr float LOG2E = 1.4426950408889634f;
    float sm_scale_l2 = rsqrt(128.0f) * LOG2E;

    uint ctx_start = 0u;
    if (p.is_sliding != 0u && p.ctx_len > p.window_size) {
        ctx_start = p.ctx_len - p.window_size;
    }
    uint ctx_count = p.ctx_len - ctx_start;
    uint chunk = (ctx_count + p.num_splits - 1u) / p.num_splits;
    uint s_beg = split * chunk;
    uint s_end = min(ctx_count, s_beg + chunk);

    uint q_idx0 = sg;
    uint q_idx1 = sg + 4u;
    bool valid0 = (q_idx0 < p.q_active_m);
    bool valid1 = (q_idx1 < p.q_active_m);

    ulong q_base0 = (ulong(q_idx0) * p.num_heads + h) * 128ul + ulong(lane) * 4ul;
    ulong q_base1 = (ulong(q_idx1) * p.num_heads + h) * 128ul + ulong(lane) * 4ul;
    float4 q0 = valid0 ? (*reinterpret_cast<device const float4*>(q + q_base0) * sm_scale_l2) : float4(0.0f);
    float4 q1 = valid1 ? (*reinterpret_cast<device const float4*>(q + q_base1) * sm_scale_l2) : float4(0.0f);

    float4 acc0 = float4(0.0f);
    float m0 = -FLT_MAX;
    float l0 = 0.0f;
    float4 acc1 = float4(0.0f);
    float m1 = -FLT_MAX;
    float l1 = 0.0f;

    threadgroup float4 tg_k[4][32]; // 2 KB
    threadgroup float4 tg_v[4][32]; // 2 KB

    ulong kv_stride = ulong(p.num_kv_heads) * 128ul;
    ulong kh_off = ulong(kh) * 128ul + ulong(lane) * 4ul;

    for (uint idx = s_beg; idx < s_end; idx += 4u) {
        uint n_tok = min(4u, s_end - idx);
        if (sg < n_tok) {
            uint pos = (ctx_start + idx + sg) % p.cache_cap;
            ulong off = ulong(pos) * kv_stride + kh_off;
            tg_k[sg][lane] = bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(k_ctx_cache + off));
            tg_v[sg][lane] = bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(v_ctx_cache + off));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid0) {
            if (n_tok == 4u) {
                float sc0 = simd_sum(dot(q0, tg_k[0][lane]));
                float sc1 = simd_sum(dot(q0, tg_k[1][lane]));
                float sc2 = simd_sum(dot(q0, tg_k[2][lane]));
                float sc3 = simd_sum(dot(q0, tg_k[3][lane]));
                float m_new = max(m0, max(max(sc0, sc1), max(sc2, sc3)));
                float alpha = (l0 > 0.0f) ? exp2(m0 - m_new) : 0.0f;
                float w0 = exp2(sc0 - m_new);
                float w1 = exp2(sc1 - m_new);
                float w2 = exp2(sc2 - m_new);
                float w3 = exp2(sc3 - m_new);
                l0 = l0 * alpha + ((w0 + w1) + (w2 + w3));
                m0 = m_new;
                acc0 = acc0 * alpha;
                acc0 = fma(float4(w0), tg_v[0][lane], acc0);
                acc0 = fma(float4(w1), tg_v[1][lane], acc0);
                acc0 = fma(float4(w2), tg_v[2][lane], acc0);
                acc0 = fma(float4(w3), tg_v[3][lane], acc0);
            } else {
                for (uint j = 0u; j < n_tok; ++j) {
                    float sc = simd_sum(dot(q0, tg_k[j][lane]));
                    float m_new = max(m0, sc);
                    float alpha = (l0 > 0.0f) ? exp2(m0 - m_new) : 0.0f;
                    float beta = exp2(sc - m_new);
                    l0 = l0 * alpha + beta;
                    m0 = m_new;
                    acc0 = fma(float4(beta), tg_v[j][lane], acc0 * alpha);
                }
            }
        }
        if (valid1) {
            if (n_tok == 4u) {
                float sc0 = simd_sum(dot(q1, tg_k[0][lane]));
                float sc1 = simd_sum(dot(q1, tg_k[1][lane]));
                float sc2 = simd_sum(dot(q1, tg_k[2][lane]));
                float sc3 = simd_sum(dot(q1, tg_k[3][lane]));
                float m_new = max(m1, max(max(sc0, sc1), max(sc2, sc3)));
                float alpha = (l1 > 0.0f) ? exp2(m1 - m_new) : 0.0f;
                float w0 = exp2(sc0 - m_new);
                float w1 = exp2(sc1 - m_new);
                float w2 = exp2(sc2 - m_new);
                float w3 = exp2(sc3 - m_new);
                l1 = l1 * alpha + ((w0 + w1) + (w2 + w3));
                m1 = m_new;
                acc1 = acc1 * alpha;
                acc1 = fma(float4(w0), tg_v[0][lane], acc1);
                acc1 = fma(float4(w1), tg_v[1][lane], acc1);
                acc1 = fma(float4(w2), tg_v[2][lane], acc1);
                acc1 = fma(float4(w3), tg_v[3][lane], acc1);
            } else {
                for (uint j = 0u; j < n_tok; ++j) {
                    float sc = simd_sum(dot(q1, tg_k[j][lane]));
                    float m_new = max(m1, sc);
                    float alpha = (l1 > 0.0f) ? exp2(m1 - m_new) : 0.0f;
                    float beta = exp2(sc - m_new);
                    l1 = l1 * alpha + beta;
                    m1 = m_new;
                    acc1 = fma(float4(beta), tg_v[j][lane], acc1 * alpha);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (split == 0u) {
        for (uint b0 = 0u; b0 < p.block_size; b0 += 4u) {
            uint n_tok = min(4u, p.block_size - b0);
            if (sg < n_tok) {
                ulong off = ulong(b0 + sg) * kv_stride + kh_off;
                tg_k[sg][lane] = *reinterpret_cast<device const float4*>(k_blk + off);
                tg_v[sg][lane] = *reinterpret_cast<device const float4*>(v_blk + off);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid0) {
                for (uint j = 0u; j < n_tok; ++j) {
                    float sc = simd_sum(dot(q0, tg_k[j][lane]));
                    float m_new = max(m0, sc);
                    float alpha = (l0 > 0.0f) ? exp2(m0 - m_new) : 0.0f;
                    float beta = exp2(sc - m_new);
                    l0 = l0 * alpha + beta;
                    m0 = m_new;
                    acc0 = fma(float4(beta), tg_v[j][lane], acc0 * alpha);
                }
            }
            if (valid1) {
                for (uint j = 0u; j < n_tok; ++j) {
                    float sc = simd_sum(dot(q1, tg_k[j][lane]));
                    float m_new = max(m1, sc);
                    float alpha = (l1 > 0.0f) ? exp2(m1 - m_new) : 0.0f;
                    float beta = exp2(sc - m_new);
                    l1 = l1 * alpha + beta;
                    m1 = m_new;
                    acc1 = fma(float4(beta), tg_v[j][lane], acc1 * alpha);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (p.num_splits == 1u) {
        if (valid0) {
            *reinterpret_cast<device float4*>(out + q_base0) = (l0 > 0.0f) ? (acc0 * (1.0f / l0)) : float4(0.0f);
        }
        if (valid1) {
            *reinterpret_cast<device float4*>(out + q_base1) = (l1 > 0.0f) ? (acc1 * (1.0f / l1)) : float4(0.0f);
        }
    } else {
        if (valid0) {
            ulong slot_idx = (ulong(q_idx0) * p.num_heads + h) * ulong(p.num_splits) + split;
            if (lane == 0u) {
                partial_ml[slot_idx * 2ul + 0ul] = m0;
                partial_ml[slot_idx * 2ul + 1ul] = l0;
            }
            *reinterpret_cast<device float4*>(partial_acc + slot_idx * 128ul + ulong(lane) * 4ul) = acc0;
        }
        if (valid1) {
            ulong slot_idx = (ulong(q_idx1) * p.num_heads + h) * ulong(p.num_splits) + split;
            if (lane == 0u) {
                partial_ml[slot_idx * 2ul + 0ul] = m1;
                partial_ml[slot_idx * 2ul + 1ul] = l1;
            }
            *reinterpret_cast<device float4*>(partial_acc + slot_idx * 128ul + ulong(lane) * 4ul) = acc1;
        }
    }
}

// Grid: tg_grid = (num_heads, q_active_m, 1), tg = (128, 1, 1)
kernel void dflash2_sdpa_splitk_combine(
    device const float* partial_ml [[buffer(0)]],
    device const float* partial_acc [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant DFlash2SdpaSplitKParams& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tg_id.x;
    uint tok = tg_id.y;
    if (h >= p.num_heads || tok >= p.q_active_m) return;

    ulong base_slot = (ulong(tok) * p.num_heads + h) * ulong(p.num_splits);
    float m_all = -FLT_MAX;
    for (uint s = 0u; s < p.num_splits; ++s) {
        float l_s = partial_ml[(base_slot + s) * 2ul + 1ul];
        if (l_s > 0.0f) {
            m_all = max(m_all, partial_ml[(base_slot + s) * 2ul + 0ul]);
        }
    }
    float l_all = 0.0f;
    float v_all = 0.0f;
    for (uint s = 0u; s < p.num_splits; ++s) {
        float l_s = partial_ml[(base_slot + s) * 2ul + 1ul];
        if (l_s > 0.0f) {
            float w = exp2(partial_ml[(base_slot + s) * 2ul + 0ul] - m_all);
            l_all += l_s * w;
            v_all = fma(partial_acc[(base_slot + s) * 128ul + tid], w, v_all);
        }
    }
    ulong out_base = (ulong(tok) * p.num_heads + h) * 128ul;
    out[out_base + tid] = (l_all > 0.0f) ? (v_all / l_all) : 0.0f;
}

// ============================================================================
// 11. GPU-Resident Stochastic Bilinear CandidateSelector (BF16 & INT8)
//     Samples draft tokens from exact temperature/top_k/min_p/top_p-filtered
//     top-K bilinear distribution and outputs normalized sparse draft probs
//     for 100% lossless Leviathan/Chen stochastic speculative verification!
// Grid: tg_grid = (1, 1, 1), tg = (256, 1, 1)
// ============================================================================

struct DFlash2StochSelectorParams {
    uint n_draft;        // 1..15
    uint top_k;          // <= 16
    uint rank;           // 256
    float softcap;       // 30.0
    uint softcap_before; // 0 = after_correction, 1 = before_correction
    uint top_k_filter;   // 0 = disabled, else <= top_k
    float inv_temp;      // 1.0 / temperature
    float top_p;         // e.g. 0.95
    float min_p;         // e.g. 0.0
    uint _pad0;
    uint _pad1;
    uint _pad2;
    float rand_u[16];    // uniform [0, 1) draws from caller SplitMix64 RNG
};

inline void dflash2_stoch_sample_step(
    uint s,
    uint tk,
    device const uint* cand_ids,
    threadgroup const float* tg_scores,
    constant DFlash2StochSelectorParams& p,
    device uint* out_dist_ids,
    device float* out_dist_probs,
    device uint* draft_toks,
    threadgroup uint& tg_prev_tok
) {
    uint ids[16];
    float sc[16];
    uint valid_n = 0u;
    for (uint c = 0u; c < tk; ++c) {
        uint tok = cand_ids[ulong(s) * tk + c];
        float v = tg_scores[c];
        if (tok != 0xFFFFFFFFu && isfinite(v)) {
            ids[valid_n] = tok;
            sc[valid_n] = v;
            valid_n += 1u;
        }
    }
    if (valid_n == 0u) {
        uint fallback = cand_ids[ulong(s) * tk];
        for (uint c = 0u; c < tk; ++c) {
            out_dist_ids[ulong(s) * tk + c] = (c == 0u) ? fallback : 0xFFFFFFFFu;
            out_dist_probs[ulong(s) * tk + c] = (c == 0u) ? 1.0f : 0.0f;
        }
        draft_toks[s + 1u] = fallback;
        tg_prev_tok = fallback;
        return;
    }

    for (uint i = 1u; i < valid_n; ++i) {
        uint ci = ids[i];
        float cs = sc[i];
        uint pos = i;
        while (pos > 0u && (cs > sc[pos - 1u] || (cs == sc[pos - 1u] && ci < ids[pos - 1u]))) {
            ids[pos] = ids[pos - 1u];
            sc[pos] = sc[pos - 1u];
            pos -= 1u;
        }
        ids[pos] = ci;
        sc[pos] = cs;
    }

    uint keep_n = (p.top_k_filter > 0u) ? min(p.top_k_filter, valid_n) : valid_n;
    if (keep_n == 0u) keep_n = 1u;

    float max_s = sc[0];
    float probs[16];
    for (uint c = 0u; c < keep_n; ++c) {
        probs[c] = exp(clamp((sc[c] - max_s) * p.inv_temp, -80.0f, 0.0f));
    }

    if (p.min_p > 0.0f && keep_n > 1u) {
        float thresh = p.min_p * probs[0];
        uint m_keep = 1u;
        while (m_keep < keep_n && probs[m_keep] >= thresh) {
            m_keep += 1u;
        }
        keep_n = m_keep;
    }

    if (p.top_p < 1.0f && keep_n > 1u) {
        float pre_mass = 0.0f;
        for (uint c = 0u; c < keep_n; ++c) pre_mass += probs[c];
        float tp = p.top_p * pre_mass;
        float cum = 0.0f;
        uint p_keep = 0u;
        while (p_keep < keep_n) {
            cum += probs[p_keep];
            p_keep += 1u;
            if (cum >= tp) break;
        }
        keep_n = max(1u, min(p_keep, keep_n));
    }

    float renorm = 0.0f;
    for (uint c = 0u; c < keep_n; ++c) renorm += probs[c];
    float inv_renorm = (renorm > 0.0f && isfinite(renorm)) ? (1.0f / renorm) : 0.0f;

    for (uint c = 0u; c < keep_n; ++c) {
        float pr = (inv_renorm > 0.0f) ? (probs[c] * inv_renorm) : ((c == 0u) ? 1.0f : 0.0f);
        probs[c] = pr;
        out_dist_ids[ulong(s) * tk + c] = ids[c];
        out_dist_probs[ulong(s) * tk + c] = pr;
    }
    for (uint c = keep_n; c < tk; ++c) {
        out_dist_ids[ulong(s) * tk + c] = (c < valid_n) ? ids[c] : 0xFFFFFFFFu;
        out_dist_probs[ulong(s) * tk + c] = 0.0f;
    }

    float u = p.rand_u[s];
    float cum = 0.0f;
    uint picked = keep_n - 1u;
    for (uint c = 0u; c < keep_n; ++c) {
        cum += probs[c];
        if (u < cum) {
            picked = c;
            break;
        }
    }
    uint tok_out = ids[picked];
    draft_toks[s + 1u] = tok_out;
    tg_prev_tok = tok_out;
}

kernel void dflash2_candidate_select_stoch(
    device const float* h_proj [[buffer(0)]],
    device const uint* cand_ids [[buffer(1)]],
    device const float* cand_vals [[buffer(2)]],
    device const ushort* pred_cb [[buffer(3)]],
    device const ushort* succ_cb [[buffer(4)]],
    device uint* draft_toks [[buffer(5)]],
    device uint* out_dist_ids [[buffer(6)]],
    device float* out_dist_probs [[buffer(7)]],
    constant DFlash2StochSelectorParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint tk = min(p.top_k, 16u);
    uint n = min(p.n_draft, 15u);
    if (n == 0u || tk == 0u) return;

    threadgroup float tg_p[512];
    threadgroup float tg_scores[16];
    threadgroup uint tg_prev_tok;

    if (tid == 0u) tg_prev_tok = draft_toks[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < n; ++s) {
        uint prev_tok = tg_prev_tok;
        device const ushort* pcb = pred_cb + ulong(prev_tok) * p.rank;
        device const float* hp = h_proj + ulong(s) * p.rank;
        for (uint r = tid; r < p.rank; r += 256u) {
            tg_p[r] = bf16_to_f32(pcb[r]) * hp[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 2u; ++pass) {
            uint c = pass * 8u + sg;
            if (c < tk) {
                uint tok = cand_ids[ulong(s) * tk + c];
                float base_u = cand_vals[ulong(s) * tk + c];
                float score = -FLT_MAX;
                if (tok != 0xFFFFFFFFu) {
                    device const ushort* scb = succ_cb + ulong(tok) * p.rank;
                    float dot_acc = 0.0f;
                    for (uint r = lane; r < p.rank; r += 32u) {
                        dot_acc = fma(tg_p[r], bf16_to_f32(scb[r]), dot_acc);
                    }
                    float corr = simd_sum(dot_acc);
                    if (lane == 0u) {
                        score = (p.softcap_before != 0u)
                            ? (apply_softcap(base_u, p.softcap) + corr)
                            : apply_softcap(base_u + corr, p.softcap);
                    }
                }
                if (lane == 0u) tg_scores[c] = score;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            dflash2_stoch_sample_step(s, tk, cand_ids, tg_scores, p, out_dist_ids, out_dist_probs, draft_toks, tg_prev_tok);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void dflash2_candidate_select_stoch_i8(
    device const float* h_proj [[buffer(0)]],
    device const uint* cand_ids [[buffer(1)]],
    device const float* cand_vals [[buffer(2)]],
    device const int8_t* pred_cb [[buffer(3)]],
    device const float* pred_scales [[buffer(4)]],
    device const int8_t* succ_cb [[buffer(5)]],
    device const float* succ_scales [[buffer(6)]],
    device uint* draft_toks [[buffer(7)]],
    device uint* out_dist_ids [[buffer(8)]],
    device float* out_dist_probs [[buffer(9)]],
    constant DFlash2StochSelectorParams& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint tk = min(p.top_k, 16u);
    uint n = min(p.n_draft, 15u);
    if (n == 0u || tk == 0u) return;

    threadgroup float tg_p[512];
    threadgroup float tg_scores[16];
    threadgroup uint tg_prev_tok;

    if (tid == 0u) tg_prev_tok = draft_toks[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < n; ++s) {
        uint prev_tok = tg_prev_tok;
        device const int8_t* pcb = pred_cb + ulong(prev_tok) * p.rank;
        float psc = pred_scales[prev_tok];
        device const float* hp = h_proj + ulong(s) * p.rank;
        for (uint r = tid; r < p.rank; r += 256u) {
            tg_p[r] = (float(pcb[r]) * psc) * hp[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 2u; ++pass) {
            uint c = pass * 8u + sg;
            if (c < tk) {
                uint tok = cand_ids[ulong(s) * tk + c];
                float base_u = cand_vals[ulong(s) * tk + c];
                float score = -FLT_MAX;
                if (tok != 0xFFFFFFFFu) {
                    device const int8_t* scb = succ_cb + ulong(tok) * p.rank;
                    float ssc = succ_scales[tok];
                    float dot_acc = 0.0f;
                    for (uint r = lane; r < p.rank; r += 32u) {
                        dot_acc = fma(tg_p[r], float(scb[r]), dot_acc);
                    }
                    float corr = simd_sum(dot_acc) * ssc;
                    if (lane == 0u) {
                        score = (p.softcap_before != 0u)
                            ? (apply_softcap(base_u, p.softcap) + corr)
                            : apply_softcap(base_u + corr, p.softcap);
                    }
                }
                if (lane == 0u) tg_scores[c] = score;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            dflash2_stoch_sample_step(s, tk, cand_ids, tg_scores, p, out_dist_ids, out_dist_probs, draft_toks, tg_prev_tok);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}


// ============================================================================
// 12. Fast Q2-G64 Target Unembed Screening + Exact HINT8-PC Top-64->Top-16 Rescore
//     Compresses target HINT8-PC `unembed` (463 MB) -> Q2-G64 (144.7 MB, 3.2x smaller!)
//     for fused NAX 8x32 Stage-1 screening, then rescores Top-64 against exact HINT8-PC!
// ============================================================================

struct DFlash2Q2ConvertParams {
    uint total_rows;
    uint cols;
    uint groups;
    uint _pad;
};

struct DFlash2Q2TopKStage1Params {
    uint m;
    uint vocab_size;
    uint k;
    uint groups;
    uint num_tgs_per_row;
    uint stage1_k;
    uint _pad0;
    uint _pad1;
};

struct DFlash2TopKStage2K64Params {
    uint m;
    uint total_partials;
    uint out_k;
    uint _pad;
};

struct DFlash2I8RescoreTopKParams {
    uint rows;
    uint k_dim;
    uint cand_k;
    uint out_k;
    uint vocab_size;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

inline float dflash2_simd_sum_xor(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline void dflash2_q2_store_half16_u4(uint w_u32, half2 sb, threadgroup uint4* dst_u4) {
    const half4 sc = half4(sb.x);
    const half4 bi = half4(sb.y);
    const uchar4 b = as_type<uchar4>(w_u32);
    const uchar4 m3 = uchar4(0x03u);
    const half4 h0 = fma(half4(b & m3), sc, bi);
    const half4 h1 = fma(half4((b >> uchar4(2u)) & m3), sc, bi);
    const half4 h2 = fma(half4((b >> uchar4(4u)) & m3), sc, bi);
    const half4 h3 = fma(half4(b >> uchar4(6u)), sc, bi);
    dst_u4[0] = uint4(as_type<uint2>(h0), as_type<uint2>(h1));
    dst_u4[1] = uint4(as_type<uint2>(h2), as_type<uint2>(h3));
}

// Grid: (total_rows, 1, 1), TG: (128, 1, 1)
kernel void dflash2_i8_to_q2_g64(
    device const int8_t* src_w         [[buffer(0)]],
    device const float* src_s          [[buffer(1)]],
    device uchar* dst_w                [[buffer(2)]],
    device half2* dst_sb               [[buffer(3)]],
    constant DFlash2Q2ConvertParams& p [[buffer(4)]],
    uint r                             [[threadgroup_position_in_grid]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]]
) {
    if (r >= p.total_rows) return;
    const float row_sc = src_s[r];
    device const int8_t* src = src_w + ulong(r) * ulong(p.cols);
    device uchar* out_w = dst_w + ulong(r) * ulong(p.cols >> 2);
    device half2* out_sb = dst_sb + ulong(r) * ulong(p.groups);

    const float alphas[4] = { 1.00f, 0.85f, 0.72f, 0.60f };
    const uint byte_idx = simd_lane >> 1;
    const uint half_pair = simd_lane & 1u;
    const uint chunk = byte_idx >> 2;
    const uint pos = byte_idx & 3u;

    for (uint g = simd_id; g < p.groups; g += 4u) {
        const uint off0 = g * 64u + chunk * 16u + pos + half_pair * 8u;
        const float e0 = float(src[off0]) * row_sc;
        const float e1 = float(src[off0 + 4u]) * row_sc;
        const float wmin = simd_min(min(e0, e1));
        const float wmax = simd_max(max(e0, e1));
        const float wmid = 0.5f * (wmin + wmax);
        const float whalf = 0.5f * (wmax - wmin);

        if (whalf <= 1e-12f) {
            if (half_pair == 0u) out_w[g * 16u + byte_idx] = 0u;
            if (simd_lane == 0u) {
                out_sb[g] = half2(half(0.0f), half(clamp(wmid, -65504.0f, 65504.0f)));
            }
            continue;
        }

        const float mean_w = simd_broadcast(dflash2_simd_sum_xor(e0 + e1), 0u) * (1.0f / 64.0f);
        float best_err = FLT_MAX;
        half2 best_sb = half2(half(0.0f), half(clamp(wmin, -65504.0f, 65504.0f)));
        uint best_nibble = 0u;

        #pragma clang loop unroll(full)
        for (uint ai = 0u; ai < 4u; ++ai) {
            const float a = alphas[ai];
            const float lo = wmid - a * whalf;
            const float hi = wmid + a * whalf;
            const float sc0 = (hi - lo) * (1.0f / 3.0f);
            const float inv_sc0 = (sc0 > 1e-12f) ? (1.0f / sc0) : 0.0f;

            const uint q0 = uint(clamp(int(rint((e0 - lo) * inv_sc0)), 0, 3));
            const uint q1 = uint(clamp(int(rint((e1 - lo) * inv_sc0)), 0, 3));
            const float fq0 = float(q0);
            const float fq1 = float(q1);

            const float mean_q = simd_broadcast(dflash2_simd_sum_xor(fq0 + fq1), 0u) * (1.0f / 64.0f);
            const float dq0 = fq0 - mean_q;
            const float dq1 = fq1 - mean_q;
            const float cov_qw = simd_broadcast(dflash2_simd_sum_xor(dq0 * (e0 - mean_w) + dq1 * (e1 - mean_w)), 0u);
            const float var_q  = simd_broadcast(dflash2_simd_sum_xor(dq0 * dq0 + dq1 * dq1), 0u);
            const float sc_opt = (var_q > 1e-9f) ? max(cov_qw / var_q, 0.0f) : sc0;
            const float bi_opt = mean_w - sc_opt * mean_q;

            const half h_sc = half(clamp(sc_opt, 0.0f, 65504.0f));
            const half h_bi = half(clamp(bi_opt, -65504.0f, 65504.0f));
            const float f_sc = float(h_sc);
            const float f_bi = float(h_bi);

            const float d0 = e0 - fma(fq0, f_sc, f_bi);
            const float d1 = e1 - fma(fq1, f_sc, f_bi);
            const float err = simd_broadcast(dflash2_simd_sum_xor(d0 * d0 + d1 * d1), 0u);
            if (err < best_err) {
                best_err = err;
                best_sb = half2(h_sc, h_bi);
                best_nibble = q0 | (q1 << 2u);
            }
        }
        const uint other_nibble = simd_shuffle_xor(best_nibble, 1u);
        if (half_pair == 0u) {
            out_w[g * 16u + byte_idx] = uchar(best_nibble | (other_nibble << 4u));
        }
        if (simd_lane == 0u) {
            out_sb[g] = best_sb;
        }
    }
}

// Fused Q2-G64 NAX 8x32 Matmul + Stage-1 Top-K per 32-row TG (4 SGs = 128 threads, 12 KB TG!)
// Grid: ((vocab_size + 31) / 32, 1, 1), TG: (128, 1, 1)
kernel void dflash2_unembed_q2g64_topk_stage1(
    device const half* x               [[buffer(0)]],
    device const uchar* w              [[buffer(1)]],
    device const half2* sb             [[buffer(2)]],
    device float* partial_vals         [[buffer(3)]],
    device uint* partial_ids           [[buffer(4)]],
    constant DFlash2Q2TopKStage1Params& p [[buffer(5)]],
    uint3 tg_id                        [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 8;
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = 32;
    constexpr uint TILE_ELEMS = static_cast<uint>(TILE_M * TILE_N);

    const uint block_n = tg_id.x * 32u;
    if (block_n >= p.vocab_size || p.m == 0u || p.m > 8u || p.groups == 0u) return;

    threadgroup half tg_b_all[4u * 32u * 32u];   // 8 KB
    threadgroup float tg_p_all[4u * TILE_ELEMS]; // 4 KB
    threadgroup half* tg_b = tg_b_all + simd_id * (32u * 32u);
    threadgroup uint4* tg_b_u4 = reinterpret_cast<threadgroup uint4*>(tg_b);
    threadgroup float* sg_dst = tg_p_all + simd_id * TILE_ELEMS;

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, TILE_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, TILE_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
    mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

    const int K = static_cast<int>(p.k);
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(K, TILE_M));
    auto tB = tensor<threadgroup half, extents<int32_t, BLOCK_K, TILE_N>, tensor_inline>(
        tg_b, extents<int32_t, BLOCK_K, TILE_N>());

    auto sA0 = tA.template slice<BLOCK_K, TILE_M>(0, 0);
    auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB), float>();

    const bool active_sg = (simd_id < p.groups);
    if (active_sg) {
        const uint lane_row = simd_lane >> 1;
        const uint lane_half = simd_lane & 1u;
        const ulong row_w_u32 = ulong(p.groups * 4u);
        device const uint* w_u32 = reinterpret_cast<device const uint*>(w);

        const uint r0 = block_n + lane_row;
        const uint r1 = block_n + lane_row + 16u;
        const bool ok0 = (r0 < p.vocab_size), ok1 = (r1 < p.vocab_size);

        for (uint g = simd_id; g < p.groups; g += 4u) {
            const ulong w_lo_off = ulong(g * 4u + lane_half);
            const ulong w_hi_off = w_lo_off + 2u;

            const half2 sb0 = ok0 ? sb[ulong(r0) * ulong(p.groups) + g] : half2(0.0h);
            const half2 sb1 = ok1 ? sb[ulong(r1) * ulong(p.groups) + g] : half2(0.0h);

            const uint w0_lo = ok0 ? w_u32[ulong(r0) * row_w_u32 + w_lo_off] : 0u;
            const uint w1_lo = ok1 ? w_u32[ulong(r1) * row_w_u32 + w_lo_off] : 0u;
            const uint w0_hi = ok0 ? w_u32[ulong(r0) * row_w_u32 + w_hi_off] : 0u;
            const uint w1_hi = ok1 ? w_u32[ulong(r1) * row_w_u32 + w_hi_off] : 0u;

            if (ok0) dflash2_q2_store_half16_u4(w0_lo, sb0, &tg_b_u4[lane_row * 4u + lane_half * 2u]);
            else { tg_b_u4[lane_row * 4u + lane_half * 2u] = uint4(0u); tg_b_u4[lane_row * 4u + lane_half * 2u + 1u] = uint4(0u); }
            if (ok1) dflash2_q2_store_half16_u4(w1_lo, sb1, &tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u]);
            else { tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u] = uint4(0u); tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u + 1u] = uint4(0u); }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const int k_base = static_cast<int>(g) * 64;
            auto sA_lo = tA.template slice<BLOCK_K, TILE_M>(k_base, 0);
            if (g == simd_id) op_mul.run(sA_lo, tB, cT);
            else              op_mac.run(sA_lo, tB, cT);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (ok0) dflash2_q2_store_half16_u4(w0_hi, sb0, &tg_b_u4[lane_row * 4u + lane_half * 2u]);
            else { tg_b_u4[lane_row * 4u + lane_half * 2u] = uint4(0u); tg_b_u4[lane_row * 4u + lane_half * 2u + 1u] = uint4(0u); }
            if (ok1) dflash2_q2_store_half16_u4(w1_hi, sb1, &tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u]);
            else { tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u] = uint4(0u); tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u + 1u] = uint4(0u); }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            auto sA_hi = tA.template slice<BLOCK_K, TILE_M>(k_base + 32, 0);
            op_mac.run(sA_hi, tB, cT);
            if (g + 4u < p.groups) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active_sg) {
        auto tTG = tensor<threadgroup float, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
            sg_dst, extents<int32_t, TILE_N, TILE_M>());
        cT.store(tTG);
    } else {
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each of the 4 SGs handles up to 2 rows (m <= 8), extracting Stage-1 Top-K from 32 vocab IDs!
    const uint sk = min(p.stage1_k, 8u);
    const uint my_id = block_n + simd_lane;
    const bool id_ok = (my_id < p.vocab_size);
    for (uint row = simd_id; row < p.m; row += 4u) {
        const uint off = row * 32u + simd_lane;
        const float raw = (tg_p_all[0u * TILE_ELEMS + off] + tg_p_all[1u * TILE_ELEMS + off]) +
                          (tg_p_all[2u * TILE_ELEMS + off] + tg_p_all[3u * TILE_ELEMS + off]);
        float v = (id_ok && !is_nonfinite_bits(raw)) ? raw : -FLT_MAX;
        const ulong base_out = (ulong(row) * ulong(p.num_tgs_per_row) + ulong(tg_id.x)) * ulong(sk);
        for (uint rank = 0u; rank < sk; ++rank) {
            const float mv = simd_max(v);
            const uint best_id = simd_min((v == mv) ? my_id : 0xFFFFFFFFu);
            if (simd_lane == 0u) {
                partial_vals[base_out + rank] = mv;
                partial_ids[base_out + rank] = best_id;
            }
            if (my_id == best_id) v = -FLT_MAX;
        }
    }
}

// Stage 2: Exact Top-K (up to 64) reduction across all `total_partials` per row.
// Grid: (m, 1, 1), TG: (256, 1, 1)
kernel void dflash2_unembed_topk_stage2_k64(
    device const float* partial_vals          [[buffer(0)]],
    device const uint* partial_ids            [[buffer(1)]],
    device uint* out_ids                      [[buffer(2)]],
    constant DFlash2TopKStage2K64Params& p    [[buffer(3)]],
    uint3 tg_id                               [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]]
) {
    const uint row = tg_id.x;
    if (row >= p.m) return;

    const uint ok = min(p.out_k, 64u);
    const ulong row_off = ulong(row) * ulong(p.total_partials);

    float top_v[8];
    uint top_id[8];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        top_v[k] = -FLT_MAX;
        top_id[k] = 0xFFFFFFFFu;
    }
    float min_v = -FLT_MAX;
    uint min_slot = 0u;

    for (uint idx = tid; idx < p.total_partials; idx += 256u) {
        const float v = partial_vals[row_off + idx];
        if (v > min_v) {
            const uint id = partial_ids[row_off + idx];
            top_v[min_slot] = v;
            top_id[min_slot] = id;
            min_v = top_v[0];
            min_slot = 0u;
            #pragma clang loop unroll(full)
            for (uint k = 1u; k < 8u; ++k) {
                if (top_v[k] < min_v || (top_v[k] == min_v && top_id[k] > top_id[min_slot])) {
                    min_v = top_v[k];
                    min_slot = k;
                }
            }
        }
    }

    threadgroup float tg_v[8];
    threadgroup uint tg_id_arr[8];
    threadgroup uint tg_best_id;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    for (uint rank = 0u; rank < ok; ++rank) {
        float lv = -FLT_MAX;
        uint lid = 0xFFFFFFFFu;
        uint lslot = 0u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            if (top_v[k] > lv || (top_v[k] == lv && top_id[k] < lid)) {
                lv = top_v[k];
                lid = top_id[k];
                lslot = k;
            }
        }
        const float sg_v = simd_max(lv);
        const uint sg_id = simd_min((lv == sg_v) ? lid : 0xFFFFFFFFu);
        if (lane == 0u) {
            tg_v[sg] = sg_v;
            tg_id_arr[sg] = sg_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float bv = tg_v[0];
            uint bid = tg_id_arr[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (tg_v[s] > bv || (tg_v[s] == bv && tg_id_arr[s] < bid)) {
                    bv = tg_v[s];
                    bid = tg_id_arr[s];
                }
            }
            tg_best_id = bid;
            out_ids[ulong(row) * ulong(ok) + rank] = bid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == tg_best_id && lid != 0xFFFFFFFFu) {
            top_v[lslot] = -FLT_MAX;
            top_id[lslot] = 0xFFFFFFFFu;
        }
    }
}

// Stage 3: Exact HINT8-PC Rescore of Top-64 -> Exact Top-16 (`cand_ids`, `cand_vals`)
// Grid: (rows, 1, 1), TG: (512, 1, 1) -> 16 SGs x 4 candidates/SG, 1-SG 64->16 sort!
kernel void dflash2_i8_rescore_topk_fused_f32(
    device const float* x                    [[buffer(0)]],
    device const int8_t* w_i8                [[buffer(1)]],
    device const float* w_scales             [[buffer(2)]],
    device const uint* cand_ids              [[buffer(3)]],
    device uint* out_ids                     [[buffer(4)]],
    device float* out_vals                   [[buffer(5)]],
    constant DFlash2I8RescoreTopKParams& p   [[buffer(6)]],
    uint row                                 [[threadgroup_position_in_grid]],
    uint simd_lane                           [[thread_index_in_simdgroup]],
    uint simd_id                             [[simdgroup_index_in_threadgroup]],
    uint simd_groups                         [[simdgroups_per_threadgroup]]
) {
    if (row >= p.rows || p.cand_k == 0u || p.cand_k > 64u || p.out_k == 0u) return;

    threadgroup uint sh_ids[64];
    threadgroup float sh_scores[64];

    const ulong cand_base = ulong(row) * ulong(p.cand_k);
    device const float4* x4 = reinterpret_cast<device const float4*>(x + ulong(row) * ulong(p.k_dim));
    const bool vec16_ok = ((p.k_dim & 15u) == 0u) && ((ulong(w_i8) & 15ul) == 0ul);
    const uint k16 = p.k_dim >> 4;
    const uint k4 = p.k_dim >> 2;

    for (uint c = simd_id; c < p.cand_k; c += simd_groups) {
        const uint tok = cand_ids[cand_base + c];
        if (tok >= p.vocab_size) {
            if (simd_lane == 0u) {
                sh_ids[c] = 0xFFFFFFFFu;
                sh_scores[c] = -FLT_MAX;
            }
            continue;
        }

        float4 acc = float4(0.0f);
        if (vec16_ok) {
            device const uint4* w16 = reinterpret_cast<device const uint4*>(w_i8 + ulong(tok) * ulong(p.k_dim));
            for (uint i = simd_lane; i < k16; i += 32u) {
                const uint4 wv = w16[i];
                const uint xi = i << 2;
                acc = fma(float4(as_type<char4>(wv.x)), x4[xi + 0u], acc);
                acc = fma(float4(as_type<char4>(wv.y)), x4[xi + 1u], acc);
                acc = fma(float4(as_type<char4>(wv.z)), x4[xi + 2u], acc);
                acc = fma(float4(as_type<char4>(wv.w)), x4[xi + 3u], acc);
            }
        } else {
            device const char4* w4 = reinterpret_cast<device const char4*>(w_i8 + ulong(tok) * ulong(p.k_dim));
            for (uint i = simd_lane; i < k4; i += 32u) {
                acc = fma(float4(w4[i]), x4[i], acc);
            }
        }
        const float total = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
        if (simd_lane == 0u) {
            const float sc = total * w_scales[tok];
            sh_ids[c] = tok;
            sh_scores[c] = is_nonfinite_bits(sc) ? -FLT_MAX : sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const ulong out_base = ulong(row) * ulong(p.out_k);
        bool act0 = (simd_lane < p.cand_k);
        bool act1 = ((simd_lane + 32u) < p.cand_k);
        const uint id0 = act0 ? sh_ids[simd_lane] : 0xFFFFFFFFu;
        const float v0 = act0 ? sh_scores[simd_lane] : -FLT_MAX;
        const uint id1 = act1 ? sh_ids[simd_lane + 32u] : 0xFFFFFFFFu;
        const float v1 = act1 ? sh_scores[simd_lane + 32u] : -FLT_MAX;

        for (uint k = 0u; k < p.out_k; ++k) {
            const float c0 = act0 ? v0 : -FLT_MAX;
            const float c1 = act1 ? v1 : -FLT_MAX;
            const bool pick0 = (c0 > c1) || (c0 == c1 && id0 <= id1);
            const float my_val = pick0 ? c0 : c1;
            const uint my_id = pick0 ? id0 : id1;
            const bool my_act = pick0 ? act0 : act1;

            const float best_val = simd_max(my_act ? my_val : -FLT_MAX);
            const uint tie_id = (my_act && my_val == best_val) ? my_id : 0xFFFFFFFFu;
            const uint best_id = simd_min(tie_id);
            if (simd_lane == 0u) {
                out_ids[out_base + k] = best_id;
                out_vals[out_base + k] = best_val;
            }
            if (act0 && id0 == best_id) act0 = false;
            else if (act1 && id1 == best_id) act1 = false;
        }
    }
}

// ============================================================================
// 13. Fused FWHT-256 HINT8 Activation Prep Kernels (100% Bit-Exact with HINT8)
//     - dflash2_grouped_dyn_conv_prep_hint8: fuses prepare conv + FWHT-256 (10x/draft)
//     - dflash2_swiglu_hint8:                fuses SwiGLU + FWHT-256 (5x/draft)
//     - dflash2_fwht256_f32_and_f16:         1-pass F32 + F16 FWHT-256 for Q2-G64 unembed
// ============================================================================

static constant constexpr float DFLASH2_DUAL_FP16_LO_SCALE = 2048.0f;

static inline float dflash2_hint8_sign(uint col, uint seed) {
    uint h = (col ^ seed) * 0x9E3779B1u;
    h ^= (h >> 16u);
    h *= 0x85EBCA6Bu;
    h ^= (h >> 13u);
    return ((h & 1u) != 0u) ? -1.0f : 1.0f;
}

static inline void dflash2_fwht256_in_register(thread float (&v)[8], uint simd_lane) {
    {
        float t0 = v[0] + v[1], t1 = v[0] - v[1]; v[0] = t0; v[1] = t1;
        float t2 = v[2] + v[3], t3 = v[2] - v[3]; v[2] = t2; v[3] = t3;
        float t4 = v[4] + v[5], t5 = v[4] - v[5]; v[4] = t4; v[5] = t5;
        float t6 = v[6] + v[7], t7 = v[6] - v[7]; v[6] = t6; v[7] = t7;
    }
    {
        float t0 = v[0] + v[2], t2 = v[0] - v[2]; v[0] = t0; v[2] = t2;
        float t1 = v[1] + v[3], t3 = v[1] - v[3]; v[1] = t1; v[3] = t3;
        float t4 = v[4] + v[6], t6 = v[4] - v[6]; v[4] = t4; v[6] = t6;
        float t5 = v[5] + v[7], t7 = v[5] - v[7]; v[5] = t5; v[7] = t7;
    }
    {
        float t0 = v[0] + v[4], t4 = v[0] - v[4]; v[0] = t0; v[4] = t4;
        float t1 = v[1] + v[5], t5 = v[1] - v[5]; v[1] = t1; v[5] = t5;
        float t2 = v[2] + v[6], t6 = v[2] - v[6]; v[2] = t2; v[6] = t6;
        float t3 = v[3] + v[7], t7 = v[3] - v[7]; v[3] = t3; v[7] = t7;
    }
    #pragma clang loop unroll(full)
    for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        const bool upper = ((simd_lane & mask) != 0u);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            const float peer = simd_shuffle_xor(v[i], mask);
            v[i] = upper ? (peer - v[i]) : (v[i] + peer);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        v[i] *= 0.0625f;
    }
}

static inline void dflash2_store_dualfp16_v8(
    thread const float (&v)[8],
    device half* out_dual,
    uint row,
    uint m,
    uint k,
    uint col_base
) {
    const float4 vc0 = clamp(float4(v[0], v[1], v[2], v[3]), -65504.0f, 65504.0f);
    const half4 hi0 = half4(vc0);
    const half4 lo0 = half4((vc0 - float4(hi0)) * DFLASH2_DUAL_FP16_LO_SCALE);
    const float4 vc1 = clamp(float4(v[4], v[5], v[6], v[7]), -65504.0f, 65504.0f);
    const half4 hi1 = half4(vc1);
    const half4 lo1 = half4((vc1 - float4(hi1)) * DFLASH2_DUAL_FP16_LO_SCALE);
    const ulong hi_off = ulong(row) * ulong(k) + ulong(col_base);
    const ulong lo_off = ulong(m + row) * ulong(k) + ulong(col_base);
    *(device packed_half4*)(out_dual + hi_off) = packed_half4(hi0);
    *(device packed_half4*)(out_dual + hi_off + 4u) = packed_half4(hi1);
    *(device packed_half4*)(out_dual + lo_off) = packed_half4(lo0);
    *(device packed_half4*)(out_dual + lo_off + 4u) = packed_half4(lo1);
}

static inline void dflash2_store_f16_v8(
    thread const float (&v)[8],
    device half* out_f16,
    uint row,
    uint k,
    uint col_base
) {
    const half4 h0 = half4(clamp(float4(v[0], v[1], v[2], v[3]), -65504.0f, 65504.0f));
    const half4 h1 = half4(clamp(float4(v[4], v[5], v[6], v[7]), -65504.0f, 65504.0f));
    const ulong row_off = ulong(row) * ulong(k) + ulong(col_base);
    *(device packed_half4*)(out_f16 + row_off) = packed_half4(h0);
    *(device packed_half4*)(out_f16 + row_off + 4u) = packed_half4(h1);
}

struct DFlash2DynConvPrepHint8Params {
    uint m;
    uint hidden;
    uint group_size;
    uint kernel_size;
    uint block_stride; // e.g. 8 (t_local = row % block_stride)
    uint num_blocks;   // hidden / 256
    uint seed;
    uint out_mode;     // 0 = Dual-FP16 (m<=8), 1 = FP16 (m<=16)
};

// Grid: (hidden / 256, ceil(m / sg_per_tg), 1), TG: (sg_per_tg * 32, 1, 1)
kernel void dflash2_grouped_dyn_conv_prep_hint8(
    device const float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const ushort* base_kernel [[buffer(2)]],
    device half* out_act [[buffer(3)]],
    constant DFlash2DynConvPrepHint8Params& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint blk = tg_id.x;
    const uint row = tg_id.y * simd_groups + simd_id;
    if (blk >= p.num_blocks || row >= p.m) return;

    const uint col_base = blk * 256u + simd_lane * 8u;
    const uint num_groups = p.hidden / p.group_size;
    const uint ks = p.kernel_size;
    const uint t_local = (p.block_stride != 0u) ? (row % p.block_stride) : row;
    const ulong delta_side_off = (ulong(row) * 2ul) * ulong(ks) * num_groups;

    float v[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        const uint c = col_base + i;
        const uint g = c / p.group_size;
        float acc = 0.0f;
        for (uint tap = 0u; tap < ks; ++tap) {
            if (t_local >= tap) {
                const float k_static = bf16_to_f32(base_kernel[ulong(tap) * p.hidden + c]);
                const float k_dyn = delta[delta_side_off + ulong(tap) * num_groups + g];
                acc = fma(k_static + k_dyn, x[ulong(row - tap) * p.hidden + c], acc);
            }
        }
        v[i] = acc * dflash2_hint8_sign(c, p.seed);
    }

    dflash2_fwht256_in_register(v, simd_lane);
    if (p.out_mode == 0u) {
        dflash2_store_dualfp16_v8(v, out_act, row, p.m, p.hidden, col_base);
    } else {
        dflash2_store_f16_v8(v, out_act, row, p.hidden, col_base);
    }
}

struct DFlash2SwiGluHint8Params {
    uint m;
    uint k;
    uint num_blocks; // k / 256
    uint seed;
    uint out_mode;   // 0 = Dual-FP16 (m<=8), 1 = FP16 (m<=16)
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Grid: (k / 256, ceil(m / sg_per_tg), 1), TG: (sg_per_tg * 32, 1, 1)
kernel void dflash2_swiglu_hint8(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device half* out_act [[buffer(2)]],
    constant DFlash2SwiGluHint8Params& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint blk = tg_id.x;
    const uint row = tg_id.y * simd_groups + simd_id;
    if (blk >= p.num_blocks || row >= p.m) return;

    const uint col_base = blk * 256u + simd_lane * 8u;
    const ulong off = ulong(row) * ulong(p.k) + ulong(col_base);
    const float4 g0 = *reinterpret_cast<device const float4*>(gate + off);
    const float4 g1 = *reinterpret_cast<device const float4*>(gate + off + 4u);
    const float4 u0 = *reinterpret_cast<device const float4*>(up + off);
    const float4 u1 = *reinterpret_cast<device const float4*>(up + off + 4u);

    float v[8];
    v[0] = (g0.x * sigmoid_f32(g0.x)) * u0.x * dflash2_hint8_sign(col_base + 0u, p.seed);
    v[1] = (g0.y * sigmoid_f32(g0.y)) * u0.y * dflash2_hint8_sign(col_base + 1u, p.seed);
    v[2] = (g0.z * sigmoid_f32(g0.z)) * u0.z * dflash2_hint8_sign(col_base + 2u, p.seed);
    v[3] = (g0.w * sigmoid_f32(g0.w)) * u0.w * dflash2_hint8_sign(col_base + 3u, p.seed);
    v[4] = (g1.x * sigmoid_f32(g1.x)) * u1.x * dflash2_hint8_sign(col_base + 4u, p.seed);
    v[5] = (g1.y * sigmoid_f32(g1.y)) * u1.y * dflash2_hint8_sign(col_base + 5u, p.seed);
    v[6] = (g1.z * sigmoid_f32(g1.z)) * u1.z * dflash2_hint8_sign(col_base + 6u, p.seed);
    v[7] = (g1.w * sigmoid_f32(g1.w)) * u1.w * dflash2_hint8_sign(col_base + 7u, p.seed);

    dflash2_fwht256_in_register(v, simd_lane);
    if (p.out_mode == 0u) {
        dflash2_store_dualfp16_v8(v, out_act, row, p.m, p.k, col_base);
    } else {
        dflash2_store_f16_v8(v, out_act, row, p.k, col_base);
    }
}

struct DFlash2FwhtDualOutParams {
    uint m;
    uint k;
    uint num_blocks;
    uint seed;
};

// Grid: (k / 256, ceil(m / sg_per_tg), 1), TG: (sg_per_tg * 32, 1, 1)
kernel void dflash2_fwht256_f32_and_f16(
    device const float* x [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    device half* out_f16 [[buffer(2)]],
    constant DFlash2FwhtDualOutParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint blk = tg_id.x;
    const uint row = tg_id.y * simd_groups + simd_id;
    if (blk >= p.num_blocks || row >= p.m) return;

    const uint col_base = blk * 256u + simd_lane * 8u;
    const ulong off = ulong(row) * ulong(p.k) + ulong(col_base);
    const float4 x0 = *reinterpret_cast<device const float4*>(x + off);
    const float4 x1 = *reinterpret_cast<device const float4*>(x + off + 4u);

    float v[8];
    v[0] = x0.x * dflash2_hint8_sign(col_base + 0u, p.seed);
    v[1] = x0.y * dflash2_hint8_sign(col_base + 1u, p.seed);
    v[2] = x0.z * dflash2_hint8_sign(col_base + 2u, p.seed);
    v[3] = x0.w * dflash2_hint8_sign(col_base + 3u, p.seed);
    v[4] = x1.x * dflash2_hint8_sign(col_base + 4u, p.seed);
    v[5] = x1.y * dflash2_hint8_sign(col_base + 5u, p.seed);
    v[6] = x1.z * dflash2_hint8_sign(col_base + 6u, p.seed);
    v[7] = x1.w * dflash2_hint8_sign(col_base + 7u, p.seed);

    dflash2_fwht256_in_register(v, simd_lane);
    *(device packed_float4*)(out_f32 + off) = packed_float4(v[0], v[1], v[2], v[3]);
    *(device packed_float4*)(out_f32 + off + 4u) = packed_float4(v[4], v[5], v[6], v[7]);
    dflash2_store_f16_v8(v, out_f16, row, p.k, col_base);
}

// ============================================================================
// 14. Dynamic Step-Meta Kernels for Metal 4 Reusable DFlash2 CB Replay
// ============================================================================

struct DFlash2StepMeta {
    uint eff_ctx_len;
    uint ingest_start_pos;
    uint ingest_m;
    uint tap_row_off;
    uint tap_stride_elems;
    uint n_draft;
    uint _pad0;
    uint _pad1;
    float rand_u[16];
};

kernel void dflash2_concat_taps_dyn(
    device const float* taps [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant DFlash2ConcatTapsParams& p [[buffer(2)]],
    device const DFlash2StepMeta* meta [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint tok = tg_id.y;
    if (tok >= p.m) return;

    const bool valid = (tok < meta->ingest_m);
    const uint src_tok = meta->tap_row_off + tok;
    const ulong tap_stride = ulong(meta->tap_stride_elems);
    const uint total_h = p.tap_count * p.hidden;

    if ((p.hidden & 3u) == 0u) {
        uint total_v4 = total_h >> 2;
        uint v4 = tg_id.x * 256u + tid;
        if (v4 >= total_v4) return;
        ulong dst_off = ulong(tok) * total_h + ulong(v4) * 4ul;
        if (!valid) {
            *reinterpret_cast<device float4*>(out + dst_off) = float4(0.0f);
            return;
        }
        uint h_v4 = p.hidden >> 2;
        uint t = v4 / h_v4;
        uint d_v4 = v4 - t * h_v4;
        ulong src_off = ulong(t) * tap_stride + ulong(src_tok) * p.hidden + ulong(d_v4) * 4ul;
        *reinterpret_cast<device float4*>(out + dst_off) = *reinterpret_cast<device const float4*>(taps + src_off);
        return;
    }

    uint idx = tg_id.x * 256u + tid;
    if (idx >= total_h) return;
    if (!valid) {
        out[ulong(tok) * total_h + idx] = 0.0f;
        return;
    }
    uint t = idx / p.hidden;
    uint d = idx - t * p.hidden;
    out[ulong(tok) * total_h + idx] = taps[ulong(t) * tap_stride + ulong(src_tok) * p.hidden + d];
}

kernel void dflash2_init_block_dyn(
    device const ushort* embed_table [[buffer(0)]],
    device const ushort* embed_norm_w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant DFlash2BlockInitParams& p [[buffer(3)]],
    device const uint* draft_toks [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint b = tg_id.x;
    if (b >= p.block_size) return;

    uint tok = (b == 0u) ? draft_toks[0] : p.mask_token_id;
    bool do_norm = (p.norm_mode == 2u) || (p.norm_mode == 1u && b == 0u);
    device const ushort* src = embed_table + ulong(tok) * p.hidden;
    device float* dst = out + ulong(b) * p.hidden;

    if (!do_norm) {
        for (uint d = tid; d < p.hidden; d += 256u) {
            dst[d] = bf16_to_f32(src[d]);
        }
        return;
    }

    threadgroup float tg_sum[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    if ((p.hidden & 3u) == 0u && p.hidden <= 4096u) {
        uint d4 = p.hidden >> 2;
        float4 r0 = (tid < d4) ? bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(src + ulong(tid) * 4ul)) : float4(0.0f);
        float4 r1 = (tid + 256u < d4) ? bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(src + ulong(tid + 256u) * 4ul)) : float4(0.0f);
        float4 r2 = (tid + 512u < d4) ? bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(src + ulong(tid + 512u) * 4ul)) : float4(0.0f);
        float4 r3 = (tid + 768u < d4) ? bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(src + ulong(tid + 768u) * 4ul)) : float4(0.0f);
        float ss = (dot(r0, r0) + dot(r1, r1)) + (dot(r2, r2) + dot(r3, r3));
        float sg_ss = simd_sum(ss);
        if (lane == 0u) tg_sum[sg] = sg_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = ((tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3])) +
                    ((tg_sum[4] + tg_sum[5]) + (tg_sum[6] + tg_sum[7]));
        float inv = rsqrt(tot * (1.0f / float(p.hidden)) + p.eps);
        if (tid < d4) *reinterpret_cast<device float4*>(dst + ulong(tid) * 4ul) = r0 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid) * 4ul)));
        if (tid + 256u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 256u) * 4ul) = r1 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 256u) * 4ul)));
        if (tid + 512u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 512u) * 4ul) = r2 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 512u) * 4ul)));
        if (tid + 768u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 768u) * 4ul) = r3 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 768u) * 4ul)));
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < p.hidden; d += 256u) {
        float v = bf16_to_f32(src[d]);
        dst[d] = v;
        ss = fma(v, v, ss);
    }
    float sg_ss = simd_sum(ss);
    if (lane == 0u) tg_sum[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = ((tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3])) +
                    ((tg_sum[4] + tg_sum[5]) + (tg_sum[6] + tg_sum[7]));
        tg_sum[0] = rsqrt(tot / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_sum[0];
    for (uint d = tid; d < p.hidden; d += 256u) {
        dst[d] = dst[d] * inv * bf16_to_f32(embed_norm_w[d]);
    }
}

kernel void dflash2_init_block_dyn_a8g64(
    device const uchar* embed_w [[buffer(0)]],
    device const ushort* embed_norm_w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant DFlash2BlockInitParams& p [[buffer(3)]],
    device const uint* draft_toks [[buffer(4)]],
    device const ushort* embed_scales [[buffer(5)]],
    device const ushort* embed_biases [[buffer(6)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint b = tg_id.x;
    if (b >= p.block_size) return;

    uint tok = (b == 0u) ? draft_toks[0] : p.mask_token_id;
    bool do_norm = (p.norm_mode == 2u) || (p.norm_mode == 1u && b == 0u);
    uint groups = p.hidden >> 6;
    device const uchar* e_row = embed_w + ulong(tok) * p.hidden;
    device const ushort* s_row = embed_scales + ulong(tok) * groups;
    device const ushort* b_row = embed_biases + ulong(tok) * groups;
    device float* dst = out + ulong(b) * p.hidden;

    if (!do_norm) {
        for (uint d = tid; d < p.hidden; d += 256u) {
            uint g = d >> 6;
            dst[d] = fma(float(e_row[d]), bf16_to_f32(s_row[g]), bf16_to_f32(b_row[g]));
        }
        return;
    }

    threadgroup float tg_sum[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    if ((p.hidden & 63u) == 0u && p.hidden <= 4096u) {
        uint d4 = p.hidden >> 2;
        float4 r0 = (tid < d4) ? df2_load_a8g64_f32x4(e_row, s_row, b_row, tid) : float4(0.0f);
        float4 r1 = (tid + 256u < d4) ? df2_load_a8g64_f32x4(e_row, s_row, b_row, tid + 256u) : float4(0.0f);
        float4 r2 = (tid + 512u < d4) ? df2_load_a8g64_f32x4(e_row, s_row, b_row, tid + 512u) : float4(0.0f);
        float4 r3 = (tid + 768u < d4) ? df2_load_a8g64_f32x4(e_row, s_row, b_row, tid + 768u) : float4(0.0f);
        float ss = (dot(r0, r0) + dot(r1, r1)) + (dot(r2, r2) + dot(r3, r3));
        float sg_ss = simd_sum(ss);
        if (lane == 0u) tg_sum[sg] = sg_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = ((tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3])) +
                    ((tg_sum[4] + tg_sum[5]) + (tg_sum[6] + tg_sum[7]));
        float inv = rsqrt(tot * (1.0f / float(p.hidden)) + p.eps);
        if (tid < d4) *reinterpret_cast<device float4*>(dst + ulong(tid) * 4ul) = r0 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid) * 4ul)));
        if (tid + 256u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 256u) * 4ul) = r1 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 256u) * 4ul)));
        if (tid + 512u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 512u) * 4ul) = r2 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 512u) * 4ul)));
        if (tid + 768u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 768u) * 4ul) = r3 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 768u) * 4ul)));
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < p.hidden; d += 256u) {
        uint g = d >> 6;
        float v = fma(float(e_row[d]), bf16_to_f32(s_row[g]), bf16_to_f32(b_row[g]));
        dst[d] = v;
        ss = fma(v, v, ss);
    }
    float sg_ss = simd_sum(ss);
    if (lane == 0u) tg_sum[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = ((tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3])) +
                    ((tg_sum[4] + tg_sum[5]) + (tg_sum[6] + tg_sum[7]));
        tg_sum[0] = rsqrt(tot / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_sum[0];
    for (uint d = tid; d < p.hidden; d += 256u) {
        dst[d] = dst[d] * inv * bf16_to_f32(embed_norm_w[d]);
    }
}

kernel void dflash2_head_norm_rope_dyn(
    device float* x [[buffer(0)]],
    device const ushort* norm_w [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device ushort* k_cache [[buffer(3)]],
    device ushort* v_cache [[buffer(4)]],
    constant DFlash2RopeParams& p [[buffer(5)]],
    device const DFlash2StepMeta* meta [[buffer(6)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tg_id.x;
    uint tok = tg_id.y;
    if (h >= p.num_heads || tok >= p.m) return;
    if (p.write_to_cache != 0u && tok >= meta->ingest_m) return;

    const uint start_pos = (p.write_to_cache != 0u) ? meta->ingest_start_pos : meta->eff_ctx_len;

    threadgroup float tg_sum[4];
    threadgroup float tmp[256];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    ulong base = (ulong(tok) * p.num_heads + h) * p.head_dim;
    float ss = 0.0f;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        float val = x[base + d];
        tmp[d] = val;
        ss = fma(val, val, ss);
    }
    float sg_ss = simd_sum(ss);
    if (lane == 0u) tg_sum[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3]);
        tg_sum[0] = rsqrt(tot * (1.0f / float(p.head_dim)) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_sum[0];

    for (uint d = tid; d < p.head_dim; d += 128u) {
        tmp[d] = tmp[d] * inv * bf16_to_f32(norm_w[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_hd = p.head_dim >> 1;
    float pos = float(start_pos + tok);
    uint slot = (start_pos + tok) % p.cache_cap;
    ulong cache_base = (ulong(slot) * p.num_heads + h) * p.head_dim;
    float inv_hd = 1.0f / float(p.head_dim);

    for (uint d = tid; d < half_hd; d += 128u) {
        float inv_freq = pow(p.rope_theta, -float(2u * d) * inv_hd);
        float angle = pos * inv_freq;
        float c = cos(angle);
        float s = sin(angle);
        float a = tmp[d];
        float b = tmp[d + half_hd];
        float ra = a * c - b * s;
        float rb = a * s + b * c;
        if (p.write_to_cache != 0u) {
            k_cache[cache_base + d] = f32_to_bf16(ra);
            k_cache[cache_base + d + half_hd] = f32_to_bf16(rb);
            v_cache[cache_base + d] = f32_to_bf16(v_in[base + d]);
            v_cache[cache_base + d + half_hd] = f32_to_bf16(v_in[base + d + half_hd]);
        } else {
            x[base + d] = ra;
            x[base + d + half_hd] = rb;
        }
    }
}

kernel void dflash2_sdpa_dyn(
    device const float* q [[buffer(0)]],
    device const ushort* k_ctx_cache [[buffer(1)]],
    device const ushort* v_ctx_cache [[buffer(2)]],
    device const float* k_blk [[buffer(3)]],
    device const float* v_blk [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant DFlash2SdpaParams& p [[buffer(6)]],
    device const DFlash2StepMeta* meta [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tg_id.x;
    uint tok = tg_id.y;
    if (h >= p.num_heads || tok >= p.block_size) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint gqa_ratio = p.num_heads / p.num_kv_heads;
    uint kh = h / gqa_ratio;
    constexpr float LOG2E = 1.4426950408889634f;
    float sm_scale_l2 = rsqrt(float(p.head_dim)) * LOG2E;

    const uint ctx_len = meta->eff_ctx_len;
    uint ctx_start = 0u;
    if (p.is_sliding != 0u && ctx_len > p.window_size) {
        ctx_start = ctx_len - p.window_size;
    }
    uint ctx_count = ctx_len - ctx_start;
    ulong q_base = (ulong(tok) * p.num_heads + h) * p.head_dim;

    if (p.head_dim == 128u) {
        float4 q_reg = (*reinterpret_cast<device const float4*>(q + q_base + ulong(lane) * 4ul)) * sm_scale_l2;
        float4 acc = float4(0.0f);
        float m_sg = -FLT_MAX;
        float l_sg = 0.0f;

        ulong kv_stride = ulong(p.num_kv_heads) * 128ul;
        ulong kh_off = ulong(kh) * 128ul + ulong(lane) * 4ul;

        for (uint idx = sg * 4u; idx < ctx_count; idx += 16u) {
            uint n_valid = min(4u, ctx_count - idx);
            uint pos0 = (ctx_start + idx) % p.cache_cap;
            if (n_valid == 4u) {
                uint p1 = (pos0 + 1u < p.cache_cap) ? (pos0 + 1u) : (pos0 + 1u - p.cache_cap);
                uint p2 = (pos0 + 2u < p.cache_cap) ? (pos0 + 2u) : (pos0 + 2u - p.cache_cap);
                uint p3 = (pos0 + 3u < p.cache_cap) ? (pos0 + 3u) : (pos0 + 3u - p.cache_cap);
                ulong o0 = ulong(pos0) * kv_stride + kh_off;
                ulong o1 = ulong(p1) * kv_stride + kh_off;
                ulong o2 = ulong(p2) * kv_stride + kh_off;
                ulong o3 = ulong(p3) * kv_stride + kh_off;

                float sc0 = simd_sum(dot(q_reg, bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(k_ctx_cache + o0))));
                float sc1 = simd_sum(dot(q_reg, bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(k_ctx_cache + o1))));
                float sc2 = simd_sum(dot(q_reg, bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(k_ctx_cache + o2))));
                float sc3 = simd_sum(dot(q_reg, bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(k_ctx_cache + o3))));

                float m_new = max(m_sg, max(max(sc0, sc1), max(sc2, sc3)));
                float alpha = (l_sg > 0.0f) ? exp2(m_sg - m_new) : 0.0f;
                float w0 = exp2(sc0 - m_new);
                float w1 = exp2(sc1 - m_new);
                float w2 = exp2(sc2 - m_new);
                float w3 = exp2(sc3 - m_new);
                l_sg = l_sg * alpha + ((w0 + w1) + (w2 + w3));
                m_sg = m_new;

                acc = acc * alpha;
                acc = fma(float4(w0), bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(v_ctx_cache + o0)), acc);
                acc = fma(float4(w1), bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(v_ctx_cache + o1)), acc);
                acc = fma(float4(w2), bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(v_ctx_cache + o2)), acc);
                acc = fma(float4(w3), bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(v_ctx_cache + o3)), acc);
            } else {
                for (uint j = 0u; j < n_valid; ++j) {
                    uint pj = (pos0 + j < p.cache_cap) ? (pos0 + j) : (pos0 + j - p.cache_cap);
                    ulong oj = ulong(pj) * kv_stride + kh_off;
                    float score = simd_sum(dot(q_reg, bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(k_ctx_cache + oj))));
                    float m_new = max(m_sg, score);
                    float alpha = (l_sg > 0.0f) ? exp2(m_sg - m_new) : 0.0f;
                    float beta = exp2(score - m_new);
                    l_sg = l_sg * alpha + beta;
                    m_sg = m_new;
                    acc = fma(float4(beta), bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(v_ctx_cache + oj)), acc * alpha);
                }
            }
        }

        for (uint b_idx = sg; b_idx < p.block_size; b_idx += 4u) {
            ulong oj = ulong(b_idx) * kv_stride + kh_off;
            float score = simd_sum(dot(q_reg, *reinterpret_cast<device const float4*>(k_blk + oj)));
            float m_new = max(m_sg, score);
            float alpha = (l_sg > 0.0f) ? exp2(m_sg - m_new) : 0.0f;
            float beta = exp2(score - m_new);
            l_sg = l_sg * alpha + beta;
            m_sg = m_new;
            acc = fma(float4(beta), *reinterpret_cast<device const float4*>(v_blk + oj), acc * alpha);
        }

        threadgroup float tg_m[4];
        threadgroup float tg_l[4];
        threadgroup float tg_acc[4 * 128];
        if (lane == 0u) { tg_m[sg] = m_sg; tg_l[sg] = l_sg; }
        *reinterpret_cast<threadgroup float4*>(tg_acc + sg * 128u + lane * 4u) = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float w0 = (tg_l[0] > 0.0f) ? exp2(tg_m[0] - m_all) : 0.0f;
        float w1 = (tg_l[1] > 0.0f) ? exp2(tg_m[1] - m_all) : 0.0f;
        float w2 = (tg_l[2] > 0.0f) ? exp2(tg_m[2] - m_all) : 0.0f;
        float w3 = (tg_l[3] > 0.0f) ? exp2(tg_m[3] - m_all) : 0.0f;
        float l_all = (tg_l[0] * w0 + tg_l[1] * w1) + (tg_l[2] * w2 + tg_l[3] * w3);
        float v_all = (tg_acc[0u * 128u + tid] * w0 + tg_acc[1u * 128u + tid] * w1) +
                      (tg_acc[2u * 128u + tid] * w2 + tg_acc[3u * 128u + tid] * w3);
        out[q_base + tid] = (l_all > 0.0f) ? (v_all / l_all) : 0.0f;
    }
}

kernel void dflash2_sdpa_hd128_splitk_dyn(
    device const float* q [[buffer(0)]],
    device const ushort* k_ctx_cache [[buffer(1)]],
    device const ushort* v_ctx_cache [[buffer(2)]],
    device const float* k_blk [[buffer(3)]],
    device const float* v_blk [[buffer(4)]],
    device float* out [[buffer(5)]],
    device float* partial_ml [[buffer(6)]],
    device float* partial_acc [[buffer(7)]],
    constant DFlash2SdpaSplitKParams& p [[buffer(8)]],
    device const DFlash2StepMeta* meta [[buffer(9)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tg_id.x;
    uint split = tg_id.y;
    if (h >= p.num_heads || split >= p.num_splits) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint kh = h / (p.num_heads / p.num_kv_heads);
    constexpr float LOG2E = 1.4426950408889634f;
    float sm_scale_l2 = rsqrt(128.0f) * LOG2E;

    const uint ctx_len = meta->eff_ctx_len;
    uint ctx_start = 0u;
    if (p.is_sliding != 0u && ctx_len > p.window_size) {
        ctx_start = ctx_len - p.window_size;
    }
    uint ctx_count = ctx_len - ctx_start;
    uint chunk = (ctx_count + p.num_splits - 1u) / p.num_splits;
    uint s_beg = split * chunk;
    uint s_end = min(ctx_count, s_beg + chunk);

    const uint q_act = (p.q_active_m == 0u) ? min(meta->n_draft + 1u, p.block_size) : p.q_active_m;
    uint q_idx0 = sg;
    uint q_idx1 = sg + 4u;
    bool valid0 = (q_idx0 < q_act);
    bool valid1 = (q_idx1 < q_act);

    ulong q_base0 = (ulong(q_idx0) * p.num_heads + h) * 128ul + ulong(lane) * 4ul;
    ulong q_base1 = (ulong(q_idx1) * p.num_heads + h) * 128ul + ulong(lane) * 4ul;
    float4 q0 = valid0 ? (*reinterpret_cast<device const float4*>(q + q_base0) * sm_scale_l2) : float4(0.0f);
    float4 q1 = valid1 ? (*reinterpret_cast<device const float4*>(q + q_base1) * sm_scale_l2) : float4(0.0f);

    float4 acc0 = float4(0.0f);
    float m0 = -FLT_MAX;
    float l0 = 0.0f;
    float4 acc1 = float4(0.0f);
    float m1 = -FLT_MAX;
    float l1 = 0.0f;

    threadgroup float4 tg_k[4][32];
    threadgroup float4 tg_v[4][32];

    ulong kv_stride = ulong(p.num_kv_heads) * 128ul;
    ulong kh_off = ulong(kh) * 128ul + ulong(lane) * 4ul;

    for (uint idx = s_beg; idx < s_end; idx += 4u) {
        uint n_tok = min(4u, s_end - idx);
        if (sg < n_tok) {
            uint pos = (ctx_start + idx + sg) % p.cache_cap;
            ulong off = ulong(pos) * kv_stride + kh_off;
            tg_k[sg][lane] = bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(k_ctx_cache + off));
            tg_v[sg][lane] = bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(v_ctx_cache + off));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid0) {
            if (n_tok == 4u) {
                float sc0 = simd_sum(dot(q0, tg_k[0][lane]));
                float sc1 = simd_sum(dot(q0, tg_k[1][lane]));
                float sc2 = simd_sum(dot(q0, tg_k[2][lane]));
                float sc3 = simd_sum(dot(q0, tg_k[3][lane]));
                float m_new = max(m0, max(max(sc0, sc1), max(sc2, sc3)));
                float alpha = (l0 > 0.0f) ? exp2(m0 - m_new) : 0.0f;
                float w0 = exp2(sc0 - m_new);
                float w1 = exp2(sc1 - m_new);
                float w2 = exp2(sc2 - m_new);
                float w3 = exp2(sc3 - m_new);
                l0 = l0 * alpha + ((w0 + w1) + (w2 + w3));
                m0 = m_new;
                acc0 = acc0 * alpha;
                acc0 = fma(float4(w0), tg_v[0][lane], acc0);
                acc0 = fma(float4(w1), tg_v[1][lane], acc0);
                acc0 = fma(float4(w2), tg_v[2][lane], acc0);
                acc0 = fma(float4(w3), tg_v[3][lane], acc0);
            } else {
                for (uint j = 0u; j < n_tok; ++j) {
                    float sc = simd_sum(dot(q0, tg_k[j][lane]));
                    float m_new = max(m0, sc);
                    float alpha = (l0 > 0.0f) ? exp2(m0 - m_new) : 0.0f;
                    float beta = exp2(sc - m_new);
                    l0 = l0 * alpha + beta;
                    m0 = m_new;
                    acc0 = fma(float4(beta), tg_v[j][lane], acc0 * alpha);
                }
            }
        }
        if (valid1) {
            if (n_tok == 4u) {
                float sc0 = simd_sum(dot(q1, tg_k[0][lane]));
                float sc1 = simd_sum(dot(q1, tg_k[1][lane]));
                float sc2 = simd_sum(dot(q1, tg_k[2][lane]));
                float sc3 = simd_sum(dot(q1, tg_k[3][lane]));
                float m_new = max(m1, max(max(sc0, sc1), max(sc2, sc3)));
                float alpha = (l1 > 0.0f) ? exp2(m1 - m_new) : 0.0f;
                float w0 = exp2(sc0 - m_new);
                float w1 = exp2(sc1 - m_new);
                float w2 = exp2(sc2 - m_new);
                float w3 = exp2(sc3 - m_new);
                l1 = l1 * alpha + ((w0 + w1) + (w2 + w3));
                m1 = m_new;
                acc1 = acc1 * alpha;
                acc1 = fma(float4(w0), tg_v[0][lane], acc1);
                acc1 = fma(float4(w1), tg_v[1][lane], acc1);
                acc1 = fma(float4(w2), tg_v[2][lane], acc1);
                acc1 = fma(float4(w3), tg_v[3][lane], acc1);
            } else {
                for (uint j = 0u; j < n_tok; ++j) {
                    float sc = simd_sum(dot(q1, tg_k[j][lane]));
                    float m_new = max(m1, sc);
                    float alpha = (l1 > 0.0f) ? exp2(m1 - m_new) : 0.0f;
                    float beta = exp2(sc - m_new);
                    l1 = l1 * alpha + beta;
                    m1 = m_new;
                    acc1 = fma(float4(beta), tg_v[j][lane], acc1 * alpha);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (split == 0u) {
        for (uint b0 = 0u; b0 < p.block_size; b0 += 4u) {
            uint n_tok = min(4u, p.block_size - b0);
            if (sg < n_tok) {
                ulong off = ulong(b0 + sg) * kv_stride + kh_off;
                tg_k[sg][lane] = *reinterpret_cast<device const float4*>(k_blk + off);
                tg_v[sg][lane] = *reinterpret_cast<device const float4*>(v_blk + off);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid0) {
                for (uint j = 0u; j < n_tok; ++j) {
                    float sc = simd_sum(dot(q0, tg_k[j][lane]));
                    float m_new = max(m0, sc);
                    float alpha = (l0 > 0.0f) ? exp2(m0 - m_new) : 0.0f;
                    float beta = exp2(sc - m_new);
                    l0 = l0 * alpha + beta;
                    m0 = m_new;
                    acc0 = fma(float4(beta), tg_v[j][lane], acc0 * alpha);
                }
            }
            if (valid1) {
                for (uint j = 0u; j < n_tok; ++j) {
                    float sc = simd_sum(dot(q1, tg_k[j][lane]));
                    float m_new = max(m1, sc);
                    float alpha = (l1 > 0.0f) ? exp2(m1 - m_new) : 0.0f;
                    float beta = exp2(sc - m_new);
                    l1 = l1 * alpha + beta;
                    m1 = m_new;
                    acc1 = fma(float4(beta), tg_v[j][lane], acc1 * alpha);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (p.num_splits == 1u) {
        if (valid0) {
            *reinterpret_cast<device float4*>(out + q_base0) = (l0 > 0.0f) ? (acc0 * (1.0f / l0)) : float4(0.0f);
        }
        if (valid1) {
            *reinterpret_cast<device float4*>(out + q_base1) = (l1 > 0.0f) ? (acc1 * (1.0f / l1)) : float4(0.0f);
        }
    } else {
        if (valid0) {
            ulong slot_idx = (ulong(q_idx0) * p.num_heads + h) * ulong(p.num_splits) + split;
            if (lane == 0u) {
                partial_ml[slot_idx * 2ul + 0ul] = m0;
                partial_ml[slot_idx * 2ul + 1ul] = l0;
            }
            *reinterpret_cast<device float4*>(partial_acc + slot_idx * 128ul + ulong(lane) * 4ul) = acc0;
        }
        if (valid1) {
            ulong slot_idx = (ulong(q_idx1) * p.num_heads + h) * ulong(p.num_splits) + split;
            if (lane == 0u) {
                partial_ml[slot_idx * 2ul + 0ul] = m1;
                partial_ml[slot_idx * 2ul + 1ul] = l1;
            }
            *reinterpret_cast<device float4*>(partial_acc + slot_idx * 128ul + ulong(lane) * 4ul) = acc1;
        }
    }
}

inline void dflash2_stoch_sample_step_u(
    uint s,
    uint tk,
    float u_draw,
    device const uint* cand_ids,
    threadgroup const float* tg_scores,
    constant DFlash2StochSelectorParams& p,
    device uint* out_dist_ids,
    device float* out_dist_probs,
    device uint* draft_toks,
    threadgroup uint& tg_prev_tok
) {
    uint ids[16];
    float sc[16];
    uint valid_n = 0u;
    for (uint c = 0u; c < tk; ++c) {
        uint tok = cand_ids[ulong(s) * tk + c];
        float v = tg_scores[c];
        if (tok != 0xFFFFFFFFu && isfinite(v)) {
            ids[valid_n] = tok;
            sc[valid_n] = v;
            valid_n += 1u;
        }
    }
    if (valid_n == 0u) {
        uint fallback = cand_ids[ulong(s) * tk];
        for (uint c = 0u; c < tk; ++c) {
            out_dist_ids[ulong(s) * tk + c] = (c == 0u) ? fallback : 0xFFFFFFFFu;
            out_dist_probs[ulong(s) * tk + c] = (c == 0u) ? 1.0f : 0.0f;
        }
        draft_toks[s + 1u] = fallback;
        tg_prev_tok = fallback;
        return;
    }

    for (uint i = 1u; i < valid_n; ++i) {
        uint ci = ids[i];
        float cs = sc[i];
        uint pos = i;
        while (pos > 0u && (cs > sc[pos - 1u] || (cs == sc[pos - 1u] && ci < ids[pos - 1u]))) {
            ids[pos] = ids[pos - 1u];
            sc[pos] = sc[pos - 1u];
            pos -= 1u;
        }
        ids[pos] = ci;
        sc[pos] = cs;
    }

    uint keep_n = (p.top_k_filter > 0u) ? min(p.top_k_filter, valid_n) : valid_n;
    if (keep_n == 0u) keep_n = 1u;

    float max_s = sc[0];
    float probs[16];
    for (uint c = 0u; c < keep_n; ++c) {
        probs[c] = exp(clamp((sc[c] - max_s) * p.inv_temp, -80.0f, 0.0f));
    }

    if (p.min_p > 0.0f && keep_n > 1u) {
        float thresh = p.min_p * probs[0];
        uint m_keep = 1u;
        while (m_keep < keep_n && probs[m_keep] >= thresh) {
            m_keep += 1u;
        }
        keep_n = m_keep;
    }

    if (p.top_p < 1.0f && keep_n > 1u) {
        float pre_mass = 0.0f;
        for (uint c = 0u; c < keep_n; ++c) pre_mass += probs[c];
        float tp = p.top_p * pre_mass;
        float cum = 0.0f;
        uint p_keep = 0u;
        while (p_keep < keep_n) {
            cum += probs[p_keep];
            p_keep += 1u;
            if (cum >= tp) break;
        }
        keep_n = max(1u, min(p_keep, keep_n));
    }

    float renorm = 0.0f;
    for (uint c = 0u; c < keep_n; ++c) renorm += probs[c];
    float inv_renorm = (renorm > 0.0f && isfinite(renorm)) ? (1.0f / renorm) : 0.0f;

    for (uint c = 0u; c < keep_n; ++c) {
        float pr = (inv_renorm > 0.0f) ? (probs[c] * inv_renorm) : ((c == 0u) ? 1.0f : 0.0f);
        probs[c] = pr;
        out_dist_ids[ulong(s) * tk + c] = ids[c];
        out_dist_probs[ulong(s) * tk + c] = pr;
    }
    for (uint c = keep_n; c < tk; ++c) {
        out_dist_ids[ulong(s) * tk + c] = (c < valid_n) ? ids[c] : 0xFFFFFFFFu;
        out_dist_probs[ulong(s) * tk + c] = 0.0f;
    }

    float cum = 0.0f;
    uint picked = keep_n - 1u;
    for (uint c = 0u; c < keep_n; ++c) {
        cum += probs[c];
        if (u_draw < cum) {
            picked = c;
            break;
        }
    }
    uint tok_out = ids[picked];
    draft_toks[s + 1u] = tok_out;
    tg_prev_tok = tok_out;
}

kernel void dflash2_candidate_select_stoch_dyn(
    device const float* h_proj [[buffer(0)]],
    device const uint* cand_ids [[buffer(1)]],
    device const float* cand_vals [[buffer(2)]],
    device const ushort* pred_cb [[buffer(3)]],
    device const ushort* succ_cb [[buffer(4)]],
    device uint* draft_toks [[buffer(5)]],
    device uint* out_dist_ids [[buffer(6)]],
    device float* out_dist_probs [[buffer(7)]],
    constant DFlash2StochSelectorParams& p [[buffer(8)]],
    device const DFlash2StepMeta* meta [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint tk = min(p.top_k, 16u);
    uint n = min(meta->n_draft, 15u);
    if (n == 0u || tk == 0u) return;

    threadgroup float tg_p[512];
    threadgroup float tg_scores[16];
    threadgroup uint tg_prev_tok;

    if (tid == 0u) tg_prev_tok = draft_toks[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < n; ++s) {
        uint prev_tok = tg_prev_tok;
        device const ushort* pcb = pred_cb + ulong(prev_tok) * p.rank;
        device const float* hp = h_proj + ulong(s) * p.rank;
        for (uint r = tid; r < p.rank; r += 256u) {
            tg_p[r] = bf16_to_f32(pcb[r]) * hp[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 2u; ++pass) {
            uint c = pass * 8u + sg;
            if (c < tk) {
                uint tok = cand_ids[ulong(s) * tk + c];
                float base_u = cand_vals[ulong(s) * tk + c];
                float score = -FLT_MAX;
                if (tok != 0xFFFFFFFFu) {
                    device const ushort* scb = succ_cb + ulong(tok) * p.rank;
                    float dot_acc = 0.0f;
                    for (uint r = lane; r < p.rank; r += 32u) {
                        dot_acc = fma(tg_p[r], bf16_to_f32(scb[r]), dot_acc);
                    }
                    float corr = simd_sum(dot_acc);
                    if (lane == 0u) {
                        score = (p.softcap_before != 0u)
                            ? (apply_softcap(base_u, p.softcap) + corr)
                            : apply_softcap(base_u + corr, p.softcap);
                    }
                }
                if (lane == 0u) tg_scores[c] = score;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            dflash2_stoch_sample_step_u(s, tk, meta->rand_u[s], cand_ids, tg_scores, p, out_dist_ids, out_dist_probs, draft_toks, tg_prev_tok);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void dflash2_candidate_select_stoch_i8_dyn(
    device const float* h_proj [[buffer(0)]],
    device const uint* cand_ids [[buffer(1)]],
    device const float* cand_vals [[buffer(2)]],
    device const int8_t* pred_cb [[buffer(3)]],
    device const float* pred_scales [[buffer(4)]],
    device const int8_t* succ_cb [[buffer(5)]],
    device const float* succ_scales [[buffer(6)]],
    device uint* draft_toks [[buffer(7)]],
    device uint* out_dist_ids [[buffer(8)]],
    device float* out_dist_probs [[buffer(9)]],
    constant DFlash2StochSelectorParams& p [[buffer(10)]],
    device const DFlash2StepMeta* meta [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint tk = min(p.top_k, 16u);
    uint n = min(meta->n_draft, 15u);
    if (n == 0u || tk == 0u) return;

    threadgroup float tg_p[512];
    threadgroup float tg_scores[16];
    threadgroup uint tg_prev_tok;

    if (tid == 0u) tg_prev_tok = draft_toks[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < n; ++s) {
        uint prev_tok = tg_prev_tok;
        device const int8_t* pcb = pred_cb + ulong(prev_tok) * p.rank;
        float psc = pred_scales[prev_tok];
        device const float* hp = h_proj + ulong(s) * p.rank;
        for (uint r = tid; r < p.rank; r += 256u) {
            tg_p[r] = (float(pcb[r]) * psc) * hp[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 2u; ++pass) {
            uint c = pass * 8u + sg;
            if (c < tk) {
                uint tok = cand_ids[ulong(s) * tk + c];
                float base_u = cand_vals[ulong(s) * tk + c];
                float score = -FLT_MAX;
                if (tok != 0xFFFFFFFFu) {
                    device const int8_t* scb = succ_cb + ulong(tok) * p.rank;
                    float ssc = succ_scales[tok];
                    float dot_acc = 0.0f;
                    for (uint r = lane; r < p.rank; r += 32u) {
                        dot_acc = fma(tg_p[r], float(scb[r]), dot_acc);
                    }
                    float corr = simd_sum(dot_acc) * ssc;
                    if (lane == 0u) {
                        score = (p.softcap_before != 0u)
                            ? (apply_softcap(base_u, p.softcap) + corr)
                            : apply_softcap(base_u + corr, p.softcap);
                    }
                }
                if (lane == 0u) tg_scores[c] = score;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            dflash2_stoch_sample_step_u(s, tk, meta->rand_u[s], cand_ids, tg_scores, p, out_dist_ids, out_dist_probs, draft_toks, tg_prev_tok);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void dflash2_unembed_topk_stage2_k64_dyn(
    device const float* partial_vals          [[buffer(0)]],
    device const uint* partial_ids            [[buffer(1)]],
    device uint* out_ids                      [[buffer(2)]],
    constant DFlash2TopKStage2K64Params& p    [[buffer(3)]],
    device const DFlash2StepMeta* meta        [[buffer(4)]],
    uint3 tg_id                               [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]]
) {
    const uint row = tg_id.x;
    if (row >= p.m || row >= meta->n_draft) return;

    const uint ok = min(p.out_k, 64u);
    const ulong row_off = ulong(row) * ulong(p.total_partials);

    float top_v[8];
    uint top_id[8];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        top_v[k] = -FLT_MAX;
        top_id[k] = 0xFFFFFFFFu;
    }
    float min_v = -FLT_MAX;
    uint min_slot = 0u;

    for (uint idx = tid; idx < p.total_partials; idx += 256u) {
        const float v = partial_vals[row_off + idx];
        if (v > min_v) {
            const uint id = partial_ids[row_off + idx];
            top_v[min_slot] = v;
            top_id[min_slot] = id;
            min_v = top_v[0];
            min_slot = 0u;
            #pragma clang loop unroll(full)
            for (uint k = 1u; k < 8u; ++k) {
                if (top_v[k] < min_v) {
                    min_v = top_v[k];
                    min_slot = k;
                }
            }
        }
    }

    threadgroup float tg_v[8];
    threadgroup uint tg_id_arr[8];
    threadgroup uint tg_best_id;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    for (uint rank = 0u; rank < ok; ++rank) {
        float lv = -FLT_MAX;
        uint lid = 0xFFFFFFFFu;
        uint lslot = 0u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            if (top_v[k] > lv || (top_v[k] == lv && top_id[k] < lid)) {
                lv = top_v[k];
                lid = top_id[k];
                lslot = k;
            }
        }
        const float sg_v = simd_max(lv);
        const uint sg_id = simd_min((lv == sg_v) ? lid : 0xFFFFFFFFu);
        if (lane == 0u) {
            tg_v[sg] = sg_v;
            tg_id_arr[sg] = sg_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float bv = tg_v[0];
            uint bid = tg_id_arr[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (tg_v[s] > bv || (tg_v[s] == bv && tg_id_arr[s] < bid)) {
                    bv = tg_v[s];
                    bid = tg_id_arr[s];
                }
            }
            tg_best_id = bid;
            out_ids[ulong(row) * ulong(ok) + rank] = bid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == tg_best_id && lid != 0xFFFFFFFFu) {
            top_v[lslot] = -FLT_MAX;
            top_id[lslot] = 0xFFFFFFFFu;
        }
    }
}

kernel void dflash2_i8_rescore_topk_fused_f32_dyn(
    device const float* x                    [[buffer(0)]],
    device const int8_t* w_i8                [[buffer(1)]],
    device const float* w_scales             [[buffer(2)]],
    device const uint* cand_ids              [[buffer(3)]],
    device uint* out_ids                     [[buffer(4)]],
    device float* out_vals                   [[buffer(5)]],
    constant DFlash2I8RescoreTopKParams& p   [[buffer(6)]],
    device const DFlash2StepMeta* meta       [[buffer(7)]],
    uint row                                 [[threadgroup_position_in_grid]],
    uint simd_lane                           [[thread_index_in_simdgroup]],
    uint simd_id                             [[simdgroup_index_in_threadgroup]],
    uint simd_groups                         [[simdgroups_per_threadgroup]]
) {
    if (row >= p.rows || row >= meta->n_draft || p.cand_k == 0u || p.cand_k > 64u || p.out_k == 0u) return;

    threadgroup uint sh_ids[64];
    threadgroup float sh_scores[64];

    const ulong cand_base = ulong(row) * ulong(p.cand_k);
    device const float4* x4 = reinterpret_cast<device const float4*>(x + ulong(row) * ulong(p.k_dim));
    const bool vec16_ok = ((p.k_dim & 15u) == 0u) && ((ulong(w_i8) & 15ul) == 0ul);
    const uint k16 = p.k_dim >> 4;
    const uint k4 = p.k_dim >> 2;

    for (uint c = simd_id; c < p.cand_k; c += simd_groups) {
        const uint tok = cand_ids[cand_base + c];
        if (tok >= p.vocab_size) {
            if (simd_lane == 0u) {
                sh_ids[c] = 0xFFFFFFFFu;
                sh_scores[c] = -FLT_MAX;
            }
            continue;
        }

        float4 acc = float4(0.0f);
        if (vec16_ok) {
            device const uint4* w16 = reinterpret_cast<device const uint4*>(w_i8 + ulong(tok) * ulong(p.k_dim));
            for (uint i = simd_lane; i < k16; i += 32u) {
                const uint4 wv = w16[i];
                const uint xi = i << 2;
                acc = fma(float4(as_type<char4>(wv.x)), x4[xi + 0u], acc);
                acc = fma(float4(as_type<char4>(wv.y)), x4[xi + 1u], acc);
                acc = fma(float4(as_type<char4>(wv.z)), x4[xi + 2u], acc);
                acc = fma(float4(as_type<char4>(wv.w)), x4[xi + 3u], acc);
            }
        } else {
            device const char4* w4 = reinterpret_cast<device const char4*>(w_i8 + ulong(tok) * ulong(p.k_dim));
            for (uint i = simd_lane; i < k4; i += 32u) {
                acc = fma(float4(w4[i]), x4[i], acc);
            }
        }
        const float total = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
        if (simd_lane == 0u) {
            const float sc = total * w_scales[tok];
            sh_ids[c] = tok;
            sh_scores[c] = is_nonfinite_bits(sc) ? -FLT_MAX : sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const ulong out_base = ulong(row) * ulong(p.out_k);
        bool act0 = (simd_lane < p.cand_k);
        bool act1 = ((simd_lane + 32u) < p.cand_k);
        const uint id0 = act0 ? sh_ids[simd_lane] : 0xFFFFFFFFu;
        const float v0 = act0 ? sh_scores[simd_lane] : -FLT_MAX;
        const uint id1 = act1 ? sh_ids[simd_lane + 32u] : 0xFFFFFFFFu;
        const float v1 = act1 ? sh_scores[simd_lane + 32u] : -FLT_MAX;

        for (uint k = 0u; k < p.out_k; ++k) {
            const float c0 = act0 ? v0 : -FLT_MAX;
            const float c1 = act1 ? v1 : -FLT_MAX;
            const bool pick0 = (c0 > c1) || (c0 == c1 && id0 <= id1);
            const float my_val = pick0 ? c0 : c1;
            const uint my_id = pick0 ? id0 : id1;
            const bool my_act = pick0 ? act0 : act1;

            const float best_val = simd_max(my_act ? my_val : -FLT_MAX);
            const uint tie_id = (my_act && my_val == best_val) ? my_id : 0xFFFFFFFFu;
            const uint best_id = simd_min(tie_id);
            if (simd_lane == 0u) {
                out_ids[out_base + k] = best_id;
                out_vals[out_base + k] = best_val;
            }
            if (act0 && id0 == best_id) act0 = false;
            else if (act1 && id1 == best_id) act1 = false;
        }
    }
}

kernel void dflash2_candidate_select_i8_dyn(
    device const float* h_proj [[buffer(0)]],
    device const uint* cand_ids [[buffer(1)]],
    device const float* cand_vals [[buffer(2)]],
    device const int8_t* pred_cb [[buffer(3)]],
    device const float* pred_scales [[buffer(4)]],
    device const int8_t* succ_cb [[buffer(5)]],
    device const float* succ_scales [[buffer(6)]],
    device uint* draft_toks [[buffer(7)]],
    constant DFlash2SelectorParams& p [[buffer(8)]],
    device const DFlash2StepMeta* meta [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint tk = min(p.top_k, 16u);
    uint n = min(meta->n_draft, 15u);
    if (n == 0u || tk == 0u) return;

    threadgroup float tg_p[512];
    threadgroup float tg_scores[16];
    threadgroup uint tg_prev_tok;

    if (p.use_viterbi == 0u) {
        if (tid == 0u) tg_prev_tok = draft_toks[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = 0u; s < n; ++s) {
            uint prev_tok = tg_prev_tok;
            device const int8_t* pcb = pred_cb + ulong(prev_tok) * p.rank;
            float psc = pred_scales[prev_tok];
            device const float* hp = h_proj + ulong(s) * p.rank;
            for (uint r = tid; r < p.rank; r += 256u) {
                tg_p[r] = (float(pcb[r]) * psc) * hp[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0u; pass < 2u; ++pass) {
                uint c = pass * 8u + sg;
                if (c < tk) {
                    uint tok = cand_ids[ulong(s) * tk + c];
                    float base_u = cand_vals[ulong(s) * tk + c];
                    float score = -FLT_MAX;
                    if (tok != 0xFFFFFFFFu) {
                        device const int8_t* scb = succ_cb + ulong(tok) * p.rank;
                        float ssc = succ_scales[tok];
                        float dot_acc = 0.0f;
                        for (uint r = lane; r < p.rank; r += 32u) {
                            dot_acc = fma(tg_p[r], float(scb[r]), dot_acc);
                        }
                        float corr = simd_sum(dot_acc) * ssc;
                        if (lane == 0u) {
                            score = (p.softcap_before != 0u)
                                ? (apply_softcap(base_u, p.softcap) + corr)
                                : apply_softcap(base_u + corr, p.softcap);
                        }
                    }
                    if (lane == 0u) tg_scores[c] = score;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                float best_s = -FLT_MAX;
                uint best_tok = cand_ids[ulong(s) * tk];
                for (uint c = 0u; c < tk; ++c) {
                    if (tg_scores[c] > best_s) {
                        best_s = tg_scores[c];
                        best_tok = cand_ids[ulong(s) * tk + c];
                    }
                }
                draft_toks[s + 1u] = best_tok;
                tg_prev_tok = best_tok;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    threadgroup float dp_prev[16];
    threadgroup float dp_curr[16];
    threadgroup uchar backptr[16 * 16];

    {
        uint anchor = draft_toks[0];
        device const int8_t* pcb = pred_cb + ulong(anchor) * p.rank;
        float psc = pred_scales[anchor];
        for (uint r = tid; r < p.rank; r += 256u) {
            tg_p[r] = (float(pcb[r]) * psc) * h_proj[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 2u; ++pass) {
            uint c = pass * 8u + sg;
            if (c < tk) {
                uint tok = cand_ids[c];
                float base_u = cand_vals[c];
                float score = -FLT_MAX;
                if (tok != 0xFFFFFFFFu) {
                    device const int8_t* scb = succ_cb + ulong(tok) * p.rank;
                    float ssc = succ_scales[tok];
                    float dot_acc = 0.0f;
                    for (uint r = lane; r < p.rank; r += 32u) {
                        dot_acc = fma(tg_p[r], float(scb[r]), dot_acc);
                    }
                    float corr = simd_sum(dot_acc) * ssc;
                    if (lane == 0u) {
                        score = (p.softcap_before != 0u)
                            ? (apply_softcap(base_u, p.softcap) + corr)
                            : apply_softcap(base_u + corr, p.softcap);
                    }
                }
                if (lane == 0u) tg_scores[c] = score;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float m_val = -FLT_MAX;
            for (uint c = 0u; c < tk; ++c) m_val = max(m_val, tg_scores[c]);
            float lse = 0.0f;
            for (uint c = 0u; c < tk; ++c) lse += exp(tg_scores[c] - m_val);
            float log_z = m_val + log(max(lse, 1e-30f));
            for (uint c = 0u; c < tk; ++c) dp_prev[c] = tg_scores[c] - log_z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint s = 1u; s < n; ++s) {
        if (tid < tk) dp_curr[tid] = -FLT_MAX;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* hp = h_proj + ulong(s) * p.rank;
        for (uint a = 0u; a < tk; ++a) {
            uint prev_tok = cand_ids[ulong(s - 1u) * tk + a];
            if (prev_tok == 0xFFFFFFFFu) continue;
            device const int8_t* pcb = pred_cb + ulong(prev_tok) * p.rank;
            float psc = pred_scales[prev_tok];
            for (uint r = tid; r < p.rank; r += 256u) {
                tg_p[r] = (float(pcb[r]) * psc) * hp[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0u; pass < 2u; ++pass) {
                uint c = pass * 8u + sg;
                if (c < tk) {
                    uint tok = cand_ids[ulong(s) * tk + c];
                    float base_u = cand_vals[ulong(s) * tk + c];
                    float score = -FLT_MAX;
                    if (tok != 0xFFFFFFFFu) {
                        device const int8_t* scb = succ_cb + ulong(tok) * p.rank;
                        float ssc = succ_scales[tok];
                        float dot_acc = 0.0f;
                        for (uint r = lane; r < p.rank; r += 32u) {
                            dot_acc = fma(tg_p[r], float(scb[r]), dot_acc);
                        }
                        float corr = simd_sum(dot_acc) * ssc;
                        if (lane == 0u) {
                            score = (p.softcap_before != 0u)
                                ? (apply_softcap(base_u, p.softcap) + corr)
                                : apply_softcap(base_u + corr, p.softcap);
                        }
                    }
                    if (lane == 0u) tg_scores[c] = score;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                float m_val = -FLT_MAX;
                for (uint c = 0u; c < tk; ++c) m_val = max(m_val, tg_scores[c]);
                float lse = 0.0f;
                for (uint c = 0u; c < tk; ++c) lse += exp(tg_scores[c] - m_val);
                float log_z = m_val + log(max(lse, 1e-30f));
                float prev_dp = dp_prev[a];
                for (uint c = 0u; c < tk; ++c) {
                    float cand_dp = prev_dp + (tg_scores[c] - log_z);
                    if (cand_dp > dp_curr[c]) {
                        dp_curr[c] = cand_dp;
                        backptr[s * 16u + c] = uchar(a);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid < tk) dp_prev[tid] = dp_curr[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float best_dp = -FLT_MAX;
        uint best_c = 0u;
        for (uint c = 0u; c < tk; ++c) {
            if (dp_prev[c] > best_dp) {
                best_dp = dp_prev[c];
                best_c = c;
            }
        }
        uint cur = best_c;
        for (int s = int(n) - 1; s >= 0; --s) {
            draft_toks[s + 1] = cand_ids[ulong(s) * tk + cur];
            if (s > 0) cur = uint(backptr[s * 16 + cur]);
        }
    }
}

// ============================================================================
// 15. Multi-Slot Batched DFlash2 Kernels (B = 2..6 concurrent streams, 1x weights!)
// ============================================================================

struct DFlash2BatchSlotMeta {
    uint slot_id;
    uint ctx_len;
    uint anchor_tok;
    uint draft_row_off;
    uint n_draft;
    uint top_k_filter;
    float top_p;
    float min_p;
};

struct DFlash2BatchInitParams {
    uint num_slots;
    uint block_size;
    uint hidden;
    uint mask_token_id;
    uint norm_mode;
    float eps;
};

// Grid: (num_slots * block_size, 1, 1), TG: (256, 1, 1)
kernel void dflash2_init_block_batched(
    device const ushort* embed_table [[buffer(0)]],
    device const ushort* embed_norm_w [[buffer(1)]],
    device float* out [[buffer(2)]],
    device const DFlash2BatchSlotMeta* slot_meta [[buffer(3)]],
    constant DFlash2BatchInitParams& p [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tg_id.x;
    uint total_rows = p.num_slots * p.block_size;
    if (row >= total_rows) return;

    uint slot_b = row / p.block_size;
    uint t_local = row - slot_b * p.block_size;
    uint tok = (t_local == 0u) ? slot_meta[slot_b].anchor_tok : p.mask_token_id;
    bool do_norm = (p.norm_mode == 2u) || (p.norm_mode == 1u && t_local == 0u);
    device const ushort* src = embed_table + ulong(tok) * p.hidden;
    device float* dst = out + ulong(row) * p.hidden;

    if (!do_norm) {
        for (uint d = tid; d < p.hidden; d += 256u) dst[d] = bf16_to_f32(src[d]);
        return;
    }

    threadgroup float tg_sum[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    if ((p.hidden & 3u) == 0u && p.hidden <= 4096u) {
        uint d4 = p.hidden >> 2;
        float4 r0 = (tid < d4) ? bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(src + ulong(tid) * 4ul)) : float4(0.0f);
        float4 r1 = (tid + 256u < d4) ? bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(src + ulong(tid + 256u) * 4ul)) : float4(0.0f);
        float4 r2 = (tid + 512u < d4) ? bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(src + ulong(tid + 512u) * 4ul)) : float4(0.0f);
        float4 r3 = (tid + 768u < d4) ? bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(src + ulong(tid + 768u) * 4ul)) : float4(0.0f);
        float ss = (dot(r0, r0) + dot(r1, r1)) + (dot(r2, r2) + dot(r3, r3));
        float sg_ss = simd_sum(ss);
        if (lane == 0u) tg_sum[sg] = sg_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = ((tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3])) +
                    ((tg_sum[4] + tg_sum[5]) + (tg_sum[6] + tg_sum[7]));
        float inv = rsqrt(tot * (1.0f / float(p.hidden)) + p.eps);
        if (tid < d4) *reinterpret_cast<device float4*>(dst + ulong(tid) * 4ul) = r0 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid) * 4ul)));
        if (tid + 256u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 256u) * 4ul) = r1 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 256u) * 4ul)));
        if (tid + 512u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 512u) * 4ul) = r2 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 512u) * 4ul)));
        if (tid + 768u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 768u) * 4ul) = r3 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 768u) * 4ul)));
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < p.hidden; d += 256u) {
        float v = bf16_to_f32(src[d]);
        dst[d] = v;
        ss = fma(v, v, ss);
    }
    float sg_ss = simd_sum(ss);
    if (lane == 0u) tg_sum[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = ((tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3])) +
                    ((tg_sum[4] + tg_sum[5]) + (tg_sum[6] + tg_sum[7]));
        tg_sum[0] = rsqrt(tot / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_sum[0];
    for (uint d = tid; d < p.hidden; d += 256u) {
        dst[d] = dst[d] * inv * bf16_to_f32(embed_norm_w[d]);
    }
}

// Grid: (num_slots * block_size, 1, 1), TG: (256, 1, 1)
kernel void dflash2_init_block_batched_a8g64(
    device const uchar* embed_w [[buffer(0)]],
    device const ushort* embed_norm_w [[buffer(1)]],
    device float* out [[buffer(2)]],
    device const DFlash2BatchSlotMeta* slot_meta [[buffer(3)]],
    constant DFlash2BatchInitParams& p [[buffer(4)]],
    device const ushort* embed_scales [[buffer(5)]],
    device const ushort* embed_biases [[buffer(6)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tg_id.x;
    uint total_rows = p.num_slots * p.block_size;
    if (row >= total_rows) return;

    uint slot_b = row / p.block_size;
    uint t_local = row - slot_b * p.block_size;
    uint tok = (t_local == 0u) ? slot_meta[slot_b].anchor_tok : p.mask_token_id;
    bool do_norm = (p.norm_mode == 2u) || (p.norm_mode == 1u && t_local == 0u);
    uint groups = p.hidden >> 6;
    device const uchar* e_row = embed_w + ulong(tok) * p.hidden;
    device const ushort* s_row = embed_scales + ulong(tok) * groups;
    device const ushort* b_row = embed_biases + ulong(tok) * groups;
    device float* dst = out + ulong(row) * p.hidden;

    if (!do_norm) {
        for (uint d = tid; d < p.hidden; d += 256u) {
            uint g = d >> 6;
            dst[d] = fma(float(e_row[d]), bf16_to_f32(s_row[g]), bf16_to_f32(b_row[g]));
        }
        return;
    }

    threadgroup float tg_sum[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    if ((p.hidden & 63u) == 0u && p.hidden <= 4096u) {
        uint d4 = p.hidden >> 2;
        float4 r0 = (tid < d4) ? df2_load_a8g64_f32x4(e_row, s_row, b_row, tid) : float4(0.0f);
        float4 r1 = (tid + 256u < d4) ? df2_load_a8g64_f32x4(e_row, s_row, b_row, tid + 256u) : float4(0.0f);
        float4 r2 = (tid + 512u < d4) ? df2_load_a8g64_f32x4(e_row, s_row, b_row, tid + 512u) : float4(0.0f);
        float4 r3 = (tid + 768u < d4) ? df2_load_a8g64_f32x4(e_row, s_row, b_row, tid + 768u) : float4(0.0f);
        float ss = (dot(r0, r0) + dot(r1, r1)) + (dot(r2, r2) + dot(r3, r3));
        float sg_ss = simd_sum(ss);
        if (lane == 0u) tg_sum[sg] = sg_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = ((tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3])) +
                    ((tg_sum[4] + tg_sum[5]) + (tg_sum[6] + tg_sum[7]));
        float inv = rsqrt(tot * (1.0f / float(p.hidden)) + p.eps);
        if (tid < d4) *reinterpret_cast<device float4*>(dst + ulong(tid) * 4ul) = r0 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid) * 4ul)));
        if (tid + 256u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 256u) * 4ul) = r1 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 256u) * 4ul)));
        if (tid + 512u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 512u) * 4ul) = r2 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 512u) * 4ul)));
        if (tid + 768u < d4) *reinterpret_cast<device float4*>(dst + ulong(tid + 768u) * 4ul) = r3 * (inv * bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(embed_norm_w + ulong(tid + 768u) * 4ul)));
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < p.hidden; d += 256u) {
        uint g = d >> 6;
        float v = fma(float(e_row[d]), bf16_to_f32(s_row[g]), bf16_to_f32(b_row[g]));
        dst[d] = v;
        ss = fma(v, v, ss);
    }
    float sg_ss = simd_sum(ss);
    if (lane == 0u) tg_sum[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = ((tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3])) +
                    ((tg_sum[4] + tg_sum[5]) + (tg_sum[6] + tg_sum[7]));
        tg_sum[0] = rsqrt(tot / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_sum[0];
    for (uint d = tid; d < p.hidden; d += 256u) {
        dst[d] = dst[d] * inv * bf16_to_f32(embed_norm_w[d]);
    }
}

struct DFlash2DynConvBatchedParams {
    uint m;
    uint hidden;
    uint group_size;
    uint kernel_size;
    uint side;
    uint add_residual;
    uint block_size;
    uint _pad;
};

kernel void dflash2_grouped_dyn_conv_batched(
    device const float* x [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const ushort* base_kernel [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant DFlash2DynConvBatchedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= p.hidden || t >= p.m) return;

    uint t_local = (p.block_size != 0u) ? (t % p.block_size) : t;
    uint num_groups = p.hidden / p.group_size;
    uint g = c / p.group_size;
    uint ks = p.kernel_size;

    ulong base_side_off = ulong(p.side) * ulong(ks) * p.hidden;
    ulong delta_side_off = (ulong(t) * 2ul + ulong(p.side)) * ulong(ks) * num_groups;

    float acc = 0.0f;
    for (uint tap = 0u; tap < ks; ++tap) {
        if (t_local >= tap) {
            float k_static = bf16_to_f32(base_kernel[base_side_off + ulong(tap) * p.hidden + c]);
            float k_dyn = delta[delta_side_off + ulong(tap) * num_groups + g];
            acc = fma(k_static + k_dyn, x[ulong(t - tap) * p.hidden + c], acc);
        }
    }
    if (p.add_residual != 0u) {
        acc += residual[ulong(t) * p.hidden + c];
    }
    out[ulong(t) * p.hidden + c] = acc;
}

struct DFlash2RopeBatchedParams {
    uint num_slots;
    uint block_size;
    uint num_heads;
    uint head_dim;
    float rope_theta;
    float eps;
};

// Grid: (num_heads, num_slots * block_size, 1), TG: (128, 1, 1)
kernel void dflash2_head_norm_rope_batched(
    device float* x [[buffer(0)]],
    device const ushort* norm_w [[buffer(1)]],
    device const DFlash2BatchSlotMeta* slot_meta [[buffer(2)]],
    constant DFlash2RopeBatchedParams& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tg_id.x;
    uint tok = tg_id.y;
    if (h >= p.num_heads || tok >= p.num_slots * p.block_size) return;

    uint slot_b = tok / p.block_size;
    uint t_local = tok - slot_b * p.block_size;
    float pos = float(slot_meta[slot_b].ctx_len + t_local);

    threadgroup float tg_sum[4];
    threadgroup float tmp[256];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    ulong base = (ulong(tok) * p.num_heads + h) * p.head_dim;
    float ss = 0.0f;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        float val = x[base + d];
        tmp[d] = val;
        ss = fma(val, val, ss);
    }
    float sg_ss = simd_sum(ss);
    if (lane == 0u) tg_sum[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3]);
        tg_sum[0] = rsqrt(tot * (1.0f / float(p.head_dim)) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_sum[0];

    for (uint d = tid; d < p.head_dim; d += 128u) {
        tmp[d] = tmp[d] * inv * bf16_to_f32(norm_w[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_hd = p.head_dim >> 1;
    float inv_hd = 1.0f / float(p.head_dim);
    for (uint d = tid; d < half_hd; d += 128u) {
        float inv_freq = pow(p.rope_theta, -float(2u * d) * inv_hd);
        float angle = pos * inv_freq;
        float c = cos(angle);
        float s = sin(angle);
        float a = tmp[d];
        float b = tmp[d + half_hd];
        x[base + d] = a * c - b * s;
        x[base + d + half_hd] = a * s + b * c;
    }
}

struct DFlash2SdpaBatchedParams {
    ulong kv_slot_stride_elems;
    uint num_slots;
    uint block_size;
    uint num_heads;
    uint num_kv_heads;
    uint window_size;
    uint is_sliding;
    uint cache_cap;
    uint num_splits;
};

// Grid: (num_heads, num_splits, num_slots), TG: (128, 1, 1)
kernel void dflash2_sdpa_hd128_batched(
    device const float* q [[buffer(0)]],
    device const ushort* k_ctx_cache [[buffer(1)]],
    device const ushort* v_ctx_cache [[buffer(2)]],
    device const float* k_blk [[buffer(3)]],
    device const float* v_blk [[buffer(4)]],
    device float* out [[buffer(5)]],
    device float* partial_ml [[buffer(6)]],
    device float* partial_acc [[buffer(7)]],
    device const DFlash2BatchSlotMeta* slot_meta [[buffer(8)]],
    constant DFlash2SdpaBatchedParams& p [[buffer(9)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tg_id.x;
    uint split = tg_id.y;
    uint b = tg_id.z;
    if (h >= p.num_heads || split >= p.num_splits || b >= p.num_slots) return;

    const DFlash2BatchSlotMeta sm = slot_meta[b];
    const uint ctx_len = sm.ctx_len;
    const ulong slot_kv_off = ulong(sm.slot_id) * p.kv_slot_stride_elems;
    device const ushort* k_ctx = k_ctx_cache + slot_kv_off;
    device const ushort* v_ctx = v_ctx_cache + slot_kv_off;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint kh = h / (p.num_heads / p.num_kv_heads);
    constexpr float LOG2E = 1.4426950408889634f;
    float sm_scale_l2 = rsqrt(128.0f) * LOG2E;

    uint ctx_start = 0u;
    if (p.is_sliding != 0u && ctx_len > p.window_size) {
        ctx_start = ctx_len - p.window_size;
    }
    uint ctx_count = ctx_len - ctx_start;
    uint chunk = (ctx_count + p.num_splits - 1u) / p.num_splits;
    uint s_beg = split * chunk;
    uint s_end = min(ctx_count, s_beg + chunk);

    uint row_base = b * p.block_size;
    uint q_idx0 = sg;
    uint q_idx1 = sg + 4u;
    bool valid0 = (q_idx0 < p.block_size);
    bool valid1 = (q_idx1 < p.block_size);

    ulong q_base0 = (ulong(row_base + q_idx0) * p.num_heads + h) * 128ul + ulong(lane) * 4ul;
    ulong q_base1 = (ulong(row_base + q_idx1) * p.num_heads + h) * 128ul + ulong(lane) * 4ul;
    float4 q0 = valid0 ? (*reinterpret_cast<device const float4*>(q + q_base0) * sm_scale_l2) : float4(0.0f);
    float4 q1 = valid1 ? (*reinterpret_cast<device const float4*>(q + q_base1) * sm_scale_l2) : float4(0.0f);

    float4 acc0 = float4(0.0f);
    float m0 = -FLT_MAX;
    float l0 = 0.0f;
    float4 acc1 = float4(0.0f);
    float m1 = -FLT_MAX;
    float l1 = 0.0f;

    threadgroup float4 tg_k[4][32];
    threadgroup float4 tg_v[4][32];

    ulong kv_stride = ulong(p.num_kv_heads) * 128ul;
    ulong kh_off = ulong(kh) * 128ul + ulong(lane) * 4ul;

    for (uint idx = s_beg; idx < s_end; idx += 4u) {
        uint n_tok = min(4u, s_end - idx);
        if (sg < n_tok) {
            uint pos = (ctx_start + idx + sg) % p.cache_cap;
            ulong off = ulong(pos) * kv_stride + kh_off;
            tg_k[sg][lane] = bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(k_ctx + off));
            tg_v[sg][lane] = bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(v_ctx + off));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid0) {
            if (n_tok == 4u) {
                float sc0 = simd_sum(dot(q0, tg_k[0][lane]));
                float sc1 = simd_sum(dot(q0, tg_k[1][lane]));
                float sc2 = simd_sum(dot(q0, tg_k[2][lane]));
                float sc3 = simd_sum(dot(q0, tg_k[3][lane]));
                float m_new = max(m0, max(max(sc0, sc1), max(sc2, sc3)));
                float alpha = (l0 > 0.0f) ? exp2(m0 - m_new) : 0.0f;
                float w0 = exp2(sc0 - m_new);
                float w1 = exp2(sc1 - m_new);
                float w2 = exp2(sc2 - m_new);
                float w3 = exp2(sc3 - m_new);
                l0 = l0 * alpha + ((w0 + w1) + (w2 + w3));
                m0 = m_new;
                acc0 = acc0 * alpha;
                acc0 = fma(float4(w0), tg_v[0][lane], acc0);
                acc0 = fma(float4(w1), tg_v[1][lane], acc0);
                acc0 = fma(float4(w2), tg_v[2][lane], acc0);
                acc0 = fma(float4(w3), tg_v[3][lane], acc0);
            } else {
                for (uint j = 0u; j < n_tok; ++j) {
                    float sc = simd_sum(dot(q0, tg_k[j][lane]));
                    float m_new = max(m0, sc);
                    float alpha = (l0 > 0.0f) ? exp2(m0 - m_new) : 0.0f;
                    float beta = exp2(sc - m_new);
                    l0 = l0 * alpha + beta;
                    m0 = m_new;
                    acc0 = fma(float4(beta), tg_v[j][lane], acc0 * alpha);
                }
            }
        }
        if (valid1) {
            if (n_tok == 4u) {
                float sc0 = simd_sum(dot(q1, tg_k[0][lane]));
                float sc1 = simd_sum(dot(q1, tg_k[1][lane]));
                float sc2 = simd_sum(dot(q1, tg_k[2][lane]));
                float sc3 = simd_sum(dot(q1, tg_k[3][lane]));
                float m_new = max(m1, max(max(sc0, sc1), max(sc2, sc3)));
                float alpha = (l1 > 0.0f) ? exp2(m1 - m_new) : 0.0f;
                float w0 = exp2(sc0 - m_new);
                float w1 = exp2(sc1 - m_new);
                float w2 = exp2(sc2 - m_new);
                float w3 = exp2(sc3 - m_new);
                l1 = l1 * alpha + ((w0 + w1) + (w2 + w3));
                m1 = m_new;
                acc1 = acc1 * alpha;
                acc1 = fma(float4(w0), tg_v[0][lane], acc1);
                acc1 = fma(float4(w1), tg_v[1][lane], acc1);
                acc1 = fma(float4(w2), tg_v[2][lane], acc1);
                acc1 = fma(float4(w3), tg_v[3][lane], acc1);
            } else {
                for (uint j = 0u; j < n_tok; ++j) {
                    float sc = simd_sum(dot(q1, tg_k[j][lane]));
                    float m_new = max(m1, sc);
                    float alpha = (l1 > 0.0f) ? exp2(m1 - m_new) : 0.0f;
                    float beta = exp2(sc - m_new);
                    l1 = l1 * alpha + beta;
                    m1 = m_new;
                    acc1 = fma(float4(beta), tg_v[j][lane], acc1 * alpha);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (split == 0u) {
        device const float* kb_slot = k_blk + ulong(row_base) * kv_stride;
        device const float* vb_slot = v_blk + ulong(row_base) * kv_stride;
        for (uint b0 = 0u; b0 < p.block_size; b0 += 4u) {
            uint n_tok = min(4u, p.block_size - b0);
            if (sg < n_tok) {
                ulong off = ulong(b0 + sg) * kv_stride + kh_off;
                tg_k[sg][lane] = *reinterpret_cast<device const float4*>(kb_slot + off);
                tg_v[sg][lane] = *reinterpret_cast<device const float4*>(vb_slot + off);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid0) {
                for (uint j = 0u; j < n_tok; ++j) {
                    float sc = simd_sum(dot(q0, tg_k[j][lane]));
                    float m_new = max(m0, sc);
                    float alpha = (l0 > 0.0f) ? exp2(m0 - m_new) : 0.0f;
                    float beta = exp2(sc - m_new);
                    l0 = l0 * alpha + beta;
                    m0 = m_new;
                    acc0 = fma(float4(beta), tg_v[j][lane], acc0 * alpha);
                }
            }
            if (valid1) {
                for (uint j = 0u; j < n_tok; ++j) {
                    float sc = simd_sum(dot(q1, tg_k[j][lane]));
                    float m_new = max(m1, sc);
                    float alpha = (l1 > 0.0f) ? exp2(m1 - m_new) : 0.0f;
                    float beta = exp2(sc - m_new);
                    l1 = l1 * alpha + beta;
                    m1 = m_new;
                    acc1 = fma(float4(beta), tg_v[j][lane], acc1 * alpha);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (p.num_splits == 1u) {
        if (valid0) {
            *reinterpret_cast<device float4*>(out + q_base0) = (l0 > 0.0f) ? (acc0 * (1.0f / l0)) : float4(0.0f);
        }
        if (valid1) {
            *reinterpret_cast<device float4*>(out + q_base1) = (l1 > 0.0f) ? (acc1 * (1.0f / l1)) : float4(0.0f);
        }
    } else {
        if (valid0) {
            ulong slot_idx = (ulong(row_base + q_idx0) * p.num_heads + h) * ulong(p.num_splits) + split;
            if (lane == 0u) {
                partial_ml[slot_idx * 2ul + 0ul] = m0;
                partial_ml[slot_idx * 2ul + 1ul] = l0;
            }
            *reinterpret_cast<device float4*>(partial_acc + slot_idx * 128ul + ulong(lane) * 4ul) = acc0;
        }
        if (valid1) {
            ulong slot_idx = (ulong(row_base + q_idx1) * p.num_heads + h) * ulong(p.num_splits) + split;
            if (lane == 0u) {
                partial_ml[slot_idx * 2ul + 0ul] = m1;
                partial_ml[slot_idx * 2ul + 1ul] = l1;
            }
            *reinterpret_cast<device float4*>(partial_acc + slot_idx * 128ul + ulong(lane) * 4ul) = acc1;
        }
    }
}

struct DFlash2GatherRowsParams {
    uint num_rows;
    uint hidden;
    uint _pad0;
    uint _pad1;
    uint row_map[16];
};

// Grid: ((hidden / 4 + 255) / 256, num_rows, 1), TG: (256, 1, 1)
kernel void dflash2_gather_draft_rows(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant DFlash2GatherRowsParams& p [[buffer(2)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint dst_row = tg_id.y;
    if (dst_row >= p.num_rows) return;
    uint src_row = p.row_map[dst_row];
    uint h4 = p.hidden >> 2;
    uint v4 = tg_id.x * 256u + tid;
    if (v4 >= h4) return;
    *reinterpret_cast<device float4*>(dst + ulong(dst_row) * p.hidden + ulong(v4) * 4ul) =
        *reinterpret_cast<device const float4*>(src + ulong(src_row) * p.hidden + ulong(v4) * 4ul);
}

// Fused Q2-G64 NAX 16x32 Matmul + Stage-1 Top-K for batched multi-slot DFlash2 (m = 1..16!)
// Reads 144.7 MB Q2-G64 unembed ONCE across ALL B=2..6 slots' packed draft rows!
// Grid: ((vocab_size + 31) / 32, 1, 1), TG: (128, 1, 1)
kernel void dflash2_unembed_q2g64_topk_stage1_m16(
    device const half* x               [[buffer(0)]],
    device const uchar* w              [[buffer(1)]],
    device const half2* sb             [[buffer(2)]],
    device float* partial_vals         [[buffer(3)]],
    device uint* partial_ids           [[buffer(4)]],
    constant DFlash2Q2TopKStage1Params& p [[buffer(5)]],
    uint3 tg_id                        [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = 32;
    constexpr uint TILE_ELEMS = static_cast<uint>(TILE_M * TILE_N);

    const uint block_n = tg_id.x * 32u;
    if (block_n >= p.vocab_size || p.m == 0u || p.m > 16u || p.groups == 0u) return;

    threadgroup half tg_b_all[4u * 32u * 32u];   // 8 KB
    threadgroup float tg_p_all[4u * TILE_ELEMS]; // 8 KB (16 KB total)
    threadgroup half* tg_b = tg_b_all + simd_id * (32u * 32u);
    threadgroup uint4* tg_b_u4 = reinterpret_cast<threadgroup uint4*>(tg_b);
    threadgroup float* sg_dst = tg_p_all + simd_id * TILE_ELEMS;

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, TILE_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, TILE_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
    mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

    const int K = static_cast<int>(p.k);
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(K, TILE_M));
    auto tB = tensor<threadgroup half, extents<int32_t, BLOCK_K, TILE_N>, tensor_inline>(
        tg_b, extents<int32_t, BLOCK_K, TILE_N>());

    auto sA0 = tA.template slice<BLOCK_K, TILE_M>(0, 0);
    auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB), float>();

    const bool active_sg = (simd_id < p.groups);
    if (active_sg) {
        const uint lane_row = simd_lane >> 1;
        const uint lane_half = simd_lane & 1u;
        const ulong row_w_u32 = ulong(p.groups * 4u);
        device const uint* w_u32 = reinterpret_cast<device const uint*>(w);

        const uint r0 = block_n + lane_row;
        const uint r1 = block_n + lane_row + 16u;
        const bool ok0 = (r0 < p.vocab_size), ok1 = (r1 < p.vocab_size);

        for (uint g = simd_id; g < p.groups; g += 4u) {
            const ulong w_lo_off = ulong(g * 4u + lane_half);
            const ulong w_hi_off = w_lo_off + 2u;

            const half2 sb0 = ok0 ? sb[ulong(r0) * ulong(p.groups) + g] : half2(0.0h);
            const half2 sb1 = ok1 ? sb[ulong(r1) * ulong(p.groups) + g] : half2(0.0h);

            const uint w0_lo = ok0 ? w_u32[ulong(r0) * row_w_u32 + w_lo_off] : 0u;
            const uint w1_lo = ok1 ? w_u32[ulong(r1) * row_w_u32 + w_lo_off] : 0u;
            const uint w0_hi = ok0 ? w_u32[ulong(r0) * row_w_u32 + w_hi_off] : 0u;
            const uint w1_hi = ok1 ? w_u32[ulong(r1) * row_w_u32 + w_hi_off] : 0u;

            if (ok0) dflash2_q2_store_half16_u4(w0_lo, sb0, &tg_b_u4[lane_row * 4u + lane_half * 2u]);
            else { tg_b_u4[lane_row * 4u + lane_half * 2u] = uint4(0u); tg_b_u4[lane_row * 4u + lane_half * 2u + 1u] = uint4(0u); }
            if (ok1) dflash2_q2_store_half16_u4(w1_lo, sb1, &tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u]);
            else { tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u] = uint4(0u); tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u + 1u] = uint4(0u); }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const int k_base = static_cast<int>(g) * 64;
            auto sA_lo = tA.template slice<BLOCK_K, TILE_M>(k_base, 0);
            if (g == simd_id) op_mul.run(sA_lo, tB, cT);
            else              op_mac.run(sA_lo, tB, cT);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (ok0) dflash2_q2_store_half16_u4(w0_hi, sb0, &tg_b_u4[lane_row * 4u + lane_half * 2u]);
            else { tg_b_u4[lane_row * 4u + lane_half * 2u] = uint4(0u); tg_b_u4[lane_row * 4u + lane_half * 2u + 1u] = uint4(0u); }
            if (ok1) dflash2_q2_store_half16_u4(w1_hi, sb1, &tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u]);
            else { tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u] = uint4(0u); tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u + 1u] = uint4(0u); }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            auto sA_hi = tA.template slice<BLOCK_K, TILE_M>(k_base + 32, 0);
            op_mac.run(sA_hi, tB, cT);
            if (g + 4u < p.groups) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active_sg) {
        auto tTG = tensor<threadgroup float, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
            sg_dst, extents<int32_t, TILE_N, TILE_M>());
        cT.store(tTG);
    } else {
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sk = min(p.stage1_k, 8u);
    const uint my_id = block_n + simd_lane;
    const bool id_ok = (my_id < p.vocab_size);
    for (uint row = simd_id; row < p.m; row += 4u) {
        const uint off = row * 32u + simd_lane;
        const float raw = (tg_p_all[0u * TILE_ELEMS + off] + tg_p_all[1u * TILE_ELEMS + off]) +
                          (tg_p_all[2u * TILE_ELEMS + off] + tg_p_all[3u * TILE_ELEMS + off]);
        float v = (id_ok && !is_nonfinite_bits(raw)) ? raw : -FLT_MAX;
        const ulong base_out = (ulong(row) * ulong(p.num_tgs_per_row) + ulong(tg_id.x)) * ulong(sk);
        for (uint rank = 0u; rank < sk; ++rank) {
            const float mv = simd_max(v);
            const uint best_id = simd_min((v == mv) ? my_id : 0xFFFFFFFFu);
            if (simd_lane == 0u) {
                partial_vals[base_out + rank] = mv;
                partial_ids[base_out + rank] = best_id;
            }
            if (my_id == best_id) v = -FLT_MAX;
        }
    }
}

struct DFlash2BatchSelectorParams {
    uint num_slots;
    uint block_size;
    uint top_k;
    uint rank;
    float softcap;
    uint softcap_before;
    float inv_temp;
    uint is_stochastic;
};

// Grid: (num_slots, 1, 1), TG: (256, 1, 1) — runs ALL B=2..6 slots' bilinear selectors in parallel!
kernel void dflash2_candidate_select_i8_batched(
    device const float* h_proj [[buffer(0)]],
    device const uint* cand_ids [[buffer(1)]],
    device const float* cand_vals [[buffer(2)]],
    device const int8_t* pred_cb [[buffer(3)]],
    device const float* pred_scales [[buffer(4)]],
    device const int8_t* succ_cb [[buffer(5)]],
    device const float* succ_scales [[buffer(6)]],
    device const DFlash2BatchSlotMeta* slot_meta [[buffer(7)]],
    device const float* rand_u_buf [[buffer(8)]],
    device uint* draft_toks [[buffer(9)]],
    device uint* out_dist_ids [[buffer(10)]],
    device float* out_dist_probs [[buffer(11)]],
    constant DFlash2BatchSelectorParams& p [[buffer(12)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint b = tg_id.x;
    if (b >= p.num_slots) return;
    const DFlash2BatchSlotMeta sm = slot_meta[b];
    const uint n = min(sm.n_draft, 15u);
    const uint tk = min(p.top_k, 16u);
    if (n == 0u || tk == 0u) return;

    const uint row0 = sm.draft_row_off;
    device const float* hp_base = h_proj + ulong(row0) * p.rank;
    device const uint* cid_base = cand_ids + ulong(row0) * tk;
    device const float* cval_base = cand_vals + ulong(row0) * tk;
    device uint* dt_out = draft_toks + ulong(b) * p.block_size;
    device uint* did_out = out_dist_ids + ulong(row0) * tk;
    device float* dpr_out = out_dist_probs + ulong(row0) * tk;

    uint sg = tid >> 5;
    uint lane = tid & 31u;

    threadgroup float tg_p[512];
    threadgroup float tg_scores[16];
    threadgroup uint tg_prev_tok;

    if (tid == 0u) {
        dt_out[0] = sm.anchor_tok;
        tg_prev_tok = sm.anchor_tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < n; ++s) {
        uint prev_tok = tg_prev_tok;
        device const int8_t* pcb = pred_cb + ulong(prev_tok) * p.rank;
        float psc = pred_scales[prev_tok];
        device const float* hp = hp_base + ulong(s) * p.rank;
        for (uint r = tid; r < p.rank; r += 256u) {
            tg_p[r] = (float(pcb[r]) * psc) * hp[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 2u; ++pass) {
            uint c = pass * 8u + sg;
            if (c < tk) {
                uint tok = cid_base[ulong(s) * tk + c];
                float base_u = cval_base[ulong(s) * tk + c];
                float score = -FLT_MAX;
                if (tok != 0xFFFFFFFFu) {
                    device const int8_t* scb = succ_cb + ulong(tok) * p.rank;
                    float ssc = succ_scales[tok];
                    float dot_acc = 0.0f;
                    for (uint r = lane; r < p.rank; r += 32u) {
                        dot_acc = fma(tg_p[r], float(scb[r]), dot_acc);
                    }
                    float corr = simd_sum(dot_acc) * ssc;
                    if (lane == 0u) {
                        score = (p.softcap_before != 0u)
                            ? (apply_softcap(base_u, p.softcap) + corr)
                            : apply_softcap(base_u + corr, p.softcap);
                    }
                }
                if (lane == 0u) tg_scores[c] = score;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            if (p.is_stochastic == 0u) {
                float best_s = -FLT_MAX;
                uint best_tok = cid_base[ulong(s) * tk];
                for (uint c = 0u; c < tk; ++c) {
                    if (tg_scores[c] > best_s) {
                        best_s = tg_scores[c];
                        best_tok = cid_base[ulong(s) * tk + c];
                    }
                }
                dt_out[s + 1u] = best_tok;
                tg_prev_tok = best_tok;
            } else {
                uint ids[16];
                float sc[16];
                uint valid_n = 0u;
                for (uint c = 0u; c < tk; ++c) {
                    uint tok = cid_base[ulong(s) * tk + c];
                    float v = tg_scores[c];
                    if (tok != 0xFFFFFFFFu && isfinite(v)) {
                        ids[valid_n] = tok;
                        sc[valid_n] = v;
                        valid_n += 1u;
                    }
                }
                if (valid_n == 0u) {
                    uint fallback = cid_base[ulong(s) * tk];
                    for (uint c = 0u; c < tk; ++c) {
                        did_out[ulong(s) * tk + c] = (c == 0u) ? fallback : 0xFFFFFFFFu;
                        dpr_out[ulong(s) * tk + c] = (c == 0u) ? 1.0f : 0.0f;
                    }
                    dt_out[s + 1u] = fallback;
                    tg_prev_tok = fallback;
                } else {
                    for (uint i = 1u; i < valid_n; ++i) {
                        uint ci = ids[i];
                        float cs = sc[i];
                        uint pos = i;
                        while (pos > 0u && (cs > sc[pos - 1u] || (cs == sc[pos - 1u] && ci < ids[pos - 1u]))) {
                            ids[pos] = ids[pos - 1u];
                            sc[pos] = sc[pos - 1u];
                            pos -= 1u;
                        }
                        ids[pos] = ci;
                        sc[pos] = cs;
                    }
                    uint keep_n = (sm.top_k_filter > 0u) ? min(sm.top_k_filter, valid_n) : valid_n;
                    if (keep_n == 0u) keep_n = 1u;
                    float max_s = sc[0];
                    float probs[16];
                    for (uint c = 0u; c < keep_n; ++c) {
                        probs[c] = exp(clamp((sc[c] - max_s) * p.inv_temp, -80.0f, 0.0f));
                    }
                    if (sm.min_p > 0.0f && keep_n > 1u) {
                        float thresh = sm.min_p * probs[0];
                        uint m_keep = 1u;
                        while (m_keep < keep_n && probs[m_keep] >= thresh) m_keep += 1u;
                        keep_n = m_keep;
                    }
                    if (sm.top_p < 1.0f && keep_n > 1u) {
                        float pre_mass = 0.0f;
                        for (uint c = 0u; c < keep_n; ++c) pre_mass += probs[c];
                        float tp = sm.top_p * pre_mass;
                        float cum = 0.0f;
                        uint p_keep = 0u;
                        while (p_keep < keep_n) {
                            cum += probs[p_keep];
                            p_keep += 1u;
                            if (cum >= tp) break;
                        }
                        keep_n = max(1u, min(p_keep, keep_n));
                    }
                    float renorm = 0.0f;
                    for (uint c = 0u; c < keep_n; ++c) renorm += probs[c];
                    float inv_renorm = (renorm > 0.0f && isfinite(renorm)) ? (1.0f / renorm) : 0.0f;
                    for (uint c = 0u; c < keep_n; ++c) {
                        float pr = (inv_renorm > 0.0f) ? (probs[c] * inv_renorm) : ((c == 0u) ? 1.0f : 0.0f);
                        probs[c] = pr;
                        did_out[ulong(s) * tk + c] = ids[c];
                        dpr_out[ulong(s) * tk + c] = pr;
                    }
                    for (uint c = keep_n; c < tk; ++c) {
                        did_out[ulong(s) * tk + c] = (c < valid_n) ? ids[c] : 0xFFFFFFFFu;
                        dpr_out[ulong(s) * tk + c] = 0.0f;
                    }
                    float u_draw = rand_u_buf[row0 + s];
                    float cum = 0.0f;
                    uint picked = keep_n - 1u;
                    for (uint c = 0u; c < keep_n; ++c) {
                        cum += probs[c];
                        if (u_draw < cum) {
                            picked = c;
                            break;
                        }
                    }
                    uint tok_out = ids[picked];
                    dt_out[s + 1u] = tok_out;
                    tg_prev_tok = tok_out;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void dflash2_sdpa_splitk_combine_dyn(
    device const float* partial_ml [[buffer(0)]],
    device const float* partial_acc [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant DFlash2SdpaSplitKParams& p [[buffer(3)]],
    device const DFlash2StepMeta* meta [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tg_id.x;
    uint tok = tg_id.y;
    const uint q_act = (p.q_active_m == 0u) ? min(meta->n_draft + 1u, p.block_size) : p.q_active_m;
    if (h >= p.num_heads || tok >= q_act) return;

    ulong base_slot = (ulong(tok) * p.num_heads + h) * ulong(p.num_splits);
    float m_all = -FLT_MAX;
    for (uint s = 0u; s < p.num_splits; ++s) {
        float l_s = partial_ml[(base_slot + s) * 2ul + 1ul];
        if (l_s > 0.0f) {
            m_all = max(m_all, partial_ml[(base_slot + s) * 2ul + 0ul]);
        }
    }
    float l_all = 0.0f;
    float v_all = 0.0f;
    for (uint s = 0u; s < p.num_splits; ++s) {
        float l_s = partial_ml[(base_slot + s) * 2ul + 1ul];
        if (l_s > 0.0f) {
            float w = exp2(partial_ml[(base_slot + s) * 2ul + 0ul] - m_all);
            l_all += l_s * w;
            v_all = fma(partial_acc[(base_slot + s) * 128ul + tid], w, v_all);
        }
    }
    ulong out_base = (ulong(tok) * p.num_heads + h) * 128ul;
    out[out_base + tid] = (l_all > 0.0f) ? (v_all / l_all) : 0.0f;
}

#if DFLASH2_HAS_MPP_NAX
kernel void dflash2_unembed_q2g64_topk_stage1_dyn(
    device const half* x               [[buffer(0)]],
    device const uchar* w              [[buffer(1)]],
    device const half2* sb             [[buffer(2)]],
    device float* partial_vals         [[buffer(3)]],
    device uint* partial_ids           [[buffer(4)]],
    constant DFlash2Q2TopKStage1Params& p [[buffer(5)]],
    device const DFlash2StepMeta* meta [[buffer(6)]],
    uint3 tg_id                        [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 8;
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = 32;
    constexpr uint TILE_ELEMS = static_cast<uint>(TILE_M * TILE_N);

    const uint block_n = tg_id.x * 32u;
    const uint eff_m = min(meta->n_draft, 8u);
    if (block_n >= p.vocab_size || eff_m == 0u || p.groups == 0u) return;

    threadgroup half tg_b_all[4u * 32u * 32u];
    threadgroup float tg_p_all[4u * TILE_ELEMS];
    threadgroup half* tg_b = tg_b_all + simd_id * (32u * 32u);
    threadgroup uint4* tg_b_u4 = reinterpret_cast<threadgroup uint4*>(tg_b);
    threadgroup float* sg_dst = tg_p_all + simd_id * TILE_ELEMS;

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, TILE_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, TILE_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
    mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

    const int K = static_cast<int>(p.k);
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x), dextents<int32_t, 2>(K, TILE_M));
    auto tB = tensor<threadgroup half, extents<int32_t, BLOCK_K, TILE_N>, tensor_inline>(
        tg_b, extents<int32_t, BLOCK_K, TILE_N>());

    auto sA0 = tA.template slice<BLOCK_K, TILE_M>(0, 0);
    auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB), float>();

    const bool active_sg = (simd_id < p.groups);
    if (active_sg) {
        const uint lane_row = simd_lane >> 1;
        const uint lane_half = simd_lane & 1u;
        const ulong row_w_u32 = ulong(p.groups * 4u);
        device const uint* w_u32 = reinterpret_cast<device const uint*>(w);

        const uint r0 = block_n + lane_row;
        const uint r1 = block_n + lane_row + 16u;
        const bool ok0 = (r0 < p.vocab_size), ok1 = (r1 < p.vocab_size);

        for (uint g = simd_id; g < p.groups; g += 4u) {
            const ulong w_lo_off = ulong(g * 4u + lane_half);
            const ulong w_hi_off = w_lo_off + 2u;

            const half2 sb0 = ok0 ? sb[ulong(r0) * ulong(p.groups) + g] : half2(0.0h);
            const half2 sb1 = ok1 ? sb[ulong(r1) * ulong(p.groups) + g] : half2(0.0h);

            const uint w0_lo = ok0 ? w_u32[ulong(r0) * row_w_u32 + w_lo_off] : 0u;
            const uint w1_lo = ok1 ? w_u32[ulong(r1) * row_w_u32 + w_lo_off] : 0u;
            const uint w0_hi = ok0 ? w_u32[ulong(r0) * row_w_u32 + w_hi_off] : 0u;
            const uint w1_hi = ok1 ? w_u32[ulong(r1) * row_w_u32 + w_hi_off] : 0u;

            if (ok0) dflash2_q2_store_half16_u4(w0_lo, sb0, &tg_b_u4[lane_row * 4u + lane_half * 2u]);
            else { tg_b_u4[lane_row * 4u + lane_half * 2u] = uint4(0u); tg_b_u4[lane_row * 4u + lane_half * 2u + 1u] = uint4(0u); }
            if (ok1) dflash2_q2_store_half16_u4(w1_lo, sb1, &tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u]);
            else { tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u] = uint4(0u); tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u + 1u] = uint4(0u); }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const int k_base = static_cast<int>(g) * 64;
            auto sA_lo = tA.template slice<BLOCK_K, TILE_M>(k_base, 0);
            if (g == simd_id) op_mul.run(sA_lo, tB, cT);
            else              op_mac.run(sA_lo, tB, cT);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (ok0) dflash2_q2_store_half16_u4(w0_hi, sb0, &tg_b_u4[lane_row * 4u + lane_half * 2u]);
            else { tg_b_u4[lane_row * 4u + lane_half * 2u] = uint4(0u); tg_b_u4[lane_row * 4u + lane_half * 2u + 1u] = uint4(0u); }
            if (ok1) dflash2_q2_store_half16_u4(w1_hi, sb1, &tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u]);
            else { tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u] = uint4(0u); tg_b_u4[(lane_row + 16u) * 4u + lane_half * 2u + 1u] = uint4(0u); }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            auto sA_hi = tA.template slice<BLOCK_K, TILE_M>(k_base + 32, 0);
            op_mac.run(sA_hi, tB, cT);
            if (g + 4u < p.groups) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active_sg) {
        auto tTG = tensor<threadgroup float, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
            sg_dst, extents<int32_t, TILE_N, TILE_M>());
        cT.store(tTG);
    } else {
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sk = min(p.stage1_k, 8u);
    const uint my_id = block_n + simd_lane;
    const bool id_ok = (my_id < p.vocab_size);
    for (uint row = simd_id; row < eff_m; row += 4u) {
        const uint off = row * 32u + simd_lane;
        const float raw = (tg_p_all[0u * TILE_ELEMS + off] + tg_p_all[1u * TILE_ELEMS + off]) +
                          (tg_p_all[2u * TILE_ELEMS + off] + tg_p_all[3u * TILE_ELEMS + off]);
        float v = (id_ok && !is_nonfinite_bits(raw)) ? raw : -FLT_MAX;
        const ulong base_out = (ulong(row) * ulong(p.num_tgs_per_row) + ulong(tg_id.x)) * ulong(sk);
        for (uint rank = 0u; rank < sk; ++rank) {
            const float mv = simd_max(v);
            const uint best_id = simd_min((v == mv) ? my_id : 0xFFFFFFFFu);
            if (simd_lane == 0u) {
                partial_vals[base_out + rank] = mv;
                partial_ids[base_out + rank] = best_id;
            }
            if (my_id == best_id) v = -FLT_MAX;
        }
    }
}
#endif

// Batched tap concat for B=2..6 shared-weight ingest (packs up to 16 non-contiguous tap rows -> contiguous [m, T*H])
struct DFlash2BatchConcatTapsParams {
    uint m;
    uint hidden;
    uint tap_count;
    uint tap_stride_elems;
    uint src_rows[16];
};

// Grid: ((tap_count * hidden / 4 + 255) / 256, m, 1), TG: (256, 1, 1)
kernel void dflash2_concat_taps_batched(
    device const float* taps [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant DFlash2BatchConcatTapsParams& p [[buffer(2)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint tok = tg_id.y;
    if (tok >= p.m || tok >= 16u) return;

    const uint src_tok = p.src_rows[tok];
    const uint total_h = p.tap_count * p.hidden;
    if ((p.hidden & 3u) == 0u) {
        uint total_v4 = total_h >> 2;
        uint v4 = tg_id.x * 256u + tid;
        if (v4 >= total_v4) return;
        uint h_v4 = p.hidden >> 2;
        uint t = v4 / h_v4;
        uint d_v4 = v4 - t * h_v4;
        ulong src_off = ulong(t) * ulong(p.tap_stride_elems) + ulong(src_tok) * p.hidden + ulong(d_v4) * 4ul;
        ulong dst_off = ulong(tok) * total_h + ulong(v4) * 4ul;
        *reinterpret_cast<device float4*>(out + dst_off) = *reinterpret_cast<device const float4*>(taps + src_off);
        return;
    }
    uint idx = tg_id.x * 256u + tid;
    if (idx >= total_h) return;
    uint t = idx / p.hidden;
    uint d = idx - t * p.hidden;
    out[ulong(tok) * total_h + idx] = taps[ulong(t) * ulong(p.tap_stride_elems) + ulong(src_tok) * p.hidden + d];
}

// Batched scatter per-head RMSNorm + NeoX RoPE -> per-slot BF16 KV ring cache (16 rows across B slots!)
struct DFlash2BatchIngestRopeParams {
    ulong kv_slot_stride_elems;
    uint m;
    uint num_heads;
    uint head_dim;
    uint cache_cap;
    float rope_theta;
    float eps;
    uint dst_slot[16];
    uint dst_pos[16];
};

// Grid: (num_heads, m, 1), TG: (128, 1, 1)
kernel void dflash2_head_norm_rope_ingest_batched(
    device const float* k_in [[buffer(0)]],
    device const ushort* norm_w [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device ushort* k_cache [[buffer(3)]],
    device ushort* v_cache [[buffer(4)]],
    constant DFlash2BatchIngestRopeParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tg_id.x;
    uint tok = tg_id.y;
    if (h >= p.num_heads || tok >= p.m || tok >= 16u) return;

    threadgroup float tg_sum[4];
    threadgroup float tmp[256];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    ulong base = (ulong(tok) * p.num_heads + h) * p.head_dim;
    float ss = 0.0f;
    for (uint d = tid; d < p.head_dim; d += 128u) {
        float val = k_in[base + d];
        tmp[d] = val;
        ss = fma(val, val, ss);
    }
    float sg_ss = simd_sum(ss);
    if (lane == 0u) tg_sum[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3]);
        tg_sum[0] = rsqrt(tot * (1.0f / float(p.head_dim)) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_sum[0];

    for (uint d = tid; d < p.head_dim; d += 128u) {
        tmp[d] = tmp[d] * inv * bf16_to_f32(norm_w[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_hd = p.head_dim >> 1;
    uint pos_u = p.dst_pos[tok];
    uint slot_id = p.dst_slot[tok];
    float pos = float(pos_u);
    uint ring_slot = pos_u % p.cache_cap;
    ulong cache_base = ulong(slot_id) * p.kv_slot_stride_elems + (ulong(ring_slot) * p.num_heads + h) * p.head_dim;
    float inv_hd = 1.0f / float(p.head_dim);

    for (uint d = tid; d < half_hd; d += 128u) {
        float inv_freq = pow(p.rope_theta, -float(2u * d) * inv_hd);
        float angle = pos * inv_freq;
        float c = cos(angle);
        float s = sin(angle);
        float a = tmp[d];
        float b = tmp[d + half_hd];
        float ra = a * c - b * s;
        float rb = a * s + b * c;
        k_cache[cache_base + d] = f32_to_bf16(ra);
        k_cache[cache_base + d + half_hd] = f32_to_bf16(rb);
        v_cache[cache_base + d] = f32_to_bf16(v_in[base + d]);
        v_cache[cache_base + d + half_hd] = f32_to_bf16(v_in[base + d + half_hd]);
    }
}
