#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define DFLASH2_HAS_MPP_NAX 1
#else
#define DFLASH2_HAS_MPP_NAX 0
#endif
using namespace metal;

// ---------------------------------------------------------------------------
// Parameter blocks (explicit 16/32-byte aligned ABI matching src/qwen38/dflash2.zig)
// ---------------------------------------------------------------------------

struct DFlash2DynConv2Params {
    uint seq_len;
    uint hidden_size;
    uint group_size;
    uint num_groups;
    uint stage;        // 0 = pre-sublayer, 1 = post-sublayer
    uint add_residual; // 0 = write conv output, 1 = write residual + conv output
    uint _pad0;
    uint _pad1;
};

struct DFlash2KvRingParams {
    uint count;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint ring_cap;
    uint mode; // 0 = append aux->ring, 1 = backup ring->aux, 2 = restore aux->ring
    uint _pad0;
    uint _pad1;
};

struct DFlash2NonCausalSwaParams {
    uint q_len;
    uint ctx_len;
    uint ring_cap;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
    uint num_splits;
};

struct DFlash2SwaSplitCombineParams {
    uint q_len;
    uint n_heads;
    uint head_dim;
    uint num_splits;
};

struct DFlash2TopKParams {
    uint rows;
    uint vocab_size;
    uint top_k;
    uint num_splits;
    uint tail_len;
    uint tail_vocab_base;
    uint _pad0;
    uint _pad1;
};

struct DFlash2ConcatTapsParams {
    uint count;
    uint num_taps;
    uint hidden_size;
    uint _pad;
};

struct DFlash2EmbedA8G64Params {
    uint seq_len;
    uint d;
    uint groups;
    uint _pad;
};

struct DFlash2PostConvNormParams {
    uint seq_len;
    uint hidden_size;
    uint group_size;
    uint num_groups;
    float eps;
    uint write_f16;
    uint f16_row_offset;
    uint f16_row_count;
};

struct DFlash2RmsNormDualParams {
    uint seq_len;
    uint hidden_size;
    float eps;
    uint write_f16;
};

struct DFlash2QkNormRopeParams {
    uint seq_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint pos_offset;
    float eps;
    float rope_theta;
    uint _pad;
};

struct DFlash2IngestKvAppendParams {
    uint count;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint ring_cap;
    float eps;
    float rope_theta;
    uint _pad;
};

struct DFlash2NaxM16Params {
    uint m;
    uint n;
    uint k;
    uint _pad;
};

struct DFlash2NaxQkvM16Params {
    uint m;
    uint n_q;
    uint n_kv;
    uint k;
};

// ---------------------------------------------------------------------------
// 1. Two-Tap Grouped Dynamic Causal Convolution (k=2, g=16)
//    - x:           [seq_len, hidden_size] FP32
//    - base_kernel: [2, 2, hidden_size] FP32  (layout: [stage, tap, c])
//    - delta:       [seq_len, 2, 2, num_groups] FP32 (layout: [t, stage, tap, group])
//    - residual:    [seq_len, hidden_size] FP32 (used iff add_residual != 0)
//    - out:         [seq_len, hidden_size] FP32
// ---------------------------------------------------------------------------
kernel void dflash2_dyn_conv2_f32(
    device const float* x [[buffer(0)]],
    device const float* base_kernel [[buffer(1)]],
    device const float* delta [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant DFlash2DynConv2Params& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= p.hidden_size || t >= p.seq_len) return;

    const uint g = c / p.group_size;
    const size_t base_s = (size_t)p.stage * 2u * (size_t)p.hidden_size;
    const size_t delta_s = ((size_t)t * 4u + (size_t)p.stage * 2u) * (size_t)p.num_groups + (size_t)g;

    const float w0 = base_kernel[base_s + c] + delta[delta_s];
    const float w1 = base_kernel[base_s + (size_t)p.hidden_size + c] + delta[delta_s + (size_t)p.num_groups];

    const size_t cur_idx = (size_t)t * (size_t)p.hidden_size + (size_t)c;
    float acc = w0 * x[cur_idx];
    if (t > 0u) {
        acc += w1 * x[cur_idx - (size_t)p.hidden_size];
    }
    if (p.add_residual != 0u) {
        acc += residual[cur_idx];
    }
    out[cur_idx] = acc;
}

// 1b. Pre-sublayer Dynamic Conv2 directly to FP16 (`core_f16`), eliminating `cast_f32_to_f16` + barrier.
//     When p._pad0 != 0 (hidden_size % 4 == 0 && group_size % 4 == 0), uses coalesced float4/half4 loads/stores!
kernel void dflash2_dyn_conv2_pre_f16(
    device const float* x [[buffer(0)]],
    device const float* base_kernel [[buffer(1)]],
    device const float* delta [[buffer(2)]],
    device half* out_f16 [[buffer(3)]],
    constant DFlash2DynConv2Params& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint t = gid.y;
    if (t >= p.seq_len) return;

    if (p._pad0 != 0u) {
        const uint c4 = gid.x;
        const uint h4 = p.hidden_size >> 2;
        if (c4 >= h4) return;
        const uint g = (c4 << 2) / p.group_size;
        const size_t delta_s = ((size_t)t * 4u) * (size_t)p.num_groups + (size_t)g;
        const float d0 = delta[delta_s];
        const float d1 = delta[delta_s + (size_t)p.num_groups];

        device const float4* bk4 = reinterpret_cast<device const float4*>(base_kernel);
        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        device half4* out4 = reinterpret_cast<device half4*>(out_f16);

        const float4 w0 = bk4[c4] + d0;
        const size_t cur4 = (size_t)t * (size_t)h4 + (size_t)c4;
        float4 acc = w0 * x4[cur4];
        if (t > 0u) {
            const float4 w1 = bk4[(size_t)h4 + (size_t)c4] + d1;
            acc = fma(w1, x4[cur4 - (size_t)h4], acc);
        }
        out4[cur4] = half4(acc);
        return;
    }

    const uint c = gid.x;
    if (c >= p.hidden_size) return;

    const uint g = c / p.group_size;
    const size_t delta_s = ((size_t)t * 4u) * (size_t)p.num_groups + (size_t)g;

    const float w0 = base_kernel[c] + delta[delta_s];
    const float w1 = base_kernel[(size_t)p.hidden_size + c] + delta[delta_s + (size_t)p.num_groups];

    const size_t cur_idx = (size_t)t * (size_t)p.hidden_size + (size_t)c;
    float acc = w0 * x[cur_idx];
    if (t > 0u) {
        acc += w1 * x[cur_idx - (size_t)p.hidden_size];
    }
    out_f16[cur_idx] = half(acc);
}

// 1c. Fused Post-sublayer Dynamic Conv2 + Residual Update + Next RMSNorm (dual FP32 + optional FP16).
//     Grid: (seq_len, 1, 1), TG: (256, 1, 1) = 8 SIMD-groups.
//     Fast float4 register-resident path (hidden_size <= 8192, %4==0, group_size %4==0) avoids
//     re-reading x_buf from DRAM in Pass 2 and emits coalesced float4/half4 stores!
kernel void dflash2_dyn_conv2_post_rmsnorm_dual(
    device const float* sub_out [[buffer(0)]],
    device const float* base_kernel [[buffer(1)]],
    device const float* delta [[buffer(2)]],
    device float* x_buf [[buffer(3)]],
    device const float* norm_w [[buffer(4)]],
    device float* normed_out [[buffer(5)]],
    device half* out_f16 [[buffer(6)]],
    constant DFlash2PostConvNormParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint t = tgid;
    if (t >= p.seq_len || p.hidden_size == 0u) return;

    const size_t delta_s = ((size_t)t * 4u + 2u) * (size_t)p.num_groups;
    const bool do_f16 = (p.write_f16 != 0u) && (t >= p.f16_row_offset) && ((t - p.f16_row_offset) < p.f16_row_count);
    threadgroup float red[8];

    if ((p.hidden_size & 3u) == 0u && (p.group_size & 3u) == 0u && p.hidden_size <= 8192u) {
        const uint h4 = p.hidden_size >> 2;
        const size_t base_s4 = 2u * (size_t)h4;
        const size_t row_off4 = (size_t)t * (size_t)h4;
        device const float4* sub4 = reinterpret_cast<device const float4*>(sub_out);
        device const float4* bk4 = reinterpret_cast<device const float4*>(base_kernel);
        device float4* x4 = reinterpret_cast<device float4*>(x_buf);
        device const float4* nw4 = reinterpret_cast<device const float4*>(norm_w);
        device float4* out4 = reinterpret_cast<device float4*>(normed_out);
        device half4* f16_4 = reinterpret_cast<device half4*>(out_f16);

        float4 reg_acc[8];
        float local_ss = 0.0f;
        uint cnt = 0u;
        for (uint c4 = lid; c4 < h4; c4 += 256u) {
            const uint g = (c4 << 2) / p.group_size;
            const float4 w0 = bk4[base_s4 + (size_t)c4] + delta[delta_s + (size_t)g];
            const size_t cur4 = row_off4 + (size_t)c4;
            float4 acc = w0 * sub4[cur4];
            if (t > 0u) {
                const float4 w1 = bk4[base_s4 + (size_t)h4 + (size_t)c4] + delta[delta_s + (size_t)p.num_groups + (size_t)g];
                acc = fma(w1, sub4[cur4 - (size_t)h4], acc);
            }
            acc += x4[cur4];
            x4[cur4] = acc;
            reg_acc[cnt++] = acc;
            local_ss += dot(acc, acc);
        }

        const float sg_ss = simd_sum(local_ss);
        if (simd_lane == 0u) red[simd_id] = sg_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const float v = (simd_lane < 8u) ? red[simd_lane] : 0.0f;
            const float total_ss = simd_sum(v);
            if (simd_lane == 0u) red[0] = rsqrt(total_ss / float(p.hidden_size) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = red[0];
        const size_t f16_off4 = do_f16 ? (size_t)(t - p.f16_row_offset) * (size_t)h4 : 0u;
        uint idx = 0u;
        for (uint c4 = lid; c4 < h4; c4 += 256u) {
            const float4 nv = (reg_acc[idx++] * inv_rms) * nw4[c4];
            out4[row_off4 + (size_t)c4] = nv;
            if (do_f16) {
                f16_4[f16_off4 + (size_t)c4] = half4(nv);
            }
        }
        return;
    }

    const size_t base_s = 2u * (size_t)p.hidden_size;
    const size_t row_off = (size_t)t * (size_t)p.hidden_size;

    float local_ss = 0.0f;
    for (uint c = lid; c < p.hidden_size; c += 256u) {
        const uint g = c / p.group_size;
        const float w0 = base_kernel[base_s + c] + delta[delta_s + g];
        const float w1 = base_kernel[base_s + (size_t)p.hidden_size + c] + delta[delta_s + (size_t)p.num_groups + g];

        const size_t cur_idx = row_off + (size_t)c;
        float acc = w0 * sub_out[cur_idx];
        if (t > 0u) {
            acc += w1 * sub_out[cur_idx - (size_t)p.hidden_size];
        }
        acc += x_buf[cur_idx];
        x_buf[cur_idx] = acc;
        local_ss += acc * acc;
    }

    const float sg_ss = simd_sum(local_ss);
    if (simd_lane == 0u) red[simd_id] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_ss = 0.0f;
    if (simd_id == 0u) {
        const float v = (simd_lane < 8u) ? red[simd_lane] : 0.0f;
        total_ss = simd_sum(v);
        if (simd_lane == 0u) red[0] = rsqrt(total_ss / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = red[0];
    const size_t f16_row_off = do_f16 ? (size_t)(t - p.f16_row_offset) * (size_t)p.hidden_size : 0u;

    for (uint c = lid; c < p.hidden_size; c += 256u) {
        const size_t cur_idx = row_off + (size_t)c;
        const float nv = x_buf[cur_idx] * inv_rms * norm_w[c];
        normed_out[cur_idx] = nv;
        if (do_f16) {
            out_f16[f16_row_off + (size_t)c] = half(nv);
        }
    }
}

// 1c-bis. Single-pass Layer-0 RMSNorm outputting FP32 (`normed_out`) + optional FP16 (`out_f16`).
//         Grid: (seq_len, 1, 1), TG: (256, 1, 1) = 8 SIMD-groups.
kernel void dflash2_rmsnorm_dual(
    device const float* x_buf [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device float* normed_out [[buffer(2)]],
    device half* out_f16 [[buffer(3)]],
    constant DFlash2RmsNormDualParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint t = tgid;
    if (t >= p.seq_len || p.hidden_size == 0u) return;

    const bool do_f16 = (p.write_f16 != 0u);
    threadgroup float red[8];

    if ((p.hidden_size & 3u) == 0u && p.hidden_size <= 8192u) {
        const uint h4 = p.hidden_size >> 2;
        const size_t row_off4 = (size_t)t * (size_t)h4;
        device const float4* x4 = reinterpret_cast<device const float4*>(x_buf);
        device const float4* nw4 = reinterpret_cast<device const float4*>(norm_w);
        device float4* out4 = reinterpret_cast<device float4*>(normed_out);
        device half4* f16_4 = reinterpret_cast<device half4*>(out_f16);

        float4 reg_x[8];
        float local_ss = 0.0f;
        uint cnt = 0u;
        for (uint c4 = lid; c4 < h4; c4 += 256u) {
            const float4 v = x4[row_off4 + (size_t)c4];
            reg_x[cnt++] = v;
            local_ss += dot(v, v);
        }
        const float sg_ss = simd_sum(local_ss);
        if (simd_lane == 0u) red[simd_id] = sg_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float v = (simd_lane < 8u) ? red[simd_lane] : 0.0f;
            const float total_ss = simd_sum(v);
            if (simd_lane == 0u) red[0] = rsqrt(total_ss / float(p.hidden_size) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = red[0];
        uint idx = 0u;
        for (uint c4 = lid; c4 < h4; c4 += 256u) {
            const float4 nv = (reg_x[idx++] * inv_rms) * nw4[c4];
            out4[row_off4 + (size_t)c4] = nv;
            if (do_f16) f16_4[row_off4 + (size_t)c4] = half4(nv);
        }
        return;
    }

    const size_t row_off = (size_t)t * (size_t)p.hidden_size;
    float local_ss = 0.0f;
    for (uint c = lid; c < p.hidden_size; c += 256u) {
        const float v = x_buf[row_off + (size_t)c];
        local_ss += v * v;
    }

    const float sg_ss = simd_sum(local_ss);
    if (simd_lane == 0u) red[simd_id] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float v = (simd_lane < 8u) ? red[simd_lane] : 0.0f;
        const float total_ss = simd_sum(v);
        if (simd_lane == 0u) red[0] = rsqrt(total_ss / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = red[0];
    for (uint c = lid; c < p.hidden_size; c += 256u) {
        const size_t cur_idx = row_off + (size_t)c;
        const float nv = x_buf[cur_idx] * inv_rms * norm_w[c];
        normed_out[cur_idx] = nv;
        if (do_f16) {
            out_f16[cur_idx] = half(nv);
        }
    }
}

// 1d-fast. Zero-SMEM, Zero-Barrier 1-SG (32-thread) float2/sincos/exp2 QK-RMSNorm + RoPE for head_dim == 128.
//          Grid: (n_heads + n_kv_heads, seq_len, 1), TG: (32, 1, 1).
kernel void dflash2_qk_rmsnorm_rope_hd128_f32(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* q_norm [[buffer(2)]],
    device const float* k_norm [[buffer(3)]],
    constant DFlash2QkNormRopeParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint h_idx = tg_id.x;
    const uint t = tg_id.y;
    const uint total_h = p.n_heads + p.n_kv_heads;
    if (h_idx >= total_h || t >= p.seq_len) return;

    const bool is_q = (h_idx < p.n_heads);
    const uint h = is_q ? h_idx : (h_idx - p.n_heads);
    const size_t base = is_q
        ? ((size_t)t * (size_t)p.n_heads + (size_t)h) * 128u
        : ((size_t)t * (size_t)p.n_kv_heads + (size_t)h) * 128u;
    device float2* ptr2 = reinterpret_cast<device float2*>((is_q ? q : k) + base);
    device const float2* nw2 = reinterpret_cast<device const float2*>(is_q ? q_norm : k_norm);

    const float2 a = ptr2[simd_lane];        // dims [2*l, 2*l+1]
    const float2 b = ptr2[simd_lane + 32u];  // dims [2*l+64, 2*l+65]
    const float total_ss = simd_sum(dot(a, a) + dot(b, b));
    const float inv_rms = rsqrt(total_ss * (1.0f / 128.0f) + p.eps);

    const float2 na = (a * inv_rms) * nw2[simd_lane];
    const float2 nb = (b * inv_rms) * nw2[simd_lane + 32u];

    const float neg_log2_theta = -log2(p.rope_theta);
    const float pos = float(p.pos_offset + t);
    const float inv_f0 = exp2(float(4u * simd_lane) * (1.0f / 128.0f) * neg_log2_theta);
    const float inv_f1 = exp2(float(4u * simd_lane + 2u) * (1.0f / 128.0f) * neg_log2_theta);

    float cos0, cos1;
    const float sin0 = sincos(pos * inv_f0, cos0);
    const float sin1 = sincos(pos * inv_f1, cos1);

    ptr2[simd_lane] = float2(na.x * cos0 - nb.x * sin0, na.y * cos1 - nb.y * sin1);
    ptr2[simd_lane + 32u] = float2(na.x * sin0 + nb.x * cos0, na.y * sin1 + nb.y * cos1);
}

// 1e-fast. Zero-SMEM, Zero-Barrier 1-SG (32-thread) Context-Ingest K-RMSNorm + RoPE + FP16 KV Ring Append (hd == 128).
//          Grid: (n_kv_heads, count, 1), TG: (32, 1, 1).
kernel void dflash2_ingest_knorm_rope_append_hd128_f16(
    device const float* k_aux [[buffer(0)]],
    device const float* v_aux [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device half* k_ring [[buffer(3)]],
    device half* v_ring [[buffer(4)]],
    constant DFlash2IngestKvAppendParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint h = tg_id.x;
    const uint t = tg_id.y;
    if (h >= p.n_kv_heads || t >= p.count || p.ring_cap == 0u) return;

    const uint slot = (p.start_pos + t) % p.ring_cap;
    const size_t aux_base = ((size_t)t * (size_t)p.n_kv_heads + (size_t)h) * 128u;
    const size_t ring_base = ((size_t)slot * (size_t)p.n_kv_heads + (size_t)h) * 128u;

    device const float2* k2 = reinterpret_cast<device const float2*>(k_aux + aux_base);
    device const float2* v2 = reinterpret_cast<device const float2*>(v_aux + aux_base);
    device const float2* nw2 = reinterpret_cast<device const float2*>(k_norm);
    device half2* kr2 = reinterpret_cast<device half2*>(k_ring + ring_base);
    device half2* vr2 = reinterpret_cast<device half2*>(v_ring + ring_base);

    const float2 a = k2[simd_lane];
    const float2 b = k2[simd_lane + 32u];
    vr2[simd_lane] = half2(v2[simd_lane]);
    vr2[simd_lane + 32u] = half2(v2[simd_lane + 32u]);

    const float total_ss = simd_sum(dot(a, a) + dot(b, b));
    const float inv_rms = rsqrt(total_ss * (1.0f / 128.0f) + p.eps);

    const float2 na = (a * inv_rms) * nw2[simd_lane];
    const float2 nb = (b * inv_rms) * nw2[simd_lane + 32u];

    const float neg_log2_theta = -log2(p.rope_theta);
    const float pos = float(p.start_pos + t);
    const float inv_f0 = exp2(float(4u * simd_lane) * (1.0f / 128.0f) * neg_log2_theta);
    const float inv_f1 = exp2(float(4u * simd_lane + 2u) * (1.0f / 128.0f) * neg_log2_theta);

    float cos0, cos1;
    const float sin0 = sincos(pos * inv_f0, cos0);
    const float sin1 = sincos(pos * inv_f1, cos1);

    kr2[simd_lane] = half2(na.x * cos0 - nb.x * sin0, na.y * cos1 - nb.y * sin1);
    kr2[simd_lane + 32u] = half2(na.x * sin0 + nb.x * cos0, na.y * sin1 + nb.y * cos1);
}

// 1d. Fused Q/K Per-Head RMSNorm + NeoX RoPE in ONE single dispatch.
//     Grid: (n_heads + n_kv_heads, seq_len, 1), TG: (128, 1, 1) = 4 SIMD-groups.
kernel void dflash2_qk_rmsnorm_rope_f32(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* q_norm [[buffer(2)]],
    device const float* k_norm [[buffer(3)]],
    constant DFlash2QkNormRopeParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint h_idx = tg_id.x;
    const uint t = tg_id.y;
    const uint total_h = p.n_heads + p.n_kv_heads;
    if (h_idx >= total_h || t >= p.seq_len || p.head_dim == 0u || p.head_dim > 256u) return;

    const bool is_q = (h_idx < p.n_heads);
    const uint h = is_q ? h_idx : (h_idx - p.n_heads);
    const size_t base = is_q
        ? ((size_t)t * (size_t)p.n_heads + (size_t)h) * (size_t)p.head_dim
        : ((size_t)t * (size_t)p.n_kv_heads + (size_t)h) * (size_t)p.head_dim;
    device float* ptr = (is_q ? q : k) + base;
    device const float* nw = is_q ? q_norm : k_norm;

    threadgroup float sh[256];
    threadgroup float red[4];

    float local_ss = 0.0f;
    for (uint d = lid; d < p.head_dim; d += 128u) {
        const float v = ptr[d];
        sh[d] = v;
        local_ss += v * v;
    }

    const float sg_ss = simd_sum(local_ss);
    if (simd_lane == 0u) red[simd_id] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        const float total_ss = (red[0] + red[1]) + (red[2] + red[3]);
        red[0] = rsqrt(total_ss / float(p.head_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = red[0];
    for (uint d = lid; d < p.head_dim; d += 128u) {
        sh[d] = sh[d] * inv_rms * nw[d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_dim = p.head_dim >> 1;
    const float pos = float(p.pos_offset + t);
    for (uint i = lid; i < half_dim; i += 128u) {
        const float exponent = float(2u * i) / float(p.head_dim);
        const float inv_freq = 1.0f / pow(p.rope_theta, exponent);
        const float angle = pos * inv_freq;
        const float cos_a = cos(angle);
        const float sin_a = sin(angle);
        const float x0 = sh[i];
        const float x1 = sh[i + half_dim];
        ptr[i] = x0 * cos_a - x1 * sin_a;
        ptr[i + half_dim] = x0 * sin_a + x1 * cos_a;
    }
}

// 1e. Fused Context-Ingest K-RMSNorm + NeoX RoPE + FP16 KV Ring Append (eliminates 2 barriers & 10 dispatches).
//     Grid: (n_kv_heads, count, 1), TG: (128, 1, 1) = 4 SIMD-groups.
kernel void dflash2_ingest_knorm_rope_append_f16(
    device const float* k_aux [[buffer(0)]],
    device const float* v_aux [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device half* k_ring [[buffer(3)]],
    device half* v_ring [[buffer(4)]],
    constant DFlash2IngestKvAppendParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint h = tg_id.x;
    const uint t = tg_id.y;
    if (h >= p.n_kv_heads || t >= p.count || p.ring_cap == 0u || p.head_dim == 0u || p.head_dim > 256u) return;

    const uint slot = (p.start_pos + t) % p.ring_cap;
    const size_t aux_base = ((size_t)t * (size_t)p.n_kv_heads + (size_t)h) * (size_t)p.head_dim;
    const size_t ring_base = ((size_t)slot * (size_t)p.n_kv_heads + (size_t)h) * (size_t)p.head_dim;

    threadgroup float sh[256];
    threadgroup float red[4];

    float local_ss = 0.0f;
    for (uint d = lid; d < p.head_dim; d += 128u) {
        const float v = k_aux[aux_base + d];
        sh[d] = v;
        local_ss += v * v;
        v_ring[ring_base + d] = half(v_aux[aux_base + d]);
    }

    const float sg_ss = simd_sum(local_ss);
    if (simd_lane == 0u) red[simd_id] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        const float total_ss = (red[0] + red[1]) + (red[2] + red[3]);
        red[0] = rsqrt(total_ss / float(p.head_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = red[0];
    for (uint d = lid; d < p.head_dim; d += 128u) {
        sh[d] = sh[d] * inv_rms * k_norm[d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_dim = p.head_dim >> 1;
    const float pos = float(p.start_pos + t);
    for (uint i = lid; i < half_dim; i += 128u) {
        const float exponent = float(2u * i) / float(p.head_dim);
        const float inv_freq = 1.0f / pow(p.rope_theta, exponent);
        const float angle = pos * inv_freq;
        const float cos_a = cos(angle);
        const float sin_a = sin(angle);
        const float x0 = sh[i];
        const float x1 = sh[i + half_dim];
        k_ring[ring_base + i] = half(x0 * cos_a - x1 * sin_a);
        k_ring[ring_base + i + half_dim] = half(x0 * sin_a + x1 * cos_a);
    }
}

// ---------------------------------------------------------------------------
// 2. O(1) Sliding-Window KV Ring Ops:
//    - FP32 exact parity: dflash2_kv_ring_op_f32
//    - FP16 production:   dflash2_kv_ring_append_f32_to_f16 (mode 0) &
//                         dflash2_kv_ring_copy_f16 (mode 1 = backup, 2 = restore)
// ---------------------------------------------------------------------------
kernel void dflash2_kv_ring_op_f32(
    device float* k_ring [[buffer(0)]],
    device float* v_ring [[buffer(1)]],
    device float* k_aux [[buffer(2)]],
    device float* v_aux [[buffer(3)]],
    constant DFlash2KvRingParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    const uint kv_dim = p.n_kv_heads * p.head_dim;
    if (d >= kv_dim || t >= p.count || p.ring_cap == 0u || p.count > p.ring_cap) return;

    const uint slot = (p.start_pos + t) % p.ring_cap;
    const size_t ring_idx = (size_t)slot * (size_t)kv_dim + (size_t)d;
    const size_t aux_idx = (size_t)t * (size_t)kv_dim + (size_t)d;

    if (p.mode == 1u) {
        k_aux[aux_idx] = k_ring[ring_idx];
        v_aux[aux_idx] = v_ring[ring_idx];
    } else {
        k_ring[ring_idx] = k_aux[aux_idx];
        v_ring[ring_idx] = v_aux[aux_idx];
    }
}

kernel void dflash2_kv_ring_append_f32_to_f16(
    device half* k_ring [[buffer(0)]],
    device half* v_ring [[buffer(1)]],
    device const float* k_aux [[buffer(2)]],
    device const float* v_aux [[buffer(3)]],
    constant DFlash2KvRingParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    const uint kv_dim = p.n_kv_heads * p.head_dim;
    if (d >= kv_dim || t >= p.count || p.ring_cap == 0u || p.count > p.ring_cap) return;

    const uint slot = (p.start_pos + t) % p.ring_cap;
    const size_t ring_idx = (size_t)slot * (size_t)kv_dim + (size_t)d;
    const size_t aux_idx = (size_t)t * (size_t)kv_dim + (size_t)d;

    k_ring[ring_idx] = half(k_aux[aux_idx]);
    v_ring[ring_idx] = half(v_aux[aux_idx]);
}

kernel void dflash2_kv_ring_copy_f16(
    device half* k_ring [[buffer(0)]],
    device half* v_ring [[buffer(1)]],
    device half* k_aux [[buffer(2)]],
    device half* v_aux [[buffer(3)]],
    constant DFlash2KvRingParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    const uint kv_dim = p.n_kv_heads * p.head_dim;
    if (d >= kv_dim || t >= p.count || p.ring_cap == 0u || p.count > p.ring_cap) return;

    const uint slot = (p.start_pos + t) % p.ring_cap;
    const size_t ring_idx = (size_t)slot * (size_t)kv_dim + (size_t)d;
    const size_t aux_idx = (size_t)t * (size_t)kv_dim + (size_t)d;

    if (p.mode == 1u) {
        k_aux[aux_idx] = k_ring[ring_idx];
        v_aux[aux_idx] = v_ring[ring_idx];
    } else {
        k_ring[ring_idx] = k_aux[aux_idx];
        v_ring[ring_idx] = v_aux[aux_idx];
    }
}

// ---------------------------------------------------------------------------
// 3. Exact FP32-KV Non-Causal Cross/Self GQA SDPA (strict FP32 parity mode)
// ---------------------------------------------------------------------------
kernel void dflash2_noncausal_swa_sdpa_f32(
    device const float* q [[buffer(0)]],
    device const float* k_ring [[buffer(1)]],
    device const float* v_ring [[buffer(2)]],
    device const float* k_noise [[buffer(3)]],
    device const float* v_noise [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant DFlash2NonCausalSwaParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint lid = lid2.x;
    const uint tg_size = tg_size2.x;
    const uint h_q = tg_id.x;
    const uint q_pos = tg_id.y;
    if (h_q >= p.n_heads || q_pos >= p.q_len || p.head_dim == 0u || p.head_dim > 256u) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint h_kv = h_q / gqa;
    const uint win_len = (p.ring_cap > 0u) ? min(p.ctx_len, p.ring_cap) : 0u;
    const uint win_start = p.ctx_len - win_len;
    const uint total_kv = win_len + p.q_len;

    const device float* q_ptr = q + ((size_t)q_pos * (size_t)p.n_heads + (size_t)h_q) * (size_t)p.head_dim;

    const float q_scale_log2 = p.scale * M_LOG2E_F;
    float q_reg[8];
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) {
        const uint d = simd_lane + r * 32u;
        q_reg[r] = (d < p.head_dim) ? (q_ptr[d] * q_scale_log2) : 0.0f;
        acc[r] = 0.0f;
    }

    float m_s = -INFINITY;
    float l_s = 0.0f;

    for (uint t = simd_id; t < total_kv; t += 4u) {
        device const float* k_ptr;
        device const float* v_ptr;
        if (t < win_len) {
            const uint slot = (win_start + t) % p.ring_cap;
            const size_t kv_off = ((size_t)slot * (size_t)p.n_kv_heads + (size_t)h_kv) * (size_t)p.head_dim;
            k_ptr = k_ring + kv_off;
            v_ptr = v_ring + kv_off;
        } else {
            const uint nt = t - win_len;
            const size_t kv_off = ((size_t)nt * (size_t)p.n_kv_heads + (size_t)h_kv) * (size_t)p.head_dim;
            k_ptr = k_noise + kv_off;
            v_ptr = v_noise + kv_off;
        }

        float partial = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            const uint d = simd_lane + r * 32u;
            if (d < p.head_dim) {
                partial += q_reg[r] * k_ptr[d];
            }
        }
        const float score = simd_sum(partial);

        if (score > m_s) {
            const float corr = isfinite(m_s) ? exp2(m_s - score) : 0.0f;
            l_s = l_s * corr + 1.0f;
            for (uint r = 0u; r < 8u; ++r) {
                const uint d = simd_lane + r * 32u;
                if (d < p.head_dim) {
                    acc[r] = acc[r] * corr + v_ptr[d];
                }
            }
            m_s = score;
        } else {
            const float wt = exp2(score - m_s);
            l_s += wt;
            for (uint r = 0u; r < 8u; ++r) {
                const uint d = simd_lane + r * 32u;
                if (d < p.head_dim) {
                    acc[r] += wt * v_ptr[d];
                }
            }
        }
    }

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_acc[4][256];

    if (simd_lane == 0u) {
        sg_m[simd_id] = m_s;
        sg_l[simd_id] = l_s;
    }
    for (uint r = 0u; r < 8u; ++r) {
        const uint d = simd_lane + r * 32u;
        if (d < p.head_dim) {
            sg_acc[simd_id][d] = acc[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float global_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
    float w_sg[4];
    float global_l = 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
        w_sg[s] = (sg_l[s] > 0.0f) ? exp2(sg_m[s] - global_m) : 0.0f;
        global_l += sg_l[s] * w_sg[s];
    }
    const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;

    device float* out_ptr = out + ((size_t)q_pos * (size_t)p.n_heads + (size_t)h_q) * (size_t)p.head_dim;
    for (uint d = lid; d < p.head_dim; d += tg_size) {
        const float v = sg_acc[0][d] * w_sg[0] +
            sg_acc[1][d] * w_sg[1] +
            sg_acc[2][d] * w_sg[2] +
            sg_acc[3][d] * w_sg[3];
        out_ptr[d] = v * inv_l;
    }
}

// ---------------------------------------------------------------------------
// 3a. General Non-Causal Cross/Self GQA SDPA Over [FP16 Sliding-Window Ctx KV, FP32 Draft Noise KV]
//     Fallback for arbitrary head_dim <= 256 or pre-Apple10 GPUs.
//     1 threadgroup (128 threads = 4 SIMD-groups) per (h_q, q_pos)
// ---------------------------------------------------------------------------
kernel void dflash2_noncausal_swa_sdpa_f16kv(
    device const float* q [[buffer(0)]],
    device const half* k_ring [[buffer(1)]],
    device const half* v_ring [[buffer(2)]],
    device const float* k_noise [[buffer(3)]],
    device const float* v_noise [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant DFlash2NonCausalSwaParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint lid = lid2.x;
    const uint tg_size = tg_size2.x;
    const uint h_q = tg_id.x;
    const uint q_pos = tg_id.y;
    if (h_q >= p.n_heads || q_pos >= p.q_len || p.head_dim == 0u || p.head_dim > 256u) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint h_kv = h_q / gqa;
    const uint win_len = (p.ring_cap > 0u) ? min(p.ctx_len, p.ring_cap) : 0u;
    const uint win_start = p.ctx_len - win_len;
    const uint win_start_mod = (p.ring_cap > 0u) ? (win_start % p.ring_cap) : 0u;
    const uint total_kv = win_len + p.q_len;

    const device float* q_ptr = q + ((size_t)q_pos * (size_t)p.n_heads + (size_t)h_q) * (size_t)p.head_dim;

    const float q_scale_log2 = p.scale * M_LOG2E_F;
    float q_reg[8];
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) {
        const uint d = simd_lane + r * 32u;
        q_reg[r] = (d < p.head_dim) ? (q_ptr[d] * q_scale_log2) : 0.0f;
        acc[r] = 0.0f;
    }

    float m_s = -INFINITY;
    float l_s = 0.0f;

    for (uint t = simd_id; t < total_kv; t += 4u) {
        if (t < win_len) {
            uint slot = win_start_mod + t;
            if (slot >= p.ring_cap) slot -= p.ring_cap;
            const size_t kv_off = ((size_t)slot * (size_t)p.n_kv_heads + (size_t)h_kv) * (size_t)p.head_dim;
            device const half* k_ptr = k_ring + kv_off;
            device const half* v_ptr = v_ring + kv_off;

            float partial = 0.0f;
            for (uint r = 0u; r < 8u; ++r) {
                const uint d = simd_lane + r * 32u;
                if (d < p.head_dim) {
                    partial += q_reg[r] * float(k_ptr[d]);
                }
            }
            const float score = simd_sum(partial);

            if (score > m_s) {
                const float corr = isfinite(m_s) ? exp2(m_s - score) : 0.0f;
                l_s = l_s * corr + 1.0f;
                for (uint r = 0u; r < 8u; ++r) {
                    const uint d = simd_lane + r * 32u;
                    if (d < p.head_dim) {
                        acc[r] = acc[r] * corr + float(v_ptr[d]);
                    }
                }
                m_s = score;
            } else {
                const float wt = exp2(score - m_s);
                l_s += wt;
                for (uint r = 0u; r < 8u; ++r) {
                    const uint d = simd_lane + r * 32u;
                    if (d < p.head_dim) {
                        acc[r] += wt * float(v_ptr[d]);
                    }
                }
            }
        } else {
            const uint nt = t - win_len;
            const size_t kv_off = ((size_t)nt * (size_t)p.n_kv_heads + (size_t)h_kv) * (size_t)p.head_dim;
            device const float* k_ptr = k_noise + kv_off;
            device const float* v_ptr = v_noise + kv_off;

            float partial = 0.0f;
            for (uint r = 0u; r < 8u; ++r) {
                const uint d = simd_lane + r * 32u;
                if (d < p.head_dim) {
                    partial += q_reg[r] * k_ptr[d];
                }
            }
            const float score = simd_sum(partial);

            if (score > m_s) {
                const float corr = isfinite(m_s) ? exp2(m_s - score) : 0.0f;
                l_s = l_s * corr + 1.0f;
                for (uint r = 0u; r < 8u; ++r) {
                    const uint d = simd_lane + r * 32u;
                    if (d < p.head_dim) {
                        acc[r] = acc[r] * corr + v_ptr[d];
                    }
                }
                m_s = score;
            } else {
                const float wt = exp2(score - m_s);
                l_s += wt;
                for (uint r = 0u; r < 8u; ++r) {
                    const uint d = simd_lane + r * 32u;
                    if (d < p.head_dim) {
                        acc[r] += wt * v_ptr[d];
                    }
                }
            }
        }
    }

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_acc[4][256];

    if (simd_lane == 0u) {
        sg_m[simd_id] = m_s;
        sg_l[simd_id] = l_s;
    }
    for (uint r = 0u; r < 8u; ++r) {
        const uint d = simd_lane + r * 32u;
        if (d < p.head_dim) {
            sg_acc[simd_id][d] = acc[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float global_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
    float w_sg[4];
    float global_l = 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
        w_sg[s] = (sg_l[s] > 0.0f) ? exp2(sg_m[s] - global_m) : 0.0f;
        global_l += sg_l[s] * w_sg[s];
    }
    const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;

    device float* out_ptr = out + ((size_t)q_pos * (size_t)p.n_heads + (size_t)h_q) * (size_t)p.head_dim;
    for (uint d = lid; d < p.head_dim; d += tg_size) {
        const float v = sg_acc[0][d] * w_sg[0] +
            sg_acc[1][d] * w_sg[1] +
            sg_acc[2][d] * w_sg[2] +
            sg_acc[3][d] * w_sg[3];
        out_ptr[d] = v * inv_l;
    }
}

#if DFLASH2_HAS_MPP_NAX
// ---------------------------------------------------------------------------
// 3b. Apple10+ NAX Query/GQA-Tiled Split-KV Non-Causal SWA SDPA (head_dim == 128)
//     Packs up to 32 (q_pos, h_q) queries sharing one h_kv into Q[32, 128], reading each
//     32-token FP16 K/V tile ONCE into threadgroup memory and multiplying all 32 Q rows
//     via M5 NAX matmul2d(32, 32, 128) + matmul2d(32, 128, 32).
//     Grid: (n_kv_heads, ceil(q_len * gqa / 32), num_splits), TG: (128, 1, 1) = 4 SGs.
//     When num_splits == 1, normalizes and writes directly to `out`.
//     When num_splits > 1, writes unnormalized `partial_o` + `(m, l)` to `partial_ml`.
// ---------------------------------------------------------------------------
struct DFlash2SwaNaxShared {
    half q_tile[32][128];   // 8 KiB
    half kv_tile[32][128];  // 8 KiB
    float s_nax[32][32];    // 4 KiB
    half p_nax[32][32];     // 2 KiB
    float rs_tg[32];        // 128 B
    float inv_l_tg[32];     // 128 B
};

template <typename OutT>
static inline void dflash2_noncausal_swa_sdpa_f16kv_nax_hd128_impl(
    device const float* q,
    device const half* k_ring,
    device const half* v_ring,
    device const float* k_noise,
    device const float* v_noise,
    device OutT* out,
    device float* partial_o,
    device float* partial_ml,
    constant DFlash2NonCausalSwaParams& p,
    threadgroup DFlash2SwaNaxShared& sh,
    uint3 tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint h_kv = tg_id.x;
    const uint q_tile_idx = tg_id.y;
    const uint split_id = tg_id.z;
    if (h_kv >= p.n_kv_heads || p.head_dim != 128u || p.q_len == 0u) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint total_m = p.q_len * gqa;
    const uint q_row_base = q_tile_idx * 32u;
    if (q_row_base >= total_m) return;

    const uint num_splits = max(1u, p.num_splits);
    if (split_id >= num_splits) return;

    const uint win_len = (p.ring_cap > 0u) ? min(p.ctx_len, p.ring_cap) : 0u;
    const uint win_start = p.ctx_len - win_len;
    const uint win_start_mod = (p.ring_cap > 0u) ? (win_start % p.ring_cap) : 0u;
    const uint total_kv = win_len + p.q_len;

    const uint num_tiles = (total_kv + 31u) / 32u;
    const uint tiles_per_split = (num_tiles + num_splits - 1u) / num_splits;
    const uint tile_begin = split_id * tiles_per_split;
    const uint tile_end = min(num_tiles, tile_begin + tiles_per_split);

    if (tile_begin >= tile_end) {
        if (num_splits > 1u && simd_lane == 0u) {
            for (uint k = 0u; k < 8u; ++k) {
                const uint r = simd_id + k * 4u;
                const uint m = q_row_base + r;
                if (m < total_m) {
                    const uint q_pos = m / gqa;
                    const uint h_q = h_kv * gqa + (m % gqa);
                    const size_t split_row = ((size_t)split_id * (size_t)p.q_len + (size_t)q_pos) * (size_t)p.n_heads + (size_t)h_q;
                    partial_ml[split_row * 2u + 0u] = -FLT_MAX;
                    partial_ml[split_row * 2u + 1u] = 0.0f;
                }
            }
        }
        return;
    }

    // 1. Collaboratively load Q[32, 128] * (scale * log2(e)) -> sh.q_tile (enables native exp2)
    const float q_scale_log2 = p.scale * M_LOG2E_F;
    for (uint r = simd_id; r < 32u; r += 4u) {
        const uint m = q_row_base + r;
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.q_tile[r]);
        if (m < total_m) {
            const uint q_pos = m / gqa;
            const uint h_q = h_kv * gqa + (m % gqa);
            const size_t q_base = ((size_t)q_pos * (size_t)p.n_heads + (size_t)h_q) * 128u;
            device const float4* q4 = reinterpret_cast<device const float4*>(q + q_base);
            dst4[simd_lane] = half4(q4[simd_lane] * q_scale_log2);
        } else {
            dst4[simd_lane] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<4>> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        32, 128, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.q_tile[0][0], dextents<int32_t, 2>(128, 32));
    auto tKV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0], dextents<int32_t, 2>(128, 32));
    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.s_nax[0][0], dextents<int32_t, 2>(32, 32));
    auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.p_nax[0][0], dextents<int32_t, 2>(32, 32));

    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
    }

    // Each of the 4 SGs owns 8 query rows for strictly FP32 online softmax (r = simd_id + k*4).
    float m_i[8];
    float l_i[8];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        m_i[k] = -FLT_MAX;
        l_i[k] = 0.0f;
    }

    for (uint tile_idx = tile_begin; tile_idx < tile_end; ++tile_idx) {
        const uint tile_start = tile_idx * 32u;
        const uint tile_len = min(32u, total_kv - tile_start);

        // 2a. Collaboratively load K tile [32, 128] -> half sh.kv_tile
        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (tk < tile_len) {
                const uint t = tile_start + tk;
                if (t < win_len) {
                    uint slot = win_start_mod + t;
                    if (slot >= p.ring_cap) slot -= p.ring_cap;
                    const size_t kv_off = ((size_t)slot * (size_t)p.n_kv_heads + (size_t)h_kv) * 128u;
                    device const half4* k4 = reinterpret_cast<device const half4*>(k_ring + kv_off);
                    dst4[simd_lane] = k4[simd_lane];
                } else {
                    const uint nt = t - win_len;
                    const size_t kv_off = ((size_t)nt * (size_t)p.n_kv_heads + (size_t)h_kv) * 128u;
                    device const float4* k4 = reinterpret_cast<device const float4*>(k_noise + kv_off);
                    dst4[simd_lane] = half4(k4[simd_lane]);
                }
            } else {
                dst4[simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. NAX matmul2d: S[32, 32] = Q[32, 128] @ K[32, 128]^T
        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2c. Strictly FP32 non-causal online softmax (8 rows per SG, 32 lanes = 32 KV positions)
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r = simd_id + k * 4u;
            const float s = (simd_lane < tile_len) ? sh.s_nax[r][simd_lane] : -FLT_MAX;
            const float tile_max = simd_max(s);
            const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
            const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
            const float w = (simd_lane < tile_len) ? exp2(s - new_max) : 0.0f;
            const float tile_sum = simd_sum(w);
            sh.p_nax[r][simd_lane] = half(w);
            if (simd_lane == 0u) sh.rs_tg[r] = (l_i[k] > 0.0f) ? rs : 1.0f;
            l_i[k] = l_i[k] * rs + tile_sum;
            m_i[k] = new_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2d. In-register FP32 rescale of cT_o + load V tile [32, 128]
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                cT_o[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }

        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (tk < tile_len) {
                const uint t = tile_start + tk;
                if (t < win_len) {
                    uint slot = win_start_mod + t;
                    if (slot >= p.ring_cap) slot -= p.ring_cap;
                    const size_t kv_off = ((size_t)slot * (size_t)p.n_kv_heads + (size_t)h_kv) * 128u;
                    device const half4* v4 = reinterpret_cast<device const half4*>(v_ring + kv_off);
                    dst4[simd_lane] = v4[simd_lane];
                } else {
                    const uint nt = t - win_len;
                    const size_t kv_off = ((size_t)nt * (size_t)p.n_kv_heads + (size_t)h_kv) * 128u;
                    device const float4* v4 = reinterpret_cast<device const float4*>(v_noise + kv_off);
                    dst4[simd_lane] = half4(v4[simd_lane]);
                }
            } else {
                dst4[simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2e. NAX matmul2d: O[32, 128] += P[32, 32] @ V[32, 128]
        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Epilogue
    if (num_splits == 1u) {
        if (simd_lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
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
                const uint m = q_row_base + r;
                if (m < total_m && d < 128u) {
                    const uint q_pos = m / gqa;
                    const uint h_q = h_kv * gqa + (m % gqa);
                    const size_t out_base = ((size_t)q_pos * (size_t)p.n_heads + (size_t)h_q) * 128u;
                    out[out_base + d] = OutT(cT_o[i] * sh.inv_l_tg[r]);
                }
            }
        }
    } else {
        if (simd_lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                const uint r = simd_id + k * 4u;
                const uint m = q_row_base + r;
                if (m < total_m) {
                    const uint q_pos = m / gqa;
                    const uint h_q = h_kv * gqa + (m % gqa);
                    const size_t split_row = ((size_t)split_id * (size_t)p.q_len + (size_t)q_pos) * (size_t)p.n_heads + (size_t)h_q;
                    partial_ml[split_row * 2u + 0u] = m_i[k];
                    partial_ml[split_row * 2u + 1u] = l_i[k];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                const uint d = (uint)idx[0];
                const uint m = q_row_base + r;
                if (m < total_m && d < 128u) {
                    const uint q_pos = m / gqa;
                    const uint h_q = h_kv * gqa + (m % gqa);
                    const size_t split_row = ((size_t)split_id * (size_t)p.q_len + (size_t)q_pos) * (size_t)p.n_heads + (size_t)h_q;
                    partial_o[split_row * 128u + d] = cT_o[i];
                }
            }
        }
    }
}

kernel void dflash2_noncausal_swa_sdpa_f16kv_nax_hd128(
    device const float* q [[buffer(0)]],
    device const half* k_ring [[buffer(1)]],
    device const half* v_ring [[buffer(2)]],
    device const float* k_noise [[buffer(3)]],
    device const float* v_noise [[buffer(4)]],
    device float* out [[buffer(5)]],
    device float* partial_o [[buffer(6)]],
    device float* partial_ml [[buffer(7)]],
    constant DFlash2NonCausalSwaParams& p [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup DFlash2SwaNaxShared sh;
    dflash2_noncausal_swa_sdpa_f16kv_nax_hd128_impl<float>(
        q, k_ring, v_ring, k_noise, v_noise, out, partial_o, partial_ml, p, sh, tg_id, simd_lane, simd_id);
}

kernel void dflash2_noncausal_swa_sdpa_f16kv_nax_hd128_f16out(
    device const float* q [[buffer(0)]],
    device const half* k_ring [[buffer(1)]],
    device const half* v_ring [[buffer(2)]],
    device const float* k_noise [[buffer(3)]],
    device const float* v_noise [[buffer(4)]],
    device half* out_f16 [[buffer(5)]],
    device float* partial_o [[buffer(6)]],
    device float* partial_ml [[buffer(7)]],
    constant DFlash2NonCausalSwaParams& p [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup DFlash2SwaNaxShared sh;
    dflash2_noncausal_swa_sdpa_f16kv_nax_hd128_impl<half>(
        q, k_ring, v_ring, k_noise, v_noise, out_f16, partial_o, partial_ml, p, sh, tg_id, simd_lane, simd_id);
}
#endif

// ---------------------------------------------------------------------------
// 3c. Split-KV Online-Softmax Reduction Combine (FP32 or direct FP16 output)
//     Grid: (n_heads, q_len, 1), TG: (128, 1, 1)
// ---------------------------------------------------------------------------
template <typename OutT>
static inline void dflash2_noncausal_swa_sdpa_split_combine_impl(
    device const float* partial_o,
    device const float* partial_ml,
    device OutT* out,
    constant DFlash2SwaSplitCombineParams& p,
    uint2 tg_id,
    uint2 lid2,
    uint2 tg_size2)
{
    const uint lid = lid2.x;
    const uint tg_size = tg_size2.x;
    const uint h_q = tg_id.x;
    const uint q_pos = tg_id.y;
    if (h_q >= p.n_heads || q_pos >= p.q_len || p.num_splits == 0u) return;

    const size_t qh_stride = (size_t)p.q_len * (size_t)p.n_heads;
    const size_t qh_idx = (size_t)q_pos * (size_t)p.n_heads + (size_t)h_q;

    float m_s[16];
    float l_s[16];
    const uint n_sp = min(p.num_splits, 16u);
    float global_m = -INFINITY;
    for (uint s = 0u; s < n_sp; ++s) {
        const size_t ml_off = ((size_t)s * qh_stride + qh_idx) * 2u;
        const float ms = partial_ml[ml_off + 0u];
        const float ls = partial_ml[ml_off + 1u];
        m_s[s] = ms;
        l_s[s] = ls;
        if (ls > 0.0f && ms > global_m) {
            global_m = ms;
        }
    }

    float w_s[16];
    float global_l = 0.0f;
    for (uint s = 0u; s < n_sp; ++s) {
        if (l_s[s] > 0.0f) {
            const float w = exp2(m_s[s] - global_m);
            w_s[s] = w;
            global_l += l_s[s] * w;
        } else {
            w_s[s] = 0.0f;
        }
    }
    const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;

    device OutT* out_ptr = out + qh_idx * (size_t)p.head_dim;
    for (uint d = lid; d < p.head_dim; d += tg_size) {
        float acc = 0.0f;
        for (uint s = 0u; s < n_sp; ++s) {
            if (w_s[s] > 0.0f) {
                const size_t split_row = (size_t)s * qh_stride + qh_idx;
                acc = fma(partial_o[split_row * (size_t)p.head_dim + (size_t)d], w_s[s], acc);
            }
        }
        out_ptr[d] = OutT(acc * inv_l);
    }
}

kernel void dflash2_noncausal_swa_sdpa_split_combine_f32(
    device const float* partial_o [[buffer(0)]],
    device const float* partial_ml [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant DFlash2SwaSplitCombineParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
    dflash2_noncausal_swa_sdpa_split_combine_impl<float>(partial_o, partial_ml, out, p, tg_id, lid2, tg_size2);
}

kernel void dflash2_noncausal_swa_sdpa_split_combine_f16out(
    device const float* partial_o [[buffer(0)]],
    device const float* partial_ml [[buffer(1)]],
    device half* out_f16 [[buffer(2)]],
    constant DFlash2SwaSplitCombineParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
    dflash2_noncausal_swa_sdpa_split_combine_impl<half>(partial_o, partial_ml, out_f16, p, tg_id, lid2, tg_size2);
}

// ---------------------------------------------------------------------------
// 4. Deterministic Single-Pass Top-K Extraction (K <= 32, lowest-ID tie-break)
//    1 threadgroup (256 threads = 8 SIMD-groups) per row
//    - logits:   [rows, vocab_size] FP32
//    - out_ids:  [rows, top_k] uint
//    - out_vals: [rows, top_k] FP32
// ---------------------------------------------------------------------------
kernel void dflash2_topk_f32(
    device const float* logits [[buffer(0)]],
    device uint* out_ids [[buffer(1)]],
    device float* out_vals [[buffer(2)]],
    constant DFlash2TopKParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgid;
    if (row >= p.rows || p.top_k == 0u || p.top_k > 32u || p.vocab_size == 0u) return;

    const uint K = p.top_k;
    const device float* row_ptr = logits + (size_t)row * (size_t)p.vocab_size;

    float vals[32];
    uint ids[32];
    for (uint i = 0u; i < K; ++i) {
        vals[i] = -INFINITY;
        ids[i] = 0xFFFFFFFFu;
    }

    for (uint v = lid; v < p.vocab_size; v += tg_size) {
        const float lv = row_ptr[v];
        const float tail_v = vals[K - 1u];
        const uint tail_id = ids[K - 1u];
        if (lv < tail_v || (lv == tail_v && v >= tail_id)) {
            continue;
        }
        uint pos = K - 1u;
        while (pos > 0u) {
            const float pv = vals[pos - 1u];
            const uint pid = ids[pos - 1u];
            if (lv > pv || (lv == pv && v < pid)) {
                vals[pos] = pv;
                ids[pos] = pid;
                pos -= 1u;
            } else {
                break;
            }
        }
        vals[pos] = lv;
        ids[pos] = v;
    }

    if (p.tail_len > 0u) {
        const device float* tail_ptr = logits + (size_t)p.rows * (size_t)p.vocab_size + (size_t)row * (size_t)p.tail_len;
        for (uint t = lid; t < p.tail_len; t += tg_size) {
            const float lv = tail_ptr[t];
            const uint vid = p.tail_vocab_base + t;
            const float tail_v = vals[K - 1u];
            const uint tail_id = ids[K - 1u];
            if (lv < tail_v || (lv == tail_v && vid >= tail_id)) {
                continue;
            }
            uint pos = K - 1u;
            while (pos > 0u) {
                const float pv = vals[pos - 1u];
                const uint pid = ids[pos - 1u];
                if (lv > pv || (lv == pv && vid < pid)) {
                    vals[pos] = pv;
                    ids[pos] = pid;
                    pos -= 1u;
                } else {
                    break;
                }
            }
            vals[pos] = lv;
            ids[pos] = vid;
        }
    }

    threadgroup float red_v[8];
    threadgroup uint red_id[8];
    threadgroup float win_val_shared;
    threadgroup uint win_id_shared;

    uint cursor = 0u;
    for (uint r = 0u; r < K; ++r) {
        const float cur_v = (cursor < K) ? vals[cursor] : -INFINITY;
        const uint cur_id = (cursor < K) ? ids[cursor] : 0xFFFFFFFFu;

        const float sm = simd_max(cur_v);
        const uint cand_id = (cur_v == sm) ? cur_id : 0xFFFFFFFFu;
        const uint sg_win_id = simd_min(cand_id);

        if (simd_lane == 0u) {
            red_v[simd_id] = sm;
            red_id[simd_id] = sg_win_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0u) {
            float best_v = red_v[0];
            uint best_id = red_id[0];
            for (uint s = 1u; s < 8u; ++s) {
                const float sv = red_v[s];
                const uint sid = red_id[s];
                if (sv > best_v || (sv == best_v && sid < best_id)) {
                    best_v = sv;
                    best_id = sid;
                }
            }
            win_val_shared = best_v;
            win_id_shared = best_id;
            out_ids[(size_t)row * (size_t)K + (size_t)r] = best_id;
            out_vals[(size_t)row * (size_t)K + (size_t)r] = best_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (cursor < K && ids[cursor] == win_id_shared) {
            cursor += 1u;
        }
    }
}

// ---------------------------------------------------------------------------
// 4b. High-Occupancy Split-V Deterministic Top-K (8 splits x 7 rows = 56 TGs!)
//     Spill-free 2-pass L1-cached cutoff scan (~124 KB/TG) + exact K-pass
//     fallback on pathological >512 tie bursts, then 1-reg/thread Stage 2!
// ---------------------------------------------------------------------------
kernel void dflash2_topk_splitv_stage1_f32(
    device const float* logits [[buffer(0)]],
    device uint* part_ids [[buffer(1)]],   // [rows, num_splits, top_k]
    device float* part_vals [[buffer(2)]], // [rows, num_splits, top_k]
    constant DFlash2TopKParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint split = tgid.x;
    const uint row = tgid.y;
    const uint K = p.top_k;
    if (row >= p.rows || split >= p.num_splits || K == 0u || K > 32u || p.vocab_size == 0u) return;

    const bool has_tail = (p.tail_len > 0u) && (p.num_splits > 1u);
    const uint prefix_splits = has_tail ? (p.num_splits - 1u) : p.num_splits;
    const bool is_tail_split = has_tail && (split == prefix_splits);

    uint v_beg;
    uint v_end;
    uint id_offset;
    const device float* row_ptr;
    if (is_tail_split) {
        v_beg = 0u;
        v_end = p.tail_len;
        id_offset = p.tail_vocab_base;
        row_ptr = logits + (size_t)p.rows * (size_t)p.vocab_size + (size_t)row * (size_t)p.tail_len;
    } else {
        const uint raw_chunk = (p.vocab_size + prefix_splits - 1u) / prefix_splits;
        const uint chunk = ((p.vocab_size & 3u) == 0u) ? ((raw_chunk + 3u) & ~3u) : raw_chunk;
        v_beg = split * chunk;
        v_end = min(v_beg + chunk, p.vocab_size);
        id_offset = 0u;
        row_ptr = logits + (size_t)row * (size_t)p.vocab_size;
    }
    const size_t out_base = ((size_t)row * (size_t)p.num_splits + (size_t)split) * (size_t)K;

    if (v_beg >= v_end) {
        for (uint r = lid; r < K; r += 256u) {
            part_ids[out_base + r] = 0xFFFFFFFFu;
            part_vals[out_base + r] = -INFINITY;
        }
        return;
    }

    // Pass 1: vectorized float4 per-thread max (100% exact lowest-ID tie-break, zero stack spills!)
    float t_max_v = -INFINITY;
    uint t_max_id = 0xFFFFFFFFu;
    const bool vec4_ok = ((v_beg & 3u) == 0u) && ((v_end & 3u) == 0u) && (((size_t)row_ptr & 15u) == 0u);
    if (vec4_ok) {
        device const float4* row4 = reinterpret_cast<device const float4*>(row_ptr);
        const uint b4 = v_beg >> 2;
        const uint e4 = v_end >> 2;
        for (uint v4 = b4 + lid; v4 < e4; v4 += 256u) {
            const float4 lv = row4[v4];
            const uint base_v = v4 << 2;
            if (lv.x > t_max_v || (lv.x == t_max_v && base_v < t_max_id)) { t_max_v = lv.x; t_max_id = base_v; }
            if (lv.y > t_max_v || (lv.y == t_max_v && (base_v + 1u) < t_max_id)) { t_max_v = lv.y; t_max_id = base_v + 1u; }
            if (lv.z > t_max_v || (lv.z == t_max_v && (base_v + 2u) < t_max_id)) { t_max_v = lv.z; t_max_id = base_v + 2u; }
            if (lv.w > t_max_v || (lv.w == t_max_v && (base_v + 3u) < t_max_id)) { t_max_v = lv.w; t_max_id = base_v + 3u; }
        }
    } else {
        for (uint v = v_beg + lid; v < v_end; v += 256u) {
            const float lv = row_ptr[v];
            if (lv > t_max_v || (lv == t_max_v && v < t_max_id)) {
                t_max_v = lv;
                t_max_id = v;
            }
        }
    }

    threadgroup float red_v[8];
    threadgroup uint red_id[8];
    threadgroup float win_v_sh;
    threadgroup uint win_id_sh;
    threadgroup atomic_uint cand_cnt;
    threadgroup float cand_v[512];
    threadgroup uint cand_id[512];

    // Exact K-th largest among 256 per-thread maxima -> guaranteed lower bound `cutoff`
    float my_v = t_max_v;
    uint my_id = t_max_id;
    float cutoff_v = -INFINITY;
    uint cutoff_id = 0xFFFFFFFFu;
    const uint k_bound = min(K, min(256u, v_end - v_beg));

    for (uint r = 0u; r < k_bound; ++r) {
        const float sm = simd_max(my_v);
        const uint si = simd_min((my_v == sm) ? my_id : 0xFFFFFFFFu);
        if (simd_lane == 0u) {
            red_v[simd_id] = sm;
            red_id[simd_id] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float lv = (simd_lane < 8u) ? red_v[simd_lane] : -INFINITY;
            const uint li = (simd_lane < 8u) ? red_id[simd_lane] : 0xFFFFFFFFu;
            const float gm = simd_max(lv);
            const uint gi = simd_min((lv == gm) ? li : 0xFFFFFFFFu);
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
            my_id = 0xFFFFFFFFu;
        }
    }

    // Pass 2: collect all elements >= (cutoff_v, cutoff_id) into TG SRAM (vectorized float4 fast path!)
    if (lid == 0u) atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (vec4_ok) {
        device const float4* row4 = reinterpret_cast<device const float4*>(row_ptr);
        const uint b4 = v_beg >> 2;
        const uint e4 = v_end >> 2;
        for (uint v4 = b4 + lid; v4 < e4; v4 += 256u) {
            const float4 lv = row4[v4];
            if (max(max(lv.x, lv.y), max(lv.z, lv.w)) < cutoff_v) continue;
            const uint base_v = v4 << 2;
            const float arr[4] = { lv.x, lv.y, lv.z, lv.w };
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint v = base_v + j;
                const float val = arr[j];
                if (val > cutoff_v || (val == cutoff_v && v <= cutoff_id)) {
                    const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                    if (idx < 512u) {
                        cand_v[idx] = val;
                        cand_id[idx] = v;
                    }
                }
            }
        }
    } else {
        for (uint v = v_beg + lid; v < v_end; v += 256u) {
            const float lv = row_ptr[v];
            if (lv > cutoff_v || (lv == cutoff_v && v <= cutoff_id)) {
                const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                if (idx < 512u) {
                    cand_v[idx] = lv;
                    cand_id[idx] = v;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_cands = atomic_load_explicit(&cand_cnt, memory_order_relaxed);
    if (total_cands <= 512u) {
        float cv0 = (lid < total_cands) ? cand_v[lid] : -INFINITY;
        uint ci0 = (lid < total_cands) ? cand_id[lid] : 0xFFFFFFFFu;
        float cv1 = (lid + 256u < total_cands) ? cand_v[lid + 256u] : -INFINITY;
        uint ci1 = (lid + 256u < total_cands) ? cand_id[lid + 256u] : 0xFFFFFFFFu;

        for (uint r = 0u; r < K; ++r) {
            const bool pick1 = (cv1 > cv0) || (cv1 == cv0 && ci1 < ci0);
            const float bv = pick1 ? cv1 : cv0;
            const uint bi = pick1 ? ci1 : ci0;

            const float sm = simd_max(bv);
            const uint si = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
            if (simd_lane == 0u) {
                red_v[simd_id] = sm;
                red_id[simd_id] = si;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                const float lv = (simd_lane < 8u) ? red_v[simd_lane] : -INFINITY;
                const uint li = (simd_lane < 8u) ? red_id[simd_lane] : 0xFFFFFFFFu;
                const float gm = simd_max(lv);
                const uint gi = simd_min((lv == gm) ? li : 0xFFFFFFFFu);
                if (simd_lane == 0u) {
                    win_v_sh = gm;
                    win_id_sh = gi;
                    part_ids[out_base + r] = (gi == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (gi + id_offset);
                    part_vals[out_base + r] = gm;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint wid = win_id_sh;
            if (ci0 == wid) { cv0 = -INFINITY; ci0 = 0xFFFFFFFFu; }
            if (ci1 == wid) { cv1 = -INFINITY; ci1 = 0xFFFFFFFFu; }
        }
        return;
    }

    // Rare pathological tie overflow (>512 equal values at cutoff): exact K-pass scan on slice
    float prev_v = INFINITY;
    uint prev_id = 0u;
    for (uint r = 0u; r < K; ++r) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint v = v_beg + lid; v < v_end; v += 256u) {
            const float lv = row_ptr[v];
            if (r > 0u && (lv > prev_v || (lv == prev_v && v <= prev_id))) continue;
            if (lv > bv || (lv == bv && v < bi)) {
                bv = lv;
                bi = v;
            }
        }
        const float sm = simd_max(bv);
        const uint si = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
        if (simd_lane == 0u) {
            red_v[simd_id] = sm;
            red_id[simd_id] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float lv = (simd_lane < 8u) ? red_v[simd_lane] : -INFINITY;
            const uint li = (simd_lane < 8u) ? red_id[simd_lane] : 0xFFFFFFFFu;
            const float gm = simd_max(lv);
            const uint gi = simd_min((lv == gm) ? li : 0xFFFFFFFFu);
            if (simd_lane == 0u) {
                win_v_sh = gm;
                win_id_sh = gi;
                part_ids[out_base + r] = (gi == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (gi + id_offset);
                part_vals[out_base + r] = gm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prev_v = win_v_sh;
        prev_id = win_id_sh;
    }
}

// Stage 2: merge `num_splits * K <= 256` partial winners per row (1 register/thread, <2 us!)
kernel void dflash2_topk_splitv_stage2_f32(
    device const uint* part_ids [[buffer(0)]],
    device const float* part_vals [[buffer(1)]],
    device uint* out_ids [[buffer(2)]],
    device float* out_vals [[buffer(3)]],
    constant DFlash2TopKParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint K = p.top_k;
    if (row >= p.rows || K == 0u || K > 32u) return;

    const uint total = p.num_splits * K;
    const size_t in_base = (size_t)row * (size_t)total;
    const size_t out_base = (size_t)row * (size_t)K;

    float my_v = (lid < total) ? part_vals[in_base + lid] : -INFINITY;
    uint my_id = (lid < total) ? part_ids[in_base + lid] : 0xFFFFFFFFu;

    threadgroup float red_v[8];
    threadgroup uint red_id[8];
    threadgroup uint win_id_sh;

    for (uint r = 0u; r < K; ++r) {
        const float sm = simd_max(my_v);
        const uint si = simd_min((my_v == sm) ? my_id : 0xFFFFFFFFu);
        if (simd_lane == 0u) {
            red_v[simd_id] = sm;
            red_id[simd_id] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float lv = (simd_lane < 8u) ? red_v[simd_lane] : -INFINITY;
            const uint li = (simd_lane < 8u) ? red_id[simd_lane] : 0xFFFFFFFFu;
            const float gm = simd_max(lv);
            const uint gi = simd_min((lv == gm) ? li : 0xFFFFFFFFu);
            if (simd_lane == 0u) {
                win_id_sh = gi;
                out_ids[out_base + r] = gi;
                out_vals[out_base + r] = gm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (my_id == win_id_sh) {
            my_v = -INFINITY;
            my_id = 0xFFFFFFFFu;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Target Tap Transpose-Concat: [num_taps, count, D] -> [count, num_taps * D]
// ---------------------------------------------------------------------------
kernel void dflash2_concat_taps_f32(
    device const float* taps [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant DFlash2ConcatTapsParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint total_d = p.num_taps * p.hidden_size;
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= total_d || row >= p.count) return;

    const uint tap = col / p.hidden_size;
    const uint d = col % p.hidden_size;
    const size_t src_idx = ((size_t)tap * (size_t)p.count + (size_t)row) * (size_t)p.hidden_size + (size_t)d;
    const size_t dst_idx = (size_t)row * (size_t)total_d + (size_t)col;
    out[dst_idx] = taps[src_idx];
}

// ---------------------------------------------------------------------------
// 6. Qwen4 Affine-U8 Group-64 Shared `embed_tokens` Lookup:
//    dequantizes `w[tok, col] * bf16(scales[tok, col >> 6]) + bf16(biases[tok, col >> 6])` -> FP32
// ---------------------------------------------------------------------------
static inline float dflash2_bf16_to_f32(ushort bits) {
    return as_type<float>((uint)bits << 16);
}

kernel void dflash2_embed_lookup_a8g64(
    device const uint* tokens [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant DFlash2EmbedA8G64Params& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint m = gid.y;
    if (col >= p.d || m >= p.seq_len) return;
    const uint tok = tokens[m];
    const uint g = col >> 6;
    const float wv = (float)w[(size_t)tok * (size_t)p.d + (size_t)col];
    const float s = dflash2_bf16_to_f32(scales[(size_t)tok * (size_t)p.groups + (size_t)g]);
    const float b = dflash2_bf16_to_f32(biases[(size_t)tok * (size_t)p.groups + (size_t)g]);
    out[(size_t)m * (size_t)p.d + (size_t)col] = wv * s + b;
}

#if DFLASH2_HAS_MPP_NAX
// ---------------------------------------------------------------------------
// 7. Static-Slice Apple10 NAX Linear Kernels for DFlash-2 (Single & Batched)
//    - 8-SG Split-K (`TILE_K = 64`) gives 0% SG imbalance for every Muse & Qwen
//      hidden/FFN/Q/fc dimension (`4096/64=64`, `5120/64=80`, `6656/64=104`,
//      `19968/64=312`, `33280/64=520` — all divisible by 8!) with `op_mul` on
//      the first K-block and safe `simd_id < num_blocks` fallback for tiny K.
// ---------------------------------------------------------------------------
template <int TILE_M, int TILE_N, int TILE_K, uint NUM_SGS>
static inline void dflash2_nax_f16_i8_static_impl(
    device const half* x,
    device const int8_t* w,
    device const float* scales,
    device float* out,
    constant DFlash2NaxM16Params& p,
    threadgroup float* tg_partials,
    uint2 tg_id,
    uint tid,
    uint simd_lane,
    uint simd_id)
{
    constexpr uint TILE_ELEMS = static_cast<uint>(TILE_M * TILE_N);
    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(p.m);
    const int N = static_cast<int>(p.n);
    const int K = static_cast<int>(p.k);
    if (block_n >= N || block_m >= M || K < TILE_K) return;

    const int M_eff = (M + TILE_M - 1) & ~(TILE_M - 1);
    const uint num_blocks = static_cast<uint>(K / TILE_K);
    threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    if (simd_id < num_blocks) {
        constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, TILE_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, TILE_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
        mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

        auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(x), dextents<int32_t, 2>(K, M_eff));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w), dextents<int32_t, 2>(K, N));
        auto tTG = tensor<threadgroup float, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
            sg_dst, extents<int32_t, TILE_N, TILE_M>());

        auto sA0 = tA.template slice<TILE_K, TILE_M>(static_cast<int>(simd_id) * TILE_K, block_m);
        auto sB0 = tB.template slice<TILE_K, TILE_N>(static_cast<int>(simd_id) * TILE_K, block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
        op_mul.run(sA0, sB0, cT);

        for (uint g = simd_id + NUM_SGS; g < num_blocks; g += NUM_SGS) {
            const int k0 = static_cast<int>(g) * TILE_K;
            auto sA = tA.template slice<TILE_K, TILE_M>(k0, block_m);
            auto sB = tB.template slice<TILE_K, TILE_N>(k0, block_n);
            op_mac.run(sA, sB, cT);
        }
        cT.store(tTG);
    } else {
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint TG_THREADS = NUM_SGS * 32u;
    const uint col = tid & static_cast<uint>(TILE_N - 1);
    const uint row0 = tid / static_cast<uint>(TILE_N);
    const uint row_step = TG_THREADS / static_cast<uint>(TILE_N);
    const uint gn = static_cast<uint>(block_n) + col;
    if (gn < p.n) {
        const float ws = scales[gn];
        for (uint r = row0; r < static_cast<uint>(TILE_M); r += row_step) {
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < p.m) {
                const uint off = r * static_cast<uint>(TILE_N) + col;
                float total = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                              (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                if (NUM_SGS == 8u) {
                    total += (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                             (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                }
                out[(size_t)gm * (size_t)p.n + (size_t)gn] = total * ws;
            }
        }
    }
}

kernel void dflash2_nax_f16_i8_16x32_f32(
    device const half* x [[buffer(0)]],
    device const int8_t* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant DFlash2NaxM16Params& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_partials[8u * 16u * 32u];
    dflash2_nax_f16_i8_static_impl<16, 32, 64, 8u>(x, w, scales, out, p, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void dflash2_nax_f16_i8_32x32_f32(
    device const half* x [[buffer(0)]],
    device const int8_t* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant DFlash2NaxM16Params& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_partials[8u * 32u * 32u];
    dflash2_nax_f16_i8_static_impl<32, 32, 64, 8u>(x, w, scales, out, p, tg_partials, tg_id, tid, simd_lane, simd_id);
}

// 7b. Fused Q + K + V Static-Slice 16x32 & 32x32 NAX W8A16 Projection (8 SGs = 256 threads/TG).
template <int TILE_M>
static inline void dflash2_nax_f16_i8_qkv_static_impl(
    device const half* x,
    device const int8_t* w_q,
    device const float* s_q,
    device const int8_t* w_k,
    device const float* s_k,
    device const int8_t* w_v,
    device const float* s_v,
    device float* out_q,
    device float* out_k,
    device float* out_v,
    constant DFlash2NaxQkvM16Params& p,
    threadgroup float* tg_partials,
    uint2 tg_id,
    uint tid,
    uint simd_lane,
    uint simd_id)
{
    constexpr int TILE_N = 32;
    constexpr int TILE_K = 64;
    constexpr uint TILE_ELEMS = static_cast<uint>(TILE_M * TILE_N);

    const uint q_blocks = p.n_q / 32u;
    const uint kv_blocks = p.n_kv / 32u;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(p.m);
    if (block_m >= M || tg_id.x >= q_blocks + 2u * kv_blocks || p.k < 64u) return;

    device const int8_t* w_ptr;
    device const float* s_ptr;
    device float* out_ptr;
    uint out_n;
    int block_n;
    if (tg_id.x < q_blocks) {
        w_ptr = w_q;
        s_ptr = s_q;
        out_ptr = out_q;
        out_n = p.n_q;
        block_n = static_cast<int>(tg_id.x) * TILE_N;
    } else if (tg_id.x < q_blocks + kv_blocks) {
        w_ptr = w_k;
        s_ptr = s_k;
        out_ptr = out_k;
        out_n = p.n_kv;
        block_n = static_cast<int>(tg_id.x - q_blocks) * TILE_N;
    } else {
        w_ptr = w_v;
        s_ptr = s_v;
        out_ptr = out_v;
        out_n = p.n_kv;
        block_n = static_cast<int>(tg_id.x - q_blocks - kv_blocks) * TILE_N;
    }

    const int N = static_cast<int>(out_n);
    const int K = static_cast<int>(p.k);
    const int M_eff = (M + TILE_M - 1) & ~(TILE_M - 1);
    const uint num_blocks = static_cast<uint>(K / TILE_K);
    threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    if (simd_id < num_blocks) {
        constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, TILE_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, TILE_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
        mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

        auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(x), dextents<int32_t, 2>(K, M_eff));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_ptr), dextents<int32_t, 2>(K, N));
        auto tTG = tensor<threadgroup float, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
            sg_dst, extents<int32_t, TILE_N, TILE_M>());

        auto sA0 = tA.template slice<TILE_K, TILE_M>(static_cast<int>(simd_id) * TILE_K, block_m);
        auto sB0 = tB.template slice<TILE_K, TILE_N>(static_cast<int>(simd_id) * TILE_K, block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
        op_mul.run(sA0, sB0, cT);

        for (uint g = simd_id + 8u; g < num_blocks; g += 8u) {
            const int k0 = static_cast<int>(g) * TILE_K;
            auto sA = tA.template slice<TILE_K, TILE_M>(k0, block_m);
            auto sB = tB.template slice<TILE_K, TILE_N>(k0, block_n);
            op_mac.run(sA, sB, cT);
        }
        cT.store(tTG);
    } else {
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = tid & 31u;
    const uint r_base = tid >> 5;
    const uint gn = static_cast<uint>(block_n) + col;
    if (gn < out_n) {
        const float s = s_ptr[gn];
        for (uint r = r_base; r < static_cast<uint>(TILE_M); r += 8u) {
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < p.m) {
                const uint off = r * 32u + col;
                const float s03 = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                                  (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                const float s47 = (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                                  (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                out_ptr[(size_t)gm * (size_t)out_n + (size_t)gn] = (s03 + s47) * s;
            }
        }
    }
}

kernel void dflash2_nax_f16_i8_qkv_16x32_f32(
    device const half* x [[buffer(0)]],
    device const int8_t* w_q [[buffer(1)]],
    device const float* s_q [[buffer(2)]],
    device const int8_t* w_k [[buffer(3)]],
    device const float* s_k [[buffer(4)]],
    device const int8_t* w_v [[buffer(5)]],
    device const float* s_v [[buffer(6)]],
    device float* out_q [[buffer(7)]],
    device float* out_k [[buffer(8)]],
    device float* out_v [[buffer(9)]],
    constant DFlash2NaxQkvM16Params& p [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_partials[8u * 16u * 32u];
    dflash2_nax_f16_i8_qkv_static_impl<16>(x, w_q, s_q, w_k, s_k, w_v, s_v, out_q, out_k, out_v, p, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void dflash2_nax_f16_i8_qkv_32x32_f32(
    device const half* x [[buffer(0)]],
    device const int8_t* w_q [[buffer(1)]],
    device const float* s_q [[buffer(2)]],
    device const int8_t* w_k [[buffer(3)]],
    device const float* s_k [[buffer(4)]],
    device const int8_t* w_v [[buffer(5)]],
    device const float* s_v [[buffer(6)]],
    device float* out_q [[buffer(7)]],
    device float* out_k [[buffer(8)]],
    device float* out_v [[buffer(9)]],
    constant DFlash2NaxQkvM16Params& p [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_partials[8u * 32u * 32u];
    dflash2_nax_f16_i8_qkv_static_impl<32>(x, w_q, s_q, w_k, s_k, w_v, s_v, out_q, out_k, out_v, p, tg_partials, tg_id, tid, simd_lane, simd_id);
}

// 7c. Single-Pass Parallel-SG Fused Gate + Up + SiLU*Mul -> FP16 Static-Slice NAX W8A16:
//     - `16x32_sg8_f16` (4 gate + 4 up SGs, TILE_K=64, 16 KiB SRAM): ~495 GB/s on M5 Max!
//     - `32x32_sg4_k128_f16` (2 gate + 2 up SGs, TILE_K=128, 16 KiB SRAM): batched M > 16!
//     - `16x64_f16` (2 gate + 2 up SGs, TILE_K=64): fallback for non-256-aligned K.
template <int TILE_M, int TILE_N, int TILE_K, uint HALF_SGS>
static inline void dflash2_nax_f16_i8_swiglu_static_impl(
    device const half* x,
    device const int8_t* w_gate,
    device const float* s_gate,
    device const int8_t* w_up,
    device const float* s_up,
    device half* out_f16,
    constant DFlash2NaxM16Params& p,
    threadgroup float* tg_partials,
    uint2 tg_id,
    uint tid,
    uint simd_lane,
    uint simd_id)
{
    constexpr uint TILE_ELEMS = static_cast<uint>(TILE_M * TILE_N);
    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(p.m);
    const int N = static_cast<int>(p.n);
    const int K = static_cast<int>(p.k);
    if (block_n >= N || block_m >= M || K < TILE_K) return;

    const int M_eff = (M + TILE_M - 1) & ~(TILE_M - 1);
    const uint num_blocks = static_cast<uint>(K / TILE_K);
    const bool is_up = (simd_id >= HALF_SGS);
    const uint local_sg = is_up ? (simd_id - HALF_SGS) : simd_id;
    device const int8_t* w_ptr = is_up ? w_up : w_gate;
    threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    if (local_sg < num_blocks) {
        constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, TILE_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, TILE_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
        mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

        auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(x), dextents<int32_t, 2>(K, M_eff));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_ptr), dextents<int32_t, 2>(K, N));
        auto tTG = tensor<threadgroup float, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
            sg_dst, extents<int32_t, TILE_N, TILE_M>());

        auto sA0 = tA.template slice<TILE_K, TILE_M>(static_cast<int>(local_sg) * TILE_K, block_m);
        auto sB0 = tB.template slice<TILE_K, TILE_N>(static_cast<int>(local_sg) * TILE_K, block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
        op_mul.run(sA0, sB0, cT);

        for (uint g = local_sg + HALF_SGS; g < num_blocks; g += HALF_SGS) {
            const int k0 = static_cast<int>(g) * TILE_K;
            auto sA = tA.template slice<TILE_K, TILE_M>(k0, block_m);
            auto sB = tB.template slice<TILE_K, TILE_N>(k0, block_n);
            op_mac.run(sA, sB, cT);
        }
        cT.store(tTG);
    } else {
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint TG_THREADS = (2u * HALF_SGS) * 32u;
    const uint col = tid & static_cast<uint>(TILE_N - 1);
    const uint row0 = tid / static_cast<uint>(TILE_N);
    const uint row_step = TG_THREADS / static_cast<uint>(TILE_N);
    const uint gn = static_cast<uint>(block_n) + col;
    if (gn < p.n) {
        const float sg = s_gate[gn];
        const float su = s_up[gn];
        for (uint r = row0; r < static_cast<uint>(TILE_M); r += row_step) {
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < p.m) {
                const uint off = r * static_cast<uint>(TILE_N) + col;
                float g_sum = tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off];
                float u_sum = tg_partials[HALF_SGS * TILE_ELEMS + off] + tg_partials[(HALF_SGS + 1u) * TILE_ELEMS + off];
                if (HALF_SGS == 4u) {
                    g_sum += tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off];
                    u_sum += tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off];
                }
                const float g = g_sum * sg;
                const float u = u_sum * su;
                out_f16[(size_t)gm * (size_t)p.n + (size_t)gn] = half((g / (1.0f + exp(-g))) * u);
            }
        }
    }
}

kernel void dflash2_nax_f16_i8_swiglu_16x64_f16(
    device const half* x [[buffer(0)]],
    device const int8_t* w_gate [[buffer(1)]],
    device const float* s_gate [[buffer(2)]],
    device const int8_t* w_up [[buffer(3)]],
    device const float* s_up [[buffer(4)]],
    device half* out_f16 [[buffer(5)]],
    constant DFlash2NaxM16Params& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_partials[4u * 16u * 64u];
    dflash2_nax_f16_i8_swiglu_static_impl<16, 64, 64, 2u>(x, w_gate, s_gate, w_up, s_up, out_f16, p, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void dflash2_nax_f16_i8_swiglu_16x32_sg8_f16(
    device const half* x [[buffer(0)]],
    device const int8_t* w_gate [[buffer(1)]],
    device const float* s_gate [[buffer(2)]],
    device const int8_t* w_up [[buffer(3)]],
    device const float* s_up [[buffer(4)]],
    device half* out_f16 [[buffer(5)]],
    constant DFlash2NaxM16Params& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_partials[8u * 16u * 32u];
    dflash2_nax_f16_i8_swiglu_static_impl<16, 32, 64, 4u>(x, w_gate, s_gate, w_up, s_up, out_f16, p, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void dflash2_nax_f16_i8_swiglu_32x32_sg4_k128_f16(
    device const half* x [[buffer(0)]],
    device const int8_t* w_gate [[buffer(1)]],
    device const float* s_gate [[buffer(2)]],
    device const int8_t* w_up [[buffer(3)]],
    device const float* s_up [[buffer(4)]],
    device half* out_f16 [[buffer(5)]],
    constant DFlash2NaxM16Params& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_partials[4u * 32u * 32u];
    dflash2_nax_f16_i8_swiglu_static_impl<32, 32, 128, 2u>(x, w_gate, s_gate, w_up, s_up, out_f16, p, tg_partials, tg_id, tid, simd_lane, simd_id);
}

// 7d. Zero-Imbalance Static-Slice W8A8 Per-Channel NAX Linear for shared HINT8-PC `lm_head`:
//     - `16x32_sg8_k64`: 8 SGs x BLOCK_K=64 (6656/64 = 104 = 8 * 13 -> 0% imbalance, ~456 GB/s!)
//     - `32x32_sg8_k64`: batched `M = 17..128` (`B=2..8` continuous batching, ~423 GB/s!)
//     - `16x32_sg4_k128`: 4 SGs x BLOCK_K=128 (retained for compatibility & parity tests)
template <int TILE_M, int BLOCK_K, uint NUM_SGS>
static inline void dflash2_nax_i8_w8a8_pc_static_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* w_i8,
    device const float* w_scales,
    device float* out,
    constant DFlash2NaxM16Params& p,
    threadgroup int32_t* tg_partials,
    uint2 tg_id,
    uint tid,
    uint simd_lane,
    uint simd_id)
{
    constexpr int TILE_N = 32;
    constexpr uint TILE_ELEMS = static_cast<uint>(TILE_M * TILE_N);
    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(p.m);
    const int N = static_cast<int>(p.n);
    const int K = static_cast<int>(p.k);
    if (block_n >= N || block_m >= M || K < BLOCK_K) return;

    const int M_eff = (M + TILE_M - 1) & ~(TILE_M - 1);
    const uint num_blocks = static_cast<uint>(K / BLOCK_K);
    threadgroup int32_t* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    if (simd_id < num_blocks) {
        constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
        mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

        auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));

        auto sA0 = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(simd_id) * BLOCK_K, block_m);
        auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(simd_id) * BLOCK_K, block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
        op_mul.run(sA0, sB0, cT);

        for (uint g = simd_id + NUM_SGS; g < num_blocks; g += NUM_SGS) {
            const int k0 = static_cast<int>(g) * BLOCK_K;
            auto sA = tA.template slice<BLOCK_K, TILE_M>(k0, block_m);
            auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
            op_mac.run(sA, sB, cT);
        }

        auto tPart = tensor<threadgroup int32_t, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
            sg_dst, extents<int32_t, TILE_N, TILE_M>());
        cT.store(tPart);
    } else {
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = tid & 31u;
    const uint row0 = tid >> 5;
    const uint gn = static_cast<uint>(block_n) + col;
    if (gn < p.n) {
        const float ws = w_scales[gn];
        for (uint r = row0; r < static_cast<uint>(TILE_M); r += NUM_SGS) {
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < p.m) {
                const uint off = r * 32u + col;
                int32_t total = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                                (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                if (NUM_SGS == 8u) {
                    total += (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                             (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                }
                out[(size_t)gm * (size_t)p.n + (size_t)gn] = float(total) * (x_scales[gm] * ws);
            }
        }
    }
}

kernel void dflash2_nax_i8_w8a8_pc_16x32_sg4_k128_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant DFlash2NaxM16Params& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup int32_t tg_partials[4u * 16u * 32u];
    dflash2_nax_i8_w8a8_pc_static_impl<16, 128, 4u>(x_i8, x_scales, w_i8, w_scales, out, p, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void dflash2_nax_i8_w8a8_pc_16x32_sg8_k64_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant DFlash2NaxM16Params& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup int32_t tg_partials[8u * 16u * 32u];
    dflash2_nax_i8_w8a8_pc_static_impl<16, 64, 8u>(x_i8, x_scales, w_i8, w_scales, out, p, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void dflash2_nax_i8_w8a8_pc_32x32_sg8_k64_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant DFlash2NaxM16Params& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup int32_t tg_partials[8u * 32u * 32u];
    dflash2_nax_i8_w8a8_pc_static_impl<32, 64, 8u>(x_i8, x_scales, w_i8, w_scales, out, p, tg_partials, tg_id, tid, simd_lane, simd_id);
}
#endif

// ---------------------------------------------------------------------------
// 8. Fast 4-SG (1 SG/row) Vectorized `char4` GEMV for Small-M (M = 1..4) Ingest
//    Slashes huge-K `fc` (`K=33280`) latency ~1.6x vs generic per-row/small-M!
// ---------------------------------------------------------------------------
kernel void dflash2_gemv_i8_smallm_f32(
    device const float* x [[buffer(0)]],
    device const int8_t* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant DFlash2NaxM16Params& p [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_x * 4u + simd_id;
    if (row >= p.n || p.m == 0u || p.m > 4u) return;

    const uint k4 = p.k >> 2;
    device const char4* w4 = reinterpret_cast<device const char4*>(w + (size_t)row * (size_t)p.k);
    device const float4* x0 = reinterpret_cast<device const float4*>(x);
    device const float4* x1 = (p.m > 1u) ? reinterpret_cast<device const float4*>(x + (size_t)p.k) : x0;
    device const float4* x2 = (p.m > 2u) ? reinterpret_cast<device const float4*>(x + 2u * (size_t)p.k) : x0;
    device const float4* x3 = (p.m > 3u) ? reinterpret_cast<device const float4*>(x + 3u * (size_t)p.k) : x0;

    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    float4 a2 = float4(0.0f);
    float4 a3 = float4(0.0f);

    if (p.m == 1u) {
        if ((p.k & 7u) == 0u) {
            const uint k8 = p.k >> 3;
            for (uint i = simd_lane; i < k8; i += 32u) {
                const uint i2 = i << 1;
                const float4 wa = float4(w4[i2]);
                const float4 wb = float4(w4[i2 + 1u]);
                a0 = fma(wa, x0[i2], a0);
                a0 = fma(wb, x0[i2 + 1u], a0);
            }
        } else {
            for (uint i = simd_lane; i < k4; i += 32u) {
                const float4 wf = float4(w4[i]);
                a0 = fma(wf, x0[i], a0);
            }
        }
    } else if (p.m == 2u) {
        for (uint i = simd_lane; i < k4; i += 32u) {
            const float4 wf = float4(w4[i]);
            a0 = fma(wf, x0[i], a0);
            a1 = fma(wf, x1[i], a1);
        }
    } else if (p.m == 3u) {
        for (uint i = simd_lane; i < k4; i += 32u) {
            const float4 wf = float4(w4[i]);
            a0 = fma(wf, x0[i], a0);
            a1 = fma(wf, x1[i], a1);
            a2 = fma(wf, x2[i], a2);
        }
    } else {
        for (uint i = simd_lane; i < k4; i += 32u) {
            const float4 wf = float4(w4[i]);
            a0 = fma(wf, x0[i], a0);
            a1 = fma(wf, x1[i], a1);
            a2 = fma(wf, x2[i], a2);
            a3 = fma(wf, x3[i], a3);
        }
    }

    const float s = scales[row];
    const float s0 = simd_sum((a0.x + a0.y) + (a0.z + a0.w));
    if (simd_lane == 0u) out[row] = s0 * s;
    if (p.m > 1u) {
        const float s1 = simd_sum((a1.x + a1.y) + (a1.z + a1.w));
        if (simd_lane == 0u) out[(size_t)p.n + (size_t)row] = s1 * s;
    }
    if (p.m > 2u) {
        const float s2 = simd_sum((a2.x + a2.y) + (a2.z + a2.w));
        if (simd_lane == 0u) out[2u * (size_t)p.n + (size_t)row] = s2 * s;
    }
    if (p.m > 3u) {
        const float s3 = simd_sum((a3.x + a3.y) + (a3.z + a3.w));
        if (simd_lane == 0u) out[3u * (size_t)p.n + (size_t)row] = s3 * s;
    }
}
