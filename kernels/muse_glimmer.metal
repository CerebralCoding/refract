#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define MUSE_HAS_MPP_NAX 1
#else
#define MUSE_HAS_MPP_NAX 0
#endif
using namespace metal;

static inline float refract_safe_inv_scale_i8(float amax) {
    return (amax > 0.0f && isfinite(amax)) ? precise::divide(127.0f, max(amax, 1e-20f)) : 0.0f;
}

// ============================================================================
// Muse Glimmer 1.5 Metal 4 Compute Kernels
//   - Affine-U8-G64 token embed + scaleless RMSNorm (`embed_norm`)
//   - Fused QK scaleless RMSNorm + qk_scale_factor + optional half-split RoPE + KV write (F32 & I8-G64, circular SWA / full)
//   - Causal GQA SDPA (prefill + split-K decode + reduce) for both circular SWA-2048 & global NoPE
//   - Post-norm (`post_norm_eps = 1e-8`) + residual add
//   - Final logit `output_multiplier` + tanh `final_logit_softcapping`
//   - Multimodal image embedding scatter (`<|patch|>`) + DFlash-2 tap copy
//   - Vision Tower (ViT-G/14 + ij bilinear pos_embed + 1-indexed 2D RoPE + 32x32 window/full SDPA + exact GELU + pixel shuffle)
//   - GPU BF16 -> HINT8-PC converter kernel (signed 256-pt FWHT + per-channel int8 quantization)
// ============================================================================

inline float bf16_bits_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float hadamard_sign_f32(uint col, uint seed) {
    uint h = (col ^ seed) * 0x9E3779B1u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) != 0u ? -1.0f : 1.0f;
}

inline void fwht256_simd32(thread float (&v)[8], uint lane) {
    // 3 in-thread butterfly stages (strides 1, 2, 4)
    for (uint i = 0; i < 8; i += 2) {
        float a = v[i];
        float b = v[i + 1];
        v[i] = a + b;
        v[i + 1] = a - b;
    }
    for (uint i = 0; i < 8; i += 4) {
        for (uint j = 0; j < 2; ++j) {
            float a = v[i + j];
            float b = v[i + j + 2];
            v[i + j] = a + b;
            v[i + j + 2] = a - b;
        }
    }
    for (uint j = 0; j < 4; ++j) {
        float a = v[j];
        float b = v[j + 4];
        v[j] = a + b;
        v[j + 4] = a - b;
    }
    // 5 cross-lane butterfly stages (strides 1, 2, 4, 8, 16 across 32 lanes)
    for (uint step = 1; step < 32; step <<= 1) {
        bool upper = (lane & step) != 0u;
        for (uint j = 0; j < 8; ++j) {
            float peer = simd_shuffle_xor(v[j], ushort(step));
            v[j] = upper ? (peer - v[j]) : (v[j] + peer);
        }
    }
    for (uint j = 0; j < 8; ++j) {
        v[j] *= 0.0625f;
    }
}

// High-accuracy erf(x) (max error < 1.5e-7 across all finite float) for exact GELU parity.
inline float erf_approx(float x) {
    float ax = fabs(x);
    if (ax >= 6.0f) return x >= 0.0f ? 1.0f : -1.0f;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float r = 1.0f - poly * exp(-ax * ax);
    return x >= 0.0f ? r : -r;
}

// ============================================================================
// 1. Token Embedding Lookup (Affine-U8-G64) + Scaleless RMSNorm (`embed_norm`)
// ============================================================================

struct MuseEmbedParams {
    uint seq_len;
    uint hidden_size;
    uint groups;
    float eps;
};

kernel void muse_embed_a8g64_norm(
    device const uint* token_ids [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const ushort* scales_bf16 [[buffer(2)]],
    device const ushort* biases_bf16 [[buffer(3)]],
    device float* out_h [[buffer(4)]],
    constant MuseEmbedParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.seq_len) return;
    uint tok = token_ids[row];
    ulong w_base = ulong(tok) * ulong(p.hidden_size);
    ulong g_base = ulong(tok) * ulong(p.groups);
    ulong o_base = ulong(row) * ulong(p.hidden_size);

    float sum_sq = 0.0f;
    if ((p.hidden_size & 3u) == 0u) {
        const uint n4 = p.hidden_size >> 2;
        device const uchar4* w4 = reinterpret_cast<device const uchar4*>(w_u8 + w_base);
        device float4* o4 = reinterpret_cast<device float4*>(out_h + o_base);
        for (uint i = tid; i < n4; i += tg_size) {
            uint g = i >> 4;
            float s = bf16_bits_to_f32(scales_bf16[g_base + g]);
            float b = bf16_bits_to_f32(biases_bf16[g_base + g]);
            float4 v = fma(float4(w4[i]), s, b);
            o4[i] = v;
            sum_sq += dot(v, v);
        }
    } else {
        for (uint c = tid; c < p.hidden_size; c += tg_size) {
            uint g = c >> 6;
            float s = bf16_bits_to_f32(scales_bf16[g_base + g]);
            float b = bf16_bits_to_f32(biases_bf16[g_base + g]);
            float v = float(w_u8[w_base + c]) * s + b;
            out_h[o_base + c] = v;
            sum_sq += v * v;
        }
    }

    threadgroup float smem[32];
    float sg_sum = simd_sum(sum_sq);
    uint sg_id = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) smem[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sgs = (tg_size + 31u) >> 5;
    float total_sq = 0.0f;
    if (sg_id == 0u) {
        float val = (lane < num_sgs) ? smem[lane] : 0.0f;
        total_sq = simd_sum(val);
        if (lane == 0u) smem[0] = rsqrt(total_sq / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = smem[0];

    if ((p.hidden_size & 3u) == 0u) {
        const uint n4 = p.hidden_size >> 2;
        device float4* o4 = reinterpret_cast<device float4*>(out_h + o_base);
        for (uint i = tid; i < n4; i += tg_size) {
            o4[i] *= inv_rms;
        }
    } else {
        for (uint c = tid; c < p.hidden_size; c += tg_size) {
            out_h[o_base + c] *= inv_rms;
        }
    }
}

// Scatter pre-normalized image embeddings into `<|patch|>` slots of `out_h`.
struct MuseScatterParams {
    uint num_slots;
    uint hidden_size;
    uint _pad0;
    uint _pad1;
};

kernel void muse_scatter_vision_embeds(
    device const uint* slot_indices [[buffer(0)]],
    device const float* img_embeds [[buffer(1)]],
    device float* hidden [[buffer(2)]],
    constant MuseScatterParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint idx = gid.y;
    if (idx >= p.num_slots || col >= p.hidden_size) return;
    uint dst_row = slot_indices[idx];
    hidden[ulong(dst_row) * ulong(p.hidden_size) + col] = img_embeds[ulong(idx) * ulong(p.hidden_size) + col];
}

// Gather arbitrary non-contiguous rows from `src_h` into contiguous `dst_h` (used by packed batch prefill lm_head).
kernel void muse_gather_rows_f32(
    device const float* src_h [[buffer(0)]],
    device const uint* row_indices [[buffer(1)]],
    device float* dst_h [[buffer(2)]],
    constant MuseScatterParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint idx = gid.y;
    if (idx >= p.num_slots) return;
    const uint src_row = row_indices[idx];
    if ((p.hidden_size & 3u) == 0u) {
        const uint c4 = gid.x;
        const uint n4 = p.hidden_size >> 2;
        if (c4 >= n4) return;
        device const float4* s4 = reinterpret_cast<device const float4*>(src_h + ulong(src_row) * ulong(p.hidden_size));
        device float4* d4 = reinterpret_cast<device float4*>(dst_h + ulong(idx) * ulong(p.hidden_size));
        d4[c4] = s4[c4];
    } else {
        const uint col = gid.x;
        if (col >= p.hidden_size) return;
        dst_h[ulong(idx) * ulong(p.hidden_size) + ulong(col)] = src_h[ulong(src_row) * ulong(p.hidden_size) + ulong(col)];
    }
}

// ============================================================================
// 2. Fused QK Scaleless RMSNorm + qk_scale_factor + Optional Half-Split RoPE + KV Write
//    Supports F32 (kv_fmt=0), INT8-G64 (kv_fmt=1), and Asymmetric Q4-G32 (kv_fmt=2).
//    Zero-SMEM, zero-barrier float4 fast path for head_dim == 128!
// ============================================================================

struct MuseQkRopeKvParams {
    uint seq_len;
    uint start_pos;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint kv_cap;        // ring size for SWA, or padded max_seq for global
    uint is_sliding;    // 1 = circular ring (pos % kv_cap), 0 = linear (pos)
    uint kv_fmt;        // 0 = F32, 1 = I8-G64, 2 = Q4-G32
    float rms_eps;
    float qk_scale;
    float rope_theta;   // > 0.0 => apply half-split RoPE, <= 0.0 => NoPE
    uint kv_cap_mask;   // (kv_cap - 1) if power of two, else 0
};

kernel void muse_qk_norm_rope_kv_write(
    device float* q_buf [[buffer(0)]],        // [seq_len, n_heads * head_dim]
    device float* k_buf [[buffer(1)]],        // [seq_len, n_kv_heads * head_dim]
    device const float* v_buf [[buffer(2)]],  // [seq_len, n_kv_heads * head_dim]
    device uchar* k_cache [[buffer(3)]],      // [n_kv, kv_cap, head_dim (f32/i8) or head_dim/2 (q4)]
    device uchar* v_cache [[buffer(4)]],      // [n_kv, kv_cap, head_dim (f32/i8) or head_dim/2 (q4)]
    device half* k_scales [[buffer(5)]],      // [n_kv, kv_cap, n_groups] (i8: half, q4: half2{scale,min})
    device half* v_scales [[buffer(6)]],      // [n_kv, kv_cap, n_groups] (i8: half, q4: half2{scale,min})
    device const float* rope_inv_freq [[buffer(7)]], // [head_dim / 2] precomputed FP64-rounded inv_freq
    constant MuseQkRopeKvParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint head_idx = tg_pos.x;
    const uint tok_idx = tg_pos.y;
    if (tok_idx >= p.seq_len) return;
    const uint total_heads = p.n_heads + p.n_kv_heads;
    if (head_idx >= total_heads) return;

    const uint hd = p.head_dim;
    const uint abs_pos = p.start_pos + tok_idx;
    const bool is_q = (head_idx < p.n_heads);

    // Zero-SMEM, zero-barrier, 100% coalesced register-resident fast path for head_dim == 128!
    if (hd == 128u) {
        if (is_q) {
            const ulong q_off = (ulong(tok_idx) * ulong(p.n_heads) + ulong(head_idx)) * 128ul;
            device float4* q4_ptr = reinterpret_cast<device float4*>(q_buf + q_off);
            float4 qv = q4_ptr[tid];
            const float total_sq = simd_sum(dot(qv, qv));
            const float scale = rsqrt(total_sq * (1.0f / 128.0f) + p.rms_eps) * p.qk_scale;
            qv *= scale;
            if (p.rope_theta > 0.0f) {
                const float4 peer = float4(
                    simd_shuffle_xor(qv.x, 16u),
                    simd_shuffle_xor(qv.y, 16u),
                    simd_shuffle_xor(qv.z, 16u),
                    simd_shuffle_xor(qv.w, 16u));
                const bool hi_half = (tid >= 16u);
                const float4 x0 = hi_half ? peer : qv;
                const float4 x1 = hi_half ? qv : peer;
                const float4 inv_f = reinterpret_cast<device const float4*>(rope_inv_freq)[tid & 15u];
                const float4 ang = float(abs_pos) * inv_f;
                float c0, c1, c2, c3;
                const float s0 = sincos(ang.x, c0);
                const float s1 = sincos(ang.y, c1);
                const float s2 = sincos(ang.z, c2);
                const float s3 = sincos(ang.w, c3);
                const float4 cv = float4(c0, c1, c2, c3);
                const float4 sv = float4(s0, s1, s2, s3);
                qv = hi_half ? fma(x0, sv, x1 * cv) : fma(x0, cv, -x1 * sv);
            }
            q4_ptr[tid] = qv;
            return;
        }

        const uint kvi = head_idx - p.n_heads;
        const ulong kv_src_off = (ulong(tok_idx) * ulong(p.n_kv_heads) + ulong(kvi)) * 128ul;
        float4 kv = reinterpret_cast<device const float4*>(k_buf + kv_src_off)[tid];
        const float4 vv = reinterpret_cast<device const float4*>(v_buf + kv_src_off)[tid];

        const float total_sq = simd_sum(dot(kv, kv));
        const float inv_rms = rsqrt(total_sq * (1.0f / 128.0f) + p.rms_eps);
        kv *= inv_rms;
        if (p.rope_theta > 0.0f) {
            const float4 peer = float4(
                simd_shuffle_xor(kv.x, 16u),
                simd_shuffle_xor(kv.y, 16u),
                simd_shuffle_xor(kv.z, 16u),
                simd_shuffle_xor(kv.w, 16u));
            const bool hi_half = (tid >= 16u);
            const float4 x0 = hi_half ? peer : kv;
            const float4 x1 = hi_half ? kv : peer;
            const float4 inv_f = reinterpret_cast<device const float4*>(rope_inv_freq)[tid & 15u];
            const float4 ang = float(abs_pos) * inv_f;
            float c0, c1, c2, c3;
            const float s0 = sincos(ang.x, c0);
            const float s1 = sincos(ang.y, c1);
            const float s2 = sincos(ang.z, c2);
            const float s3 = sincos(ang.w, c3);
            const float4 cv = float4(c0, c1, c2, c3);
            const float4 sv = float4(s0, s1, s2, s3);
            kv = hi_half ? fma(x0, sv, x1 * cv) : fma(x0, cv, -x1 * sv);
        }

        const uint slot = (p.is_sliding != 0u)
            ? ((p.kv_cap_mask != 0u) ? (abs_pos & p.kv_cap_mask) : (abs_pos % p.kv_cap))
            : abs_pos;
        const ulong tok_cache = ulong(kvi) * ulong(p.kv_cap) + ulong(slot);

        if (p.kv_fmt == 0u) {
            reinterpret_cast<device float4*>(k_cache)[tok_cache * 32ul + ulong(tid)] = kv;
            reinterpret_cast<device float4*>(v_cache)[tok_cache * 32ul + ulong(tid)] = vv;
        } else if (p.kv_fmt == 1u) {
            // Symmetric INT8 Group-64: lanes 0..15 = group 0, lanes 16..31 = group 1
            float ka = max(max(fabs(kv.x), fabs(kv.y)), max(fabs(kv.z), fabs(kv.w)));
            float va = max(max(fabs(vv.x), fabs(vv.y)), max(fabs(vv.z), fabs(vv.w)));
            ka = max(ka, simd_shuffle_xor(ka, 8u));
            ka = max(ka, simd_shuffle_xor(ka, 4u));
            ka = max(ka, simd_shuffle_xor(ka, 2u));
            ka = max(ka, simd_shuffle_xor(ka, 1u));
            va = max(va, simd_shuffle_xor(va, 8u));
            va = max(va, simd_shuffle_xor(va, 4u));
            va = max(va, simd_shuffle_xor(va, 2u));
            va = max(va, simd_shuffle_xor(va, 1u));
            const float ks = (ka > 0.0f) ? (ka / 127.0f) : 1.0f;
            const float vs = (va > 0.0f) ? (va / 127.0f) : 1.0f;
            const float inv_ks = refract_safe_inv_scale_i8(ka);
            const float inv_vs = refract_safe_inv_scale_i8(va);
            if ((tid & 15u) == 0u) {
                const uint g = tid >> 4;
                k_scales[tok_cache * 2ul + ulong(g)] = half(ks);
                v_scales[tok_cache * 2ul + ulong(g)] = half(vs);
            }
            reinterpret_cast<device char4*>(k_cache)[tok_cache * 32ul + ulong(tid)] =
                char4(clamp(rint(kv * inv_ks), float4(-127.0f), float4(127.0f)));
            reinterpret_cast<device char4*>(v_cache)[tok_cache * 32ul + ulong(tid)] =
                char4(clamp(rint(vv * inv_vs), float4(-127.0f), float4(127.0f)));
        } else {
            // Asymmetric Q4 Group-32: 4 groups of 8 lanes each -> 1 coalesced ushort + half2{scale, min}
            float kmin = min(min(kv.x, kv.y), min(kv.z, kv.w));
            float kmax = max(max(kv.x, kv.y), max(kv.z, kv.w));
            float vmin = min(min(vv.x, vv.y), min(vv.z, vv.w));
            float vmax = max(max(vv.x, vv.y), max(vv.z, vv.w));
            kmin = min(kmin, simd_shuffle_xor(kmin, 4u));
            kmin = min(kmin, simd_shuffle_xor(kmin, 2u));
            kmin = min(kmin, simd_shuffle_xor(kmin, 1u));
            kmax = max(kmax, simd_shuffle_xor(kmax, 4u));
            kmax = max(kmax, simd_shuffle_xor(kmax, 2u));
            kmax = max(kmax, simd_shuffle_xor(kmax, 1u));
            vmin = min(vmin, simd_shuffle_xor(vmin, 4u));
            vmin = min(vmin, simd_shuffle_xor(vmin, 2u));
            vmin = min(vmin, simd_shuffle_xor(vmin, 1u));
            vmax = max(vmax, simd_shuffle_xor(vmax, 4u));
            vmax = max(vmax, simd_shuffle_xor(vmax, 2u));
            vmax = max(vmax, simd_shuffle_xor(vmax, 1u));

            const half kmin_h = half(kmin);
            const float kmin_f = float(kmin_h);
            const half ks_h = half(max(0.0f, kmax - kmin_f) * (1.0f / 15.0f));
            const float ks_f = float(ks_h);
            const float inv_ks = (ks_f > 0.0f) ? (1.0f / ks_f) : 0.0f;

            const half vmin_h = half(vmin);
            const float vmin_f = float(vmin_h);
            const half vs_h = half(max(0.0f, vmax - vmin_f) * (1.0f / 15.0f));
            const float vs_f = float(vs_h);
            const float inv_vs = (vs_f > 0.0f) ? (1.0f / vs_f) : 0.0f;

            if ((tid & 7u) == 0u) {
                const uint g = tid >> 3;
                reinterpret_cast<device half2*>(k_scales)[tok_cache * 4ul + ulong(g)] = half2(ks_h, kmin_h);
                reinterpret_cast<device half2*>(v_scales)[tok_cache * 4ul + ulong(g)] = half2(vs_h, vmin_h);
            }
            const uint4 kq = uint4(clamp(rint((kv - kmin_f) * inv_ks), float4(0.0f), float4(15.0f)));
            const uint4 vq = uint4(clamp(rint((vv - vmin_f) * inv_vs), float4(0.0f), float4(15.0f)));
            reinterpret_cast<device ushort*>(k_cache)[tok_cache * 32ul + ulong(tid)] =
                ushort(kq.x | (kq.y << 4) | (kq.z << 8) | (kq.w << 12));
            reinterpret_cast<device ushort*>(v_cache)[tok_cache * 32ul + ulong(tid)] =
                ushort(vq.x | (vq.y << 4) | (vq.z << 8) | (vq.w << 12));
        }
        return;
    }

    // Generic path for head_dim != 128 (e.g. head_dim = 64 in unit tests)
    const uint half_hd = hd >> 1;
    threadgroup float vec[256];

    if (is_q) {
        const ulong q_off = (ulong(tok_idx) * ulong(p.n_heads) + ulong(head_idx)) * ulong(hd);
        float sum_sq = 0.0f;
        for (uint j = tid; j < hd; j += 32u) {
            float val = q_buf[q_off + j];
            vec[j] = val;
            sum_sq += val * val;
        }
        float total_sq = simd_sum(sum_sq);
        float scale = rsqrt(total_sq / float(hd) + p.rms_eps) * p.qk_scale;
        for (uint j = tid; j < hd; j += 32u) {
            vec[j] *= scale;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (p.rope_theta > 0.0f) {
            for (uint i = tid; i < half_hd; i += 32u) {
                float angle = float(abs_pos) * rope_inv_freq[i];
                float c;
                float s = sincos(angle, c);
                float x0 = vec[i];
                float x1 = vec[i + half_hd];
                q_buf[q_off + i] = x0 * c - x1 * s;
                q_buf[q_off + i + half_hd] = x0 * s + x1 * c;
            }
        } else {
            for (uint j = tid; j < hd; j += 32u) {
                q_buf[q_off + j] = vec[j];
            }
        }
        return;
    }

    const uint kvi = head_idx - p.n_heads;
    const ulong kv_src_off = (ulong(tok_idx) * ulong(p.n_kv_heads) + ulong(kvi)) * ulong(hd);

    float sum_sq = 0.0f;
    for (uint j = tid; j < hd; j += 32u) {
        float val = k_buf[kv_src_off + j];
        vec[j] = val;
        sum_sq += val * val;
    }
    float total_sq = simd_sum(sum_sq);
    float inv_rms = rsqrt(total_sq / float(hd) + p.rms_eps);
    for (uint j = tid; j < hd; j += 32u) {
        vec[j] *= inv_rms;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float k_out[256];
    if (p.rope_theta > 0.0f) {
        for (uint i = tid; i < half_hd; i += 32u) {
            float angle = float(abs_pos) * rope_inv_freq[i];
            float c;
            float s = sincos(angle, c);
            float x0 = vec[i];
            float x1 = vec[i + half_hd];
            k_out[i] = x0 * c - x1 * s;
            k_out[i + half_hd] = x0 * s + x1 * c;
        }
    } else {
        for (uint j = tid; j < hd; j += 32u) {
            k_out[j] = vec[j];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint slot = (p.is_sliding != 0u)
        ? ((p.kv_cap_mask != 0u) ? (abs_pos & p.kv_cap_mask) : (abs_pos % p.kv_cap))
        : abs_pos;
    const ulong tok_cache = ulong(kvi) * ulong(p.kv_cap) + ulong(slot);

    if (p.kv_fmt == 0u) {
        device float* kc_f32 = reinterpret_cast<device float*>(k_cache);
        device float* vc_f32 = reinterpret_cast<device float*>(v_cache);
        const ulong cache_idx = tok_cache * ulong(hd);
        for (uint j = tid; j < hd; j += 32u) {
            kc_f32[cache_idx + j] = k_out[j];
            vc_f32[cache_idx + j] = v_buf[kv_src_off + j];
        }
    } else if (p.kv_fmt == 1u) {
        const uint n_groups = (hd + 63u) >> 6;
        device char* kc_i8 = reinterpret_cast<device char*>(k_cache);
        device char* vc_i8 = reinterpret_cast<device char*>(v_cache);
        const ulong cache_idx = tok_cache * ulong(hd);
        const ulong sc_base = tok_cache * ulong(n_groups);

        for (uint g = 0; g < n_groups; ++g) {
            uint g_start = g << 6;
            uint g_end = min(g_start + 64u, hd);
            float k_amax = 0.0f;
            float v_amax = 0.0f;
            for (uint j = g_start + tid; j < g_end; j += 32u) {
                k_amax = max(k_amax, fabs(k_out[j]));
                v_amax = max(v_amax, fabs(v_buf[kv_src_off + j]));
            }
            k_amax = simd_max(k_amax);
            v_amax = simd_max(v_amax);
            float ks = (k_amax > 0.0f) ? (k_amax / 127.0f) : 1.0f;
            float vs = (v_amax > 0.0f) ? (v_amax / 127.0f) : 1.0f;
            float inv_ks = refract_safe_inv_scale_i8(k_amax);
            float inv_vs = refract_safe_inv_scale_i8(v_amax);
            if (tid == 0u) {
                k_scales[sc_base + g] = half(ks);
                v_scales[sc_base + g] = half(vs);
            }
            for (uint j = g_start + tid; j < g_end; j += 32u) {
                kc_i8[cache_idx + j] = char(clamp(rint(k_out[j] * inv_ks), -127.0f, 127.0f));
                vc_i8[cache_idx + j] = char(clamp(rint(v_buf[kv_src_off + j] * inv_vs), -127.0f, 127.0f));
            }
        }
    } else {
        // Asymmetric Q4 Group-32 generic path (matches hd==128 nibble & half2 layout bit-for-bit)
        const uint n_groups = (hd + 31u) >> 5;
        const ulong byte_row = tok_cache * ulong(hd >> 1);
        const ulong sc_base = tok_cache * ulong(n_groups);
        device half2* ks2 = reinterpret_cast<device half2*>(k_scales);
        device half2* vs2 = reinterpret_cast<device half2*>(v_scales);
        for (uint g = 0; g < n_groups; ++g) {
            const uint d = (g << 5) + tid;
            const bool valid = (d < hd);
            const float kv_val = valid ? k_out[d] : 0.0f;
            const float vv_val = valid ? v_buf[kv_src_off + d] : 0.0f;
            const float kmin = simd_min(valid ? kv_val : FLT_MAX);
            const float kmax = simd_max(valid ? kv_val : -FLT_MAX);
            const float vmin = simd_min(valid ? vv_val : FLT_MAX);
            const float vmax = simd_max(valid ? vv_val : -FLT_MAX);

            const half kmin_h = half(kmin);
            const float kmin_f = float(kmin_h);
            const half ks_h = half(max(0.0f, kmax - kmin_f) * (1.0f / 15.0f));
            const float ks_f = float(ks_h);
            const float inv_ks = (ks_f > 0.0f) ? (1.0f / ks_f) : 0.0f;

            const half vmin_h = half(vmin);
            const float vmin_f = float(vmin_h);
            const half vs_h = half(max(0.0f, vmax - vmin_f) * (1.0f / 15.0f));
            const float vs_f = float(vs_h);
            const float inv_vs = (vs_f > 0.0f) ? (1.0f / vs_f) : 0.0f;

            const uint kq_lo = valid ? uint(clamp(rint((kv_val - kmin_f) * inv_ks), 0.0f, 15.0f)) : 0u;
            const uint kq_hi = simd_shuffle_xor(kq_lo, 1u);
            const uint vq_lo = valid ? uint(clamp(rint((vv_val - vmin_f) * inv_vs), 0.0f, 15.0f)) : 0u;
            const uint vq_hi = simd_shuffle_xor(vq_lo, 1u);

            if (tid == 0u) {
                ks2[sc_base + ulong(g)] = half2(ks_h, kmin_h);
                vs2[sc_base + ulong(g)] = half2(vs_h, vmin_h);
            }
            if ((tid & 1u) == 0u && valid) {
                const ulong b_idx = byte_row + ulong((g << 4) + (tid >> 1));
                k_cache[b_idx] = uchar(kq_lo | (kq_hi << 4));
                v_cache[b_idx] = uchar(vq_lo | (vq_hi << 4));
            }
        }
    }
}

// Variant of `muse_qk_norm_rope_kv_write` for `head_dim == 128` prefill128:
// Writes pre-scaled `half4` Q directly in `[n_kv_heads, seq_len * gqa, 128]` (2x less Q DRAM write, 0 extra dispatches!).
kernel void muse_qk_norm_rope_kv_write_q16(
    device const float* q_buf [[buffer(0)]],  // [seq_len, n_heads * 128]
    device const float* k_buf [[buffer(1)]],  // [seq_len, n_kv_heads * 128]
    device const float* v_buf [[buffer(2)]],  // [seq_len, n_kv_heads * 128]
    device half* q_half_gqa [[buffer(3)]],    // [n_kv_heads, seq_len * gqa, 128]
    device uchar* k_cache [[buffer(4)]],      // [n_kv, kv_cap, 128 (f32/i8) or 64 (q4)]
    device uchar* v_cache [[buffer(5)]],      // [n_kv, kv_cap, 128 (f32/i8) or 64 (q4)]
    device half* k_scales [[buffer(6)]],      // [n_kv, kv_cap, n_groups]
    device half* v_scales [[buffer(7)]],      // [n_kv, kv_cap, n_groups]
    device const float* rope_inv_freq [[buffer(8)]], // [64]
    constant MuseQkRopeKvParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint head_idx = tg_pos.x;
    const uint tok_idx = tg_pos.y;
    if (tok_idx >= p.seq_len) return;
    const uint total_heads = p.n_heads + p.n_kv_heads;
    if (head_idx >= total_heads) return;

    const uint abs_pos = p.start_pos + tok_idx;
    if (head_idx < p.n_heads) {
        const ulong q_off = (ulong(tok_idx) * ulong(p.n_heads) + ulong(head_idx)) * 128ul;
        float4 qv = reinterpret_cast<device const float4*>(q_buf + q_off)[tid];
        const float total_sq = simd_sum(dot(qv, qv));
        // Pre-scale by qk_scale * (1/sqrt(128)) * log2(e) for direct NAX exp2() SDPA!
        constexpr float inv_sqrt128_log2e = 0.08838834764831845f * M_LOG2E_F;
        const float scale = rsqrt(total_sq * (1.0f / 128.0f) + p.rms_eps) * (p.qk_scale * inv_sqrt128_log2e);
        qv *= scale;
        if (p.rope_theta > 0.0f) {
            const float4 peer = float4(
                simd_shuffle_xor(qv.x, 16u),
                simd_shuffle_xor(qv.y, 16u),
                simd_shuffle_xor(qv.z, 16u),
                simd_shuffle_xor(qv.w, 16u));
            const bool hi_half = (tid >= 16u);
            const float4 x0 = hi_half ? peer : qv;
            const float4 x1 = hi_half ? qv : peer;
            const float4 inv_f = reinterpret_cast<device const float4*>(rope_inv_freq)[tid & 15u];
            const float4 ang = float(abs_pos) * inv_f;
            float c0, c1, c2, c3;
            const float s0 = sincos(ang.x, c0);
            const float s1 = sincos(ang.y, c1);
            const float s2 = sincos(ang.z, c2);
            const float s3 = sincos(ang.w, c3);
            const float4 cv = float4(c0, c1, c2, c3);
            const float4 sv = float4(s0, s1, s2, s3);
            qv = hi_half ? fma(x0, sv, x1 * cv) : fma(x0, cv, -x1 * sv);
        }
        const uint gqa = p.n_heads / p.n_kv_heads;
        const uint kvi = head_idx / gqa;
        const uint h_in_g = head_idx - kvi * gqa;
        const ulong dst_row = (ulong(kvi) * ulong(p.seq_len) + ulong(tok_idx)) * ulong(gqa) + ulong(h_in_g);
        reinterpret_cast<device half4*>(q_half_gqa)[dst_row * 32ul + ulong(tid)] = half4(qv);
        return;
    }

    const uint kvi = head_idx - p.n_heads;
    const ulong kv_src_off = (ulong(tok_idx) * ulong(p.n_kv_heads) + ulong(kvi)) * 128ul;
    float4 kv = reinterpret_cast<device const float4*>(k_buf + kv_src_off)[tid];
    const float4 vv = reinterpret_cast<device const float4*>(v_buf + kv_src_off)[tid];

    const float total_sq = simd_sum(dot(kv, kv));
    const float inv_rms = rsqrt(total_sq * (1.0f / 128.0f) + p.rms_eps);
    kv *= inv_rms;
    if (p.rope_theta > 0.0f) {
        const float4 peer = float4(
            simd_shuffle_xor(kv.x, 16u),
            simd_shuffle_xor(kv.y, 16u),
            simd_shuffle_xor(kv.z, 16u),
            simd_shuffle_xor(kv.w, 16u));
        const bool hi_half = (tid >= 16u);
        const float4 x0 = hi_half ? peer : kv;
        const float4 x1 = hi_half ? kv : peer;
        const float4 inv_f = reinterpret_cast<device const float4*>(rope_inv_freq)[tid & 15u];
        const float4 ang = float(abs_pos) * inv_f;
        float c0, c1, c2, c3;
        const float s0 = sincos(ang.x, c0);
        const float s1 = sincos(ang.y, c1);
        const float s2 = sincos(ang.z, c2);
        const float s3 = sincos(ang.w, c3);
        const float4 cv = float4(c0, c1, c2, c3);
        const float4 sv = float4(s0, s1, s2, s3);
        kv = hi_half ? fma(x0, sv, x1 * cv) : fma(x0, cv, -x1 * sv);
    }

    const uint slot = (p.is_sliding != 0u)
        ? ((p.kv_cap_mask != 0u) ? (abs_pos & p.kv_cap_mask) : (abs_pos % p.kv_cap))
        : abs_pos;
    const ulong tok_cache = ulong(kvi) * ulong(p.kv_cap) + ulong(slot);

    if (p.kv_fmt == 0u) {
        reinterpret_cast<device float4*>(k_cache)[tok_cache * 32ul + ulong(tid)] = kv;
        reinterpret_cast<device float4*>(v_cache)[tok_cache * 32ul + ulong(tid)] = vv;
    } else if (p.kv_fmt == 1u) {
        float ka = max(max(fabs(kv.x), fabs(kv.y)), max(fabs(kv.z), fabs(kv.w)));
        float va = max(max(fabs(vv.x), fabs(vv.y)), max(fabs(vv.z), fabs(vv.w)));
        ka = max(ka, simd_shuffle_xor(ka, 8u));
        ka = max(ka, simd_shuffle_xor(ka, 4u));
        ka = max(ka, simd_shuffle_xor(ka, 2u));
        ka = max(ka, simd_shuffle_xor(ka, 1u));
        va = max(va, simd_shuffle_xor(va, 8u));
        va = max(va, simd_shuffle_xor(va, 4u));
        va = max(va, simd_shuffle_xor(va, 2u));
        va = max(va, simd_shuffle_xor(va, 1u));
        const float ks = (ka > 0.0f) ? (ka / 127.0f) : 1.0f;
        const float vs = (va > 0.0f) ? (va / 127.0f) : 1.0f;
        const float inv_ks = refract_safe_inv_scale_i8(ka);
        const float inv_vs = refract_safe_inv_scale_i8(va);
        if ((tid & 15u) == 0u) {
            const uint g = tid >> 4;
            k_scales[tok_cache * 2ul + ulong(g)] = half(ks);
            v_scales[tok_cache * 2ul + ulong(g)] = half(vs);
        }
        reinterpret_cast<device char4*>(k_cache)[tok_cache * 32ul + ulong(tid)] =
            char4(clamp(rint(kv * inv_ks), float4(-127.0f), float4(127.0f)));
        reinterpret_cast<device char4*>(v_cache)[tok_cache * 32ul + ulong(tid)] =
            char4(clamp(rint(vv * inv_vs), float4(-127.0f), float4(127.0f)));
    } else {
        float kmin = min(min(kv.x, kv.y), min(kv.z, kv.w));
        float kmax = max(max(kv.x, kv.y), max(kv.z, kv.w));
        float vmin = min(min(vv.x, vv.y), min(vv.z, vv.w));
        float vmax = max(max(vv.x, vv.y), max(vv.z, vv.w));
        kmin = min(kmin, simd_shuffle_xor(kmin, 4u));
        kmin = min(kmin, simd_shuffle_xor(kmin, 2u));
        kmin = min(kmin, simd_shuffle_xor(kmin, 1u));
        kmax = max(kmax, simd_shuffle_xor(kmax, 4u));
        kmax = max(kmax, simd_shuffle_xor(kmax, 2u));
        kmax = max(kmax, simd_shuffle_xor(kmax, 1u));
        vmin = min(vmin, simd_shuffle_xor(vmin, 4u));
        vmin = min(vmin, simd_shuffle_xor(vmin, 2u));
        vmin = min(vmin, simd_shuffle_xor(vmin, 1u));
        vmax = max(vmax, simd_shuffle_xor(vmax, 4u));
        vmax = max(vmax, simd_shuffle_xor(vmax, 2u));
        vmax = max(vmax, simd_shuffle_xor(vmax, 1u));

        const half kmin_h = half(kmin);
        const float kmin_f = float(kmin_h);
        const half ks_h = half(max(0.0f, kmax - kmin_f) * (1.0f / 15.0f));
        const float ks_f = float(ks_h);
        const float inv_ks = (ks_f > 0.0f) ? (1.0f / ks_f) : 0.0f;

        const half vmin_h = half(vmin);
        const float vmin_f = float(vmin_h);
        const half vs_h = half(max(0.0f, vmax - vmin_f) * (1.0f / 15.0f));
        const float vs_f = float(vs_h);
        const float inv_vs = (vs_f > 0.0f) ? (1.0f / vs_f) : 0.0f;

        if ((tid & 7u) == 0u) {
            const uint g = tid >> 3;
            reinterpret_cast<device half2*>(k_scales)[tok_cache * 4ul + ulong(g)] = half2(ks_h, kmin_h);
            reinterpret_cast<device half2*>(v_scales)[tok_cache * 4ul + ulong(g)] = half2(vs_h, vmin_h);
        }
        const uint4 kq = uint4(clamp(rint((kv - kmin_f) * inv_ks), float4(0.0f), float4(15.0f)));
        const uint4 vq = uint4(clamp(rint((vv - vmin_f) * inv_vs), float4(0.0f), float4(15.0f)));
        reinterpret_cast<device ushort*>(k_cache)[tok_cache * 32ul + ulong(tid)] =
            ushort(kq.x | (kq.y << 4) | (kq.z << 8) | (kq.w << 12));
        reinterpret_cast<device ushort*>(v_cache)[tok_cache * 32ul + ulong(tid)] =
            ushort(vq.x | (vq.y << 4) | (vq.z << 8) | (vq.w << 12));
    }
}

// ============================================================================
// 2b. Shared Chunk RoPE Cos/Sin Table + 4-SG/TG QK-Norm/RoPE/KV-Write +
//     Single-Dispatch Descriptor-Batched QK-Norm/RoPE/KV-Write (`B = 2..8`)
// ============================================================================

struct MuseBatchSlotDesc {
    device uchar* k_cache;
    device uchar* v_cache;
    device half*  k_scales;
    device half*  v_scales;
    uint row_off;      // starting row in flat [total_m, ...] buffers
    uint q_len;        // lens[bi]
    uint start_pos;    // slot_pos[bi]
    uint kv_cap;       // lk.cap
    uint kv_cap_mask;  // (kv_cap - 1) if power of two & sliding, else 0
    uint num_splits;   // slot_splits[bi] (>= 1)
    uint po_row_off;   // starting partial row index in sdpa_partial_out / sdpa_partial_ml
    uint q_tile_off;   // starting q_tile index in batched SDPA grid
};

struct MuseRopeCsParams {
    uint seq_len;
    uint start_pos;
    uint half_hd;
    uint batch_size;
};

// Precomputes `[seq_len, 2, 64]` (cos[64], sin[64]) ONCE per chunk before the 52-layer loop
// so all 39 SWA layers share identical RoPE trig with ZERO per-layer `sincos()` SFU calls!
// Grid = (ceil(seq_len / 4), 1, 1), TG = (256, 1, 1) -> 64 threads/token, runs concurrently with embed!
kernel void muse_precompute_rope_cs(
    device const float* rope_inv_freq [[buffer(0)]],
    device float* rope_cs [[buffer(1)]],
    constant MuseRopeCsParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]]
) {
    const uint tok = tg_x * 4u + (tid >> 6);
    const uint i = tid & 63u;
    if (tok >= p.seq_len || i >= p.half_hd) return;
    float c;
    const float s = sincos(float(p.start_pos + tok) * rope_inv_freq[i], c);
    const ulong base = ulong(tok) * 128ul;
    rope_cs[base + ulong(i)] = c;
    rope_cs[base + 64ul + ulong(i)] = s;
}

kernel void muse_precompute_rope_cs_batch(
    device const float* rope_inv_freq [[buffer(0)]],
    device float* rope_cs [[buffer(1)]],
    constant MuseRopeCsParams& p [[buffer(2)]],
    constant MuseBatchSlotDesc* slots [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]]
) {
    const uint tok = tg_x * 4u + (tid >> 6);
    const uint i = tid & 63u;
    if (tok >= p.seq_len || i >= p.half_hd) return;
    uint abs_pos = tok;
    for (uint bi = 0u; bi < p.batch_size; ++bi) {
        const uint r0 = slots[bi].row_off;
        if (tok >= r0 && tok < r0 + slots[bi].q_len) {
            abs_pos = slots[bi].start_pos + (tok - r0);
            break;
        }
    }
    float c;
    const float s = sincos(float(abs_pos) * rope_inv_freq[i], c);
    const ulong base = ulong(tok) * 128ul;
    rope_cs[base + ulong(i)] = c;
    rope_cs[base + 64ul + ulong(i)] = s;
}

struct MuseQkRopeKvFastParams {
    uint seq_len;
    uint start_pos;
    uint n_heads;
    uint n_kv_heads;
    uint kv_cap;
    uint is_sliding;
    uint kv_fmt;
    uint use_shared_cs;
    float rms_eps;
    float qk_scale;
    float rope_theta;
    uint kv_cap_mask;
    uint batch_size;
    uint q_tg_groups;
    uint _pad0;
    uint _pad1;
};

static inline void muse_store_kv_hd128_lane(
    float4 kv,
    float4 vv,
    device uchar* k_cache,
    device uchar* v_cache,
    device half* k_scales,
    device half* v_scales,
    ulong tok_cache,
    uint kv_fmt,
    uint lane
) {
    if (kv_fmt == 0u) {
        reinterpret_cast<device float4*>(k_cache)[tok_cache * 32ul + ulong(lane)] = kv;
        reinterpret_cast<device float4*>(v_cache)[tok_cache * 32ul + ulong(lane)] = vv;
    } else if (kv_fmt == 1u) {
        float ka = max(max(fabs(kv.x), fabs(kv.y)), max(fabs(kv.z), fabs(kv.w)));
        float va = max(max(fabs(vv.x), fabs(vv.y)), max(fabs(vv.z), fabs(vv.w)));
        ka = max(ka, simd_shuffle_xor(ka, 8u));
        ka = max(ka, simd_shuffle_xor(ka, 4u));
        ka = max(ka, simd_shuffle_xor(ka, 2u));
        ka = max(ka, simd_shuffle_xor(ka, 1u));
        va = max(va, simd_shuffle_xor(va, 8u));
        va = max(va, simd_shuffle_xor(va, 4u));
        va = max(va, simd_shuffle_xor(va, 2u));
        va = max(va, simd_shuffle_xor(va, 1u));
        const float ks = (ka > 0.0f) ? (ka / 127.0f) : 1.0f;
        const float vs = (va > 0.0f) ? (va / 127.0f) : 1.0f;
        const float inv_ks = refract_safe_inv_scale_i8(ka);
        const float inv_vs = refract_safe_inv_scale_i8(va);
        if ((lane & 15u) == 0u) {
            const uint g = lane >> 4;
            k_scales[tok_cache * 2ul + ulong(g)] = half(ks);
            v_scales[tok_cache * 2ul + ulong(g)] = half(vs);
        }
        reinterpret_cast<device char4*>(k_cache)[tok_cache * 32ul + ulong(lane)] =
            char4(clamp(rint(kv * inv_ks), float4(-127.0f), float4(127.0f)));
        reinterpret_cast<device char4*>(v_cache)[tok_cache * 32ul + ulong(lane)] =
            char4(clamp(rint(vv * inv_vs), float4(-127.0f), float4(127.0f)));
    } else {
        float kmin = min(min(kv.x, kv.y), min(kv.z, kv.w));
        float kmax = max(max(kv.x, kv.y), max(kv.z, kv.w));
        float vmin = min(min(vv.x, vv.y), min(vv.z, vv.w));
        float vmax = max(max(vv.x, vv.y), max(vv.z, vv.w));
        kmin = min(kmin, simd_shuffle_xor(kmin, 4u));
        kmin = min(kmin, simd_shuffle_xor(kmin, 2u));
        kmin = min(kmin, simd_shuffle_xor(kmin, 1u));
        kmax = max(kmax, simd_shuffle_xor(kmax, 4u));
        kmax = max(kmax, simd_shuffle_xor(kmax, 2u));
        kmax = max(kmax, simd_shuffle_xor(kmax, 1u));
        vmin = min(vmin, simd_shuffle_xor(vmin, 4u));
        vmin = min(vmin, simd_shuffle_xor(vmin, 2u));
        vmin = min(vmin, simd_shuffle_xor(vmin, 1u));
        vmax = max(vmax, simd_shuffle_xor(vmax, 4u));
        vmax = max(vmax, simd_shuffle_xor(vmax, 2u));
        vmax = max(vmax, simd_shuffle_xor(vmax, 1u));

        const half kmin_h = half(kmin);
        const float kmin_f = float(kmin_h);
        const half ks_h = half(max(0.0f, kmax - kmin_f) * (1.0f / 15.0f));
        const float ks_f = float(ks_h);
        const float inv_ks = (ks_f > 0.0f) ? (1.0f / ks_f) : 0.0f;

        const half vmin_h = half(vmin);
        const float vmin_f = float(vmin_h);
        const half vs_h = half(max(0.0f, vmax - vmin_f) * (1.0f / 15.0f));
        const float vs_f = float(vs_h);
        const float inv_vs = (vs_f > 0.0f) ? (1.0f / vs_f) : 0.0f;

        if ((lane & 7u) == 0u) {
            const uint g = lane >> 3;
            reinterpret_cast<device half2*>(k_scales)[tok_cache * 4ul + ulong(g)] = half2(ks_h, kmin_h);
            reinterpret_cast<device half2*>(v_scales)[tok_cache * 4ul + ulong(g)] = half2(vs_h, vmin_h);
        }
        const uint4 kq = uint4(clamp(rint((kv - kmin_f) * inv_ks), float4(0.0f), float4(15.0f)));
        const uint4 vq = uint4(clamp(rint((vv - vmin_f) * inv_vs), float4(0.0f), float4(15.0f)));
        reinterpret_cast<device ushort*>(k_cache)[tok_cache * 32ul + ulong(lane)] =
            ushort(kq.x | (kq.y << 4) | (kq.z << 8) | (kq.w << 12));
        reinterpret_cast<device ushort*>(v_cache)[tok_cache * 32ul + ulong(lane)] =
            ushort(vq.x | (vq.y << 4) | (vq.z << 8) | (vq.w << 12));
    }
}

static inline float4 muse_apply_rope_hd128_lane(
    float4 v,
    device const float* rope_inv_freq,
    device const float* rope_cs,
    uint tok_idx,
    uint abs_pos,
    uint use_shared_cs,
    uint lane
) {
    const float4 peer = float4(
        simd_shuffle_xor(v.x, 16u),
        simd_shuffle_xor(v.y, 16u),
        simd_shuffle_xor(v.z, 16u),
        simd_shuffle_xor(v.w, 16u));
    const bool hi_half = (lane >= 16u);
    const float4 x0 = hi_half ? peer : v;
    const float4 x1 = hi_half ? v : peer;
    const uint l16 = lane & 15u;
    float4 cv, sv;
    if (use_shared_cs != 0u) {
        const ulong cs_base = ulong(tok_idx) * 128ul;
        cv = reinterpret_cast<device const float4*>(rope_cs + cs_base)[l16];
        sv = reinterpret_cast<device const float4*>(rope_cs + cs_base + 64ul)[l16];
    } else {
        const float4 inv_f = reinterpret_cast<device const float4*>(rope_inv_freq)[l16];
        const float4 ang = float(abs_pos) * inv_f;
        float c0, c1, c2, c3;
        const float s0 = sincos(ang.x, c0);
        const float s1 = sincos(ang.y, c1);
        const float s2 = sincos(ang.z, c2);
        const float s3 = sincos(ang.w, c3);
        cv = float4(c0, c1, c2, c3);
        sv = float4(s0, s1, s2, s3);
    }
    return hi_half ? fma(x0, sv, x1 * cv) : fma(x0, cv, -x1 * sv);
}

// 4-SG/TG QK-Norm + Shared-CS RoPE + KV-Write (3.8x fewer TGs, 0 sincos() across all 39 SWA layers!)
// Grid = (ceil(n_heads / 4) + ceil(n_kv_heads / 4), seq_len, 1), TG = (128, 1, 1)
kernel void muse_qk_norm_rope_kv_write_q16_fast(
    device const float* q_buf [[buffer(0)]],
    device const float* k_buf [[buffer(1)]],
    device const float* v_buf [[buffer(2)]],
    device half* q_half_gqa [[buffer(3)]],
    device uchar* k_cache [[buffer(4)]],
    device uchar* v_cache [[buffer(5)]],
    device half* k_scales [[buffer(6)]],
    device half* v_scales [[buffer(7)]],
    device const float* rope_inv_freq [[buffer(8)]],
    device const float* rope_cs [[buffer(9)]],
    constant MuseQkRopeKvFastParams& p [[buffer(10)]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint tok_idx = tg_pos.y;
    if (tok_idx >= p.seq_len) return;
    const uint abs_pos = p.start_pos + tok_idx;

    if (tg_pos.x < p.q_tg_groups) {
        const uint head_idx = tg_pos.x * 4u + simd_id;
        if (head_idx >= p.n_heads) return;
        const ulong q_off = (ulong(tok_idx) * ulong(p.n_heads) + ulong(head_idx)) * 128ul;
        float4 qv = reinterpret_cast<device const float4*>(q_buf + q_off)[simd_lane];
        const float total_sq = simd_sum(dot(qv, qv));
        constexpr float inv_sqrt128_log2e = 0.08838834764831845f * M_LOG2E_F;
        const float scale = rsqrt(total_sq * (1.0f / 128.0f) + p.rms_eps) * (p.qk_scale * inv_sqrt128_log2e);
        qv *= scale;
        if (p.rope_theta > 0.0f) {
            qv = muse_apply_rope_hd128_lane(qv, rope_inv_freq, rope_cs, tok_idx, abs_pos, p.use_shared_cs, simd_lane);
        }
        const uint gqa = p.n_heads / p.n_kv_heads;
        const uint kvi = head_idx / gqa;
        const uint h_in_g = head_idx - kvi * gqa;
        const ulong dst_row = (ulong(kvi) * ulong(p.seq_len) + ulong(tok_idx)) * ulong(gqa) + ulong(h_in_g);
        reinterpret_cast<device half4*>(q_half_gqa)[dst_row * 32ul + ulong(simd_lane)] = half4(qv);
        return;
    }

    const uint kvi = (tg_pos.x - p.q_tg_groups) * 4u + simd_id;
    if (kvi >= p.n_kv_heads) return;
    const ulong kv_src_off = (ulong(tok_idx) * ulong(p.n_kv_heads) + ulong(kvi)) * 128ul;
    float4 kv = reinterpret_cast<device const float4*>(k_buf + kv_src_off)[simd_lane];
    const float4 vv = reinterpret_cast<device const float4*>(v_buf + kv_src_off)[simd_lane];
    const float total_sq = simd_sum(dot(kv, kv));
    kv *= rsqrt(total_sq * (1.0f / 128.0f) + p.rms_eps);
    if (p.rope_theta > 0.0f) {
        kv = muse_apply_rope_hd128_lane(kv, rope_inv_freq, rope_cs, tok_idx, abs_pos, p.use_shared_cs, simd_lane);
    }
    const uint slot = (p.is_sliding != 0u)
        ? ((p.kv_cap_mask != 0u) ? (abs_pos & p.kv_cap_mask) : (abs_pos % p.kv_cap))
        : abs_pos;
    const ulong tok_cache = ulong(kvi) * ulong(p.kv_cap) + ulong(slot);
    muse_store_kv_hd128_lane(kv, vv, k_cache, v_cache, k_scales, v_scales, tok_cache, p.kv_fmt, simd_lane);
}

// Single-dispatch Batched QK-Norm + Shared-CS RoPE + KV-Write across B=2..8 slots!
// Grid = (ceil(n_heads / 4) + ceil(n_kv_heads / 4), total_m, 1), TG = (128, 1, 1)
kernel void muse_qk_norm_rope_kv_write_q16_batch(
    device const float* q_buf [[buffer(0)]],
    device const float* k_buf [[buffer(1)]],
    device const float* v_buf [[buffer(2)]],
    device half* q_half_gqa [[buffer(3)]],
    device const float* rope_inv_freq [[buffer(4)]],
    device const float* rope_cs [[buffer(5)]],
    constant MuseQkRopeKvFastParams& p [[buffer(6)]],
    constant MuseBatchSlotDesc* slots [[buffer(7)]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint tok_global = tg_pos.y;
    if (tok_global >= p.seq_len) return;

    uint bi = 0u;
    for (uint b = 0u; b < p.batch_size; ++b) {
        if (tok_global >= slots[b].row_off && tok_global < slots[b].row_off + slots[b].q_len) {
            bi = b;
            break;
        }
    }
    const MuseBatchSlotDesc desc = slots[bi];
    const uint tok_local = tok_global - desc.row_off;
    const uint abs_pos = desc.start_pos + tok_local;

    if (tg_pos.x < p.q_tg_groups) {
        const uint head_idx = tg_pos.x * 4u + simd_id;
        if (head_idx >= p.n_heads) return;
        const ulong q_off = (ulong(tok_global) * ulong(p.n_heads) + ulong(head_idx)) * 128ul;
        float4 qv = reinterpret_cast<device const float4*>(q_buf + q_off)[simd_lane];
        const float total_sq = simd_sum(dot(qv, qv));
        constexpr float inv_sqrt128_log2e = 0.08838834764831845f * M_LOG2E_F;
        const float scale = rsqrt(total_sq * (1.0f / 128.0f) + p.rms_eps) * (p.qk_scale * inv_sqrt128_log2e);
        qv *= scale;
        if (p.rope_theta > 0.0f) {
            qv = muse_apply_rope_hd128_lane(qv, rope_inv_freq, rope_cs, tok_global, abs_pos, p.use_shared_cs, simd_lane);
        }
        const uint gqa = p.n_heads / p.n_kv_heads;
        const uint kvi = head_idx / gqa;
        const uint h_in_g = head_idx - kvi * gqa;
        const ulong slot_q16_row_base = ulong(desc.row_off) * ulong(p.n_heads);
        const ulong dst_row = slot_q16_row_base + (ulong(kvi) * ulong(desc.q_len) + ulong(tok_local)) * ulong(gqa) + ulong(h_in_g);
        reinterpret_cast<device half4*>(q_half_gqa)[dst_row * 32ul + ulong(simd_lane)] = half4(qv);
        return;
    }

    const uint kvi = (tg_pos.x - p.q_tg_groups) * 4u + simd_id;
    if (kvi >= p.n_kv_heads) return;
    const ulong kv_src_off = (ulong(tok_global) * ulong(p.n_kv_heads) + ulong(kvi)) * 128ul;
    float4 kv = reinterpret_cast<device const float4*>(k_buf + kv_src_off)[simd_lane];
    const float4 vv = reinterpret_cast<device const float4*>(v_buf + kv_src_off)[simd_lane];
    const float total_sq = simd_sum(dot(kv, kv));
    kv *= rsqrt(total_sq * (1.0f / 128.0f) + p.rms_eps);
    if (p.rope_theta > 0.0f) {
        kv = muse_apply_rope_hd128_lane(kv, rope_inv_freq, rope_cs, tok_global, abs_pos, p.use_shared_cs, simd_lane);
    }
    const uint slot = (p.is_sliding != 0u)
        ? ((desc.kv_cap_mask != 0u) ? (abs_pos & desc.kv_cap_mask) : (abs_pos % desc.kv_cap))
        : abs_pos;
    const ulong tok_cache = ulong(kvi) * ulong(desc.kv_cap) + ulong(slot);
    muse_store_kv_hd128_lane(kv, vv, desc.k_cache, desc.v_cache, desc.k_scales, desc.v_scales, tok_cache, p.kv_fmt, simd_lane);
}

// ============================================================================
// 3. Causal GQA SDPA (Circular SWA-2048 & Global Full; F32, INT8-G64 & Q4-G32 KV)
// ============================================================================

struct MuseSdpaParams {
    uint seq_len;        // M (query tokens in this chunk)
    uint start_pos;      // absolute position of query token 0
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint kv_cap;         // circular ring capacity (SWA) or padded max_seq (global)
    uint sliding_window; // > 0 if sliding, 0 if full global
    uint kv_fmt;         // 0 = F32, 1 = INT8-G64, 2 = Q4-G32
    uint num_splits;     // split-K partitions for decode
    float inv_sqrt_hd;
    uint kv_cap_mask;    // (kv_cap - 1) if power of two, else 0
    uint _pad1;
};

// Decode / small-M Split-K SDPA fallback (any head_dim): grid = (n_heads, num_splits, seq_len), tg = (32, 1, 1)
kernel void muse_sdpa_splitk(
    device const float* q_buf [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* partial_out [[buffer(5)]], // [seq_len, n_heads, num_splits, head_dim]
    device float* partial_m [[buffer(6)]],   // [seq_len, n_heads, num_splits]
    device float* partial_l [[buffer(7)]],   // [seq_len, n_heads, num_splits]
    constant MuseSdpaParams& p [[buffer(8)]],
    uint lane [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]
) {
    uint hi = tg_pos.x;
    uint sp = tg_pos.y;
    uint qi = tg_pos.z;
    if (hi >= p.n_heads || sp >= p.num_splits || qi >= p.seq_len) return;

    uint hd = p.head_dim;
    uint kvi = hi / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.start_pos + qi;
    uint win_start = (p.sliding_window > 0u && (q_pos + 1u) > p.sliding_window)
        ? (q_pos + 1u - p.sliding_window)
        : 0u;
    uint total_kv = q_pos + 1u - win_start;

    uint chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
    uint k_begin = win_start + sp * chunk;
    uint k_end = min(win_start + total_kv, k_begin + chunk);

    ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(p.num_splits) + ulong(sp);
    ulong po_base = ml_idx * ulong(hd);

    if (k_begin >= k_end) {
        if (lane == 0u) {
            partial_m[ml_idx] = -INFINITY;
            partial_l[ml_idx] = 0.0f;
        }
        for (uint j = lane; j < hd; j += 32u) partial_out[po_base + j] = 0.0f;
        return;
    }

    const float q_scale_log2 = p.inv_sqrt_hd * M_LOG2E_F;
    float q_reg[8];
    float o_acc[8];
    uint iters = (hd + 31u) >> 5;
    ulong q_base = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(hd);
    for (uint r = 0; r < iters; ++r) {
        uint j = r * 32u + lane;
        q_reg[r] = (j < hd) ? (q_buf[q_base + j] * q_scale_log2) : 0.0f;
        o_acc[r] = 0.0f;
    }

    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    ulong kv_head_base = ulong(kvi) * ulong(p.kv_cap);

    if (p.kv_fmt == 0u) {
        device const float* kc = reinterpret_cast<device const float*>(k_cache);
        device const float* vc = reinterpret_cast<device const float*>(v_cache);
        for (uint t = k_begin; t < k_end; ++t) {
            uint slot = (p.sliding_window > 0u) ? ((p.kv_cap_mask != 0u) ? (t & p.kv_cap_mask) : (t % p.kv_cap)) : t;
            ulong row_off = (kv_head_base + ulong(slot)) * ulong(hd);
            float dot = 0.0f;
            for (uint r = 0; r < iters; ++r) {
                uint j = r * 32u + lane;
                if (j < hd) dot += q_reg[r] * kc[row_off + j];
            }
            float score = simd_sum(dot);
            float alpha;
            float beta;
            if (l_cur == 0.0f) {
                alpha = 0.0f;
                beta = 1.0f;
                m_cur = score;
            } else {
                float diff = score - m_cur;
                float e = exp2(-fabs(diff));
                bool gt = (diff > 0.0f);
                alpha = gt ? e : 1.0f;
                beta = gt ? 1.0f : e;
                m_cur = gt ? score : m_cur;
            }
            l_cur = fma(l_cur, alpha, beta);
            for (uint r = 0; r < iters; ++r) {
                uint j = r * 32u + lane;
                if (j < hd) o_acc[r] = fma(beta, vc[row_off + j], o_acc[r] * alpha);
            }
        }
    } else if (p.kv_fmt == 1u) {
        uint n_groups = (hd + 63u) >> 6;
        device const char* kc = reinterpret_cast<device const char*>(k_cache);
        device const char* vc = reinterpret_cast<device const char*>(v_cache);
        for (uint t = k_begin; t < k_end; ++t) {
            uint slot = (p.sliding_window > 0u) ? ((p.kv_cap_mask != 0u) ? (t & p.kv_cap_mask) : (t % p.kv_cap)) : t;
            ulong tok_idx = kv_head_base + ulong(slot);
            ulong row_off = tok_idx * ulong(hd);
            ulong sc_off = tok_idx * ulong(n_groups);
            float dot = 0.0f;
            for (uint r = 0; r < iters; ++r) {
                uint j = r * 32u + lane;
                if (j < hd) {
                    float ks = float(k_scales[sc_off + (j >> 6)]);
                    dot += q_reg[r] * (float(kc[row_off + j]) * ks);
                }
            }
            float score = simd_sum(dot);
            float alpha;
            float beta;
            if (l_cur == 0.0f) {
                alpha = 0.0f;
                beta = 1.0f;
                m_cur = score;
            } else {
                float diff = score - m_cur;
                float e = exp2(-fabs(diff));
                bool gt = (diff > 0.0f);
                alpha = gt ? e : 1.0f;
                beta = gt ? 1.0f : e;
                m_cur = gt ? score : m_cur;
            }
            l_cur = fma(l_cur, alpha, beta);
            for (uint r = 0; r < iters; ++r) {
                uint j = r * 32u + lane;
                if (j < hd) {
                    float vs = float(v_scales[sc_off + (j >> 6)]);
                    o_acc[r] = fma(beta, float(vc[row_off + j]) * vs, o_acc[r] * alpha);
                }
            }
        }
    } else {
        uint n_groups = (hd + 31u) >> 5;
        device const half2* ks2 = reinterpret_cast<device const half2*>(k_scales);
        device const half2* vs2 = reinterpret_cast<device const half2*>(v_scales);
        for (uint t = k_begin; t < k_end; ++t) {
            uint slot = (p.sliding_window > 0u) ? ((p.kv_cap_mask != 0u) ? (t & p.kv_cap_mask) : (t % p.kv_cap)) : t;
            ulong tok_idx = kv_head_base + ulong(slot);
            ulong byte_row = tok_idx * ulong(hd >> 1);
            ulong sc_off = tok_idx * ulong(n_groups);
            float dot = 0.0f;
            for (uint r = 0; r < iters; ++r) {
                uint j = r * 32u + lane;
                if (j < hd) {
                    half2 sm = ks2[sc_off + (j >> 5)];
                    uchar b = k_cache[byte_row + (j >> 1)];
                    uint nib = (uint(b) >> ((j & 1u) << 2)) & 0xFu;
                    dot += q_reg[r] * fma(float(nib), float(sm.x), float(sm.y));
                }
            }
            float score = simd_sum(dot);
            float alpha;
            float beta;
            if (l_cur == 0.0f) {
                alpha = 0.0f;
                beta = 1.0f;
                m_cur = score;
            } else {
                float diff = score - m_cur;
                float e = exp2(-fabs(diff));
                bool gt = (diff > 0.0f);
                alpha = gt ? e : 1.0f;
                beta = gt ? 1.0f : e;
                m_cur = gt ? score : m_cur;
            }
            l_cur = fma(l_cur, alpha, beta);
            for (uint r = 0; r < iters; ++r) {
                uint j = r * 32u + lane;
                if (j < hd) {
                    half2 sm = vs2[sc_off + (j >> 5)];
                    uchar b = v_cache[byte_row + (j >> 1)];
                    uint nib = (uint(b) >> ((j & 1u) << 2)) & 0xFu;
                    o_acc[r] = fma(beta, fma(float(nib), float(sm.x), float(sm.y)), o_acc[r] * alpha);
                }
            }
        }
    }

    if (lane == 0u) {
        // Convert log2 max back to natural log for ABI compatibility with reduce kernels
        partial_m[ml_idx] = (l_cur > 0.0f) ? (m_cur * M_LN2_F) : -INFINITY;
        partial_l[ml_idx] = l_cur;
    }
    for (uint r = 0; r < iters; ++r) {
        uint j = r * 32u + lane;
        if (j < hd) partial_out[po_base + j] = o_acc[r];
    }
}

// Single-pass vectorized split-K reduce into `attn_out [seq_len, n_heads * head_dim]`:
// grid = (n_heads, seq_len, 1), tg = (32, 1, 1)
kernel void muse_sdpa_reduce(
    device const float* partial_out [[buffer(0)]],
    device const float* partial_m [[buffer(1)]],
    device const float* partial_l [[buffer(2)]],
    device float* attn_out [[buffer(3)]],
    constant MuseSdpaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    uint hi = tg_pos.x;
    uint qi = tg_pos.y;
    if (hi >= p.n_heads || qi >= p.seq_len) return;

    const ulong base_ml = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(p.num_splits);
    float m_max = -INFINITY;
    for (uint sp = 0; sp < p.num_splits; ++sp) {
        m_max = max(m_max, partial_m[base_ml + sp]);
    }

    const uint hd = p.head_dim;
    const ulong dst_base = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(hd);
    if (hd == 128u) {
        float l_sum = 0.0f;
        float4 acc = float4(0.0f);
        for (uint sp = 0; sp < p.num_splits; ++sp) {
            const float l_sp = partial_l[base_ml + sp];
            if (l_sp > 0.0f) {
                const float w = exp2((partial_m[base_ml + sp] - m_max) * M_LOG2E_F);
                l_sum += l_sp * w;
                const device float4* po4 = reinterpret_cast<device const float4*>(partial_out + (base_ml + sp) * 128ul);
                acc = fma(w, po4[lane], acc);
            }
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        reinterpret_cast<device float4*>(attn_out + dst_base)[lane] = acc * inv_l;
        return;
    }

    float l_sum = 0.0f;
    for (uint sp = 0; sp < p.num_splits; ++sp) {
        const float l_sp = partial_l[base_ml + sp];
        if (l_sp > 0.0f) l_sum += l_sp * exp2((partial_m[base_ml + sp] - m_max) * M_LOG2E_F);
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint j = lane; j < hd; j += 32u) {
        float acc = 0.0f;
        for (uint sp = 0; sp < p.num_splits; ++sp) {
            const float l_sp = partial_l[base_ml + sp];
            if (l_sp > 0.0f) {
                const float w = exp2((partial_m[base_ml + sp] - m_max) * M_LOG2E_F);
                acc += w * partial_out[(base_ml + sp) * ulong(hd) + j];
            }
        }
        attn_out[dst_base + j] = acc * inv_l;
    }
}

// ============================================================================
// 3b. Metal 4 NAX GQA-Grouped Tiled FlashAttention SDPA (head_dim == 128)
//     - 32 Q-rows x 32 KV-tokens (4 SGs, 20.25 KiB SRAM): direct & Split-K (up to 64 splits)
//     - 64 Q-rows x 32 KV-tokens (8 SGs, 32.00 KiB SRAM): prefill-specialized (2x fewer KV reads!)
//     Handles circular SWA-2048 (with bitmask fast path) & global NoPE up to 1M tokens,
//     and F32 (KV_FMT=0), INT8-G64 (KV_FMT=1), and Asymmetric Q4-G32 (KV_FMT=2).
// ============================================================================

#if MUSE_HAS_MPP_NAX
constexpr constant float MUSE_LOG2E = 1.44269504088896340736f;
constexpr constant float MUSE_LN2   = 0.69314718055994530942f;

struct MuseSdpaNaxHd128Shared {
    half q_tile[32][128];   // 8,192 B
    half kv_tile[32][128];  // 8,192 B
    union {
        float s_nax[32][32]; // 4,096 B
        half  p_nax[32][32]; // 2,048 B
    } sp;
    float rs_tg[32];        //   128 B
    float inv_l_tg[32];     //   128 B
};                          // Total = 20,736 B

template <int KV_FMT>
static inline half4 muse_load_kv_hd128_vec4(
    device const float* f32_ptr,
    device const char* i8_ptr,
    device const uchar* q4_ptr,
    device const half* i8_scales,
    device const half2* q4_scales,
    ulong tok_idx,
    uint simd_lane)
{
    if (KV_FMT == 0) {
        device const float4* v4 = reinterpret_cast<device const float4*>(f32_ptr + tok_idx * 128ul);
        return half4(v4[simd_lane]);
    } else if (KV_FMT == 1) {
        const half sc = i8_scales[tok_idx * 2ul + ulong(simd_lane >> 4)];
        device const packed_char4* v4 = reinterpret_cast<device const packed_char4*>(i8_ptr + tok_idx * 128ul);
        return half4(char4(v4[simd_lane])) * sc;
    } else {
        const half2 sm = q4_scales[tok_idx * 4ul + ulong(simd_lane >> 3)];
        const ushort pk = reinterpret_cast<device const ushort*>(q4_ptr + tok_idx * 64ul)[simd_lane];
        const half4 qv = half4(
            half(pk & 0xFu),
            half((pk >> 4) & 0xFu),
            half((pk >> 8) & 0xFu),
            half((pk >> 12) & 0xFu));
        return fma(qv, sm.x, sm.y);
    }
}

template <int KV_FMT, bool SPLIT_K>
static inline void muse_sdpa_nax_hd128_impl(
    device const float* q_buf,
    device const uchar* k_cache,
    device const uchar* v_cache,
    device const half* k_scales,
    device const half* v_scales,
    device float* out_buf,       // SPLIT_K ? partial_out [seq_len, n_heads, num_splits, 128] : attn_out [seq_len, n_heads, 128]
    device float* partial_m,     // SPLIT_K only: [seq_len, n_heads, num_splits]
    device float* partial_l,     // SPLIT_K only: [seq_len, n_heads, num_splits]
    constant MuseSdpaParams& p,
    threadgroup MuseSdpaNaxHd128Shared& sh,
    uint h_group,
    uint q_tile,
    uint split_id,
    uint simd_lane,
    uint simd_id)
{
    if (p.head_dim != 128u || p.seq_len == 0u || p.n_kv_heads == 0u) return;
    const uint num_splits = SPLIT_K ? max(1u, p.num_splits) : 1u;
    if (SPLIT_K && split_id >= num_splits) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint heads_per_tg = (gqa <= 32u && (32u % gqa) == 0u) ? gqa : ((gqa % 16u == 0u) ? 16u : ((gqa % 8u == 0u) ? 8u : 1u));
    const uint toks_per_tg = 32u / heads_per_tg;
    const uint active_rows = heads_per_tg * toks_per_tg;
    const uint h_base = h_group * heads_per_tg;
    const uint q_tg_start = q_tile * toks_per_tg;
    if (h_base >= p.n_heads || q_tg_start >= p.seq_len) return;

    const uint kvi = h_base / gqa;
    const uint q_tg_end = min(p.seq_len, q_tg_start + toks_per_tg);
    const uint q_pos_first = p.start_pos + q_tg_start;
    const uint q_pos_last  = p.start_pos + (q_tg_end - 1u);
    const uint tg_kv_begin = (p.sliding_window > 0u && (q_pos_first + 1u) > p.sliding_window)
        ? (q_pos_first + 1u - p.sliding_window)
        : 0u;
    const uint tg_kv_end = q_pos_last + 1u;
    const uint total_kv = (tg_kv_end > tg_kv_begin) ? (tg_kv_end - tg_kv_begin) : 0u;
    const uint total_tiles = (total_kv + 31u) >> 5;
    const uint tiles_per_split = SPLIT_K ? ((total_tiles + num_splits - 1u) / num_splits) : total_tiles;
    const uint ti_begin = SPLIT_K ? (split_id * tiles_per_split) : 0u;
    const uint ti_end   = SPLIT_K ? min(total_tiles, ti_begin + tiles_per_split) : total_tiles;

    // Fast path for empty split partition
    if (SPLIT_K && ti_begin >= ti_end) {
        for (uint r = simd_id; r < active_rows; r += 4u) {
            const uint q_local = r / heads_per_tg;
            const uint h_local = r - q_local * heads_per_tg;
            const uint qi = q_tg_start + q_local;
            const uint hi = h_base + h_local;
            if (qi < p.seq_len && hi < p.n_heads) {
                const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
                if (simd_lane == 0u) {
                    partial_m[ml_idx] = -INFINITY;
                    partial_l[ml_idx] = 0.0f;
                }
                device float4* o4 = reinterpret_cast<device float4*>(out_buf + ml_idx * 128ul);
                o4[simd_lane] = float4(0.0f);
            }
        }
        return;
    }

    // 1. Collaboratively load Q[32, 128] * (inv_sqrt_hd * log2(e)) into sh.q_tile (enables 1-cycle exp2!)
    const float scale_log2 = p.inv_sqrt_hd * MUSE_LOG2E;
    for (uint r = simd_id; r < 32u; r += 4u) {
        const uint q_local = r / heads_per_tg;
        const uint h_local = r - q_local * heads_per_tg;
        const uint qi = q_tg_start + q_local;
        const uint hi = h_base + h_local;
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.q_tile[r]);
        if (r < active_rows && qi < p.seq_len && hi < p.n_heads) {
            const ulong q_off = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * 128ul;
            device const float4* q4 = reinterpret_cast<device const float4*>(q_buf + q_off);
            dst4[simd_lane] = half4(q4[simd_lane] * scale_log2);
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

    auto tQ  = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.q_tile[0][0],  dextents<int32_t, 2>(128, 32));
    auto tKV = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0], dextents<int32_t, 2>(128, 32));
    auto tS  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.sp.s_nax[0][0], dextents<int32_t, 2>(32, 32));
    auto tP  = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.sp.p_nax[0][0], dextents<int32_t, 2>(32, 32));

    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
    }

    float m_i[8];
    float l_i[8];
    uint win_s[8];
    uint win_e[8];
    const uint interior_start = (p.sliding_window > 0u && (q_pos_last + 1u) > p.sliding_window)
        ? (q_pos_last + 1u - p.sliding_window)
        : 0u;
    const uint interior_end = q_pos_first + 1u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        m_i[k] = -INFINITY;
        l_i[k] = 0.0f;
        const uint r = simd_id + k * 4u;
        const uint qi = q_tg_start + (r / heads_per_tg);
        if (r < active_rows && qi < p.seq_len) {
            const uint qp = p.start_pos + qi;
            win_s[k] = (p.sliding_window > 0u && (qp + 1u) > p.sliding_window) ? (qp + 1u - p.sliding_window) : 0u;
            win_e[k] = qp + 1u;
        } else {
            win_s[k] = 0u;
            win_e[k] = 0u;
        }
    }

    const ulong kv_head_base = ulong(kvi) * ulong(p.kv_cap);
    const bool is_swa = (p.sliding_window > 0u);
    const uint cap_mask = p.kv_cap_mask;
    device const float* kc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(k_cache) : nullptr;
    device const float* vc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(v_cache) : nullptr;
    device const char*  kc_i8  = (KV_FMT == 1) ? reinterpret_cast<device const char*>(k_cache)  : nullptr;
    device const char*  vc_i8  = (KV_FMT == 1) ? reinterpret_cast<device const char*>(v_cache)  : nullptr;
    device const half2* ks_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(k_scales) : nullptr;
    device const half2* vs_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(v_scales) : nullptr;

    for (uint ti = ti_begin; ti < ti_end; ++ti) {
        const uint tile_start = tg_kv_begin + (ti << 5);
        const uint tile_len = min(32u, tg_kv_end - tile_start);
        const bool full_valid = (tile_len == 32u) && (tile_start >= interior_start) && ((tile_start + 32u) <= interior_end);

        // 2a. Collaboratively load K[32, 128] -> half sh.kv_tile (4 SGs x 8 rows)
        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (full_valid || tk < tile_len) {
                const uint t = tile_start + tk;
                const uint slot = is_swa ? ((cap_mask != 0u) ? (t & cap_mask) : (t % p.kv_cap)) : t;
                dst4[simd_lane] = muse_load_kv_hd128_vec4<KV_FMT>(
                    kc_f32, kc_i8, k_cache, k_scales, ks_q4, kv_head_base + ulong(slot), simd_lane);
            } else {
                dst4[simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. ONE full-K NAX call: S[32, 32] = Q[32, 128] @ K[32, 128]^T
        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2c. Pull S rows into registers before aliasing sh.sp.p_nax
        float s_row[8];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            s_row[k] = sh.sp.s_nax[simd_id + k * 4u][simd_lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Strictly FP32 causal + SWA online softmax using 1-cycle native exp2()
        if (full_valid) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                const uint r = simd_id + k * 4u;
                const float s = s_row[k];
                const float tile_max = simd_max(s);
                const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
                const float w = exp2(s - new_max);
                const float tile_sum = simd_sum(w);
                sh.sp.p_nax[r][simd_lane] = half(w);
                if (simd_lane == 0u) sh.rs_tg[r] = (l_i[k] > 0.0f) ? rs : 1.0f;
                l_i[k] = l_i[k] * rs + tile_sum;
                m_i[k] = new_max;
            }
        } else {
            const uint t_lane = tile_start + simd_lane;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                const uint r = simd_id + k * 4u;
                const bool any_valid = (win_e[k] > tile_start) && (tile_start + tile_len > win_s[k]);
                if (any_valid) {
                    const bool ok = (simd_lane < tile_len) && (t_lane >= win_s[k]) && (t_lane < win_e[k]);
                    const float s = ok ? s_row[k] : -INFINITY;
                    const float tile_max = simd_max(s);
                    const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                    const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
                    const float w = ok ? exp2(s - new_max) : 0.0f;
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
        }

        // Overlapped V[32, 128] load (kv_tile dead after op_qk)
        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (full_valid || tk < tile_len) {
                const uint t = tile_start + tk;
                const uint slot = is_swa ? ((cap_mask != 0u) ? (t & cap_mask) : (t % p.kv_cap)) : t;
                dst4[simd_lane] = muse_load_kv_hd128_vec4<KV_FMT>(
                    vc_f32, vc_i8, v_cache, v_scales, vs_q4, kv_head_base + ulong(slot), simd_lane);
            } else {
                dst4[simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale FP32 accumulator in registers
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                cT_o[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }

        // 2d. ONE full-N NAX call: O[32, 128] += P[32, 32] @ V[32, 128]
        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Epilogue
    if (SPLIT_K) {
        if (simd_lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                const uint r = simd_id + k * 4u;
                const uint q_local = r / heads_per_tg;
                const uint h_local = r - q_local * heads_per_tg;
                const uint qi = q_tg_start + q_local;
                const uint hi = h_base + h_local;
                if (r < active_rows && qi < p.seq_len && hi < p.n_heads) {
                    const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
                    // Convert log2 max back to natural log for ABI compatibility with reduce kernels
                    partial_m[ml_idx] = (l_i[k] > 0.0f) ? (m_i[k] * MUSE_LN2) : -INFINITY;
                    partial_l[ml_idx] = l_i[k];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                const uint d = (uint)idx[0];
                const uint q_local = r / heads_per_tg;
                const uint h_local = r - q_local * heads_per_tg;
                const uint qi = q_tg_start + q_local;
                const uint hi = h_base + h_local;
                if (r < active_rows && qi < p.seq_len && hi < p.n_heads) {
                    const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
                    out_buf[ml_idx * 128ul + ulong(d)] = cT_o[i];
                }
            }
        }
    } else {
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
                const uint q_local = r / heads_per_tg;
                const uint h_local = r - q_local * heads_per_tg;
                const uint qi = q_tg_start + q_local;
                const uint hi = h_base + h_local;
                if (r < active_rows && qi < p.seq_len && hi < p.n_heads) {
                    const ulong dst_off = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * 128ul;
                    out_buf[dst_off + ulong(d)] = cT_o[i] * sh.inv_l_tg[r];
                }
            }
        }
    }
}

// Prefill-Specialized 64 Q-rows x 32 KV-tokens Metal 4 NAX FlashAttention (8 SGs = 256 threads, 32.00 KiB SRAM):
// Processes 4 query tokens x 16 GQA heads per TG -> HALVES K & V cache DRAM reads across 8K..1M prefill!
struct MuseSdpaNaxHd128Prefill64Shared {
    half q_tile[64][128];   // 16,384 B
    half kv_tile[32][128];  //  8,192 B
    half p_nax[64][32];     //  4,096 B
    union {
        float s_nax[32][32]; // 4,096 B
        float rs_tg[64];     //   256 B
        float inv_l_tg[64];  //   256 B
    } scratch;
};                           // Total = 32,768 B (exact 32 KiB)

template <int KV_FMT>
static inline void muse_sdpa_nax_hd128_prefill64_impl(
    device const float* q_buf,
    device const uchar* k_cache,
    device const uchar* v_cache,
    device const half* k_scales,
    device const half* v_scales,
    device float* attn_out,
    constant MuseSdpaParams& p,
    threadgroup MuseSdpaNaxHd128Prefill64Shared& sh,
    uint h_group,
    uint q_tile,
    uint simd_lane,
    uint simd_id)
{
    if (p.head_dim != 128u || p.seq_len == 0u || p.n_kv_heads == 0u) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint heads_per_tg = (gqa <= 64u && (64u % gqa) == 0u) ? gqa
        : ((gqa % 32u == 0u) ? 32u : ((gqa % 16u == 0u) ? 16u : ((gqa % 8u == 0u) ? 8u : 1u)));
    const uint toks_per_tg = 64u / heads_per_tg;
    const uint active_rows = heads_per_tg * toks_per_tg;
    const uint h_base = h_group * heads_per_tg;
    const uint q_tg_start = q_tile * toks_per_tg;
    if (h_base >= p.n_heads || q_tg_start >= p.seq_len) return;

    const uint kvi = h_base / gqa;
    const uint q_tg_end = min(p.seq_len, q_tg_start + toks_per_tg);
    const uint q_pos_first = p.start_pos + q_tg_start;
    const uint q_pos_last  = p.start_pos + (q_tg_end - 1u);
    const uint tg_kv_begin = (p.sliding_window > 0u && (q_pos_first + 1u) > p.sliding_window)
        ? (q_pos_first + 1u - p.sliding_window)
        : 0u;
    const uint tg_kv_end = q_pos_last + 1u;
    const uint total_kv = (tg_kv_end > tg_kv_begin) ? (tg_kv_end - tg_kv_begin) : 0u;
    const uint total_tiles = (total_kv + 31u) >> 5;

    // 1. Load Q[64, 128] * (inv_sqrt_hd * log2(e)) across 8 SGs (8 rows/SG)
    const float scale_log2 = p.inv_sqrt_hd * MUSE_LOG2E;
    for (uint r = simd_id; r < 64u; r += 8u) {
        const uint q_local = r / heads_per_tg;
        const uint h_local = r - q_local * heads_per_tg;
        const uint qi = q_tg_start + q_local;
        const uint hi = h_base + h_local;
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.q_tile[r]);
        if (r < active_rows && qi < p.seq_len && hi < p.n_heads) {
            const ulong q_off = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * 128ul;
            device const float4* q4 = reinterpret_cast<device const float4*>(q_buf + q_off);
            dst4[simd_lane] = half4(q4[simd_lane] * scale_log2);
        } else {
            dst4[simd_lane] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<8>> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        64, 128, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto tQ0 = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.q_tile[0][0],  dextents<int32_t, 2>(128, 32));
    auto tQ1 = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.q_tile[32][0], dextents<int32_t, 2>(128, 32));
    auto tKV = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0], dextents<int32_t, 2>(128, 32));
    auto tS  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.scratch.s_nax[0][0], dextents<int32_t, 2>(32, 32));
    auto tP  = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.p_nax[0][0],   dextents<int32_t, 2>(32, 64));

    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
    }

    float m0[4], l0[4], m1[4], l1[4];
    uint ws0[4], we0[4], ws1[4], we1[4];
    const uint interior_start = (p.sliding_window > 0u && (q_pos_last + 1u) > p.sliding_window)
        ? (q_pos_last + 1u - p.sliding_window)
        : 0u;
    const uint interior_end = q_pos_first + 1u;

    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        m0[k] = -INFINITY; l0[k] = 0.0f;
        m1[k] = -INFINITY; l1[k] = 0.0f;
        const uint r0 = simd_id + k * 8u;
        const uint qi0 = q_tg_start + (r0 / heads_per_tg);
        if (r0 < active_rows && qi0 < p.seq_len) {
            const uint qp = p.start_pos + qi0;
            ws0[k] = (p.sliding_window > 0u && (qp + 1u) > p.sliding_window) ? (qp + 1u - p.sliding_window) : 0u;
            we0[k] = qp + 1u;
        } else {
            ws0[k] = 0u; we0[k] = 0u;
        }
        const uint r1 = 32u + r0;
        const uint qi1 = q_tg_start + (r1 / heads_per_tg);
        if (r1 < active_rows && qi1 < p.seq_len) {
            const uint qp = p.start_pos + qi1;
            ws1[k] = (p.sliding_window > 0u && (qp + 1u) > p.sliding_window) ? (qp + 1u - p.sliding_window) : 0u;
            we1[k] = qp + 1u;
        } else {
            ws1[k] = 0u; we1[k] = 0u;
        }
    }

    const ulong kv_head_base = ulong(kvi) * ulong(p.kv_cap);
    const bool is_swa = (p.sliding_window > 0u);
    const uint cap_mask = p.kv_cap_mask;
    device const float* kc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(k_cache) : nullptr;
    device const float* vc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(v_cache) : nullptr;
    device const char*  kc_i8  = (KV_FMT == 1) ? reinterpret_cast<device const char*>(k_cache)  : nullptr;
    device const char*  vc_i8  = (KV_FMT == 1) ? reinterpret_cast<device const char*>(v_cache)  : nullptr;
    device const half2* ks_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(k_scales) : nullptr;
    device const half2* vs_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(v_scales) : nullptr;

    for (uint ti = 0u; ti < total_tiles; ++ti) {
        const uint tile_start = tg_kv_begin + (ti << 5);
        const uint tile_len = min(32u, tg_kv_end - tile_start);
        const bool full_valid = (tile_len == 32u) && (tile_start >= interior_start) && ((tile_start + 32u) <= interior_end);

        // 2a. Load K[32, 128] ONCE across 8 SGs (4 rows/SG)
        for (uint tk = simd_id; tk < 32u; tk += 8u) {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (full_valid || tk < tile_len) {
                const uint t = tile_start + tk;
                const uint slot = is_swa ? ((cap_mask != 0u) ? (t & cap_mask) : (t % p.kv_cap)) : t;
                dst4[simd_lane] = muse_load_kv_hd128_vec4<KV_FMT>(
                    kc_f32, kc_i8, k_cache, k_scales, ks_q4, kv_head_base + ulong(slot), simd_lane);
            } else {
                dst4[simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. Half 0: S0[32, 32] = Q[0..31] @ K^T -> softmax into p_nax[0..31], rs0 in registers
        op_qk.run(tQ0, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rs0[4];
        const uint t_lane = tile_start + simd_lane;
        if (full_valid) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const uint r = simd_id + k * 8u;
                const float s = sh.scratch.s_nax[r][simd_lane];
                const float tile_max = simd_max(s);
                const float new_max = (l0[k] > 0.0f) ? max(m0[k], tile_max) : tile_max;
                const float rs = (l0[k] > 0.0f) ? exp2(m0[k] - new_max) : 0.0f;
                const float w = exp2(s - new_max);
                const float tile_sum = simd_sum(w);
                sh.p_nax[r][simd_lane] = half(w);
                rs0[k] = (l0[k] > 0.0f) ? rs : 1.0f;
                l0[k] = l0[k] * rs + tile_sum;
                m0[k] = new_max;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const uint r = simd_id + k * 8u;
                const bool any_valid = (we0[k] > tile_start) && (tile_start + tile_len > ws0[k]);
                if (any_valid) {
                    const bool ok = (simd_lane < tile_len) && (t_lane >= ws0[k]) && (t_lane < we0[k]);
                    const float s = ok ? sh.scratch.s_nax[r][simd_lane] : -INFINITY;
                    const float tile_max = simd_max(s);
                    const float new_max = (l0[k] > 0.0f) ? max(m0[k], tile_max) : tile_max;
                    const float rs = (l0[k] > 0.0f) ? exp2(m0[k] - new_max) : 0.0f;
                    const float w = ok ? exp2(s - new_max) : 0.0f;
                    const float tile_sum = simd_sum(w);
                    sh.p_nax[r][simd_lane] = half(w);
                    rs0[k] = (l0[k] > 0.0f) ? rs : 1.0f;
                    l0[k] = l0[k] * rs + tile_sum;
                    m0[k] = new_max;
                } else {
                    sh.p_nax[r][simd_lane] = half(0.0h);
                    rs0[k] = 1.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2c. Half 1: S1[32, 32] = Q[32..63] @ K^T -> pull s_nax into registers, barrier, then softmax + rs_tg + V load!
        op_qk.run(tQ1, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s1_row[4];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            s1_row[k] = sh.scratch.s_nax[simd_id + k * 8u][simd_lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (full_valid) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const uint r_sub = simd_id + k * 8u;
                const uint r = 32u + r_sub;
                const float s = s1_row[k];
                const float tile_max = simd_max(s);
                const float new_max = (l1[k] > 0.0f) ? max(m1[k], tile_max) : tile_max;
                const float rs = (l1[k] > 0.0f) ? exp2(m1[k] - new_max) : 0.0f;
                const float w = exp2(s - new_max);
                const float tile_sum = simd_sum(w);
                sh.p_nax[r][simd_lane] = half(w);
                if (simd_lane == 0u) {
                    sh.scratch.rs_tg[r_sub] = rs0[k];
                    sh.scratch.rs_tg[r] = (l1[k] > 0.0f) ? rs : 1.0f;
                }
                l1[k] = l1[k] * rs + tile_sum;
                m1[k] = new_max;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const uint r_sub = simd_id + k * 8u;
                const uint r = 32u + r_sub;
                const bool any_valid = (we1[k] > tile_start) && (tile_start + tile_len > ws1[k]);
                if (any_valid) {
                    const bool ok = (simd_lane < tile_len) && (t_lane >= ws1[k]) && (t_lane < we1[k]);
                    const float s = ok ? s1_row[k] : -INFINITY;
                    const float tile_max = simd_max(s);
                    const float new_max = (l1[k] > 0.0f) ? max(m1[k], tile_max) : tile_max;
                    const float rs = (l1[k] > 0.0f) ? exp2(m1[k] - new_max) : 0.0f;
                    const float w = ok ? exp2(s - new_max) : 0.0f;
                    const float tile_sum = simd_sum(w);
                    sh.p_nax[r][simd_lane] = half(w);
                    if (simd_lane == 0u) {
                        sh.scratch.rs_tg[r_sub] = rs0[k];
                        sh.scratch.rs_tg[r] = (l1[k] > 0.0f) ? rs : 1.0f;
                    }
                    l1[k] = l1[k] * rs + tile_sum;
                    m1[k] = new_max;
                } else {
                    sh.p_nax[r][simd_lane] = half(0.0h);
                    if (simd_lane == 0u) {
                        sh.scratch.rs_tg[r_sub] = rs0[k];
                        sh.scratch.rs_tg[r] = 1.0f;
                    }
                }
            }
        }

        // Overlapped V[32, 128] load ONCE across 8 SGs (4 rows/SG)
        for (uint tk = simd_id; tk < 32u; tk += 8u) {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (full_valid || tk < tile_len) {
                const uint t = tile_start + tk;
                const uint slot = is_swa ? ((cap_mask != 0u) ? (t & cap_mask) : (t % p.kv_cap)) : t;
                dst4[simd_lane] = muse_load_kv_hd128_vec4<KV_FMT>(
                    vc_f32, vc_i8, v_cache, v_scales, vs_q4, kv_head_base + ulong(slot), simd_lane);
            } else {
                dst4[simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale FP32 accumulator in registers
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                cT_o[i] *= sh.scratch.rs_tg[(uint)idx[1]];
            }
        }

        // 2d. ONE full 64x128x32 NAX call: O[64, 128] += P[64, 32] @ V[32, 128]
        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Epilogue
    if (simd_lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r0 = simd_id + k * 8u;
            sh.scratch.inv_l_tg[r0] = (l0[k] > 0.0f) ? (1.0f / l0[k]) : 0.0f;
            sh.scratch.inv_l_tg[32u + r0] = (l1[k] > 0.0f) ? (1.0f / l1[k]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) {
            auto idx = cT_o.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            const uint d = (uint)idx[0];
            const uint q_local = r / heads_per_tg;
            const uint h_local = r - q_local * heads_per_tg;
            const uint qi = q_tg_start + q_local;
            const uint hi = h_base + h_local;
            if (r < active_rows && qi < p.seq_len && hi < p.n_heads) {
                const ulong dst_off = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * 128ul;
                attn_out[dst_off + ulong(d)] = cT_o[i] * sh.scratch.inv_l_tg[r];
            }
        }
    }
}

kernel void muse_sdpa_nax_hd128_f32(
    device const float* q_buf [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device float* attn_out [[buffer(3)]],
    constant MuseSdpaParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Shared sh;
    muse_sdpa_nax_hd128_impl<0, false>(
        q_buf, k_cache, v_cache, nullptr, nullptr, attn_out, nullptr, nullptr, p, sh,
        tg_id.x, tg_id.y, 0u, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_i8(
    device const float* q_buf [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* attn_out [[buffer(5)]],
    constant MuseSdpaParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Shared sh;
    muse_sdpa_nax_hd128_impl<1, false>(
        q_buf, k_cache, v_cache, k_scales, v_scales, attn_out, nullptr, nullptr, p, sh,
        tg_id.x, tg_id.y, 0u, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_q4(
    device const float* q_buf [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* attn_out [[buffer(5)]],
    constant MuseSdpaParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Shared sh;
    muse_sdpa_nax_hd128_impl<2, false>(
        q_buf, k_cache, v_cache, k_scales, v_scales, attn_out, nullptr, nullptr, p, sh,
        tg_id.x, tg_id.y, 0u, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_prefill64_f32(
    device const float* q_buf [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device float* attn_out [[buffer(3)]],
    constant MuseSdpaParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64Shared sh;
    muse_sdpa_nax_hd128_prefill64_impl<0>(
        q_buf, k_cache, v_cache, nullptr, nullptr, attn_out, p, sh,
        tg_id.x, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_prefill64_i8(
    device const float* q_buf [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* attn_out [[buffer(5)]],
    constant MuseSdpaParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64Shared sh;
    muse_sdpa_nax_hd128_prefill64_impl<1>(
        q_buf, k_cache, v_cache, k_scales, v_scales, attn_out, p, sh,
        tg_id.x, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_prefill64_q4(
    device const float* q_buf [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* attn_out [[buffer(5)]],
    constant MuseSdpaParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64Shared sh;
    muse_sdpa_nax_hd128_prefill64_impl<2>(
        q_buf, k_cache, v_cache, k_scales, v_scales, attn_out, p, sh,
        tg_id.x, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_splitk_f32(
    device const float* q_buf [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device float* partial_out [[buffer(3)]],
    device float* partial_m [[buffer(4)]],
    device float* partial_l [[buffer(5)]],
    constant MuseSdpaParams& p [[buffer(6)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Shared sh;
    muse_sdpa_nax_hd128_impl<0, true>(
        q_buf, k_cache, v_cache, nullptr, nullptr, partial_out, partial_m, partial_l, p, sh,
        tg_id.x, tg_id.z, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_splitk_i8(
    device const float* q_buf [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    device float* partial_m [[buffer(6)]],
    device float* partial_l [[buffer(7)]],
    constant MuseSdpaParams& p [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Shared sh;
    muse_sdpa_nax_hd128_impl<1, true>(
        q_buf, k_cache, v_cache, k_scales, v_scales, partial_out, partial_m, partial_l, p, sh,
        tg_id.x, tg_id.z, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_splitk_q4(
    device const float* q_buf [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    device float* partial_m [[buffer(6)]],
    device float* partial_l [[buffer(7)]],
    constant MuseSdpaParams& p [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Shared sh;
    muse_sdpa_nax_hd128_impl<2, true>(
        q_buf, k_cache, v_cache, k_scales, v_scales, partial_out, partial_m, partial_l, p, sh,
        tg_id.x, tg_id.z, tg_id.y, simd_lane, simd_id);
}
// Dedicated M=1 16 Q-rows x 32 KV-tokens Split-K Metal 4 NAX SDPA (4 SGs, 14.1 KiB SRAM -> 2x TG residency!):
// Eliminates 50% zero-padded Q rows at M=1 and scales up to 64 splits (128 TGs) across all 40 M5 Max cores.
struct MuseSdpaNaxHd128M1Shared {
    half q_tile[16][128];   // 4,096 B
    half kv_tile[32][128];  // 8,192 B
    union {
        float s_nax[16][32]; // 2,048 B
        half  p_nax[16][32]; // 1,024 B
    } sp;
    float rs_tg[16];        //    64 B
};                          // Total = 14,400 B (< 16 KiB)

template <int KV_FMT>
static inline void muse_sdpa_nax_hd128_m1_splitk_impl(
    device const float* q_buf,
    device const uchar* k_cache,
    device const uchar* v_cache,
    device const half* k_scales,
    device const half* v_scales,
    device float* partial_out,
    device float* partial_m,
    device float* partial_l,
    constant MuseSdpaParams& p,
    threadgroup MuseSdpaNaxHd128M1Shared& sh,
    uint h_group,
    uint split_id,
    uint simd_lane,
    uint simd_id)
{
    if (p.head_dim != 128u || p.seq_len == 0u || p.n_kv_heads == 0u) return;
    const uint num_splits = max(1u, p.num_splits);
    if (split_id >= num_splits) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint h_base = h_group * 16u;
    if (h_base >= p.n_heads) return;

    const uint kvi = h_base / gqa;
    const uint qp = p.start_pos;
    const uint win_s = (p.sliding_window > 0u && (qp + 1u) > p.sliding_window) ? (qp + 1u - p.sliding_window) : 0u;
    const uint win_e = qp + 1u;
    const uint total_kv = win_e - win_s;
    const uint total_tiles = (total_kv + 31u) >> 5;
    const uint base_t = total_tiles / num_splits;
    const uint rem_t  = total_tiles - base_t * num_splits;
    const uint ti_begin = split_id * base_t + min(split_id, rem_t);
    const uint ti_end = ti_begin + base_t + ((split_id < rem_t) ? 1u : 0u);

    if (ti_begin >= ti_end) {
        for (uint r = simd_id; r < 16u; r += 4u) {
            const uint hi = h_base + r;
            if (hi < p.n_heads) {
                const ulong ml_idx = ulong(hi) * ulong(num_splits) + ulong(split_id);
                if (simd_lane == 0u) {
                    partial_m[ml_idx] = -INFINITY;
                    partial_l[ml_idx] = 0.0f;
                }
                reinterpret_cast<device float4*>(partial_out + ml_idx * 128ul)[simd_lane] = float4(0.0f);
            }
        }
        return;
    }

    const float scale_log2 = p.inv_sqrt_hd * MUSE_LOG2E;
    for (uint r = simd_id; r < 16u; r += 4u) {
        const uint hi = h_base + r;
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.q_tile[r]);
        if (hi < p.n_heads) {
            device const float4* q4 = reinterpret_cast<device const float4*>(q_buf + ulong(hi) * 128ul);
            dst4[simd_lane] = half4(q4[simd_lane] * scale_log2);
        } else {
            dst4[simd_lane] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<4>> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 128, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ  = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.q_tile[0][0],  dextents<int32_t, 2>(128, 16));
    auto tKV = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0], dextents<int32_t, 2>(128, 32));
    auto tS  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.sp.s_nax[0][0], dextents<int32_t, 2>(32, 16));
    auto tP  = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.sp.p_nax[0][0], dextents<int32_t, 2>(32, 16));

    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
    }

    float m_i[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float l_i[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const ulong kv_head_base = ulong(kvi) * ulong(p.kv_cap);
    const bool is_swa = (p.sliding_window > 0u);
    const uint cap_mask = p.kv_cap_mask;
    device const float* kc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(k_cache) : nullptr;
    device const float* vc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(v_cache) : nullptr;
    device const char*  kc_i8  = (KV_FMT == 1) ? reinterpret_cast<device const char*>(k_cache)  : nullptr;
    device const char*  vc_i8  = (KV_FMT == 1) ? reinterpret_cast<device const char*>(v_cache)  : nullptr;
    device const half2* ks_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(k_scales) : nullptr;
    device const half2* vs_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(v_scales) : nullptr;

    for (uint ti = ti_begin; ti < ti_end; ++ti) {
        const uint tile_start = win_s + (ti << 5);
        const uint tile_len = min(32u, win_e - tile_start);
        const bool full_valid = (tile_len == 32u);

        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (full_valid || tk < tile_len) {
                const uint t = tile_start + tk;
                const uint slot = is_swa ? ((cap_mask != 0u) ? (t & cap_mask) : (t % p.kv_cap)) : t;
                dst4[simd_lane] = muse_load_kv_hd128_vec4<KV_FMT>(
                    kc_f32, kc_i8, k_cache, k_scales, ks_q4, kv_head_base + ulong(slot), simd_lane);
            } else {
                dst4[simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_row[4];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            s_row[k] = sh.sp.s_nax[simd_id + k * 4u][simd_lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool lane_ok = full_valid || (simd_lane < tile_len);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            const float s = lane_ok ? s_row[k] : -INFINITY;
            const float tile_max = simd_max(s);
            const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
            const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
            const float w = lane_ok ? exp2(s - new_max) : 0.0f;
            const float tile_sum = simd_sum(w);
            sh.sp.p_nax[r][simd_lane] = half(w);
            if (simd_lane == 0u) sh.rs_tg[r] = (l_i[k] > 0.0f) ? rs : 1.0f;
            l_i[k] = l_i[k] * rs + tile_sum;
            m_i[k] = new_max;
        }

        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (full_valid || tk < tile_len) {
                const uint t = tile_start + tk;
                const uint slot = is_swa ? ((cap_mask != 0u) ? (t & cap_mask) : (t % p.kv_cap)) : t;
                dst4[simd_lane] = muse_load_kv_hd128_vec4<KV_FMT>(
                    vc_f32, vc_i8, v_cache, v_scales, vs_q4, kv_head_base + ulong(slot), simd_lane);
            } else {
                dst4[simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                cT_o[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }

        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            const uint hi = h_base + r;
            if (hi < p.n_heads) {
                const ulong ml_idx = ulong(hi) * ulong(num_splits) + ulong(split_id);
                partial_m[ml_idx] = (l_i[k] > 0.0f) ? (m_i[k] * MUSE_LN2) : -INFINITY;
                partial_l[ml_idx] = l_i[k];
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) {
            auto idx = cT_o.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            const uint d = (uint)idx[0];
            const uint hi = h_base + r;
            if (hi < p.n_heads) {
                const ulong ml_idx = ulong(hi) * ulong(num_splits) + ulong(split_id);
                partial_out[ml_idx * 128ul + ulong(d)] = cT_o[i];
            }
        }
    }
}

kernel void muse_sdpa_nax_hd128_m1_splitk_f32(
    device const float* q_buf [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device float* partial_out [[buffer(3)]],
    device float* partial_m [[buffer(4)]],
    device float* partial_l [[buffer(5)]],
    constant MuseSdpaParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Shared sh;
    muse_sdpa_nax_hd128_m1_splitk_impl<0>(
        q_buf, k_cache, v_cache, nullptr, nullptr, partial_out, partial_m, partial_l, p, sh,
        tg_id.x, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_m1_splitk_i8(
    device const float* q_buf [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    device float* partial_m [[buffer(6)]],
    device float* partial_l [[buffer(7)]],
    constant MuseSdpaParams& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Shared sh;
    muse_sdpa_nax_hd128_m1_splitk_impl<1>(
        q_buf, k_cache, v_cache, k_scales, v_scales, partial_out, partial_m, partial_l, p, sh,
        tg_id.x, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_m1_splitk_q4(
    device const float* q_buf [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    device float* partial_m [[buffer(6)]],
    device float* partial_l [[buffer(7)]],
    constant MuseSdpaParams& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Shared sh;
    muse_sdpa_nax_hd128_m1_splitk_impl<2>(
        q_buf, k_cache, v_cache, k_scales, v_scales, partial_out, partial_m, partial_l, p, sh,
        tg_id.x, tg_id.y, simd_lane, simd_id);
}

// ============================================================================
// 3b1. 4x-Wider Coalesced KV Loader (`ushort4` Q4-G32 / `uint4` I8-G64),
//      Ultra-Fast Prefill-64x64 (`BM=64, BN=64`, 8 SGs, 32 KiB SRAM, 2 iters/64 rows),
//      and Zero-TG-Barrier 1-SG/TG M=1 Split-K NAX FlashDecode (14.4 KiB SRAM)!
// ============================================================================

template <int KV_FMT>
static inline void muse_load_kv_hd128_4rows(
    device const float* c_f32,
    device const uchar* cache,
    device const half* sc_i8,
    device const half2* sc_q4,
    threadgroup half kv_tile[][128],
    ulong kv_head_base,
    uint tile_start,
    uint tile_len,
    bool full_valid,
    bool is_swa,
    uint cap_mask,
    uint kv_cap,
    uint row_base,
    uint simd_lane
) {
    if (KV_FMT == 2) {
        const uint r_sub = simd_lane >> 3;
        const uint g8 = simd_lane & 7u;
        const uint tk = row_base + r_sub;
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(kv_tile[tk]) + (g8 << 2);
        if (full_valid || tk < tile_len) {
            const uint t = tile_start + tk;
            const uint slot = is_swa ? ((cap_mask != 0u) ? (t & cap_mask) : (t % kv_cap)) : t;
            const ulong tok_idx = kv_head_base + ulong(slot);
            const half2 sm = sc_q4[tok_idx * 4ul + ulong(g8 >> 1)];
            const ushort4 pk = reinterpret_cast<device const ushort4*>(cache + tok_idx * 64ul)[g8];
            const half4 q0 = half4(half(pk.x & 0xFu), half((pk.x >> 4) & 0xFu), half((pk.x >> 8) & 0xFu), half((pk.x >> 12) & 0xFu));
            const half4 q1 = half4(half(pk.y & 0xFu), half((pk.y >> 4) & 0xFu), half((pk.y >> 8) & 0xFu), half((pk.y >> 12) & 0xFu));
            const half4 q2 = half4(half(pk.z & 0xFu), half((pk.z >> 4) & 0xFu), half((pk.z >> 8) & 0xFu), half((pk.z >> 12) & 0xFu));
            const half4 q3 = half4(half(pk.w & 0xFu), half((pk.w >> 4) & 0xFu), half((pk.w >> 8) & 0xFu), half((pk.w >> 12) & 0xFu));
            dst4[0] = fma(q0, sm.x, sm.y);
            dst4[1] = fma(q1, sm.x, sm.y);
            dst4[2] = fma(q2, sm.x, sm.y);
            dst4[3] = fma(q3, sm.x, sm.y);
        } else {
            dst4[0] = half4(0.0h);
            dst4[1] = half4(0.0h);
            dst4[2] = half4(0.0h);
            dst4[3] = half4(0.0h);
        }
    } else if (KV_FMT == 1) {
        const uint r_sub = simd_lane >> 3;
        const uint g8 = simd_lane & 7u;
        const uint tk = row_base + r_sub;
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(kv_tile[tk]) + (g8 << 2);
        if (full_valid || tk < tile_len) {
            const uint t = tile_start + tk;
            const uint slot = is_swa ? ((cap_mask != 0u) ? (t & cap_mask) : (t % kv_cap)) : t;
            const ulong tok_idx = kv_head_base + ulong(slot);
            const half sc = sc_i8[tok_idx * 2ul + ulong(g8 >> 2)];
            const uint4 pk = reinterpret_cast<device const uint4*>(cache + tok_idx * 128ul)[g8];
            dst4[0] = half4(as_type<char4>(pk.x)) * sc;
            dst4[1] = half4(as_type<char4>(pk.y)) * sc;
            dst4[2] = half4(as_type<char4>(pk.z)) * sc;
            dst4[3] = half4(as_type<char4>(pk.w)) * sc;
        } else {
            dst4[0] = half4(0.0h);
            dst4[1] = half4(0.0h);
            dst4[2] = half4(0.0h);
            dst4[3] = half4(0.0h);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            const uint tk = row_base + r;
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(kv_tile[tk]);
            if (full_valid || tk < tile_len) {
                const uint t = tile_start + tk;
                const uint slot = is_swa ? ((cap_mask != 0u) ? (t & cap_mask) : (t % kv_cap)) : t;
                const ulong tok_idx = kv_head_base + ulong(slot);
                dst4[simd_lane] = half4(reinterpret_cast<device const float4*>(c_f32 + tok_idx * 128ul)[simd_lane]);
            } else {
                dst4[simd_lane] = half4(0.0h);
            }
        }
    }
}

struct MuseSdpaNaxHd128Prefill64x64Shared {
    half kv_tile[64][128];     // 16,384 B
    union {
        float s_nax[64][64];   // 16,384 B
        struct {
            half  p_nax[64][64]; //  8,192 B
            float rs[64];        //    256 B
            float inv_l[64];     //    256 B (inv_l[0..7] also holds per-SG rescale flags during loop!)
        } pr;                    //  8,704 B
    } sp;                        // 16,384 B
};                               // Total = 32,768 B (exact 32 KiB)

template <int KV_FMT, bool SPLIT_K, bool GATED_F16_OUT>
static inline void muse_sdpa_nax_hd128_prefill64x64_core(
    device const half* q_half_gqa, // [n_kv_heads, seq_len * gqa, 128] pre-scaled by inv_sqrt_hd * log2(e)
    device const uchar* k_cache,
    device const uchar* v_cache,
    device const half* k_scales,
    device const half* v_scales,
    device const float* gate_buf,  // GATED_F16_OUT only: [seq_len, n_heads * 128]
    device float* out_f32,         // (!SPLIT_K && !GATED_F16_OUT): attn_out [seq_len, n_heads, 128]
    device half* out_f16,          // SPLIT_K: normalized partial_out_f16; GATED_F16_OUT: attn_out_f16
    device float2* partial_ml,     // SPLIT_K only: [seq_len, n_heads, num_splits] float2(m_log2, l)
    MuseSdpaParams p,
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared& sh,
    uint h_group,
    uint q_tile_raw,
    uint split_id,
    uint simd_lane,
    uint simd_id)
{
    if (p.head_dim != 128u || p.seq_len == 0u || p.n_kv_heads == 0u) return;
    const uint num_splits = SPLIT_K ? max(1u, p.num_splits) : 1u;
    if (SPLIT_K && split_id >= num_splits) return;
    const uint gqa = p.n_heads / p.n_kv_heads;
    if (gqa != 16u) return;
    const uint kvi = h_group;
    if (kvi >= p.n_kv_heads) return;
    const uint h_base = kvi * 16u;
    const uint num_q_tiles = (p.seq_len + 3u) >> 2;
    if (q_tile_raw >= num_q_tiles) return;
    // Reverse q_tile scheduling for Global NoPE prefill so longest causal tiles launch FIRST (no tail wave!)
    const uint q_tile = (!SPLIT_K && p.sliding_window == 0u) ? (num_q_tiles - 1u - q_tile_raw) : q_tile_raw;
    const uint q_tg_start = q_tile * 4u;
    if (q_tg_start >= p.seq_len) return;

    const uint q_tg_end = min(p.seq_len, q_tg_start + 4u);
    const uint active_rows = (q_tg_end - q_tg_start) * 16u;
    const uint q_pos_first = p.start_pos + q_tg_start;
    const uint q_pos_last  = p.start_pos + (q_tg_end - 1u);
    const uint tg_kv_begin = (p.sliding_window > 0u && (q_pos_first + 1u) > p.sliding_window)
        ? (q_pos_first + 1u - p.sliding_window)
        : 0u;
    const uint tg_kv_end = q_pos_last + 1u;
    const uint total_kv = (tg_kv_end > tg_kv_begin) ? (tg_kv_end - tg_kv_begin) : 0u;
    const uint total_tiles = (total_kv + 63u) >> 6;
    const uint base_t = SPLIT_K ? (total_tiles / num_splits) : total_tiles;
    const uint rem_t  = SPLIT_K ? (total_tiles - base_t * num_splits) : 0u;
    const uint ti_begin = SPLIT_K ? (split_id * base_t + min(split_id, rem_t)) : 0u;
    const uint ti_end   = SPLIT_K ? (ti_begin + base_t + ((split_id < rem_t) ? 1u : 0u)) : total_tiles;

    if (SPLIT_K && ti_begin >= ti_end) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r = simd_id + k * 8u;
            if (r < active_rows) {
                const uint qi = q_tg_start + (r >> 4);
                const uint hi = h_base + (r & 15u);
                const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
                if (simd_lane == 0u) {
                    partial_ml[ml_idx] = float2(-INFINITY, 0.0f);
                }
                reinterpret_cast<device half4*>(out_f16 + ml_idx * 128ul)[simd_lane] = half4(0.0h);
            }
        }
        return;
    }

    const uint interior_start = (p.sliding_window > 0u && (q_pos_last + 1u) > p.sliding_window)
        ? (q_pos_last + 1u - p.sliding_window)
        : 0u;
    const uint interior_end = q_pos_first + 1u;
    uint ti_int_begin = (interior_start > tg_kv_begin) ? ((interior_start - tg_kv_begin + 63u) >> 6) : 0u;
    uint ti_int_end = (interior_end > tg_kv_begin) ? ((interior_end - tg_kv_begin) >> 6) : 0u;
    ti_int_begin = min(ti_int_begin, total_tiles);
    ti_int_end = min(max(ti_int_begin, ti_int_end), total_tiles);

    const uint p1_beg = ti_begin;
    const uint p1_end = min(ti_end, max(ti_begin, ti_int_begin));
    const uint p2_beg = p1_end;
    const uint p2_end = min(ti_end, max(p1_end, ti_int_end));
    const uint p3_beg = p2_end;
    const uint p3_end = ti_end;

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<8>> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        64, 128, 64, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    const int q_total_rows = static_cast<int>(p.seq_len * 16u);
    device half* q_kvi_ptr = const_cast<device half*>(q_half_gqa + ulong(kvi) * ulong(p.seq_len) * 16ul * 128ul);
    auto tQ_dev = tensor<device half, dextents<int32_t, 2>, tensor_inline>(q_kvi_ptr, dextents<int32_t, 2>(128, q_total_rows));
    const int q_row0 = static_cast<int>(q_tg_start * 16u);
    const bool full_q_tile = (q_tg_start + 4u <= p.seq_len);

    auto tKV = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0],      dextents<int32_t, 2>(128, 64));
    auto tS  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.sp.s_nax[0][0],     dextents<int32_t, 2>(64, 64));
    auto tP  = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.sp.pr.p_nax[0][0],  dextents<int32_t, 2>(64, 64));

    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
    }

    float m_i[8], l_i[8];
    uint ws[8], we[8];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        m_i[k] = -INFINITY;
        l_i[k] = 0.0f;
        const uint r = simd_id + k * 8u;
        const uint qi = q_tg_start + (r >> 4);
        if (r < active_rows && qi < p.seq_len) {
            const uint qp = p.start_pos + qi;
            ws[k] = (p.sliding_window > 0u && (qp + 1u) > p.sliding_window) ? (qp + 1u - p.sliding_window) : 0u;
            we[k] = qp + 1u;
        } else {
            ws[k] = 0u;
            we[k] = 0u;
        }
    }

    const ulong kv_head_base = ulong(kvi) * ulong(p.kv_cap);
    const bool is_swa = (p.sliding_window > 0u);
    const uint cap_mask = p.kv_cap_mask;
    device const float* kc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(k_cache) : nullptr;
    device const float* vc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(v_cache) : nullptr;
    device const half2* ks_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(k_scales) : nullptr;
    device const half2* vs_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(v_scales) : nullptr;

    // Phase 1: Left boundary tiles (0 for Global NoPE, <=1 for SWA)
    for (uint ti = p1_beg; ti < p1_end; ++ti) {
        const uint tile_start = tg_kv_begin + (ti << 6);
        const uint tile_len = min(64u, tg_kv_end - tile_start);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(kc_f32, k_cache, k_scales, ks_q4, sh.kv_tile,
                kv_head_base, tile_start, tile_len, false, is_swa, cap_mask, p.kv_cap, (u * 8u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (full_q_tile) {
            auto q_s = tQ_dev.template slice<128, 64>(0, q_row0);
            op_qk.run(q_s, tKV, tS);
        } else {
            auto q_s = tQ_dev.slice(0, q_row0);
            op_qk.run(q_s, tKV, tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s0_row[8], s1_row[8];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r = simd_id + k * 8u;
            s0_row[k] = sh.sp.s_nax[r][simd_lane];
            s1_row[k] = sh.sp.s_nax[r][simd_lane + 32u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint t0 = tile_start + simd_lane;
        const uint t1 = tile_start + simd_lane + 32u;
        bool sg_rs = false;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r = simd_id + k * 8u;
            const bool any_valid = (we[k] > tile_start) && (tile_start + tile_len > ws[k]);
            if (any_valid) {
                const bool ok0 = (simd_lane < tile_len) && (t0 >= ws[k]) && (t0 < we[k]);
                const bool ok1 = ((simd_lane + 32u) < tile_len) && (t1 >= ws[k]) && (t1 < we[k]);
                const float s0 = ok0 ? s0_row[k] : -INFINITY;
                const float s1 = ok1 ? s1_row[k] : -INFINITY;
                const float tile_max = simd_max(max(s0, s1));
                const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
                const float w0 = ok0 ? exp2(s0 - new_max) : 0.0f;
                const float w1 = ok1 ? exp2(s1 - new_max) : 0.0f;
                const float tile_sum = simd_sum(w0 + w1);
                sh.sp.pr.p_nax[r][simd_lane] = half(w0);
                sh.sp.pr.p_nax[r][simd_lane + 32u] = half(w1);
                const float rs_store = (l_i[k] > 0.0f) ? rs : 1.0f;
                if (simd_lane == 0u) {
                    sh.sp.pr.rs[r] = rs_store;
                    if (rs_store != 1.0f) sg_rs = true;
                }
                l_i[k] = l_i[k] * rs + tile_sum;
                m_i[k] = new_max;
            } else {
                sh.sp.pr.p_nax[r][simd_lane] = half(0.0h);
                sh.sp.pr.p_nax[r][simd_lane + 32u] = half(0.0h);
                if (simd_lane == 0u) sh.sp.pr.rs[r] = 1.0f;
            }
        }
        if (simd_lane == 0u) sh.sp.pr.inv_l[simd_id] = sg_rs ? 1.0f : 0.0f;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(vc_f32, v_cache, v_scales, vs_q4, sh.kv_tile,
                kv_head_base, tile_start, tile_len, false, is_swa, cap_mask, p.kv_cap, (u * 8u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool any_rs = ((sh.sp.pr.inv_l[0] + sh.sp.pr.inv_l[1] + sh.sp.pr.inv_l[2] + sh.sp.pr.inv_l[3]) +
                             (sh.sp.pr.inv_l[4] + sh.sp.pr.inv_l[5] + sh.sp.pr.inv_l[6] + sh.sp.pr.inv_l[7])) != 0.0f;
        if (any_rs) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    cT_o[i] *= sh.sp.pr.rs[(uint)idx[1]];
                }
            }
        }
        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 2: Hoisted Branchless Interior Unmasked Loop + Conditional cT_o Rescale Skip!
    for (uint ti = p2_beg; ti < p2_end; ++ti) {
        const uint tile_start = tg_kv_begin + (ti << 6);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(kc_f32, k_cache, k_scales, ks_q4, sh.kv_tile,
                kv_head_base, tile_start, 64u, true, is_swa, cap_mask, p.kv_cap, (u * 8u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (full_q_tile) {
            auto q_s = tQ_dev.template slice<128, 64>(0, q_row0);
            op_qk.run(q_s, tKV, tS);
        } else {
            auto q_s = tQ_dev.slice(0, q_row0);
            op_qk.run(q_s, tKV, tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s0_row[8], s1_row[8];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r = simd_id + k * 8u;
            s0_row[k] = sh.sp.s_nax[r][simd_lane];
            s1_row[k] = sh.sp.s_nax[r][simd_lane + 32u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool sg_rs = false;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r = simd_id + k * 8u;
            const float s0 = s0_row[k];
            const float s1 = s1_row[k];
            const float tile_max = simd_max(max(s0, s1));
            const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
            const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
            const float w0 = exp2(s0 - new_max);
            const float w1 = exp2(s1 - new_max);
            const float tile_sum = simd_sum(w0 + w1);
            sh.sp.pr.p_nax[r][simd_lane] = half(w0);
            sh.sp.pr.p_nax[r][simd_lane + 32u] = half(w1);
            const float rs_store = (l_i[k] > 0.0f) ? rs : 1.0f;
            if (simd_lane == 0u) {
                sh.sp.pr.rs[r] = rs_store;
                if (rs_store != 1.0f) sg_rs = true;
            }
            l_i[k] = l_i[k] * rs + tile_sum;
            m_i[k] = new_max;
        }
        if (simd_lane == 0u) sh.sp.pr.inv_l[simd_id] = sg_rs ? 1.0f : 0.0f;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(vc_f32, v_cache, v_scales, vs_q4, sh.kv_tile,
                kv_head_base, tile_start, 64u, true, is_swa, cap_mask, p.kv_cap, (u * 8u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool any_rs = ((sh.sp.pr.inv_l[0] + sh.sp.pr.inv_l[1] + sh.sp.pr.inv_l[2] + sh.sp.pr.inv_l[3]) +
                             (sh.sp.pr.inv_l[4] + sh.sp.pr.inv_l[5] + sh.sp.pr.inv_l[6] + sh.sp.pr.inv_l[7])) != 0.0f;
        if (any_rs) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    cT_o[i] *= sh.sp.pr.rs[(uint)idx[1]];
                }
            }
        }
        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 3: Right causal boundary tiles (<= 1 tile)
    for (uint ti = p3_beg; ti < p3_end; ++ti) {
        const uint tile_start = tg_kv_begin + (ti << 6);
        const uint tile_len = min(64u, tg_kv_end - tile_start);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(kc_f32, k_cache, k_scales, ks_q4, sh.kv_tile,
                kv_head_base, tile_start, tile_len, false, is_swa, cap_mask, p.kv_cap, (u * 8u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (full_q_tile) {
            auto q_s = tQ_dev.template slice<128, 64>(0, q_row0);
            op_qk.run(q_s, tKV, tS);
        } else {
            auto q_s = tQ_dev.slice(0, q_row0);
            op_qk.run(q_s, tKV, tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s0_row[8], s1_row[8];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r = simd_id + k * 8u;
            s0_row[k] = sh.sp.s_nax[r][simd_lane];
            s1_row[k] = sh.sp.s_nax[r][simd_lane + 32u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint t0 = tile_start + simd_lane;
        const uint t1 = tile_start + simd_lane + 32u;
        bool sg_rs = false;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r = simd_id + k * 8u;
            const bool any_valid = (we[k] > tile_start) && (tile_start + tile_len > ws[k]);
            if (any_valid) {
                const bool ok0 = (simd_lane < tile_len) && (t0 >= ws[k]) && (t0 < we[k]);
                const bool ok1 = ((simd_lane + 32u) < tile_len) && (t1 >= ws[k]) && (t1 < we[k]);
                const float s0 = ok0 ? s0_row[k] : -INFINITY;
                const float s1 = ok1 ? s1_row[k] : -INFINITY;
                const float tile_max = simd_max(max(s0, s1));
                const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
                const float w0 = ok0 ? exp2(s0 - new_max) : 0.0f;
                const float w1 = ok1 ? exp2(s1 - new_max) : 0.0f;
                const float tile_sum = simd_sum(w0 + w1);
                sh.sp.pr.p_nax[r][simd_lane] = half(w0);
                sh.sp.pr.p_nax[r][simd_lane + 32u] = half(w1);
                const float rs_store = (l_i[k] > 0.0f) ? rs : 1.0f;
                if (simd_lane == 0u) {
                    sh.sp.pr.rs[r] = rs_store;
                    if (rs_store != 1.0f) sg_rs = true;
                }
                l_i[k] = l_i[k] * rs + tile_sum;
                m_i[k] = new_max;
            } else {
                sh.sp.pr.p_nax[r][simd_lane] = half(0.0h);
                sh.sp.pr.p_nax[r][simd_lane + 32u] = half(0.0h);
                if (simd_lane == 0u) sh.sp.pr.rs[r] = 1.0f;
            }
        }
        if (simd_lane == 0u) sh.sp.pr.inv_l[simd_id] = sg_rs ? 1.0f : 0.0f;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(vc_f32, v_cache, v_scales, vs_q4, sh.kv_tile,
                kv_head_base, tile_start, tile_len, false, is_swa, cap_mask, p.kv_cap, (u * 8u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool any_rs = ((sh.sp.pr.inv_l[0] + sh.sp.pr.inv_l[1] + sh.sp.pr.inv_l[2] + sh.sp.pr.inv_l[3]) +
                             (sh.sp.pr.inv_l[4] + sh.sp.pr.inv_l[5] + sh.sp.pr.inv_l[6] + sh.sp.pr.inv_l[7])) != 0.0f;
        if (any_rs) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    cT_o[i] *= sh.sp.pr.rs[(uint)idx[1]];
                }
            }
        }
        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: normalize by 1/l_i (eliminates FP16 overflow at any context length!)
    if (simd_lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r = simd_id + k * 8u;
            sh.sp.pr.inv_l[r] = (l_i[k] > 0.0f) ? (1.0f / l_i[k]) : 0.0f;
            if (SPLIT_K && r < active_rows) {
                const uint qi = q_tg_start + (r >> 4);
                const uint hi = h_base + (r & 15u);
                const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
                partial_ml[ml_idx] = (l_i[k] > 0.0f) ? float2(m_i[k], l_i[k]) : float2(-INFINITY, 0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (SPLIT_K) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                const uint d = (uint)idx[0];
                if (r < active_rows) {
                    const uint qi = q_tg_start + (r >> 4);
                    const uint hi = h_base + (r & 15u);
                    const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
                    const float val = cT_o[i] * sh.sp.pr.inv_l[r];
                    out_f16[ml_idx * 128ul + ulong(d)] = half(clamp(val, -65504.0f, 65504.0f));
                }
            }
        }
    } else if (GATED_F16_OUT) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                const uint d = (uint)idx[0];
                if (r < active_rows) {
                    const uint qi = q_tg_start + (r >> 4);
                    const uint hi = h_base + (r & 15u);
                    const ulong dst_off = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * 128ul + ulong(d);
                    const float o_val = cT_o[i] * sh.sp.pr.inv_l[r];
                    const float g_val = gate_buf[dst_off];
                    const float gated = o_val / (1.0f + exp2(-g_val * MUSE_LOG2E));
                    out_f16[dst_off] = half(clamp(gated, -65504.0f, 65504.0f));
                }
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                const uint d = (uint)idx[0];
                if (r < active_rows) {
                    const uint qi = q_tg_start + (r >> 4);
                    const uint hi = h_base + (r & 15u);
                    const ulong dst_off = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * 128ul;
                    out_f32[dst_off + ulong(d)] = cT_o[i] * sh.sp.pr.inv_l[r];
                }
            }
        }
    }
}

kernel void muse_sdpa_nax_hd128_prefill64x64_f32(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device float* attn_out [[buffer(3)]],
    constant MuseSdpaParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared sh;
    muse_sdpa_nax_hd128_prefill64x64_core<0, false, false>(
        q_half_gqa, k_cache, v_cache, nullptr, nullptr, nullptr, attn_out, nullptr, nullptr, p, sh,
        tg_id.x, tg_id.y, 0u, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_prefill64x64_i8(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* attn_out [[buffer(5)]],
    constant MuseSdpaParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared sh;
    muse_sdpa_nax_hd128_prefill64x64_core<1, false, false>(
        q_half_gqa, k_cache, v_cache, k_scales, v_scales, nullptr, attn_out, nullptr, nullptr, p, sh,
        tg_id.x, tg_id.y, 0u, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_prefill64x64_q4(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* attn_out [[buffer(5)]],
    constant MuseSdpaParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared sh;
    muse_sdpa_nax_hd128_prefill64x64_core<2, false, false>(
        q_half_gqa, k_cache, v_cache, k_scales, v_scales, nullptr, attn_out, nullptr, nullptr, p, sh,
        tg_id.x, tg_id.y, 0u, simd_lane, simd_id);
}

// Prefill64x64 with fused `exp2` sigmoid output gate -> FP16 `attn_out_f16` (halves attn_out DRAM & eliminates slow exp()!)
kernel void muse_sdpa_nax_hd128_prefill64x64_gated_f16_f32(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const float* gate_buf [[buffer(3)]],
    device half* attn_out_f16 [[buffer(4)]],
    constant MuseSdpaParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared sh;
    muse_sdpa_nax_hd128_prefill64x64_core<0, false, true>(
        q_half_gqa, k_cache, v_cache, nullptr, nullptr, gate_buf, nullptr, attn_out_f16, nullptr, p, sh,
        tg_id.x, tg_id.y, 0u, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_prefill64x64_gated_f16_i8(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device const float* gate_buf [[buffer(5)]],
    device half* attn_out_f16 [[buffer(6)]],
    constant MuseSdpaParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared sh;
    muse_sdpa_nax_hd128_prefill64x64_core<1, false, true>(
        q_half_gqa, k_cache, v_cache, k_scales, v_scales, gate_buf, nullptr, attn_out_f16, nullptr, p, sh,
        tg_id.x, tg_id.y, 0u, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_prefill64x64_gated_f16_q4(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device const float* gate_buf [[buffer(5)]],
    device half* attn_out_f16 [[buffer(6)]],
    constant MuseSdpaParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared sh;
    muse_sdpa_nax_hd128_prefill64x64_core<2, false, true>(
        q_half_gqa, k_cache, v_cache, k_scales, v_scales, gate_buf, nullptr, attn_out_f16, nullptr, p, sh,
        tg_id.x, tg_id.y, 0u, simd_lane, simd_id);
}

// Cooperative 8-SG BM=64xBN=64 Split-K NAX SDPA -> Normalized FP16 `partial_out` + `float2 partial_ml`
// (32 FP32 cT_o regs/thread, 0 idle SGs for any M>=2, BN=64 halving barriers & tile loop, conditional rescale!)
kernel void muse_sdpa_nax_hd128_splitk64x64_f16_f32(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device half* partial_out [[buffer(3)]],
    device float2* partial_ml [[buffer(4)]],
    constant MuseSdpaParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared sh;
    muse_sdpa_nax_hd128_prefill64x64_core<0, true, false>(
        q_half_gqa, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, partial_out, partial_ml, p, sh,
        tg_id.x, tg_id.z, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_splitk64x64_f16_i8(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device half* partial_out [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    constant MuseSdpaParams& p [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared sh;
    muse_sdpa_nax_hd128_prefill64x64_core<1, true, false>(
        q_half_gqa, k_cache, v_cache, k_scales, v_scales, nullptr, nullptr, partial_out, partial_ml, p, sh,
        tg_id.x, tg_id.z, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_splitk64x64_f16_q4(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device half* partial_out [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    constant MuseSdpaParams& p [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared sh;
    muse_sdpa_nax_hd128_prefill64x64_core<2, true, false>(
        q_half_gqa, k_cache, v_cache, k_scales, v_scales, nullptr, nullptr, partial_out, partial_ml, p, sh,
        tg_id.x, tg_id.z, tg_id.y, simd_lane, simd_id);
}

// Single-Dispatch Batched Cooperative 8-SG BM=64xBN=64 Split-K SDPA across B=2..8 heterogeneous slots!
// Grid = (n_kv_heads, max_splits, total_q_tiles), TG = (256, 1, 1). `p._pad1` carries `batch_size`.
template <int KV_FMT>
static inline void muse_sdpa_nax_hd128_splitk64x64_f16_batch_entry(
    device const half* q_half_gqa,
    device half* partial_out,
    device float2* partial_ml,
    constant MuseSdpaParams& p,
    constant MuseBatchSlotDesc* slots,
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared& sh,
    uint3 tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint batch_size = p._pad1;
    const uint qt_global = tg_id.z;
    uint bi = batch_size;
    for (uint b = 0u; b < batch_size; ++b) {
        const uint n_qt = (slots[b].q_len + 3u) >> 2;
        if (qt_global >= slots[b].q_tile_off && qt_global < slots[b].q_tile_off + n_qt) {
            bi = b;
            break;
        }
    }
    if (bi >= batch_size) return;
    const MuseBatchSlotDesc desc = slots[bi];
    const uint n_sp = max(1u, desc.num_splits);
    if (tg_id.y >= n_sp) return;

    MuseSdpaParams p_slot = p;
    p_slot.seq_len = desc.q_len;
    p_slot.start_pos = desc.start_pos;
    p_slot.kv_cap = desc.kv_cap;
    p_slot.kv_cap_mask = desc.kv_cap_mask;
    p_slot.num_splits = n_sp;

    const ulong q16_off = ulong(desc.row_off) * ulong(p.n_heads) * 128ul;
    const ulong po_off = ulong(desc.po_row_off) * ulong(p.n_heads) * 128ul;
    const ulong ml_off = ulong(desc.po_row_off) * ulong(p.n_heads);

    muse_sdpa_nax_hd128_prefill64x64_core<KV_FMT, true, false>(
        q_half_gqa + q16_off,
        desc.k_cache,
        desc.v_cache,
        desc.k_scales,
        desc.v_scales,
        nullptr,
        nullptr,
        partial_out + po_off,
        partial_ml + ml_off,
        p_slot,
        sh,
        tg_id.x,
        qt_global - desc.q_tile_off,
        tg_id.y,
        simd_lane,
        simd_id);
}

kernel void muse_sdpa_nax_hd128_splitk64x64_f16_batch_f32(
    device const half* q_half_gqa [[buffer(0)]],
    device half* partial_out [[buffer(1)]],
    device float2* partial_ml [[buffer(2)]],
    constant MuseSdpaParams& p [[buffer(3)]],
    constant MuseBatchSlotDesc* slots [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared sh;
    muse_sdpa_nax_hd128_splitk64x64_f16_batch_entry<0>(q_half_gqa, partial_out, partial_ml, p, slots, sh, tg_id, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_splitk64x64_f16_batch_i8(
    device const half* q_half_gqa [[buffer(0)]],
    device half* partial_out [[buffer(1)]],
    device float2* partial_ml [[buffer(2)]],
    constant MuseSdpaParams& p [[buffer(3)]],
    constant MuseBatchSlotDesc* slots [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared sh;
    muse_sdpa_nax_hd128_splitk64x64_f16_batch_entry<1>(q_half_gqa, partial_out, partial_ml, p, slots, sh, tg_id, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_splitk64x64_f16_batch_q4(
    device const half* q_half_gqa [[buffer(0)]],
    device half* partial_out [[buffer(1)]],
    device float2* partial_ml [[buffer(2)]],
    constant MuseSdpaParams& p [[buffer(3)]],
    constant MuseBatchSlotDesc* slots [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared sh;
    muse_sdpa_nax_hd128_splitk64x64_f16_batch_entry<2>(q_half_gqa, partial_out, partial_ml, p, slots, sh, tg_id, simd_lane, simd_id);
}

// Single-Dispatch Batched Gated FP16 Prefill64x64 across B=2..8 slots (for packed batch prefill!)
template <int KV_FMT>
static inline void muse_sdpa_nax_hd128_prefill64x64_gated_f16_batch_entry(
    device const half* q_half_gqa,
    device const float* gate_buf,
    device half* attn_out_f16,
    constant MuseSdpaParams& p,
    constant MuseBatchSlotDesc* slots,
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared& sh,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint batch_size = p._pad1;
    const uint qt_global = tg_id.y;
    uint bi = batch_size;
    for (uint b = 0u; b < batch_size; ++b) {
        const uint n_qt = (slots[b].q_len + 3u) >> 2;
        if (qt_global >= slots[b].q_tile_off && qt_global < slots[b].q_tile_off + n_qt) {
            bi = b;
            break;
        }
    }
    if (bi >= batch_size) return;
    const MuseBatchSlotDesc desc = slots[bi];

    MuseSdpaParams p_slot = p;
    p_slot.seq_len = desc.q_len;
    p_slot.start_pos = desc.start_pos;
    p_slot.kv_cap = desc.kv_cap;
    p_slot.kv_cap_mask = desc.kv_cap_mask;
    p_slot.num_splits = 1u;

    const ulong row_elem_off = ulong(desc.row_off) * ulong(p.n_heads) * 128ul;
    muse_sdpa_nax_hd128_prefill64x64_core<KV_FMT, false, true>(
        q_half_gqa + row_elem_off,
        desc.k_cache,
        desc.v_cache,
        desc.k_scales,
        desc.v_scales,
        gate_buf + row_elem_off,
        nullptr,
        attn_out_f16 + row_elem_off,
        nullptr,
        p_slot,
        sh,
        tg_id.x,
        qt_global - desc.q_tile_off,
        0u,
        simd_lane,
        simd_id);
}

kernel void muse_sdpa_nax_hd128_prefill64x64_gated_f16_batch_f32(
    device const half* q_half_gqa [[buffer(0)]],
    device const float* gate_buf [[buffer(1)]],
    device half* attn_out_f16 [[buffer(2)]],
    constant MuseSdpaParams& p [[buffer(3)]],
    constant MuseBatchSlotDesc* slots [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared sh;
    muse_sdpa_nax_hd128_prefill64x64_gated_f16_batch_entry<0>(q_half_gqa, gate_buf, attn_out_f16, p, slots, sh, tg_id, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_prefill64x64_gated_f16_batch_i8(
    device const half* q_half_gqa [[buffer(0)]],
    device const float* gate_buf [[buffer(1)]],
    device half* attn_out_f16 [[buffer(2)]],
    constant MuseSdpaParams& p [[buffer(3)]],
    constant MuseBatchSlotDesc* slots [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared sh;
    muse_sdpa_nax_hd128_prefill64x64_gated_f16_batch_entry<1>(q_half_gqa, gate_buf, attn_out_f16, p, slots, sh, tg_id, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_prefill64x64_gated_f16_batch_q4(
    device const half* q_half_gqa [[buffer(0)]],
    device const float* gate_buf [[buffer(1)]],
    device half* attn_out_f16 [[buffer(2)]],
    constant MuseSdpaParams& p [[buffer(3)]],
    constant MuseBatchSlotDesc* slots [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128Prefill64x64Shared sh;
    muse_sdpa_nax_hd128_prefill64x64_gated_f16_batch_entry<2>(q_half_gqa, gate_buf, attn_out_f16, p, slots, sh, tg_id, simd_lane, simd_id);
}

// ============================================================================
// 3b1a. Cooperative 8-SG High-Occupancy BM=64xBN=32 (16 KiB = 2 TGs/core!)
//       AND 2x-KV-Reuse BM=128xBN=32 (8 toks x 16 heads, 25 KiB, disjoint S/P)
//       Split-K NAX SDPA -> Normalized FP16 `partial_out` + `float2 partial_ml`
// ============================================================================

struct MuseSdpaNaxHd128SplitK64x32CoopShared {
    half kv_tile[32][128];       //  8,192 B
    union {
        float s_nax[64][32];     //  8,192 B
        struct {
            half  p_nax[64][32]; //  4,096 B
            float rs[64];        //    256 B
            float inv_l[64];     //    256 B
        } pr;                    //  4,608 B
    } sp;                        //  8,192 B
};                               // Total = 16,384 B (exact 16 KiB -> 2 TGs/core!)

template <int KV_FMT>
static inline void muse_sdpa_nax_hd128_splitk64x32_coop_core(
    device const half* q_half_gqa,
    device const uchar* k_cache,
    device const uchar* v_cache,
    device const half* k_scales,
    device const half* v_scales,
    device half* out_f16,
    device float2* partial_ml,
    MuseSdpaParams p,
    threadgroup MuseSdpaNaxHd128SplitK64x32CoopShared& sh,
    uint h_group,
    uint q_tile,
    uint split_id,
    uint simd_lane,
    uint simd_id)
{
    if (p.head_dim != 128u || p.seq_len == 0u || p.n_kv_heads == 0u) return;
    const uint num_splits = max(1u, p.num_splits);
    if (split_id >= num_splits) return;
    const uint gqa = p.n_heads / p.n_kv_heads;
    if (gqa != 16u) return;
    const uint kvi = h_group;
    if (kvi >= p.n_kv_heads) return;
    const uint h_base = kvi * 16u;
    const uint q_tg_start = q_tile * 4u;
    if (q_tg_start >= p.seq_len) return;

    const uint q_tg_end = min(p.seq_len, q_tg_start + 4u);
    const uint active_rows = (q_tg_end - q_tg_start) * 16u;
    const uint q_pos_first = p.start_pos + q_tg_start;
    const uint q_pos_last  = p.start_pos + (q_tg_end - 1u);
    const uint tg_kv_begin = (p.sliding_window > 0u && (q_pos_first + 1u) > p.sliding_window)
        ? (q_pos_first + 1u - p.sliding_window)
        : 0u;
    const uint tg_kv_end = q_pos_last + 1u;
    const uint total_kv = (tg_kv_end > tg_kv_begin) ? (tg_kv_end - tg_kv_begin) : 0u;
    const uint total_tiles = (total_kv + 31u) >> 5;
    const uint base_t = total_tiles / num_splits;
    const uint rem_t  = total_tiles - base_t * num_splits;
    const uint ti_begin = split_id * base_t + min(split_id, rem_t);
    const uint ti_end   = ti_begin + base_t + ((split_id < rem_t) ? 1u : 0u);

    if (ti_begin >= ti_end) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r = simd_id + k * 8u;
            if (r < active_rows) {
                const uint qi = q_tg_start + (r >> 4);
                const uint hi = h_base + (r & 15u);
                const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
                if (simd_lane == 0u) partial_ml[ml_idx] = float2(-INFINITY, 0.0f);
                reinterpret_cast<device half4*>(out_f16 + ml_idx * 128ul)[simd_lane] = half4(0.0h);
            }
        }
        return;
    }

    const uint interior_start = (p.sliding_window > 0u && (q_pos_last + 1u) > p.sliding_window)
        ? (q_pos_last + 1u - p.sliding_window)
        : 0u;
    const uint interior_end = q_pos_first + 1u;
    uint ti_int_begin = (interior_start > tg_kv_begin) ? ((interior_start - tg_kv_begin + 31u) >> 5) : 0u;
    uint ti_int_end = (interior_end > tg_kv_begin) ? ((interior_end - tg_kv_begin) >> 5) : 0u;
    ti_int_begin = min(ti_int_begin, total_tiles);
    ti_int_end = min(max(ti_int_begin, ti_int_end), total_tiles);

    const uint p1_beg = ti_begin;
    const uint p1_end = min(ti_end, max(ti_begin, ti_int_begin));
    const uint p2_beg = p1_end;
    const uint p2_end = min(ti_end, max(p1_end, ti_int_end));
    const uint p3_beg = p2_end;
    const uint p3_end = ti_end;

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        64, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<8>> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        64, 128, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    const int q_total_rows = static_cast<int>(p.seq_len * 16u);
    device half* q_kvi_ptr = const_cast<device half*>(q_half_gqa + ulong(kvi) * ulong(p.seq_len) * 16ul * 128ul);
    auto tQ_dev = tensor<device half, dextents<int32_t, 2>, tensor_inline>(q_kvi_ptr, dextents<int32_t, 2>(128, q_total_rows));
    const int q_row0 = static_cast<int>(q_tg_start * 16u);
    const bool full_q_tile = (q_tg_start + 4u <= p.seq_len);

    auto tKV = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0],     dextents<int32_t, 2>(128, 32));
    auto tS  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.sp.s_nax[0][0],    dextents<int32_t, 2>(32, 64));
    auto tP  = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.sp.pr.p_nax[0][0], dextents<int32_t, 2>(32, 64));

    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
    }

    float m_i[8], l_i[8];
    uint ws[8], we[8];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        m_i[k] = -INFINITY;
        l_i[k] = 0.0f;
        const uint r = simd_id + k * 8u;
        const uint qi = q_tg_start + (r >> 4);
        if (r < active_rows && qi < p.seq_len) {
            const uint qp = p.start_pos + qi;
            ws[k] = (p.sliding_window > 0u && (qp + 1u) > p.sliding_window) ? (qp + 1u - p.sliding_window) : 0u;
            we[k] = qp + 1u;
        } else {
            ws[k] = 0u;
            we[k] = 0u;
        }
    }

    const ulong kv_head_base = ulong(kvi) * ulong(p.kv_cap);
    const bool is_swa = (p.sliding_window > 0u);
    const uint cap_mask = p.kv_cap_mask;
    device const float* kc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(k_cache) : nullptr;
    device const float* vc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(v_cache) : nullptr;
    device const half2* ks_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(k_scales) : nullptr;
    device const half2* vs_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(v_scales) : nullptr;

    for (uint ti = p1_beg; ti < p1_end; ++ti) {
        const uint tile_start = tg_kv_begin + (ti << 5);
        const uint tile_len = min(32u, tg_kv_end - tile_start);
        muse_load_kv_hd128_4rows<KV_FMT>(kc_f32, k_cache, k_scales, ks_q4, sh.kv_tile,
            kv_head_base, tile_start, tile_len, false, is_swa, cap_mask, p.kv_cap, simd_id * 4u, simd_lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (full_q_tile) { auto q_s = tQ_dev.template slice<128, 64>(0, q_row0); op_qk.run(q_s, tKV, tS); }
        else { auto q_s = tQ_dev.slice(0, q_row0); op_qk.run(q_s, tKV, tS); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_row[8];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) s_row[k] = sh.sp.s_nax[simd_id + k * 8u][simd_lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint t_lane = tile_start + simd_lane;
        bool sg_rs = false;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r = simd_id + k * 8u;
            const bool any_valid = (we[k] > tile_start) && (tile_start + tile_len > ws[k]);
            if (any_valid) {
                const bool ok = (simd_lane < tile_len) && (t_lane >= ws[k]) && (t_lane < we[k]);
                const float s = ok ? s_row[k] : -INFINITY;
                const float tile_max = simd_max(s);
                const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
                const float w = ok ? exp2(s - new_max) : 0.0f;
                const float tile_sum = simd_sum(w);
                sh.sp.pr.p_nax[r][simd_lane] = half(w);
                const float rs_store = (l_i[k] > 0.0f) ? rs : 1.0f;
                if (simd_lane == 0u) { sh.sp.pr.rs[r] = rs_store; if (rs_store != 1.0f) sg_rs = true; }
                l_i[k] = l_i[k] * rs + tile_sum;
                m_i[k] = new_max;
            } else {
                sh.sp.pr.p_nax[r][simd_lane] = half(0.0h);
                if (simd_lane == 0u) sh.sp.pr.rs[r] = 1.0f;
            }
        }
        if (simd_lane == 0u) sh.sp.pr.inv_l[simd_id] = sg_rs ? 1.0f : 0.0f;
        muse_load_kv_hd128_4rows<KV_FMT>(vc_f32, v_cache, v_scales, vs_q4, sh.kv_tile,
            kv_head_base, tile_start, tile_len, false, is_swa, cap_mask, p.kv_cap, simd_id * 4u, simd_lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool any_rs = ((sh.sp.pr.inv_l[0] + sh.sp.pr.inv_l[1] + sh.sp.pr.inv_l[2] + sh.sp.pr.inv_l[3]) +
                             (sh.sp.pr.inv_l[4] + sh.sp.pr.inv_l[5] + sh.sp.pr.inv_l[6] + sh.sp.pr.inv_l[7])) != 0.0f;
        if (any_rs) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    cT_o[i] *= sh.sp.pr.rs[(uint)idx[1]];
                }
            }
        }
        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint ti = p2_beg; ti < p2_end; ++ti) {
        const uint tile_start = tg_kv_begin + (ti << 5);
        muse_load_kv_hd128_4rows<KV_FMT>(kc_f32, k_cache, k_scales, ks_q4, sh.kv_tile,
            kv_head_base, tile_start, 32u, true, is_swa, cap_mask, p.kv_cap, simd_id * 4u, simd_lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (full_q_tile) { auto q_s = tQ_dev.template slice<128, 64>(0, q_row0); op_qk.run(q_s, tKV, tS); }
        else { auto q_s = tQ_dev.slice(0, q_row0); op_qk.run(q_s, tKV, tS); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_row[8];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) s_row[k] = sh.sp.s_nax[simd_id + k * 8u][simd_lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool sg_rs = false;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r = simd_id + k * 8u;
            const float s = s_row[k];
            const float tile_max = simd_max(s);
            const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
            const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
            const float w = exp2(s - new_max);
            const float tile_sum = simd_sum(w);
            sh.sp.pr.p_nax[r][simd_lane] = half(w);
            const float rs_store = (l_i[k] > 0.0f) ? rs : 1.0f;
            if (simd_lane == 0u) { sh.sp.pr.rs[r] = rs_store; if (rs_store != 1.0f) sg_rs = true; }
            l_i[k] = l_i[k] * rs + tile_sum;
            m_i[k] = new_max;
        }
        if (simd_lane == 0u) sh.sp.pr.inv_l[simd_id] = sg_rs ? 1.0f : 0.0f;
        muse_load_kv_hd128_4rows<KV_FMT>(vc_f32, v_cache, v_scales, vs_q4, sh.kv_tile,
            kv_head_base, tile_start, 32u, true, is_swa, cap_mask, p.kv_cap, simd_id * 4u, simd_lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool any_rs = ((sh.sp.pr.inv_l[0] + sh.sp.pr.inv_l[1] + sh.sp.pr.inv_l[2] + sh.sp.pr.inv_l[3]) +
                             (sh.sp.pr.inv_l[4] + sh.sp.pr.inv_l[5] + sh.sp.pr.inv_l[6] + sh.sp.pr.inv_l[7])) != 0.0f;
        if (any_rs) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    cT_o[i] *= sh.sp.pr.rs[(uint)idx[1]];
                }
            }
        }
        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint ti = p3_beg; ti < p3_end; ++ti) {
        const uint tile_start = tg_kv_begin + (ti << 5);
        const uint tile_len = min(32u, tg_kv_end - tile_start);
        muse_load_kv_hd128_4rows<KV_FMT>(kc_f32, k_cache, k_scales, ks_q4, sh.kv_tile,
            kv_head_base, tile_start, tile_len, false, is_swa, cap_mask, p.kv_cap, simd_id * 4u, simd_lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (full_q_tile) { auto q_s = tQ_dev.template slice<128, 64>(0, q_row0); op_qk.run(q_s, tKV, tS); }
        else { auto q_s = tQ_dev.slice(0, q_row0); op_qk.run(q_s, tKV, tS); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_row[8];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) s_row[k] = sh.sp.s_nax[simd_id + k * 8u][simd_lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint t_lane = tile_start + simd_lane;
        bool sg_rs = false;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r = simd_id + k * 8u;
            const bool any_valid = (we[k] > tile_start) && (tile_start + tile_len > ws[k]);
            if (any_valid) {
                const bool ok = (simd_lane < tile_len) && (t_lane >= ws[k]) && (t_lane < we[k]);
                const float s = ok ? s_row[k] : -INFINITY;
                const float tile_max = simd_max(s);
                const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
                const float w = ok ? exp2(s - new_max) : 0.0f;
                const float tile_sum = simd_sum(w);
                sh.sp.pr.p_nax[r][simd_lane] = half(w);
                const float rs_store = (l_i[k] > 0.0f) ? rs : 1.0f;
                if (simd_lane == 0u) { sh.sp.pr.rs[r] = rs_store; if (rs_store != 1.0f) sg_rs = true; }
                l_i[k] = l_i[k] * rs + tile_sum;
                m_i[k] = new_max;
            } else {
                sh.sp.pr.p_nax[r][simd_lane] = half(0.0h);
                if (simd_lane == 0u) sh.sp.pr.rs[r] = 1.0f;
            }
        }
        if (simd_lane == 0u) sh.sp.pr.inv_l[simd_id] = sg_rs ? 1.0f : 0.0f;
        muse_load_kv_hd128_4rows<KV_FMT>(vc_f32, v_cache, v_scales, vs_q4, sh.kv_tile,
            kv_head_base, tile_start, tile_len, false, is_swa, cap_mask, p.kv_cap, simd_id * 4u, simd_lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool any_rs = ((sh.sp.pr.inv_l[0] + sh.sp.pr.inv_l[1] + sh.sp.pr.inv_l[2] + sh.sp.pr.inv_l[3]) +
                             (sh.sp.pr.inv_l[4] + sh.sp.pr.inv_l[5] + sh.sp.pr.inv_l[6] + sh.sp.pr.inv_l[7])) != 0.0f;
        if (any_rs) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    cT_o[i] *= sh.sp.pr.rs[(uint)idx[1]];
                }
            }
        }
        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r = simd_id + k * 8u;
            sh.sp.pr.inv_l[r] = (l_i[k] > 0.0f) ? (1.0f / l_i[k]) : 0.0f;
            if (r < active_rows) {
                const uint qi = q_tg_start + (r >> 4);
                const uint hi = h_base + (r & 15u);
                const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
                partial_ml[ml_idx] = (l_i[k] > 0.0f) ? float2(m_i[k], l_i[k]) : float2(-INFINITY, 0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) {
            auto idx = cT_o.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            const uint d = (uint)idx[0];
            if (r < active_rows) {
                const uint qi = q_tg_start + (r >> 4);
                const uint hi = h_base + (r & 15u);
                const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
                const float val = cT_o[i] * sh.sp.pr.inv_l[r];
                out_f16[ml_idx * 128ul + ulong(d)] = half(clamp(val, -65504.0f, 65504.0f));
            }
        }
    }
}

kernel void muse_sdpa_nax_hd128_splitk64x32_coop_f16_f32(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device half* partial_out [[buffer(3)]],
    device float2* partial_ml [[buffer(4)]],
    constant MuseSdpaParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128SplitK64x32CoopShared sh;
    muse_sdpa_nax_hd128_splitk64x32_coop_core<0>(
        q_half_gqa, k_cache, v_cache, nullptr, nullptr, partial_out, partial_ml, p, sh,
        tg_id.x, tg_id.z, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_splitk64x32_coop_f16_i8(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device half* partial_out [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    constant MuseSdpaParams& p [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128SplitK64x32CoopShared sh;
    muse_sdpa_nax_hd128_splitk64x32_coop_core<1>(
        q_half_gqa, k_cache, v_cache, k_scales, v_scales, partial_out, partial_ml, p, sh,
        tg_id.x, tg_id.z, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_splitk64x32_coop_f16_q4(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device half* partial_out [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    constant MuseSdpaParams& p [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128SplitK64x32CoopShared sh;
    muse_sdpa_nax_hd128_splitk64x32_coop_core<2>(
        q_half_gqa, k_cache, v_cache, k_scales, v_scales, partial_out, partial_ml, p, sh,
        tg_id.x, tg_id.z, tg_id.y, simd_lane, simd_id);
}

// 2x-KV-Reuse BM=128xBN=32 (8 toks x 16 GQA heads/TG, 25 KiB SRAM, disjoint S/P -> 0 s_row barrier!)
struct MuseSdpaNaxHd128SplitK128x32Shared {
    half  kv_tile[32][128]; //  8,192 B
    float s_nax[64][32];    //  8,192 B (disjoint from p_nax0/p_nax1!)
    half  p_nax0[64][32];   //  4,096 B
    half  p_nax1[64][32];   //  4,096 B
    float rs0[64];          //    256 B
    float rs1[64];          //    256 B
    float inv_l[128];       //    512 B (inv_l[0..7]=sg_rs0, inv_l[8..15]=sg_rs1 during loop!)
};                          // Total = 25,600 B (25.0 KiB)

template <int KV_FMT>
static inline void muse_sdpa_nax_hd128_splitk128x32_core(
    device const half* q_half_gqa,
    device const uchar* k_cache,
    device const uchar* v_cache,
    device const half* k_scales,
    device const half* v_scales,
    device half* out_f16,
    device float2* partial_ml,
    MuseSdpaParams p,
    threadgroup MuseSdpaNaxHd128SplitK128x32Shared& sh,
    uint h_group,
    uint q_tile,
    uint split_id,
    uint simd_lane,
    uint simd_id)
{
    if (p.head_dim != 128u || p.seq_len == 0u || p.n_kv_heads == 0u) return;
    const uint num_splits = max(1u, p.num_splits);
    if (split_id >= num_splits) return;
    const uint gqa = p.n_heads / p.n_kv_heads;
    if (gqa != 16u) return;
    const uint kvi = h_group;
    if (kvi >= p.n_kv_heads) return;
    const uint h_base = kvi * 16u;
    const uint q_tg_start = q_tile * 8u;
    if (q_tg_start >= p.seq_len) return;

    const uint q_tg_end = min(p.seq_len, q_tg_start + 8u);
    const uint active_rows = (q_tg_end - q_tg_start) * 16u;
    const uint q_pos_first = p.start_pos + q_tg_start;
    const uint q_pos_last  = p.start_pos + (q_tg_end - 1u);
    const uint tg_kv_begin = (p.sliding_window > 0u && (q_pos_first + 1u) > p.sliding_window)
        ? (q_pos_first + 1u - p.sliding_window)
        : 0u;
    const uint tg_kv_end = q_pos_last + 1u;
    const uint total_kv = (tg_kv_end > tg_kv_begin) ? (tg_kv_end - tg_kv_begin) : 0u;
    const uint total_tiles = (total_kv + 31u) >> 5;
    const uint base_t = total_tiles / num_splits;
    const uint rem_t  = total_tiles - base_t * num_splits;
    const uint ti_begin = split_id * base_t + min(split_id, rem_t);
    const uint ti_end   = ti_begin + base_t + ((split_id < rem_t) ? 1u : 0u);

    if (ti_begin >= ti_end) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 16u; ++k) {
            const uint r = simd_id + k * 8u;
            if (r < active_rows) {
                const uint qi = q_tg_start + (r >> 4);
                const uint hi = h_base + (r & 15u);
                const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
                if (simd_lane == 0u) partial_ml[ml_idx] = float2(-INFINITY, 0.0f);
                reinterpret_cast<device half4*>(out_f16 + ml_idx * 128ul)[simd_lane] = half4(0.0h);
            }
        }
        return;
    }

    const uint interior_start = (p.sliding_window > 0u && (q_pos_last + 1u) > p.sliding_window)
        ? (q_pos_last + 1u - p.sliding_window)
        : 0u;
    const uint interior_end = q_pos_first + 1u;
    uint ti_int_begin = (interior_start > tg_kv_begin) ? ((interior_start - tg_kv_begin + 31u) >> 5) : 0u;
    uint ti_int_end = (interior_end > tg_kv_begin) ? ((interior_end - tg_kv_begin) >> 5) : 0u;
    ti_int_begin = min(ti_int_begin, total_tiles);
    ti_int_end = min(max(ti_int_begin, ti_int_end), total_tiles);

    const uint p1_beg = ti_begin;
    const uint p1_end = min(ti_end, max(ti_begin, ti_int_begin));
    const uint p2_beg = p1_end;
    const uint p2_end = min(ti_end, max(p1_end, ti_int_end));
    const uint p3_beg = p2_end;
    const uint p3_end = ti_end;

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        64, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<8>> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        64, 128, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    const int q_total_rows = static_cast<int>(p.seq_len * 16u);
    device half* q_kvi_ptr = const_cast<device half*>(q_half_gqa + ulong(kvi) * ulong(p.seq_len) * 16ul * 128ul);
    auto tQ_dev = tensor<device half, dextents<int32_t, 2>, tensor_inline>(q_kvi_ptr, dextents<int32_t, 2>(128, q_total_rows));
    const int q_row0 = static_cast<int>(q_tg_start * 16u);
    const int q_row1 = static_cast<int>((q_tg_start + 4u) * 16u);
    const bool full_q0 = (q_tg_start + 4u <= p.seq_len);
    const bool has_q1  = (q_tg_start + 4u < p.seq_len);
    const bool full_q1 = (q_tg_start + 8u <= p.seq_len);

    auto tKV = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0], dextents<int32_t, 2>(128, 32));
    auto tS  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.s_nax[0][0],   dextents<int32_t, 2>(32, 64));
    auto tP0 = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.p_nax0[0][0],  dextents<int32_t, 2>(32, 64));
    auto tP1 = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.p_nax1[0][0],  dextents<int32_t, 2>(32, 64));

    auto cT_o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP0), decltype(tKV), float>();
    auto cT_o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP1), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o0.get_capacity(); ++i) {
        if (cT_o0.is_valid_element(i)) cT_o0[i] = 0.0f;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o1.get_capacity(); ++i) {
        if (cT_o1.is_valid_element(i)) cT_o1[i] = 0.0f;
    }

    float m0[8], l0[8], m1[8], l1[8];
    uint ws0[8], we0[8], ws1[8], we1[8];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        m0[k] = -INFINITY; l0[k] = 0.0f;
        m1[k] = -INFINITY; l1[k] = 0.0f;
        const uint r0 = simd_id + k * 8u;
        const uint qi0 = q_tg_start + (r0 >> 4);
        if (r0 < active_rows && qi0 < p.seq_len) {
            const uint qp = p.start_pos + qi0;
            ws0[k] = (p.sliding_window > 0u && (qp + 1u) > p.sliding_window) ? (qp + 1u - p.sliding_window) : 0u;
            we0[k] = qp + 1u;
        } else { ws0[k] = 0u; we0[k] = 0u; }
        const uint r1 = 64u + r0;
        const uint qi1 = q_tg_start + (r1 >> 4);
        if (r1 < active_rows && qi1 < p.seq_len) {
            const uint qp = p.start_pos + qi1;
            ws1[k] = (p.sliding_window > 0u && (qp + 1u) > p.sliding_window) ? (qp + 1u - p.sliding_window) : 0u;
            we1[k] = qp + 1u;
        } else { ws1[k] = 0u; we1[k] = 0u; }
    }

    const ulong kv_head_base = ulong(kvi) * ulong(p.kv_cap);
    const bool is_swa = (p.sliding_window > 0u);
    const uint cap_mask = p.kv_cap_mask;
    device const float* kc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(k_cache) : nullptr;
    device const float* vc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(v_cache) : nullptr;
    device const half2* ks_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(k_scales) : nullptr;
    device const half2* vs_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(v_scales) : nullptr;

    // Phase 1 & Phase 3 share masked body; Phase 2 is branchless interior
    for (uint phase = 0u; phase < 3u; ++phase) {
        const uint tb = (phase == 0u) ? p1_beg : ((phase == 1u) ? p2_beg : p3_beg);
        const uint te = (phase == 0u) ? p1_end : ((phase == 1u) ? p2_end : p3_end);
        const bool unmasked = (phase == 1u);
        for (uint ti = tb; ti < te; ++ti) {
            const uint tile_start = tg_kv_begin + (ti << 5);
            const uint tile_len = unmasked ? 32u : min(32u, tg_kv_end - tile_start);
            muse_load_kv_hd128_4rows<KV_FMT>(kc_f32, k_cache, k_scales, ks_q4, sh.kv_tile,
                kv_head_base, tile_start, tile_len, unmasked, is_swa, cap_mask, p.kv_cap, simd_id * 4u, simd_lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Half 0: Q[0..63] @ K^T -> s_nax -> softmax into p_nax0 (disjoint!)
            if (full_q0) { auto q_s = tQ_dev.template slice<128, 64>(0, q_row0); op_qk.run(q_s, tKV, tS); }
            else { auto q_s = tQ_dev.slice(0, q_row0); op_qk.run(q_s, tKV, tS); }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint t_lane = tile_start + simd_lane;
            bool sg_rs0 = false;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                const uint r = simd_id + k * 8u;
                const bool any_v = unmasked || ((we0[k] > tile_start) && (tile_start + tile_len > ws0[k]));
                if (any_v) {
                    const bool ok = unmasked || ((simd_lane < tile_len) && (t_lane >= ws0[k]) && (t_lane < we0[k]));
                    const float s = ok ? sh.s_nax[r][simd_lane] : -INFINITY;
                    const float tile_max = simd_max(s);
                    const float new_max = (l0[k] > 0.0f) ? max(m0[k], tile_max) : tile_max;
                    const float rs = (l0[k] > 0.0f) ? exp2(m0[k] - new_max) : 0.0f;
                    const float w = ok ? exp2(s - new_max) : 0.0f;
                    const float tile_sum = simd_sum(w);
                    sh.p_nax0[r][simd_lane] = half(w);
                    const float rs_store = (l0[k] > 0.0f) ? rs : 1.0f;
                    if (simd_lane == 0u) { sh.rs0[r] = rs_store; if (rs_store != 1.0f) sg_rs0 = true; }
                    l0[k] = l0[k] * rs + tile_sum;
                    m0[k] = new_max;
                } else {
                    sh.p_nax0[r][simd_lane] = half(0.0h);
                    if (simd_lane == 0u) sh.rs0[r] = 1.0f;
                }
            }
            if (simd_lane == 0u) sh.inv_l[simd_id] = sg_rs0 ? 1.0f : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Half 1: Q[64..127] @ K^T -> s_nax -> softmax into p_nax1 + overlapped V load!
            bool sg_rs1 = false;
            if (has_q1) {
                if (full_q1) { auto q_s = tQ_dev.template slice<128, 64>(0, q_row1); op_qk.run(q_s, tKV, tS); }
                else { auto q_s = tQ_dev.slice(0, q_row1); op_qk.run(q_s, tKV, tS); }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) {
                    const uint r = simd_id + k * 8u;
                    const bool any_v = unmasked || ((we1[k] > tile_start) && (tile_start + tile_len > ws1[k]));
                    if (any_v) {
                        const bool ok = unmasked || ((simd_lane < tile_len) && (t_lane >= ws1[k]) && (t_lane < we1[k]));
                        const float s = ok ? sh.s_nax[r][simd_lane] : -INFINITY;
                        const float tile_max = simd_max(s);
                        const float new_max = (l1[k] > 0.0f) ? max(m1[k], tile_max) : tile_max;
                        const float rs = (l1[k] > 0.0f) ? exp2(m1[k] - new_max) : 0.0f;
                        const float w = ok ? exp2(s - new_max) : 0.0f;
                        const float tile_sum = simd_sum(w);
                        sh.p_nax1[r][simd_lane] = half(w);
                        const float rs_store = (l1[k] > 0.0f) ? rs : 1.0f;
                        if (simd_lane == 0u) { sh.rs1[r] = rs_store; if (rs_store != 1.0f) sg_rs1 = true; }
                        l1[k] = l1[k] * rs + tile_sum;
                        m1[k] = new_max;
                    } else {
                        sh.p_nax1[r][simd_lane] = half(0.0h);
                        if (simd_lane == 0u) sh.rs1[r] = 1.0f;
                    }
                }
            }
            if (simd_lane == 0u) sh.inv_l[8u + simd_id] = sg_rs1 ? 1.0f : 0.0f;

            // Load V[32, 128] ONCE for both halves!
            muse_load_kv_hd128_4rows<KV_FMT>(vc_f32, v_cache, v_scales, vs_q4, sh.kv_tile,
                kv_head_base, tile_start, tile_len, unmasked, is_swa, cap_mask, p.kv_cap, simd_id * 4u, simd_lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const bool any_rs0 = ((sh.inv_l[0] + sh.inv_l[1] + sh.inv_l[2] + sh.inv_l[3]) +
                                  (sh.inv_l[4] + sh.inv_l[5] + sh.inv_l[6] + sh.inv_l[7])) != 0.0f;
            if (any_rs0) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT_o0.get_capacity(); ++i) {
                    if (cT_o0.is_valid_element(i)) {
                        auto idx = cT_o0.get_multidimensional_index(i);
                        cT_o0[i] *= sh.rs0[(uint)idx[1]];
                    }
                }
            }
            op_pv.run(tP0, tKV, cT_o0);
            if (has_q1) {
                const bool any_rs1 = ((sh.inv_l[8] + sh.inv_l[9] + sh.inv_l[10] + sh.inv_l[11]) +
                                      (sh.inv_l[12] + sh.inv_l[13] + sh.inv_l[14] + sh.inv_l[15])) != 0.0f;
                if (any_rs1) {
                    #pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < cT_o1.get_capacity(); ++i) {
                        if (cT_o1.is_valid_element(i)) {
                            auto idx = cT_o1.get_multidimensional_index(i);
                            cT_o1[i] *= sh.rs1[(uint)idx[1]];
                        }
                    }
                }
                op_pv.run(tP1, tKV, cT_o1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (simd_lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r0 = simd_id + k * 8u;
            sh.inv_l[r0] = (l0[k] > 0.0f) ? (1.0f / l0[k]) : 0.0f;
            if (r0 < active_rows) {
                const uint qi = q_tg_start + (r0 >> 4);
                const uint hi = h_base + (r0 & 15u);
                const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
                partial_ml[ml_idx] = (l0[k] > 0.0f) ? float2(m0[k], l0[k]) : float2(-INFINITY, 0.0f);
            }
            const uint r1 = 64u + r0;
            sh.inv_l[r1] = (l1[k] > 0.0f) ? (1.0f / l1[k]) : 0.0f;
            if (r1 < active_rows) {
                const uint qi = q_tg_start + (r1 >> 4);
                const uint hi = h_base + (r1 & 15u);
                const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
                partial_ml[ml_idx] = (l1[k] > 0.0f) ? float2(m1[k], l1[k]) : float2(-INFINITY, 0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o0.get_capacity(); ++i) {
        if (cT_o0.is_valid_element(i)) {
            auto idx = cT_o0.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            const uint d = (uint)idx[0];
            if (r < active_rows) {
                const uint qi = q_tg_start + (r >> 4);
                const uint hi = h_base + (r & 15u);
                const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
                out_f16[ml_idx * 128ul + ulong(d)] = half(clamp(cT_o0[i] * sh.inv_l[r], -65504.0f, 65504.0f));
            }
        }
    }
    if (has_q1) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o1.get_capacity(); ++i) {
            if (cT_o1.is_valid_element(i)) {
                auto idx = cT_o1.get_multidimensional_index(i);
                const uint r = 64u + (uint)idx[1];
                const uint d = (uint)idx[0];
                if (r < active_rows) {
                    const uint qi = q_tg_start + (r >> 4);
                    const uint hi = h_base + (r & 15u);
                    const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
                    out_f16[ml_idx * 128ul + ulong(d)] = half(clamp(cT_o1[i] * sh.inv_l[r], -65504.0f, 65504.0f));
                }
            }
        }
    }
}

kernel void muse_sdpa_nax_hd128_splitk128x32_f16_f32(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device half* partial_out [[buffer(3)]],
    device float2* partial_ml [[buffer(4)]],
    constant MuseSdpaParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128SplitK128x32Shared sh;
    muse_sdpa_nax_hd128_splitk128x32_core<0>(
        q_half_gqa, k_cache, v_cache, nullptr, nullptr, partial_out, partial_ml, p, sh,
        tg_id.x, tg_id.z, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_splitk128x32_f16_i8(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device half* partial_out [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    constant MuseSdpaParams& p [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128SplitK128x32Shared sh;
    muse_sdpa_nax_hd128_splitk128x32_core<1>(
        q_half_gqa, k_cache, v_cache, k_scales, v_scales, partial_out, partial_ml, p, sh,
        tg_id.x, tg_id.z, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_splitk128x32_f16_q4(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device half* partial_out [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    constant MuseSdpaParams& p [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128SplitK128x32Shared sh;
    muse_sdpa_nax_hd128_splitk128x32_core<2>(
        q_half_gqa, k_cache, v_cache, k_scales, v_scales, partial_out, partial_ml, p, sh,
        tg_id.x, tg_id.z, tg_id.y, simd_lane, simd_id);
}

struct MuseSdpaNaxHd128SplitK64x32SgSp {
    union {
        float s_nax[16][32];     // 2,048 B
        struct {
            half  p_nax[16][32]; // 1,024 B
            float rs[16];        //    64 B
        } pr;                    // 1,088 B
    } u;                         // 2,048 B
};

struct MuseSdpaNaxHd128SplitK64x32Shared {
    half kv_tile[32][128];                   //  8,192 B
    MuseSdpaNaxHd128SplitK64x32SgSp sp[4];   //  8,192 B (100% disjoint per SG -> 0 cross-SG softmax barriers!)
};                                           // Total = 16,384 B (exact 16 KiB -> 2 TGs/core dual-TG latency hiding!)

template <int KV_FMT>
static inline void muse_sdpa_nax_hd128_splitk64x32_impl(
    device const half* q_half_gqa,
    device const uchar* k_cache,
    device const uchar* v_cache,
    device const half* k_scales,
    device const half* v_scales,
    device float* partial_out,
    device float* partial_m,
    device float* partial_l,
    constant MuseSdpaParams& p,
    threadgroup MuseSdpaNaxHd128SplitK64x32Shared& sh,
    uint h_group,
    uint q_tile,
    uint split_id,
    uint simd_lane,
    uint simd_id)
{
    if (p.head_dim != 128u || p.seq_len == 0u || p.n_kv_heads == 0u) return;
    const uint num_splits = max(1u, p.num_splits);
    if (split_id >= num_splits) return;
    const uint gqa = p.n_heads / p.n_kv_heads;
    if (gqa != 16u) return;
    const uint kvi = h_group;
    if (kvi >= p.n_kv_heads) return;
    const uint h_base = kvi * 16u;
    const uint q_tg_start = q_tile * 4u;
    if (q_tg_start >= p.seq_len) return;

    const uint qi = q_tg_start + simd_id;
    const bool sg_active = (qi < p.seq_len);
    const uint q_tg_end = min(p.seq_len, q_tg_start + 4u);
    const uint q_pos_first = p.start_pos + q_tg_start;
    const uint q_pos_last  = p.start_pos + (q_tg_end - 1u);
    const uint tg_kv_begin = (p.sliding_window > 0u && (q_pos_first + 1u) > p.sliding_window)
        ? (q_pos_first + 1u - p.sliding_window)
        : 0u;
    const uint tg_kv_end = q_pos_last + 1u;
    const uint total_kv = (tg_kv_end > tg_kv_begin) ? (tg_kv_end - tg_kv_begin) : 0u;
    const uint total_tiles = (total_kv + 31u) >> 5;
    const uint base_t = total_tiles / num_splits;
    const uint rem_t  = total_tiles - base_t * num_splits;
    const uint ti_begin = split_id * base_t + min(split_id, rem_t);
    const uint ti_end   = ti_begin + base_t + ((split_id < rem_t) ? 1u : 0u);

    if (ti_begin >= ti_end) {
        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 16u; ++r) {
                const uint hi = h_base + r;
                const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
                if (simd_lane == 0u) {
                    partial_m[ml_idx] = -INFINITY;
                    partial_l[ml_idx] = 0.0f;
                }
                reinterpret_cast<device float4*>(partial_out + ml_idx * 128ul)[simd_lane] = float4(0.0f);
            }
        }
        return;
    }

    const uint interior_start = (p.sliding_window > 0u && (q_pos_last + 1u) > p.sliding_window)
        ? (q_pos_last + 1u - p.sliding_window)
        : 0u;
    const uint interior_end = q_pos_first + 1u;
    uint ti_int_begin = (interior_start > tg_kv_begin) ? ((interior_start - tg_kv_begin + 31u) >> 5) : 0u;
    uint ti_int_end = (interior_end > tg_kv_begin) ? ((interior_end - tg_kv_begin) >> 5) : 0u;
    ti_int_begin = min(ti_int_begin, total_tiles);
    ti_int_end = min(max(ti_int_begin, ti_int_end), total_tiles);

    const uint p1_beg = ti_begin;
    const uint p1_end = min(ti_end, max(ti_begin, ti_int_begin));
    const uint p2_beg = p1_end;
    const uint p2_end = min(ti_end, max(p1_end, ti_int_end));
    const uint p3_beg = p2_end;
    const uint p3_end = ti_end;

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroup> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 128, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroup> op_pv;

    const int q_total_rows = static_cast<int>(p.seq_len * 16u);
    device half* q_kvi_ptr = const_cast<device half*>(q_half_gqa + ulong(kvi) * ulong(p.seq_len) * 16ul * 128ul);
    auto tQ_dev = tensor<device half, dextents<int32_t, 2>, tensor_inline>(q_kvi_ptr, dextents<int32_t, 2>(128, q_total_rows));
    const int q_row_sg = sg_active ? static_cast<int>(qi * 16u) : 0;

    auto tKV   = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0],             dextents<int32_t, 2>(128, 32));
    auto tS_sg = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.sp[simd_id].u.s_nax[0][0], dextents<int32_t, 2>(32, 16));
    auto tP_sg = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.sp[simd_id].u.pr.p_nax[0][0], dextents<int32_t, 2>(32, 16));

    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP_sg), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
    }

    float m_i[16], l_i[16];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        m_i[k] = -INFINITY;
        l_i[k] = 0.0f;
    }
    const uint qp = sg_active ? (p.start_pos + qi) : 0u;
    const uint ws = (sg_active && p.sliding_window > 0u && (qp + 1u) > p.sliding_window) ? (qp + 1u - p.sliding_window) : 0u;
    const uint we = sg_active ? (qp + 1u) : 0u;

    const ulong kv_head_base = ulong(kvi) * ulong(p.kv_cap);
    const bool is_swa = (p.sliding_window > 0u);
    const uint cap_mask = p.kv_cap_mask;
    device const float* kc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(k_cache) : nullptr;
    device const float* vc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(v_cache) : nullptr;
    device const half2* ks_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(k_scales) : nullptr;
    device const half2* vs_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(v_scales) : nullptr;

    // Phase 1: Left boundary tiles
    for (uint ti = p1_beg; ti < p1_end; ++ti) {
        const uint tile_start = tg_kv_begin + (ti << 5);
        const uint tile_len = min(32u, tg_kv_end - tile_start);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(kc_f32, k_cache, k_scales, ks_q4, sh.kv_tile,
                kv_head_base, tile_start, tile_len, false, is_swa, cap_mask, p.kv_cap, (u * 4u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            auto q_s = tQ_dev.template slice<128, 16>(0, q_row_sg);
            op_qk.run(q_s, tKV, tS_sg);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float s_row[16];
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; ++k) s_row[k] = sh.sp[simd_id].u.s_nax[k][simd_lane];
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const bool any_valid = (we > tile_start) && (tile_start + tile_len > ws);
            const uint t_lane = tile_start + simd_lane;
            const bool ok = any_valid && (simd_lane < tile_len) && (t_lane >= ws) && (t_lane < we);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; ++k) {
                if (any_valid) {
                    const float s = ok ? s_row[k] : -INFINITY;
                    const float tile_max = simd_max(s);
                    const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                    const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
                    const float w = ok ? exp2(s - new_max) : 0.0f;
                    const float tile_sum = simd_sum(w);
                    sh.sp[simd_id].u.pr.p_nax[k][simd_lane] = half(w);
                    if (simd_lane == 0u) sh.sp[simd_id].u.pr.rs[k] = (l_i[k] > 0.0f) ? rs : 1.0f;
                    l_i[k] = l_i[k] * rs + tile_sum;
                    m_i[k] = new_max;
                } else {
                    sh.sp[simd_id].u.pr.p_nax[k][simd_lane] = half(0.0h);
                    if (simd_lane == 0u) sh.sp[simd_id].u.pr.rs[k] = 1.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(vc_f32, v_cache, v_scales, vs_q4, sh.kv_tile,
                kv_head_base, tile_start, tile_len, false, is_swa, cap_mask, p.kv_cap, (u * 4u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    cT_o[i] *= sh.sp[simd_id].u.pr.rs[(uint)idx[1]];
                }
            }
            op_pv.run(tP_sg, tKV, cT_o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 2: Hoisted Branchless Interior Unmasked Loop (99.9% of 16K tiles!)
    for (uint ti = p2_beg; ti < p2_end; ++ti) {
        const uint tile_start = tg_kv_begin + (ti << 5);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(kc_f32, k_cache, k_scales, ks_q4, sh.kv_tile,
                kv_head_base, tile_start, 32u, true, is_swa, cap_mask, p.kv_cap, (u * 4u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            auto q_s = tQ_dev.template slice<128, 16>(0, q_row_sg);
            op_qk.run(q_s, tKV, tS_sg);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float s_row[16];
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; ++k) s_row[k] = sh.sp[simd_id].u.s_nax[k][simd_lane];
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; ++k) {
                const float s = s_row[k];
                const float tile_max = simd_max(s);
                const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
                const float w = exp2(s - new_max);
                const float tile_sum = simd_sum(w);
                sh.sp[simd_id].u.pr.p_nax[k][simd_lane] = half(w);
                if (simd_lane == 0u) sh.sp[simd_id].u.pr.rs[k] = (l_i[k] > 0.0f) ? rs : 1.0f;
                l_i[k] = l_i[k] * rs + tile_sum;
                m_i[k] = new_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(vc_f32, v_cache, v_scales, vs_q4, sh.kv_tile,
                kv_head_base, tile_start, 32u, true, is_swa, cap_mask, p.kv_cap, (u * 4u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    cT_o[i] *= sh.sp[simd_id].u.pr.rs[(uint)idx[1]];
                }
            }
            op_pv.run(tP_sg, tKV, cT_o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 3: Right causal boundary tiles
    for (uint ti = p3_beg; ti < p3_end; ++ti) {
        const uint tile_start = tg_kv_begin + (ti << 5);
        const uint tile_len = min(32u, tg_kv_end - tile_start);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(kc_f32, k_cache, k_scales, ks_q4, sh.kv_tile,
                kv_head_base, tile_start, tile_len, false, is_swa, cap_mask, p.kv_cap, (u * 4u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            auto q_s = tQ_dev.template slice<128, 16>(0, q_row_sg);
            op_qk.run(q_s, tKV, tS_sg);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float s_row[16];
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; ++k) s_row[k] = sh.sp[simd_id].u.s_nax[k][simd_lane];
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const bool any_valid = (we > tile_start) && (tile_start + tile_len > ws);
            const uint t_lane = tile_start + simd_lane;
            const bool ok = any_valid && (simd_lane < tile_len) && (t_lane >= ws) && (t_lane < we);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; ++k) {
                if (any_valid) {
                    const float s = ok ? s_row[k] : -INFINITY;
                    const float tile_max = simd_max(s);
                    const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                    const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
                    const float w = ok ? exp2(s - new_max) : 0.0f;
                    const float tile_sum = simd_sum(w);
                    sh.sp[simd_id].u.pr.p_nax[k][simd_lane] = half(w);
                    if (simd_lane == 0u) sh.sp[simd_id].u.pr.rs[k] = (l_i[k] > 0.0f) ? rs : 1.0f;
                    l_i[k] = l_i[k] * rs + tile_sum;
                    m_i[k] = new_max;
                } else {
                    sh.sp[simd_id].u.pr.p_nax[k][simd_lane] = half(0.0h);
                    if (simd_lane == 0u) sh.sp[simd_id].u.pr.rs[k] = 1.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(vc_f32, v_cache, v_scales, vs_q4, sh.kv_tile,
                kv_head_base, tile_start, tile_len, false, is_swa, cap_mask, p.kv_cap, (u * 4u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    cT_o[i] *= sh.sp[simd_id].u.pr.rs[(uint)idx[1]];
                }
            }
            op_pv.run(tP_sg, tKV, cT_o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;

    if (simd_lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 16u; ++k) {
            const uint hi = h_base + k;
            const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
            partial_m[ml_idx] = (l_i[k] > 0.0f) ? (m_i[k] * MUSE_LN2) : -INFINITY;
            partial_l[ml_idx] = l_i[k];
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) {
            auto idx = cT_o.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            const uint d = (uint)idx[0];
            const uint hi = h_base + r;
            const ulong ml_idx = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(num_splits) + ulong(split_id);
            partial_out[ml_idx * 128ul + ulong(d)] = cT_o[i];
        }
    }
}

kernel void muse_sdpa_nax_hd128_splitk64x64_f32(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device float* partial_out [[buffer(3)]],
    device float* partial_m [[buffer(4)]],
    device float* partial_l [[buffer(5)]],
    constant MuseSdpaParams& p [[buffer(6)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128SplitK64x32Shared sh;
    muse_sdpa_nax_hd128_splitk64x32_impl<0>(
        q_half_gqa, k_cache, v_cache, nullptr, nullptr, partial_out, partial_m, partial_l, p, sh,
        tg_id.x, tg_id.z, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_splitk64x64_i8(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    device float* partial_m [[buffer(6)]],
    device float* partial_l [[buffer(7)]],
    constant MuseSdpaParams& p [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128SplitK64x32Shared sh;
    muse_sdpa_nax_hd128_splitk64x32_impl<1>(
        q_half_gqa, k_cache, v_cache, k_scales, v_scales, partial_out, partial_m, partial_l, p, sh,
        tg_id.x, tg_id.z, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_splitk64x64_q4(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    device float* partial_m [[buffer(6)]],
    device float* partial_l [[buffer(7)]],
    constant MuseSdpaParams& p [[buffer(8)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128SplitK64x32Shared sh;
    muse_sdpa_nax_hd128_splitk64x32_impl<2>(
        q_half_gqa, k_cache, v_cache, k_scales, v_scales, partial_out, partial_m, partial_l, p, sh,
        tg_id.x, tg_id.z, tg_id.y, simd_lane, simd_id);
}

// ============================================================================
// 3b1b. High-Occupancy 4-SG/TG NAX M=1 Split-K FlashDecode (16x32x128 + 16x128x32)
//       14.4 KiB SRAM (2 TGs/core = 8 SGs/core = 256 threads/core, 4x occupancy!),
//       16 floats/thread cT_o (ZERO spills), 2-iter coalesced `ushort4`/`uint4` KV loads,
//       hoisted branchless interior loop!
// ============================================================================

template <int KV_FMT>
static inline void muse_sdpa_nax_hd128_m1_splitk_4sg_impl(
    device const float* q_buf,
    device const uchar* k_cache,
    device const uchar* v_cache,
    device const half* k_scales,
    device const half* v_scales,
    device float* partial_out,
    device float* partial_m,
    device float* partial_l,
    constant MuseSdpaParams& p,
    threadgroup MuseSdpaNaxHd128M1Shared& sh,
    uint h_group,
    uint split_id,
    uint simd_lane,
    uint simd_id)
{
    if (p.head_dim != 128u || p.seq_len == 0u || p.n_kv_heads == 0u) return;
    const uint num_splits = max(1u, p.num_splits);
    if (split_id >= num_splits) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint h_base = h_group * 16u;
    if (h_base >= p.n_heads) return;

    const uint kvi = h_base / gqa;
    const uint qp = p.start_pos;
    const uint win_s = (p.sliding_window > 0u && (qp + 1u) > p.sliding_window) ? (qp + 1u - p.sliding_window) : 0u;
    const uint win_e = qp + 1u;
    const uint total_kv = win_e - win_s;
    const uint total_tiles = (total_kv + 31u) >> 5;
    const uint base_t = total_tiles / num_splits;
    const uint rem_t  = total_tiles - base_t * num_splits;
    const uint ti_begin = split_id * base_t + min(split_id, rem_t);
    const uint ti_end = ti_begin + base_t + ((split_id < rem_t) ? 1u : 0u);

    if (ti_begin >= ti_end) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            const uint hi = h_base + r;
            if (hi < p.n_heads) {
                const ulong ml_idx = ulong(hi) * ulong(num_splits) + ulong(split_id);
                if (simd_lane == 0u) {
                    partial_m[ml_idx] = -INFINITY;
                    partial_l[ml_idx] = 0.0f;
                }
                reinterpret_cast<device float4*>(partial_out + ml_idx * 128ul)[simd_lane] = float4(0.0f);
            }
        }
        return;
    }

    const float scale_log2 = p.inv_sqrt_hd * MUSE_LOG2E;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const uint r = simd_id + k * 4u;
        const uint hi = h_base + r;
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.q_tile[r]);
        if (hi < p.n_heads) {
            device const float4* q4 = reinterpret_cast<device const float4*>(q_buf + ulong(hi) * 128ul);
            dst4[simd_lane] = half4(q4[simd_lane] * scale_log2);
        } else {
            dst4[simd_lane] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<4>> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 128, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ  = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.q_tile[0][0],  dextents<int32_t, 2>(128, 16));
    auto tKV = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0], dextents<int32_t, 2>(128, 32));
    auto tS  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.sp.s_nax[0][0], dextents<int32_t, 2>(32, 16));
    auto tP  = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.sp.p_nax[0][0], dextents<int32_t, 2>(32, 16));

    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
    }

    float m_i[4];
    float l_i[4];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        m_i[k] = -INFINITY;
        l_i[k] = 0.0f;
    }

    const ulong kv_head_base = ulong(kvi) * ulong(p.kv_cap);
    const bool is_swa = (p.sliding_window > 0u);
    const uint cap_mask = p.kv_cap_mask;
    device const float* kc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(k_cache) : nullptr;
    device const float* vc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(v_cache) : nullptr;
    device const half2* ks_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(k_scales) : nullptr;
    device const half2* vs_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(v_scales) : nullptr;

    const bool has_tail = (ti_end == total_tiles) && ((total_kv & 31u) != 0u);
    const uint ti_full_end = has_tail ? (ti_end - 1u) : ti_end;

    // Fast path: 100% branchless full 32-token KV tiles (99.9% of all 64K-1M decode tiles!)
    for (uint ti = ti_begin; ti < ti_full_end; ++ti) {
        const uint tile_start = win_s + (ti << 5);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(kc_f32, k_cache, k_scales, ks_q4, sh.kv_tile,
                kv_head_base, tile_start, 32u, true, is_swa, cap_mask, p.kv_cap, (u * 4u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_row[4];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) s_row[k] = sh.sp.s_nax[simd_id + k * 4u][simd_lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            const float s = s_row[k];
            const float tile_max = simd_max(s);
            const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
            const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
            const float w = exp2(s - new_max);
            const float tile_sum = simd_sum(w);
            sh.sp.p_nax[r][simd_lane] = half(w);
            if (simd_lane == 0u) sh.rs_tg[r] = (l_i[k] > 0.0f) ? rs : 1.0f;
            l_i[k] = l_i[k] * rs + tile_sum;
            m_i[k] = new_max;
        }

        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(vc_f32, v_cache, v_scales, vs_q4, sh.kv_tile,
                kv_head_base, tile_start, 32u, true, is_swa, cap_mask, p.kv_cap, (u * 4u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                cT_o[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }
        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Optional single tail tile (<32 valid tokens)
    if (has_tail) {
        const uint tile_start = win_s + (ti_full_end << 5);
        const uint tile_len = win_e - tile_start;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(kc_f32, k_cache, k_scales, ks_q4, sh.kv_tile,
                kv_head_base, tile_start, tile_len, false, is_swa, cap_mask, p.kv_cap, (u * 4u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_row[4];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) s_row[k] = sh.sp.s_nax[simd_id + k * 4u][simd_lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool lane_ok = (simd_lane < tile_len);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            const float s = lane_ok ? s_row[k] : -INFINITY;
            const float tile_max = simd_max(s);
            const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
            const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
            const float w = lane_ok ? exp2(s - new_max) : 0.0f;
            const float tile_sum = simd_sum(w);
            sh.sp.p_nax[r][simd_lane] = half(w);
            if (simd_lane == 0u) sh.rs_tg[r] = (l_i[k] > 0.0f) ? rs : 1.0f;
            l_i[k] = l_i[k] * rs + tile_sum;
            m_i[k] = new_max;
        }

        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 2u; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(vc_f32, v_cache, v_scales, vs_q4, sh.kv_tile,
                kv_head_base, tile_start, tile_len, false, is_swa, cap_mask, p.kv_cap, (u * 4u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                cT_o[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }
        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            const uint hi = h_base + r;
            if (hi < p.n_heads) {
                const ulong ml_idx = ulong(hi) * ulong(num_splits) + ulong(split_id);
                partial_m[ml_idx] = (l_i[k] > 0.0f) ? (m_i[k] * MUSE_LN2) : -INFINITY;
                partial_l[ml_idx] = l_i[k];
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) {
            auto idx = cT_o.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            const uint d = (uint)idx[0];
            const uint hi = h_base + r;
            if (hi < p.n_heads) {
                const ulong ml_idx = ulong(hi) * ulong(num_splits) + ulong(split_id);
                partial_out[ml_idx * 128ul + ulong(d)] = cT_o[i];
            }
        }
    }
}

kernel void muse_sdpa_nax_hd128_m1_splitk_4sg_f32(
    device const float* q_buf [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device float* partial_out [[buffer(3)]],
    device float* partial_m [[buffer(4)]],
    device float* partial_l [[buffer(5)]],
    constant MuseSdpaParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Shared sh;
    muse_sdpa_nax_hd128_m1_splitk_4sg_impl<0>(
        q_buf, k_cache, v_cache, nullptr, nullptr, partial_out, partial_m, partial_l, p, sh,
        tg_id.x, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_m1_splitk_4sg_i8(
    device const float* q_buf [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    device float* partial_m [[buffer(6)]],
    device float* partial_l [[buffer(7)]],
    constant MuseSdpaParams& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Shared sh;
    muse_sdpa_nax_hd128_m1_splitk_4sg_impl<1>(
        q_buf, k_cache, v_cache, k_scales, v_scales, partial_out, partial_m, partial_l, p, sh,
        tg_id.x, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_m1_splitk_4sg_q4(
    device const float* q_buf [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    device float* partial_m [[buffer(6)]],
    device float* partial_l [[buffer(7)]],
    constant MuseSdpaParams& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Shared sh;
    muse_sdpa_nax_hd128_m1_splitk_4sg_impl<2>(
        q_buf, k_cache, v_cache, k_scales, v_scales, partial_out, partial_m, partial_l, p, sh,
        tg_id.x, tg_id.y, simd_lane, simd_id);
}

// ============================================================================
// 3b1c. Next-Gen M=1 Q16 FlashDecode (`BN=32` 11.4 KiB & `BN=64` 22.6 KiB, 4 SGs/TG)
//       + Single-Dispatch Batched M=1 FlashDecode (`B=2..8`):
//       - Direct device `q_half_gqa` (0 B Q SRAM, 0 Q-load barrier!)
//       - Disjoint `s_nax` / `p_nax` (4 TG barriers/tile -> 2.5x fewer barriers at BN=64!)
//       - Zero-atomic `tile_needs_rescale` skip via `inv_l[0..3]`
//       - Normalized FP16 `partial_out` + interleaved `float2(m_log2, l)` `partial_ml`
// ============================================================================

template <int BN>
struct MuseSdpaNaxHd128M1Q16Shared {
    half  kv_tile[BN][128]; // BN=32:  8,192 B | BN=64: 16,384 B
    float s_nax[16][BN];    // BN=32:  2,048 B | BN=64:  4,096 B (disjoint from p_nax!)
    half  p_nax[16][BN];    // BN=32:  1,024 B | BN=64:  2,048 B
    float rs_tg[16];        //             64 B
    float inv_l[16];        //             64 B (inv_l[0..3] holds per-SG rescale flags during loop!)
};                          // BN=32: 11,392 B (<12 KiB) | BN=64: 22,656 B (<24 KiB)

template <int KV_FMT, int BN>
static inline void muse_sdpa_nax_hd128_m1_q16_core(
    device const half* q_half_gqa,
    device const uchar* k_cache,
    device const uchar* v_cache,
    device const half* k_scales,
    device const half* v_scales,
    device half* partial_out,
    device float2* partial_ml,
    MuseSdpaParams p,
    threadgroup MuseSdpaNaxHd128M1Q16Shared<BN>& sh,
    uint h_group,
    uint split_id,
    uint simd_lane,
    uint simd_id)
{
    if (p.head_dim != 128u || p.seq_len == 0u || p.n_kv_heads == 0u) return;
    const uint num_splits = max(1u, p.num_splits);
    if (split_id >= num_splits) return;
    const uint gqa = p.n_heads / p.n_kv_heads;
    if (gqa != 16u) return;
    const uint kvi = h_group;
    if (kvi >= p.n_kv_heads) return;
    const uint h_base = kvi * 16u;

    const uint qp = p.start_pos;
    const uint win_s = (p.sliding_window > 0u && (qp + 1u) > p.sliding_window) ? (qp + 1u - p.sliding_window) : 0u;
    const uint win_e = qp + 1u;
    const uint total_kv = win_e - win_s;
    constexpr uint BN_SHIFT = (BN == 64) ? 6u : 5u;
    constexpr uint BN_MASK  = uint(BN) - 1u;
    const uint total_tiles = (total_kv + BN_MASK) >> BN_SHIFT;
    const uint base_t = total_tiles / num_splits;
    const uint rem_t  = total_tiles - base_t * num_splits;
    const uint ti_begin = split_id * base_t + min(split_id, rem_t);
    const uint ti_end = ti_begin + base_t + ((split_id < rem_t) ? 1u : 0u);

    if (ti_begin >= ti_end) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            const uint hi = h_base + r;
            const ulong ml_idx = ulong(hi) * ulong(num_splits) + ulong(split_id);
            if (simd_lane == 0u) partial_ml[ml_idx] = float2(-INFINITY, 0.0f);
            reinterpret_cast<device half4*>(partial_out + ml_idx * 128ul)[simd_lane] = half4(0.0h);
        }
        return;
    }

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, BN, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<4>> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 128, BN, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    device half* q_kvi_ptr = const_cast<device half*>(q_half_gqa + ulong(kvi) * 16ul * 128ul);
    auto tQ  = tensor<device half,      dextents<int32_t, 2>, tensor_inline>(q_kvi_ptr, dextents<int32_t, 2>(128, 16));
    auto tKV = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0], dextents<int32_t, 2>(128, BN));
    auto tS  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.s_nax[0][0],   dextents<int32_t, 2>(BN, 16));
    auto tP  = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.p_nax[0][0],   dextents<int32_t, 2>(BN, 16));

    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
    }

    float m_i[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float l_i[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const ulong kv_head_base = ulong(kvi) * ulong(p.kv_cap);
    const bool is_swa = (p.sliding_window > 0u);
    const uint cap_mask = p.kv_cap_mask;
    device const float* kc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(k_cache) : nullptr;
    device const float* vc_f32 = (KV_FMT == 0) ? reinterpret_cast<device const float*>(v_cache) : nullptr;
    device const half2* ks_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(k_scales) : nullptr;
    device const half2* vs_q4  = (KV_FMT == 2) ? reinterpret_cast<device const half2*>(v_scales) : nullptr;

    constexpr uint KV_ITERS = uint(BN) / 16u; // 4 SGs * 4 rows = 16 rows/iter -> 2 (BN=32) or 4 (BN=64)
    const bool has_tail = (ti_end == total_tiles) && ((total_kv & BN_MASK) != 0u);
    const uint ti_full_end = has_tail ? (ti_end - 1u) : ti_end;

    // Branchless interior loop (ONLY 4 TG barriers per BN tokens!)
    for (uint ti = ti_begin; ti < ti_full_end; ++ti) {
        const uint tile_start = win_s + (ti << BN_SHIFT);
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < KV_ITERS; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(kc_f32, k_cache, k_scales, ks_q4, sh.kv_tile,
                kv_head_base, tile_start, uint(BN), true, is_swa, cap_mask, p.kv_cap, (u * 4u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool sg_rs = false;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            if (BN == 64) {
                const float s0 = sh.s_nax[r][simd_lane];
                const float s1 = sh.s_nax[r][simd_lane + 32u];
                const float tile_max = simd_max(max(s0, s1));
                const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
                const float w0 = exp2(s0 - new_max);
                const float w1 = exp2(s1 - new_max);
                const float tile_sum = simd_sum(w0 + w1);
                sh.p_nax[r][simd_lane] = half(w0);
                sh.p_nax[r][simd_lane + 32u] = half(w1);
                const float rs_store = (l_i[k] > 0.0f) ? rs : 1.0f;
                if (simd_lane == 0u) { sh.rs_tg[r] = rs_store; if (rs_store != 1.0f) sg_rs = true; }
                l_i[k] = l_i[k] * rs + tile_sum;
                m_i[k] = new_max;
            } else {
                const float s = sh.s_nax[r][simd_lane];
                const float tile_max = simd_max(s);
                const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
                const float w = exp2(s - new_max);
                const float tile_sum = simd_sum(w);
                sh.p_nax[r][simd_lane] = half(w);
                const float rs_store = (l_i[k] > 0.0f) ? rs : 1.0f;
                if (simd_lane == 0u) { sh.rs_tg[r] = rs_store; if (rs_store != 1.0f) sg_rs = true; }
                l_i[k] = l_i[k] * rs + tile_sum;
                m_i[k] = new_max;
            }
        }
        if (simd_lane == 0u) sh.inv_l[simd_id] = sg_rs ? 1.0f : 0.0f;

        #pragma clang loop unroll(full)
        for (uint u = 0u; u < KV_ITERS; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(vc_f32, v_cache, v_scales, vs_q4, sh.kv_tile,
                kv_head_base, tile_start, uint(BN), true, is_swa, cap_mask, p.kv_cap, (u * 4u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sh.inv_l[0] + sh.inv_l[1] + sh.inv_l[2] + sh.inv_l[3]) != 0.0f) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    cT_o[i] *= sh.rs_tg[(uint)idx[1]];
                }
            }
        }
        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (has_tail) {
        const uint tile_start = win_s + (ti_full_end << BN_SHIFT);
        const uint tile_len = win_e - tile_start;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < KV_ITERS; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(kc_f32, k_cache, k_scales, ks_q4, sh.kv_tile,
                kv_head_base, tile_start, tile_len, false, is_swa, cap_mask, p.kv_cap, (u * 4u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool sg_rs = false;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            if (BN == 64) {
                const bool ok0 = (simd_lane < tile_len);
                const bool ok1 = ((simd_lane + 32u) < tile_len);
                const float s0 = ok0 ? sh.s_nax[r][simd_lane] : -INFINITY;
                const float s1 = ok1 ? sh.s_nax[r][simd_lane + 32u] : -INFINITY;
                const float tile_max = simd_max(max(s0, s1));
                const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
                const float w0 = ok0 ? exp2(s0 - new_max) : 0.0f;
                const float w1 = ok1 ? exp2(s1 - new_max) : 0.0f;
                const float tile_sum = simd_sum(w0 + w1);
                sh.p_nax[r][simd_lane] = half(w0);
                sh.p_nax[r][simd_lane + 32u] = half(w1);
                const float rs_store = (l_i[k] > 0.0f) ? rs : 1.0f;
                if (simd_lane == 0u) { sh.rs_tg[r] = rs_store; if (rs_store != 1.0f) sg_rs = true; }
                l_i[k] = l_i[k] * rs + tile_sum;
                m_i[k] = new_max;
            } else {
                const bool ok = (simd_lane < tile_len);
                const float s = ok ? sh.s_nax[r][simd_lane] : -INFINITY;
                const float tile_max = simd_max(s);
                const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
                const float w = ok ? exp2(s - new_max) : 0.0f;
                const float tile_sum = simd_sum(w);
                sh.p_nax[r][simd_lane] = half(w);
                const float rs_store = (l_i[k] > 0.0f) ? rs : 1.0f;
                if (simd_lane == 0u) { sh.rs_tg[r] = rs_store; if (rs_store != 1.0f) sg_rs = true; }
                l_i[k] = l_i[k] * rs + tile_sum;
                m_i[k] = new_max;
            }
        }
        if (simd_lane == 0u) sh.inv_l[simd_id] = sg_rs ? 1.0f : 0.0f;

        #pragma clang loop unroll(full)
        for (uint u = 0u; u < KV_ITERS; ++u) {
            muse_load_kv_hd128_4rows<KV_FMT>(vc_f32, v_cache, v_scales, vs_q4, sh.kv_tile,
                kv_head_base, tile_start, tile_len, false, is_swa, cap_mask, p.kv_cap, (u * 4u + simd_id) * 4u, simd_lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sh.inv_l[0] + sh.inv_l[1] + sh.inv_l[2] + sh.inv_l[3]) != 0.0f) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    cT_o[i] *= sh.rs_tg[(uint)idx[1]];
                }
            }
        }
        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            sh.inv_l[r] = (l_i[k] > 0.0f) ? (1.0f / l_i[k]) : 0.0f;
            const uint hi = h_base + r;
            const ulong ml_idx = ulong(hi) * ulong(num_splits) + ulong(split_id);
            partial_ml[ml_idx] = (l_i[k] > 0.0f) ? float2(m_i[k], l_i[k]) : float2(-INFINITY, 0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) {
            auto idx = cT_o.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            const uint d = (uint)idx[0];
            const uint hi = h_base + r;
            const ulong ml_idx = ulong(hi) * ulong(num_splits) + ulong(split_id);
            partial_out[ml_idx * 128ul + ulong(d)] = half(clamp(cT_o[i] * sh.inv_l[r], -65504.0f, 65504.0f));
        }
    }
}

kernel void muse_sdpa_nax_hd128_m1_q16_bn32_f16_f32(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device half* partial_out [[buffer(3)]],
    device float2* partial_ml [[buffer(4)]],
    constant MuseSdpaParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Q16Shared<32> sh;
    muse_sdpa_nax_hd128_m1_q16_core<0, 32>(q_half_gqa, k_cache, v_cache, nullptr, nullptr, partial_out, partial_ml, p, sh, tg_id.x, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_m1_q16_bn32_f16_i8(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device half* partial_out [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    constant MuseSdpaParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Q16Shared<32> sh;
    muse_sdpa_nax_hd128_m1_q16_core<1, 32>(q_half_gqa, k_cache, v_cache, k_scales, v_scales, partial_out, partial_ml, p, sh, tg_id.x, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_m1_q16_bn32_f16_q4(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device half* partial_out [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    constant MuseSdpaParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Q16Shared<32> sh;
    muse_sdpa_nax_hd128_m1_q16_core<2, 32>(q_half_gqa, k_cache, v_cache, k_scales, v_scales, partial_out, partial_ml, p, sh, tg_id.x, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_m1_q16_bn64_f16_f32(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device half* partial_out [[buffer(3)]],
    device float2* partial_ml [[buffer(4)]],
    constant MuseSdpaParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Q16Shared<64> sh;
    muse_sdpa_nax_hd128_m1_q16_core<0, 64>(q_half_gqa, k_cache, v_cache, nullptr, nullptr, partial_out, partial_ml, p, sh, tg_id.x, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_m1_q16_bn64_f16_i8(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device half* partial_out [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    constant MuseSdpaParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Q16Shared<64> sh;
    muse_sdpa_nax_hd128_m1_q16_core<1, 64>(q_half_gqa, k_cache, v_cache, k_scales, v_scales, partial_out, partial_ml, p, sh, tg_id.x, tg_id.y, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_m1_q16_bn64_f16_q4(
    device const half* q_half_gqa [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const half* k_scales [[buffer(3)]],
    device const half* v_scales [[buffer(4)]],
    device half* partial_out [[buffer(5)]],
    device float2* partial_ml [[buffer(6)]],
    constant MuseSdpaParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Q16Shared<64> sh;
    muse_sdpa_nax_hd128_m1_q16_core<2, 64>(q_half_gqa, k_cache, v_cache, k_scales, v_scales, partial_out, partial_ml, p, sh, tg_id.x, tg_id.y, simd_lane, simd_id);
}

// Single-Dispatch Batched M=1 Q16 FlashDecode (`B=2..8` slots, 1 tok/slot): Grid = (n_kv_heads, max_splits, B)
template <int KV_FMT, int BN>
static inline void muse_sdpa_nax_hd128_m1_q16_batch_entry(
    device const half* q_half_gqa,
    device half* partial_out,
    device float2* partial_ml,
    constant MuseSdpaParams& p,
    constant MuseBatchSlotDesc* slots,
    threadgroup MuseSdpaNaxHd128M1Q16Shared<BN>& sh,
    uint3 tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint bi = tg_id.z;
    if (bi >= p._pad1) return;
    const MuseBatchSlotDesc desc = slots[bi];
    const uint n_sp = max(1u, desc.num_splits);
    if (tg_id.y >= n_sp) return;

    MuseSdpaParams p_slot = p;
    p_slot.seq_len = 1u;
    p_slot.start_pos = desc.start_pos;
    p_slot.kv_cap = desc.kv_cap;
    p_slot.kv_cap_mask = desc.kv_cap_mask;
    p_slot.num_splits = n_sp;

    const ulong q16_off = ulong(desc.row_off) * ulong(p.n_heads) * 128ul;
    const ulong po_off = ulong(desc.po_row_off) * ulong(p.n_heads) * 128ul;
    const ulong ml_off = ulong(desc.po_row_off) * ulong(p.n_heads);

    muse_sdpa_nax_hd128_m1_q16_core<KV_FMT, BN>(
        q_half_gqa + q16_off,
        desc.k_cache,
        desc.v_cache,
        desc.k_scales,
        desc.v_scales,
        partial_out + po_off,
        partial_ml + ml_off,
        p_slot,
        sh,
        tg_id.x,
        tg_id.y,
        simd_lane,
        simd_id);
}

kernel void muse_sdpa_nax_hd128_m1_q16_bn64_f16_batch_f32(
    device const half* q_half_gqa [[buffer(0)]],
    device half* partial_out [[buffer(1)]],
    device float2* partial_ml [[buffer(2)]],
    constant MuseSdpaParams& p [[buffer(3)]],
    constant MuseBatchSlotDesc* slots [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Q16Shared<64> sh;
    muse_sdpa_nax_hd128_m1_q16_batch_entry<0, 64>(q_half_gqa, partial_out, partial_ml, p, slots, sh, tg_id, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_m1_q16_bn64_f16_batch_i8(
    device const half* q_half_gqa [[buffer(0)]],
    device half* partial_out [[buffer(1)]],
    device float2* partial_ml [[buffer(2)]],
    constant MuseSdpaParams& p [[buffer(3)]],
    constant MuseBatchSlotDesc* slots [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Q16Shared<64> sh;
    muse_sdpa_nax_hd128_m1_q16_batch_entry<1, 64>(q_half_gqa, partial_out, partial_ml, p, slots, sh, tg_id, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_m1_q16_bn64_f16_batch_q4(
    device const half* q_half_gqa [[buffer(0)]],
    device half* partial_out [[buffer(1)]],
    device float2* partial_ml [[buffer(2)]],
    constant MuseSdpaParams& p [[buffer(3)]],
    constant MuseBatchSlotDesc* slots [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Q16Shared<64> sh;
    muse_sdpa_nax_hd128_m1_q16_batch_entry<2, 64>(q_half_gqa, partial_out, partial_ml, p, slots, sh, tg_id, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_m1_q16_bn32_f16_batch_f32(
    device const half* q_half_gqa [[buffer(0)]],
    device half* partial_out [[buffer(1)]],
    device float2* partial_ml [[buffer(2)]],
    constant MuseSdpaParams& p [[buffer(3)]],
    constant MuseBatchSlotDesc* slots [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Q16Shared<32> sh;
    muse_sdpa_nax_hd128_m1_q16_batch_entry<0, 32>(q_half_gqa, partial_out, partial_ml, p, slots, sh, tg_id, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_m1_q16_bn32_f16_batch_i8(
    device const half* q_half_gqa [[buffer(0)]],
    device half* partial_out [[buffer(1)]],
    device float2* partial_ml [[buffer(2)]],
    constant MuseSdpaParams& p [[buffer(3)]],
    constant MuseBatchSlotDesc* slots [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Q16Shared<32> sh;
    muse_sdpa_nax_hd128_m1_q16_batch_entry<1, 32>(q_half_gqa, partial_out, partial_ml, p, slots, sh, tg_id, simd_lane, simd_id);
}

kernel void muse_sdpa_nax_hd128_m1_q16_bn32_f16_batch_q4(
    device const half* q_half_gqa [[buffer(0)]],
    device half* partial_out [[buffer(1)]],
    device float2* partial_ml [[buffer(2)]],
    constant MuseSdpaParams& p [[buffer(3)]],
    constant MuseBatchSlotDesc* slots [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup MuseSdpaNaxHd128M1Q16Shared<32> sh;
    muse_sdpa_nax_hd128_m1_q16_batch_entry<2, 32>(q_half_gqa, partial_out, partial_ml, p, slots, sh, tg_id, simd_lane, simd_id);
}

// ============================================================================
// 3b2. Balanced BLOCK_K=128, NUM_SGS=4 (8 KiB SRAM) Narrow W8A8 NAX GEMM for Muse
//      Eliminates 25% 8-SG Split-K imbalance on Muse K=6656 (52/4=13), K=19968 (156/4=39),
//      and K=4096 (32/4=8), while doubling TG residency (8 KiB vs 16 KiB SRAM)!
// ============================================================================

struct MuseW8A8NarrowParams {
    uint m;
    uint n;
    uint k;
    uint num_k128; // k / 128
    uint flags;    // bit 0: has_bias, bit 1: x_padded_16
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct MuseW8A8NarrowStacked4Params {
    uint m;
    uint k;
    uint num_k128; // k / 128
    uint num_slices;
    uint slice_rows[4];
    uint scale_offsets[4];
    uint out_mode; // bit 0: contiguous_out, bit 1: x_padded_16
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void muse_matmul_i8_w8a8_nax_pc_narrow_bk128_sg4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant MuseW8A8NarrowParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = 128;
    constexpr uint NUM_SGS = 4u;
    constexpr uint TILE_ELEMS = 16u * 32u;

    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const bool has_bias_flag = (params.flags & 1u) != 0u;
    const bool x_padded_flag = (params.flags & 2u) != 0u;
    const int M_eff = x_padded_flag ? ((M + 15) & ~15) : M;

    threadgroup int32_t tg_partials[NUM_SGS * TILE_ELEMS];
    threadgroup int32_t* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    if (simd_id < params.num_k128) {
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
            auto sA0 = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(simd_id * 128u), block_m);
            auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(simd_id * 128u), block_n);
            auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
            op_mul.run(sA0, sB0, cT);
            for (uint g = simd_id + NUM_SGS; g < params.num_k128; g += NUM_SGS) {
                const int k0 = static_cast<int>(g * 128u);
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
                const_cast<device int8_t*>(w_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
            auto mA0 = tA0.slice(0, block_m);
            auto mB0 = tB0.slice(0, block_n);
            auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
            op_mul.run(mA0, mB0, cT);
            for (uint g = simd_id + NUM_SGS; g < params.num_k128; g += NUM_SGS) {
                const size_t k0 = (size_t)g * (size_t)BLOCK_K;
                auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(x_i8 + k0), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
                auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_i8 + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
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
    const uint gn = static_cast<uint>(block_n) + col;
    if (gn < params.n) {
        const float ws = w_scales[gn];
        const float b = has_bias_flag ? bias[gn] : 0.0f;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = row0 + it * 4u;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const uint off = r * 32u + col;
                const int32_t total = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                                      (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = float(total) * (x_scales[gm] * ws) + b;
            }
        }
    }
}

kernel void muse_matmul_i8_w8a8_nax_pc_narrow_stacked4_bk128_sg4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_stacked [[buffer(2)]],
    device const float* s_stacked [[buffer(3)]],
    device float* out0 [[buffer(4)]],
    device float* out1 [[buffer(5)]],
    device float* out2 [[buffer(6)]],
    device float* out3 [[buffer(7)]],
    constant MuseW8A8NarrowStacked4Params& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = 128;
    constexpr uint NUM_SGS = 4u;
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

    threadgroup int32_t tg_partials[NUM_SGS * TILE_ELEMS];
    threadgroup int32_t* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    if (simd_id < params.num_k128) {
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
            auto sA0 = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(simd_id * 128u), block_m);
            auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(simd_id * 128u), block_n);
            auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
            op_mul.run(sA0, sB0, cT);
            for (uint g = simd_id + NUM_SGS; g < params.num_k128; g += NUM_SGS) {
                const int k0 = static_cast<int>(g * 128u);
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
            for (uint g = simd_id + NUM_SGS; g < params.num_k128; g += NUM_SGS) {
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
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = row0 + it * 4u;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const uint off = r * 32u + col;
                const int32_t total = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                                      (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                dst[(size_t)gm * (size_t)dst_stride + (size_t)dst_col] = float(total) * (x_scales[gm] * ws);
            }
        }
        return;
    }

    if (gn < total_n) {
        uint g_si = 0u;
        uint g_local = gn;
        if (gn < n0_lim) { g_si = 0u; g_local = gn; }
        else if (gn < n1_lim) { g_si = 1u; g_local = gn - n0_lim; }
        else if (gn < n2_lim) { g_si = 2u; g_local = gn - n1_lim; }
        else { g_si = 3u; g_local = gn - n2_lim; }
        const float ws = s_stacked[(size_t)params.scale_offsets[g_si] + (size_t)g_local];
        device float* dst = contiguous_out
            ? out0
            : ((g_si == 0u) ? out0 : ((g_si == 1u) ? out1 : ((g_si == 2u) ? out2 : out3)));
        const uint dst_col = contiguous_out ? gn : g_local;
        const uint dst_stride = contiguous_out ? total_n : params.slice_rows[g_si];
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = row0 + it * 4u;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const uint off = r * 32u + col;
                const int32_t total = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                                      (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                dst[(size_t)gm * (size_t)dst_stride + (size_t)dst_col] = float(total) * (x_scales[gm] * ws);
            }
        }
    }
}

// ============================================================================
// 3b3. Static BLOCK_K=64 Split-K Narrow W8A8 NAX (`16x32`/`32x32` SG=8 + `16x64` SG=4/SG=8)
//      0% SG imbalance on Muse K=6656 (104), K=19968 (312), K=4096 (64) with static `slice<64, ...>`!
// ============================================================================

template <int TILE_M, int TILE_N, uint NUM_SGS, bool HALF_SRAM>
static inline void muse_nax_pc_narrow_bk64_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* w_i8,
    device const float* w_scales,
    device const float* bias,
    device float* out,
    constant MuseW8A8NarrowParams& params,
    threadgroup int32_t* tg_partials,
    uint2 tg_id,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    constexpr int BLOCK_K = 64;
    constexpr uint TILE_ELEMS = static_cast<uint>(TILE_M * TILE_N);
    constexpr uint U_TN = static_cast<uint>(TILE_N);

    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const bool has_bias_flag = (params.flags & 1u) != 0u;
    const bool x_padded_flag = (params.flags & 2u) != 0u;
    const int M_eff = x_padded_flag ? ((M + TILE_M - 1) & ~(TILE_M - 1)) : M;
    const uint num_k64 = params.k >> 6;

    const uint k0_safe_blk = (simd_id < num_k64) ? simd_id : 0u;
    threadgroup int32_t* sg_dst = tg_partials + (HALF_SRAM ? (simd_id & 3u) : simd_id) * TILE_ELEMS;

    if (block_m + TILE_M <= M_eff && block_n + TILE_N <= N) {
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
        auto sA0 = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(k0_safe_blk * 64u), block_m);
        auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(k0_safe_blk * 64u), block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
        if (simd_id < num_k64) {
            op_mul.run(sA0, sB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k64; g += NUM_SGS) {
                const int k0 = static_cast<int>(g * 64u);
                auto sA = tA.template slice<BLOCK_K, TILE_M>(k0, block_m);
                auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
                op_mac.run(sA, sB, cT);
            }
        }
        if (!HALF_SRAM || simd_id < 4u) {
            if (simd_id < num_k64) {
                auto tPart = tensor<threadgroup int32_t, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
                    sg_dst, extents<int32_t, TILE_N, TILE_M>());
                cT.store(tPart);
            } else {
                #pragma clang loop unroll(full)
                for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (HALF_SRAM) {
            if (simd_id >= 4u && simd_id < num_k64) {
                const uint16_t cap = cT.get_capacity();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cap; ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        sg_dst[static_cast<uint>(idx[1]) * U_TN + static_cast<uint>(idx[0])] += cT[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
        mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;
        const size_t k0_init = (size_t)k0_safe_blk * (size_t)BLOCK_K;
        auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
        auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
        auto mA0 = tA0.slice(0, block_m);
        auto mB0 = tB0.slice(0, block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
        if (simd_id < num_k64) {
            op_mul.run(mA0, mB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k64; g += NUM_SGS) {
                const size_t k0 = (size_t)g * (size_t)BLOCK_K;
                auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(x_i8 + k0), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
                auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_i8 + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
                auto mA = tAg.slice(0, block_m);
                auto mB = tBg.slice(0, block_n);
                op_mac.run(mA, mB, cT);
            }
        }
        if (!HALF_SRAM || simd_id < 4u) {
            if (simd_id < num_k64) {
                const uint16_t cap = cT.get_capacity();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cap; ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const uint r = static_cast<uint>(idx[1]);
                        const uint c = static_cast<uint>(idx[0]);
                        if (r < static_cast<uint>(TILE_M) && c < U_TN) sg_dst[r * U_TN + c] = cT[i];
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (HALF_SRAM) {
            if (simd_id >= 4u && simd_id < num_k64) {
                const uint16_t cap = cT.get_capacity();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cap; ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const uint r = static_cast<uint>(idx[1]);
                        const uint c = static_cast<uint>(idx[0]);
                        if (r < static_cast<uint>(TILE_M) && c < U_TN) sg_dst[r * U_TN + c] += cT[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    constexpr uint ROW_STEP = (NUM_SGS * 32u) / U_TN;
    constexpr uint ROW_ITERS = static_cast<uint>(TILE_M) / ROW_STEP;
    const uint col = tid & (U_TN - 1u);
    const uint row0 = tid / U_TN;
    const uint gn = static_cast<uint>(block_n) + col;
    if (gn < params.n) {
        const float ws = w_scales[gn];
        const float b = has_bias_flag ? bias[gn] : 0.0f;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < ROW_ITERS; ++it) {
            const uint r = row0 + it * ROW_STEP;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const uint off = r * U_TN + col;
                int32_t total =
                    (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                    (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                if (!HALF_SRAM && NUM_SGS == 8u) {
                    total +=
                        (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                        (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                }
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = float(total) * (x_scales[gm] * ws) + b;
            }
        }
    }
}

template <int TILE_M, int TILE_N, uint NUM_SGS, bool HALF_SRAM>
static inline void muse_nax_pc_narrow_stacked4_bk64_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* w_stacked,
    device const float* s_stacked,
    device float* out0,
    device float* out1,
    device float* out2,
    device float* out3,
    constant MuseW8A8NarrowStacked4Params& params,
    threadgroup int32_t* tg_partials,
    uint2 tg_id,
    uint tid,
    uint simd_lane,
    uint simd_id
) {
    constexpr int BLOCK_K = 64;
    constexpr uint TILE_ELEMS = static_cast<uint>(TILE_M * TILE_N);
    constexpr uint U_TN = static_cast<uint>(TILE_N);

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
    const int M_eff = x_padded_flag ? ((M + TILE_M - 1) & ~(TILE_M - 1)) : M;
    const uint num_k64 = params.k >> 6;

    const uint k0_safe_blk = (simd_id < num_k64) ? simd_id : 0u;
    threadgroup int32_t* sg_dst = tg_partials + (HALF_SRAM ? (simd_id & 3u) : simd_id) * TILE_ELEMS;

    if (block_m + TILE_M <= M_eff && block_n + TILE_N <= N) {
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
            const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N));
        auto sA0 = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(k0_safe_blk * 64u), block_m);
        auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(k0_safe_blk * 64u), block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
        if (simd_id < num_k64) {
            op_mul.run(sA0, sB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k64; g += NUM_SGS) {
                const int k0 = static_cast<int>(g * 64u);
                auto sA = tA.template slice<BLOCK_K, TILE_M>(k0, block_m);
                auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
                op_mac.run(sA, sB, cT);
            }
        }
        if (!HALF_SRAM || simd_id < 4u) {
            if (simd_id < num_k64) {
                auto tPart = tensor<threadgroup int32_t, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
                    sg_dst, extents<int32_t, TILE_N, TILE_M>());
                cT.store(tPart);
            } else {
                #pragma clang loop unroll(full)
                for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (HALF_SRAM) {
            if (simd_id >= 4u && simd_id < num_k64) {
                const uint16_t cap = cT.get_capacity();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cap; ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        sg_dst[static_cast<uint>(idx[1]) * U_TN + static_cast<uint>(idx[0])] += cT[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
        mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;
        const size_t k0_init = (size_t)k0_safe_blk * (size_t)BLOCK_K;
        auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
        auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_stacked + k0_init), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
        auto mA0 = tA0.slice(0, block_m);
        auto mB0 = tB0.slice(0, block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
        if (simd_id < num_k64) {
            op_mul.run(mA0, mB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k64; g += NUM_SGS) {
                const size_t k0 = (size_t)g * (size_t)BLOCK_K;
                auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(x_i8 + k0), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
                auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_stacked + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
                auto mA = tAg.slice(0, block_m);
                auto mB = tBg.slice(0, block_n);
                op_mac.run(mA, mB, cT);
            }
        }
        if (!HALF_SRAM || simd_id < 4u) {
            if (simd_id < num_k64) {
                const uint16_t cap = cT.get_capacity();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cap; ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const uint r = static_cast<uint>(idx[1]);
                        const uint c = static_cast<uint>(idx[0]);
                        if (r < static_cast<uint>(TILE_M) && c < U_TN) sg_dst[r * U_TN + c] = cT[i];
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (HALF_SRAM) {
            if (simd_id >= 4u && simd_id < num_k64) {
                const uint16_t cap = cT.get_capacity();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cap; ++i) {
                    if (cT.is_valid_element(i)) {
                        auto idx = cT.get_multidimensional_index(i);
                        const uint r = static_cast<uint>(idx[1]);
                        const uint c = static_cast<uint>(idx[0]);
                        if (r < static_cast<uint>(TILE_M) && c < U_TN) sg_dst[r * U_TN + c] += cT[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    constexpr uint ROW_STEP = (NUM_SGS * 32u) / U_TN;
    constexpr uint ROW_ITERS = static_cast<uint>(TILE_M) / ROW_STEP;
    const uint col = tid & (U_TN - 1u);
    const uint row0 = tid / U_TN;
    const uint u_block_n = static_cast<uint>(block_n);
    const uint gn = u_block_n + col;

    uint s_idx = 0u;
    uint slice_start = 0u;
    if (u_block_n < n0_lim) { s_idx = 0u; slice_start = 0u; }
    else if (u_block_n < n1_lim) { s_idx = 1u; slice_start = n0_lim; }
    else if (u_block_n < n2_lim) { s_idx = 2u; slice_start = n1_lim; }
    else { s_idx = 3u; slice_start = n2_lim; }
    const uint slice_n = params.slice_rows[s_idx];
    const uint local_block_n = u_block_n - slice_start;
    const bool single_slice_interior = (local_block_n + U_TN <= slice_n);

    if (single_slice_interior) {
        const float ws = s_stacked[(size_t)params.scale_offsets[s_idx] + (size_t)(local_block_n + col)];
        device float* dst = contiguous_out
            ? out0
            : ((s_idx == 0u) ? out0 : ((s_idx == 1u) ? out1 : ((s_idx == 2u) ? out2 : out3)));
        const uint dst_col = contiguous_out ? gn : (local_block_n + col);
        const uint dst_stride = contiguous_out ? total_n : slice_n;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < ROW_ITERS; ++it) {
            const uint r = row0 + it * ROW_STEP;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const uint off = r * U_TN + col;
                int32_t total =
                    (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                    (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                if (!HALF_SRAM && NUM_SGS == 8u) {
                    total +=
                        (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                        (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                }
                dst[(size_t)gm * (size_t)dst_stride + (size_t)dst_col] = float(total) * (x_scales[gm] * ws);
            }
        }
        return;
    }

    if (gn < total_n) {
        uint g_si = 0u;
        uint g_local = gn;
        if (gn < n0_lim) { g_si = 0u; g_local = gn; }
        else if (gn < n1_lim) { g_si = 1u; g_local = gn - n0_lim; }
        else if (gn < n2_lim) { g_si = 2u; g_local = gn - n1_lim; }
        else { g_si = 3u; g_local = gn - n2_lim; }
        const float ws = s_stacked[(size_t)params.scale_offsets[g_si] + (size_t)g_local];
        device float* dst = contiguous_out
            ? out0
            : ((g_si == 0u) ? out0 : ((g_si == 1u) ? out1 : ((g_si == 2u) ? out2 : out3)));
        const uint dst_col = contiguous_out ? gn : g_local;
        const uint dst_stride = contiguous_out ? total_n : params.slice_rows[g_si];
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < ROW_ITERS; ++it) {
            const uint r = row0 + it * ROW_STEP;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const uint off = r * U_TN + col;
                int32_t total =
                    (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                    (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                if (!HALF_SRAM && NUM_SGS == 8u) {
                    total +=
                        (tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                        (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]);
                }
                dst[(size_t)gm * (size_t)dst_stride + (size_t)dst_col] = float(total) * (x_scales[gm] * ws);
            }
        }
    }
}

kernel void muse_matmul_i8_w8a8_nax_pc_narrow_16x32_bk64_sg8_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant MuseW8A8NarrowParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int32_t tg_partials[8u * 16u * 32u];
    muse_nax_pc_narrow_bk64_impl<16, 32, 8u, false>(
        x_i8, x_scales, w_i8, w_scales, bias, out, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void muse_matmul_i8_w8a8_nax_pc_narrow_32x32_bk128_sg4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant MuseW8A8NarrowParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 32;
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = 128;
    constexpr uint NUM_SGS = 4u;
    constexpr uint TILE_ELEMS = 32u * 32u;

    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const bool has_bias_flag = (params.flags & 1u) != 0u;
    const bool x_padded_flag = (params.flags & 2u) != 0u;
    const int M_eff = x_padded_flag ? ((M + TILE_M - 1) & ~(TILE_M - 1)) : M;
    const uint num_k128 = params.num_k128;

    threadgroup int32_t tg_partials[NUM_SGS * TILE_ELEMS];
    threadgroup int32_t* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, TILE_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, TILE_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
    mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

    if (block_m + TILE_M <= M_eff && block_n + TILE_N <= N) {
        const uint k0_safe = (simd_id < num_k128) ? simd_id : 0u;
        auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
        auto sA0 = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(k0_safe * 128u), block_m);
        auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(k0_safe * 128u), block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
        if (simd_id < num_k128) {
            op_mul.run(sA0, sB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k128; g += NUM_SGS) {
                const int k0 = static_cast<int>(g * 128u);
                auto sA = tA.template slice<BLOCK_K, TILE_M>(k0, block_m);
                auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
                op_mac.run(sA, sB, cT);
            }
            auto tPart = tensor<threadgroup int32_t, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
                sg_dst, extents<int32_t, TILE_N, TILE_M>());
            cT.store(tPart);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
        }
    } else {
        const uint k0_safe = (simd_id < num_k128) ? simd_id : 0u;
        const size_t k0_init = (size_t)k0_safe * (size_t)BLOCK_K;
        auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
        auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
        auto mA0 = tA0.slice(0, block_m);
        auto mB0 = tB0.slice(0, block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
        #pragma clang loop unroll(full)
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id < num_k128) {
            op_mul.run(mA0, mB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k128; g += NUM_SGS) {
                const size_t k0 = (size_t)g * (size_t)BLOCK_K;
                auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(x_i8 + k0), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
                auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_i8 + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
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
                    if (r < 32u && c < 32u) sg_dst[r * 32u + c] = cT[i];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = tid & 31u;
    const uint row0 = tid >> 5;
    const uint gn = static_cast<uint>(block_n) + col;
    if (gn < params.n) {
        const float ws = w_scales[gn];
        const float b = has_bias_flag ? bias[gn] : 0.0f;
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 8u; ++it) {
            const uint r = row0 + it * 4u;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const uint off = r * 32u + col;
                const int32_t total = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                                      (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = float(total) * (x_scales[gm] * ws) + b;
            }
        }
    }
}

kernel void muse_matmul_i8_w8a8_nax_pc_narrow_stacked4_16x32_bk64_sg8_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_stacked [[buffer(2)]],
    device const float* s_stacked [[buffer(3)]],
    device float* out0 [[buffer(4)]],
    device float* out1 [[buffer(5)]],
    device float* out2 [[buffer(6)]],
    device float* out3 [[buffer(7)]],
    constant MuseW8A8NarrowStacked4Params& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup int32_t tg_partials[8u * 16u * 32u];
    muse_nax_pc_narrow_stacked4_bk64_impl<16, 32, 8u, false>(
        x_i8, x_scales, w_stacked, s_stacked, out0, out1, out2, out3, params, tg_partials, tg_id, tid, simd_lane, simd_id);
}

kernel void muse_matmul_i8_w8a8_nax_pc_narrow_stacked4_32x32_bk128_sg4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_stacked [[buffer(2)]],
    device const float* s_stacked [[buffer(3)]],
    device float* out0 [[buffer(4)]],
    device float* out1 [[buffer(5)]],
    device float* out2 [[buffer(6)]],
    device float* out3 [[buffer(7)]],
    constant MuseW8A8NarrowStacked4Params& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 32;
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = 128;
    constexpr uint NUM_SGS = 4u;
    constexpr uint TILE_ELEMS = 32u * 32u;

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
    const int M_eff = x_padded_flag ? ((M + TILE_M - 1) & ~(TILE_M - 1)) : M;
    const uint num_k128 = params.num_k128;

    threadgroup int32_t tg_partials[NUM_SGS * TILE_ELEMS];
    threadgroup int32_t* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, TILE_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, TILE_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
    mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

    if (block_m + TILE_M <= M_eff && block_n + TILE_N <= N) {
        const uint k0_safe = (simd_id < num_k128) ? simd_id : 0u;
        auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N));
        auto sA0 = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(k0_safe * 128u), block_m);
        auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(k0_safe * 128u), block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
        if (simd_id < num_k128) {
            op_mul.run(sA0, sB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k128; g += NUM_SGS) {
                const int k0 = static_cast<int>(g * 128u);
                auto sA = tA.template slice<BLOCK_K, TILE_M>(k0, block_m);
                auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
                op_mac.run(sA, sB, cT);
            }
            auto tPart = tensor<threadgroup int32_t, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
                sg_dst, extents<int32_t, TILE_N, TILE_M>());
            cT.store(tPart);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
        }
    } else {
        const uint k0_safe = (simd_id < num_k128) ? simd_id : 0u;
        const size_t k0_init = (size_t)k0_safe * (size_t)BLOCK_K;
        auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
        auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_stacked + k0_init), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
        auto mA0 = tA0.slice(0, block_m);
        auto mB0 = tB0.slice(0, block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
        #pragma clang loop unroll(full)
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id < num_k128) {
            op_mul.run(mA0, mB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k128; g += NUM_SGS) {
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
                    if (r < 32u && c < 32u) sg_dst[r * 32u + c] = cT[i];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col4 = tid & 7u;
    const uint col = col4 << 2;
    const uint row0 = tid >> 3;
    const uint gn = static_cast<uint>(block_n) + col;
    if (gn >= total_n) return;

    uint g_si = 0u;
    uint g_local = gn;
    if (gn < n0_lim) { g_si = 0u; g_local = gn; }
    else if (gn < n1_lim) { g_si = 1u; g_local = gn - n0_lim; }
    else if (gn < n2_lim) { g_si = 2u; g_local = gn - n1_lim; }
    else { g_si = 3u; g_local = gn - n2_lim; }
    const uint slice_n = params.slice_rows[g_si];

    if (g_local + 4u <= slice_n) {
        const size_t sc_base = (size_t)params.scale_offsets[g_si] + (size_t)g_local;
        const float4 ws4 = float4(s_stacked[sc_base], s_stacked[sc_base + 1u], s_stacked[sc_base + 2u], s_stacked[sc_base + 3u]);
        device float* dst = contiguous_out
            ? out0
            : ((g_si == 0u) ? out0 : ((g_si == 1u) ? out1 : ((g_si == 2u) ? out2 : out3)));
        const uint dst_col = contiguous_out ? gn : g_local;
        const uint dst_stride = contiguous_out ? total_n : slice_n;
        const bool aligned4 = ((dst_stride & 3u) == 0u) && ((dst_col & 3u) == 0u);
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 2u; ++it) {
            const uint r = row0 + it * 16u;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const uint off = r * 32u + col;
                const int4 p0 = *reinterpret_cast<threadgroup const int4*>(tg_partials + 0u * TILE_ELEMS + off);
                const int4 p1 = *reinterpret_cast<threadgroup const int4*>(tg_partials + 1u * TILE_ELEMS + off);
                const int4 p2 = *reinterpret_cast<threadgroup const int4*>(tg_partials + 2u * TILE_ELEMS + off);
                const int4 p3 = *reinterpret_cast<threadgroup const int4*>(tg_partials + 3u * TILE_ELEMS + off);
                const float4 val = float4((p0 + p1) + (p2 + p3)) * (x_scales[gm] * ws4);
                device float* dst_p = dst + (size_t)gm * (size_t)dst_stride + (size_t)dst_col;
                if (aligned4) *reinterpret_cast<device float4*>(dst_p) = val;
                else { dst_p[0] = val.x; dst_p[1] = val.y; dst_p[2] = val.z; dst_p[3] = val.w; }
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 2u; ++it) {
            const uint r = row0 + it * 16u;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const float xs = x_scales[gm];
                for (uint c = 0u; c < 4u && (gn + c) < total_n; ++c) {
                    const uint gnc = gn + c;
                    uint c_si = 0u;
                    uint c_local = gnc;
                    if (gnc < n0_lim) { c_si = 0u; c_local = gnc; }
                    else if (gnc < n1_lim) { c_si = 1u; c_local = gnc - n0_lim; }
                    else if (gnc < n2_lim) { c_si = 2u; c_local = gnc - n1_lim; }
                    else { c_si = 3u; c_local = gnc - n2_lim; }
                    const float ws = s_stacked[(size_t)params.scale_offsets[c_si] + (size_t)c_local];
                    device float* dst = contiguous_out
                        ? out0
                        : ((c_si == 0u) ? out0 : ((c_si == 1u) ? out1 : ((c_si == 2u) ? out2 : out3)));
                    const uint dst_col = contiguous_out ? gnc : c_local;
                    const uint dst_stride = contiguous_out ? total_n : params.slice_rows[c_si];
                    const uint off = r * 32u + col + c;
                    const int32_t total = (tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                                          (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off]);
                    dst[(size_t)gm * (size_t)dst_stride + (size_t)dst_col] = float(total) * (xs * ws);
                }
            }
        }
    }
}

// ============================================================================
// 3b3b. Zero-SRAM, Zero-Barrier Single-Read M=33..64 Narrow W8A8 NAX (`64x64`, 4 SGs = 2x2 of 32x32)
//       with canonical float4 vectorized store epilogue + 2-way Split-K `64x32` (`208 TGs` @ N=6656!)
// ============================================================================

template <typename CoopT>
static inline bool muse_is_canonical_32x32_ct(thread const CoopT& cT, uint simd_lane) {
    if (cT.get_capacity() != 32u) return false;
    const uint r0 = ((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u);
    const uint c0 = ((simd_lane & 1u) << 2) | (simd_lane & 8u);
    auto i0 = cT.get_multidimensional_index(uint16_t(0));
    auto i1 = cT.get_multidimensional_index(uint16_t(16));
    auto i2 = cT.get_multidimensional_index(uint16_t(31));
    return (static_cast<uint>(i0[1]) == r0 && static_cast<uint>(i0[0]) == c0) &&
           (static_cast<uint>(i1[1]) == r0 + 16u && static_cast<uint>(i1[0]) == c0) &&
           (static_cast<uint>(i2[1]) == r0 + 24u && static_cast<uint>(i2[0]) == c0 + 19u);
}

template <typename CoopT>
static inline void muse_store_pc_32x32_interior(
    thread const CoopT& cT,
    float xs_lane,
    float ws_lane,
    device const float* bias,
    device float* out,
    uint m_limit,
    uint n_stride,
    bool has_bias,
    int block_m,
    int block_n,
    uint dst_col_base,
    uint simd_lane
) {
    if (muse_is_canonical_32x32_ct(cT, simd_lane)) {
        const ushort r0 = static_cast<ushort>(((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u));
        const ushort c0 = static_cast<ushort>(((simd_lane & 1u) << 2) | (simd_lane & 8u));
        const float xs0 = simd_shuffle(xs_lane, r0);
        const float xs1 = simd_shuffle(xs_lane, r0 + 8u);
        const float xs2 = simd_shuffle(xs_lane, r0 + 16u);
        const float xs3 = simd_shuffle(xs_lane, r0 + 24u);

        const uint gm0 = static_cast<uint>(block_m) + static_cast<uint>(r0);
        const uint gm1 = gm0 + 8u;
        const uint gm2 = gm0 + 16u;
        const uint gm3 = gm0 + 24u;
        const size_t n_u = (size_t)n_stride;
        const bool aligned4 = ((n_stride & 3u) == 0u) && ((dst_col_base & 3u) == 0u);

        #pragma clang loop unroll(full)
        for (uint16_t nc = 0u; nc < 2u; ++nc) {
            const ushort col_base = c0 + static_cast<ushort>(nc * 16u);
            const uint16_t b0 = nc * 8u;
            const uint16_t b1 = 16u + nc * 8u;
            const float4 wv = float4(
                simd_shuffle(ws_lane, col_base + 0u),
                simd_shuffle(ws_lane, col_base + 1u),
                simd_shuffle(ws_lane, col_base + 2u),
                simd_shuffle(ws_lane, col_base + 3u));
            const float4 bv = has_bias
                ? *reinterpret_cast<device const float4*>(bias + (size_t)(block_n + static_cast<int>(col_base)))
                : float4(0.0f);
            const uint co = dst_col_base + static_cast<uint>(col_base);
            if (gm0 < m_limit) {
                const float4 v0 = float4(float(cT[b0 + 0u]), float(cT[b0 + 1u]), float(cT[b0 + 2u]), float(cT[b0 + 3u])) * (xs0 * wv) + bv;
                device float* p0 = out + (size_t)gm0 * n_u + (size_t)co;
                if (aligned4) *reinterpret_cast<device float4*>(p0) = v0;
                else { p0[0] = v0.x; p0[1] = v0.y; p0[2] = v0.z; p0[3] = v0.w; }
            }
            if (gm1 < m_limit) {
                const float4 v1 = float4(float(cT[b0 + 4u]), float(cT[b0 + 5u]), float(cT[b0 + 6u]), float(cT[b0 + 7u])) * (xs1 * wv) + bv;
                device float* p1 = out + (size_t)gm1 * n_u + (size_t)co;
                if (aligned4) *reinterpret_cast<device float4*>(p1) = v1;
                else { p1[0] = v1.x; p1[1] = v1.y; p1[2] = v1.z; p1[3] = v1.w; }
            }
            if (gm2 < m_limit) {
                const float4 v2 = float4(float(cT[b1 + 0u]), float(cT[b1 + 1u]), float(cT[b1 + 2u]), float(cT[b1 + 3u])) * (xs2 * wv) + bv;
                device float* p2 = out + (size_t)gm2 * n_u + (size_t)co;
                if (aligned4) *reinterpret_cast<device float4*>(p2) = v2;
                else { p2[0] = v2.x; p2[1] = v2.y; p2[2] = v2.z; p2[3] = v2.w; }
            }
            if (gm3 < m_limit) {
                const float4 v3 = float4(float(cT[b1 + 4u]), float(cT[b1 + 5u]), float(cT[b1 + 6u]), float(cT[b1 + 7u])) * (xs3 * wv) + bv;
                device float* p3 = out + (size_t)gm3 * n_u + (size_t)co;
                if (aligned4) *reinterpret_cast<device float4*>(p3) = v3;
                else { p3[0] = v3.x; p3[1] = v3.y; p3[2] = v3.z; p3[3] = v3.w; }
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
        const float ws_v = simd_shuffle(ws_lane, c);
        if (valid) {
            const uint gm = static_cast<uint>(block_m) + static_cast<uint>(r);
            if (gm < m_limit) {
                float val = float(cT[i]) * (xs_v * ws_v);
                if (has_bias) val += bias[block_n + static_cast<int>(c)];
                out[(size_t)gm * (size_t)n_stride + (size_t)(dst_col_base + static_cast<uint>(c))] = val;
            }
        }
    }
}

kernel void muse_matmul_i8_w8a8_nax_pc_narrow_64x64_sg4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant MuseW8A8NarrowParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int SG_M = 32;
    constexpr int SG_N = 32;

    const int block_m = static_cast<int>(tg_id.y) * 64 + static_cast<int>(simd_id >> 1) * SG_M;
    const int block_n = static_cast<int>(tg_id.x) * 64 + static_cast<int>(simd_id & 1u) * SG_N;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const bool has_bias_flag = (params.flags & 1u) != 0u;
    const bool x_padded_flag = (params.flags & 2u) != 0u;
    const int M_eff = x_padded_flag ? ((M + 63) & ~63) : M;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const uint lane_gn = static_cast<uint>(block_n) + simd_lane;
    const float xs_lane = (lane_gm < params.m) ? x_scales[lane_gm] : 0.0f;
    const float ws_lane = (lane_gn < params.n) ? w_scales[lane_gn] : 0.0f;

    if (block_m + SG_M <= M_eff && block_n + SG_N <= N) {
        auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
        auto sA = tA.template slice<dynamic_extent, SG_M>(0, block_m);
        auto sB = tB.template slice<dynamic_extent, SG_N>(0, block_n);
        auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
        op_full.run(sA, sB, cT);
        muse_store_pc_32x32_interior(
            cT, xs_lane, ws_lane, bias, out, params.m, params.n, has_bias_flag,
            block_m, block_n, static_cast<uint>(block_n), simd_lane);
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
        if (valid) {
            const uint gm = static_cast<uint>(block_m) + static_cast<uint>(r);
            const uint gn = static_cast<uint>(block_n) + static_cast<uint>(c);
            if (gm < params.m && gn < params.n) {
                float val = float(cT[i]) * (xs_v * ws_v);
                if (has_bias_flag) val += bias[gn];
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = val;
            }
        }
    }
}

kernel void muse_matmul_i8_w8a8_nax_pc_narrow_stacked4_64x64_sg4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_stacked [[buffer(2)]],
    device const float* s_stacked [[buffer(3)]],
    device float* out0 [[buffer(4)]],
    device float* out1 [[buffer(5)]],
    device float* out2 [[buffer(6)]],
    device float* out3 [[buffer(7)]],
    constant MuseW8A8NarrowStacked4Params& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int SG_M = 32;
    constexpr int SG_N = 32;

    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);

    const int block_m = static_cast<int>(tg_id.y) * 64 + static_cast<int>(simd_id >> 1) * SG_M;
    const int block_n = static_cast<int>(tg_id.x) * 64 + static_cast<int>(simd_id & 1u) * SG_N;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(total_n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const bool contiguous_out = (params.out_mode & 1u) != 0u;
    const bool x_padded_flag = (params.out_mode & 2u) != 0u;
    const int M_eff = x_padded_flag ? ((M + 63) & ~63) : M;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const float xs_lane = (lane_gm < params.m) ? x_scales[lane_gm] : 0.0f;

    const uint u_block_n = static_cast<uint>(block_n);
    uint s_idx = 0u;
    uint slice_start = 0u;
    if (u_block_n < n0_lim) { s_idx = 0u; slice_start = 0u; }
    else if (u_block_n < n1_lim) { s_idx = 1u; slice_start = n0_lim; }
    else if (u_block_n < n2_lim) { s_idx = 2u; slice_start = n1_lim; }
    else { s_idx = 3u; slice_start = n2_lim; }
    const uint slice_n = params.slice_rows[s_idx];
    const uint local_block_n = u_block_n - slice_start;
    const bool single_slice_interior = (block_m + SG_M <= M_eff) && (local_block_n + static_cast<uint>(SG_N) <= slice_n);

    if (single_slice_interior) {
        auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N));
        auto sA = tA.template slice<dynamic_extent, SG_M>(0, block_m);
        auto sB = tB.template slice<dynamic_extent, SG_N>(0, block_n);
        auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
        op_full.run(sA, sB, cT);

        const float ws_lane = s_stacked[(size_t)params.scale_offsets[s_idx] + (size_t)(local_block_n + simd_lane)];
        device float* dst = contiguous_out
            ? out0
            : ((s_idx == 0u) ? out0 : ((s_idx == 1u) ? out1 : ((s_idx == 2u) ? out2 : out3)));
        const uint dst_col_base = contiguous_out ? u_block_n : local_block_n;
        const uint dst_stride = contiguous_out ? total_n : slice_n;
        muse_store_pc_32x32_interior(
            cT, xs_lane, ws_lane, out0, dst, params.m, dst_stride, false,
            block_m, block_n, dst_col_base, simd_lane);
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

    const uint16_t cap = cT.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        const bool valid = cT.is_valid_element(i);
        auto idx = cT.get_multidimensional_index(i);
        const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
        const float xs_v = simd_shuffle(xs_lane, r);
        if (valid) {
            const uint gm = static_cast<uint>(block_m) + static_cast<uint>(r);
            const uint gn = static_cast<uint>(block_n) + static_cast<uint>(idx[0]);
            if (gm < params.m && gn < total_n) {
                uint g_si = 0u;
                uint g_local = gn;
                if (gn < n0_lim) { g_si = 0u; g_local = gn; }
                else if (gn < n1_lim) { g_si = 1u; g_local = gn - n0_lim; }
                else if (gn < n2_lim) { g_si = 2u; g_local = gn - n1_lim; }
                else { g_si = 3u; g_local = gn - n2_lim; }
                const float ws = s_stacked[(size_t)params.scale_offsets[g_si] + (size_t)g_local];
                device float* dst = contiguous_out
                    ? out0
                    : ((g_si == 0u) ? out0 : ((g_si == 1u) ? out1 : ((g_si == 2u) ? out2 : out3)));
                const uint dst_col = contiguous_out ? gn : g_local;
                const uint dst_stride = contiguous_out ? total_n : params.slice_rows[g_si];
                dst[(size_t)gm * (size_t)dst_stride + (size_t)dst_col] = float(cT[i]) * (xs_v * ws);
            }
        }
    }
}

// 2-Way Split-K M=33..64 Narrow W8A8 NAX (`64x32`, 4 SGs = 2 M-halves x 2 K-halves, 16 KiB SRAM -> 2 TGs/core):
// Doubles grid count (`N=6656 -> 208 TGs = 5.2 waves` vs 2.6 waves) and halves serial K=19,968 latency at B=4!
kernel void muse_matmul_i8_w8a8_nax_pc_narrow_64x32_k2_sg4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant MuseW8A8NarrowParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int SG_M = 32;
    constexpr int SG_N = 32;
    constexpr uint TILE_ELEMS = 32u * 32u;

    const int block_n = static_cast<int>(tg_id.x) * SG_N;
    const int tg_m = static_cast<int>(tg_id.y) * 64;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || tg_m >= M) return;

    const uint sg_m = simd_id >> 1;
    const uint sg_k = simd_id & 1u;
    const int block_m = tg_m + static_cast<int>(sg_m) * SG_M;
    const bool has_bias_flag = (params.flags & 1u) != 0u;
    const bool x_padded_flag = (params.flags & 2u) != 0u;
    const int M_eff = x_padded_flag ? ((M + 63) & ~63) : M;

    const int k_half = K >> 1;
    const size_t k_off = (sg_k != 0u) ? (size_t)k_half : 0ul;

    threadgroup int32_t tg_partials[4u * TILE_ELEMS]; // 16,384 B exact
    threadgroup int32_t* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    if (block_m < M) {
        if (block_m + SG_M <= M_eff && block_n + SG_N <= N) {
            auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8 + k_off), dextents<int32_t, 2>(k_half, M_eff), array<int32_t, 2>{1, K});
            auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_i8 + k_off), dextents<int32_t, 2>(k_half, N), array<int32_t, 2>{1, K});
            auto sA = tA.template slice<dynamic_extent, SG_M>(0, block_m);
            auto sB = tB.template slice<dynamic_extent, SG_N>(0, block_n);
            auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
            op_full.run(sA, sB, cT);
            auto tPart = tensor<threadgroup int32_t, extents<int32_t, SG_N, SG_M>, tensor_inline>(
                sg_dst, extents<int32_t, SG_N, SG_M>());
            cT.store(tPart);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8 + k_off), dextents<int32_t, 2>(k_half, M), array<int32_t, 2>{1, K});
            auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_i8 + k_off), dextents<int32_t, 2>(k_half, N), array<int32_t, 2>{1, K});
            auto mA = tA.slice(0, block_m);
            auto mB = tB.slice(0, block_n);
            auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
            op_full.run(mA, mB, cT);
            const uint16_t cap = cT.get_capacity();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint r = static_cast<uint>(idx[1]);
                    const uint c = static_cast<uint>(idx[0]);
                    if (r < 32u && c < 32u) sg_dst[r * 32u + c] = cT[i];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced float4 reduction epilogue: 128 threads = 16 rows x 8 float4 cols, 4 passes = 64 rows
    const uint col4 = tid & 7u;
    const uint col = col4 << 2;
    const uint gn = static_cast<uint>(block_n) + col;
    const uint row0 = tid >> 3;
    if (gn + 4u <= params.n) {
        const float4 ws4 = float4(w_scales[gn], w_scales[gn + 1u], w_scales[gn + 2u], w_scales[gn + 3u]);
        const float4 b4 = has_bias_flag
            ? float4(bias[gn], bias[gn + 1u], bias[gn + 2u], bias[gn + 3u])
            : float4(0.0f);
        const bool aligned4 = ((params.n & 3u) == 0u);
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = row0 + it * 16u;
            const uint gm = static_cast<uint>(tg_m) + r;
            if (gm < params.m) {
                const uint mh = r >> 5;
                const uint rl = r & 31u;
                const uint off = rl * 32u + col;
                const int4 p0 = *reinterpret_cast<threadgroup const int4*>(tg_partials + (mh * 2u + 0u) * TILE_ELEMS + off);
                const int4 p1 = *reinterpret_cast<threadgroup const int4*>(tg_partials + (mh * 2u + 1u) * TILE_ELEMS + off);
                const float4 val = float4(p0 + p1) * (x_scales[gm] * ws4) + b4;
                device float* dst_p = out + (size_t)gm * (size_t)params.n + (size_t)gn;
                if (aligned4) *reinterpret_cast<device float4*>(dst_p) = val;
                else { dst_p[0] = val.x; dst_p[1] = val.y; dst_p[2] = val.z; dst_p[3] = val.w; }
            }
        }
    } else if (gn < params.n) {
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = row0 + it * 16u;
            const uint gm = static_cast<uint>(tg_m) + r;
            if (gm < params.m) {
                const uint mh = r >> 5;
                const uint rl = r & 31u;
                const float xs = x_scales[gm];
                for (uint c = 0u; c < 4u && (gn + c) < params.n; ++c) {
                    const uint off = rl * 32u + col + c;
                    const int32_t tot = tg_partials[(mh * 2u + 0u) * TILE_ELEMS + off] +
                                        tg_partials[(mh * 2u + 1u) * TILE_ELEMS + off];
                    float v = float(tot) * (xs * w_scales[gn + c]);
                    if (has_bias_flag) v += bias[gn + c];
                    out[(size_t)gm * (size_t)params.n + (size_t)(gn + c)] = v;
                }
            }
        }
    }
}

kernel void muse_matmul_i8_w8a8_nax_pc_narrow_stacked4_64x32_k2_sg4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_stacked [[buffer(2)]],
    device const float* s_stacked [[buffer(3)]],
    device float* out0 [[buffer(4)]],
    device float* out1 [[buffer(5)]],
    device float* out2 [[buffer(6)]],
    device float* out3 [[buffer(7)]],
    constant MuseW8A8NarrowStacked4Params& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int SG_M = 32;
    constexpr int SG_N = 32;
    constexpr uint TILE_ELEMS = 32u * 32u;

    const uint n0_lim = params.slice_rows[0];
    const uint n1_lim = n0_lim + ((params.num_slices > 1u) ? params.slice_rows[1] : 0u);
    const uint n2_lim = n1_lim + ((params.num_slices > 2u) ? params.slice_rows[2] : 0u);
    const uint total_n = n2_lim + ((params.num_slices > 3u) ? params.slice_rows[3] : 0u);

    const int block_n = static_cast<int>(tg_id.x) * SG_N;
    const int tg_m = static_cast<int>(tg_id.y) * 64;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(total_n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || tg_m >= M) return;

    const uint sg_m = simd_id >> 1;
    const uint sg_k = simd_id & 1u;
    const int block_m = tg_m + static_cast<int>(sg_m) * SG_M;
    const bool contiguous_out = (params.out_mode & 1u) != 0u;
    const bool x_padded_flag = (params.out_mode & 2u) != 0u;
    const int M_eff = x_padded_flag ? ((M + 63) & ~63) : M;

    const int k_half = K >> 1;
    const size_t k_off = (sg_k != 0u) ? (size_t)k_half : 0ul;

    threadgroup int32_t tg_partials[4u * TILE_ELEMS];
    threadgroup int32_t* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    if (block_m < M) {
        if (block_m + SG_M <= M_eff && block_n + SG_N <= N) {
            auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8 + k_off), dextents<int32_t, 2>(k_half, M_eff), array<int32_t, 2>{1, K});
            auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_stacked + k_off), dextents<int32_t, 2>(k_half, N), array<int32_t, 2>{1, K});
            auto sA = tA.template slice<dynamic_extent, SG_M>(0, block_m);
            auto sB = tB.template slice<dynamic_extent, SG_N>(0, block_n);
            auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
            op_full.run(sA, sB, cT);
            auto tPart = tensor<threadgroup int32_t, extents<int32_t, SG_N, SG_M>, tensor_inline>(
                sg_dst, extents<int32_t, SG_N, SG_M>());
            cT.store(tPart);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8 + k_off), dextents<int32_t, 2>(k_half, M), array<int32_t, 2>{1, K});
            auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_stacked + k_off), dextents<int32_t, 2>(k_half, N), array<int32_t, 2>{1, K});
            auto mA = tA.slice(0, block_m);
            auto mB = tB.slice(0, block_n);
            auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
            op_full.run(mA, mB, cT);
            const uint16_t cap = cT.get_capacity();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint r = static_cast<uint>(idx[1]);
                    const uint c = static_cast<uint>(idx[0]);
                    if (r < 32u && c < 32u) sg_dst[r * 32u + c] = cT[i];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col4 = tid & 7u;
    const uint col = col4 << 2;
    const uint gn = static_cast<uint>(block_n) + col;
    const uint row0 = tid >> 3;
    if (gn >= total_n) return;

    uint g_si = 0u;
    uint g_local = gn;
    if (gn < n0_lim) { g_si = 0u; g_local = gn; }
    else if (gn < n1_lim) { g_si = 1u; g_local = gn - n0_lim; }
    else if (gn < n2_lim) { g_si = 2u; g_local = gn - n1_lim; }
    else { g_si = 3u; g_local = gn - n2_lim; }
    const uint slice_n = params.slice_rows[g_si];

    if (g_local + 4u <= slice_n) {
        const size_t sc_base = (size_t)params.scale_offsets[g_si] + (size_t)g_local;
        const float4 ws4 = float4(s_stacked[sc_base], s_stacked[sc_base + 1u], s_stacked[sc_base + 2u], s_stacked[sc_base + 3u]);
        device float* dst = contiguous_out
            ? out0
            : ((g_si == 0u) ? out0 : ((g_si == 1u) ? out1 : ((g_si == 2u) ? out2 : out3)));
        const uint dst_col = contiguous_out ? gn : g_local;
        const uint dst_stride = contiguous_out ? total_n : slice_n;
        const bool aligned4 = ((dst_stride & 3u) == 0u) && ((dst_col & 3u) == 0u);
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = row0 + it * 16u;
            const uint gm = static_cast<uint>(tg_m) + r;
            if (gm < params.m) {
                const uint mh = r >> 5;
                const uint rl = r & 31u;
                const uint off = rl * 32u + col;
                const int4 p0 = *reinterpret_cast<threadgroup const int4*>(tg_partials + (mh * 2u + 0u) * TILE_ELEMS + off);
                const int4 p1 = *reinterpret_cast<threadgroup const int4*>(tg_partials + (mh * 2u + 1u) * TILE_ELEMS + off);
                const float4 val = float4(p0 + p1) * (x_scales[gm] * ws4);
                device float* dst_p = dst + (size_t)gm * (size_t)dst_stride + (size_t)dst_col;
                if (aligned4) *reinterpret_cast<device float4*>(dst_p) = val;
                else { dst_p[0] = val.x; dst_p[1] = val.y; dst_p[2] = val.z; dst_p[3] = val.w; }
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = row0 + it * 16u;
            const uint gm = static_cast<uint>(tg_m) + r;
            if (gm < params.m) {
                const uint mh = r >> 5;
                const uint rl = r & 31u;
                const float xs = x_scales[gm];
                for (uint c = 0u; c < 4u && (gn + c) < total_n; ++c) {
                    const uint gnc = gn + c;
                    uint c_si = 0u;
                    uint c_local = gnc;
                    if (gnc < n0_lim) { c_si = 0u; c_local = gnc; }
                    else if (gnc < n1_lim) { c_si = 1u; c_local = gnc - n0_lim; }
                    else if (gnc < n2_lim) { c_si = 2u; c_local = gnc - n1_lim; }
                    else { c_si = 3u; c_local = gnc - n2_lim; }
                    const float ws = s_stacked[(size_t)params.scale_offsets[c_si] + (size_t)c_local];
                    device float* dst = contiguous_out
                        ? out0
                        : ((c_si == 0u) ? out0 : ((c_si == 1u) ? out1 : ((c_si == 2u) ? out2 : out3)));
                    const uint dst_col = contiguous_out ? gnc : c_local;
                    const uint dst_stride = contiguous_out ? total_n : params.slice_rows[c_si];
                    const uint off = rl * 32u + col + c;
                    const int32_t tot = tg_partials[(mh * 2u + 0u) * TILE_ELEMS + off] +
                                        tg_partials[(mh * 2u + 1u) * TILE_ELEMS + off];
                    dst[(size_t)gm * (size_t)dst_stride + (size_t)dst_col] = float(tot) * (xs * ws);
                }
            }
        }
    }
}

// ============================================================================
// 3b4. High-Throughput 128x128 8-SG (4x2 SGs, each 32x64, 0 SRAM, 0 barriers)
//      W8A8 NAX Prefill GEMM (+ Stacked4) with 8x8 tile swizzling for L2 reuse
// ============================================================================

static inline uint2 muse_swizzle_tile_8x8(uint2 tg_id, uint tiles_x, uint tiles_y) {
    const uint group_id = tg_id.y >> 3;
    const uint group_y0 = group_id << 3;
    const uint group_h = min(8u, tiles_y - group_y0);
    const uint linear = (tg_id.y - group_y0) * tiles_x + tg_id.x;
    const uint tx = linear / group_h;
    const uint ty = group_y0 + (linear - tx * group_h);
    return uint2(tx, ty);
}

static inline uint2 muse_swizzle_tile_m4(uint2 tg_id, uint tiles_x, uint tiles_y) {
    const uint group_id = tg_id.y >> 2;
    const uint group_y0 = group_id << 2;
    const uint group_h = min(4u, tiles_y - group_y0);
    const uint linear = (tg_id.y - group_y0) * tiles_x + tg_id.x;
    const uint tx = linear / group_h;
    const uint ty = group_y0 + (linear - tx * group_h);
    return uint2(tx, ty);
}

template <typename CoopT>
static inline bool muse_is_canonical_32x64_ct(thread const CoopT& cT, uint simd_lane) {
    if (cT.get_capacity() != 64u) return false;
    const uint r0 = ((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u);
    const uint c0 = ((simd_lane & 1u) << 2) | (simd_lane & 8u);
    auto i0 = cT.get_multidimensional_index(uint16_t(0));
    auto i1 = cT.get_multidimensional_index(uint16_t(32));
    auto i2 = cT.get_multidimensional_index(uint16_t(63));
    return (static_cast<uint>(i0[1]) == r0 && static_cast<uint>(i0[0]) == c0) &&
           (static_cast<uint>(i1[1]) == r0 + 16u && static_cast<uint>(i1[0]) == c0) &&
           (static_cast<uint>(i2[1]) == r0 + 24u && static_cast<uint>(i2[0]) == c0 + 51u);
}

template <typename CoopT>
static inline void muse_store_pc_32x64_interior(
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

    if (muse_is_canonical_32x64_ct(cT, simd_lane)) {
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
                ? *reinterpret_cast<device const float4*>(bias + (size_t)(block_n + static_cast<int>(c0) + static_cast<int>(nc * 16u)))
                : float4(0.0f);
            const float4 v0 = float4(float(cT[b0 + 0u]), float(cT[b0 + 1u]), float(cT[b0 + 2u]), float(cT[b0 + 3u])) * (xs0 * wv) + bv;
            const float4 v1 = float4(float(cT[b0 + 4u]), float(cT[b0 + 5u]), float(cT[b0 + 6u]), float(cT[b0 + 7u])) * (xs1 * wv) + bv;
            const float4 v2 = float4(float(cT[b1 + 0u]), float(cT[b1 + 1u]), float(cT[b1 + 2u]), float(cT[b1 + 3u])) * (xs2 * wv) + bv;
            const float4 v3 = float4(float(cT[b1 + 4u]), float(cT[b1 + 5u]), float(cT[b1 + 6u]), float(cT[b1 + 7u])) * (xs3 * wv) + bv;
            const uint co = (uint)nc * 16u;
            if (aligned4) {
                *reinterpret_cast<device float4*>(out_r0 + co) = v0;
                *reinterpret_cast<device float4*>(out_r1 + co) = v1;
                *reinterpret_cast<device float4*>(out_r2 + co) = v2;
                *reinterpret_cast<device float4*>(out_r3 + co) = v3;
            } else {
                out_r0[co + 0u] = v0.x; out_r0[co + 1u] = v0.y; out_r0[co + 2u] = v0.z; out_r0[co + 3u] = v0.w;
                out_r1[co + 0u] = v1.x; out_r1[co + 1u] = v1.y; out_r1[co + 2u] = v1.z; out_r1[co + 3u] = v1.w;
                out_r2[co + 0u] = v2.x; out_r2[co + 1u] = v2.y; out_r2[co + 2u] = v2.z; out_r2[co + 3u] = v2.w;
                out_r3[co + 0u] = v3.x; out_r3[co + 1u] = v3.y; out_r3[co + 2u] = v3.z; out_r3[co + 3u] = v3.w;
            }
        }
        return;
    }

    const uint16_t cap = cT.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const ushort r = static_cast<ushort>(idx[1]);
            const ushort c = static_cast<ushort>(idx[0]);
            const float xs_v = simd_shuffle(xs_lane, r);
            const float ws_v = (c < 32u) ? simd_shuffle(ws_lo, c & 31u) : simd_shuffle(ws_hi, c & 31u);
            float val = float(cT[i]) * (xs_v * ws_v);
            if (has_bias != 0u) val += bias[block_n + static_cast<int>(c)];
            out[(size_t)(block_m + static_cast<int>(r)) * (size_t)n_stride + (size_t)(dst_col_base + static_cast<uint>(c))] = val;
        }
    }
}

kernel void muse_matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant MuseW8A8NarrowParams& params [[buffer(6)]],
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
    const uint2 tile = (tiles_y >= 8u)
        ? muse_swizzle_tile_m4(tg_id, tiles_x, tiles_y)
        : muse_swizzle_tile_8x8(tg_id, tiles_x, tiles_y);

    const int block_m = static_cast<int>(tile.y) * TILE_M + static_cast<int>(simd_id >> 1) * SG_M;
    const int block_n = static_cast<int>(tile.x) * TILE_N + static_cast<int>(simd_id & 1u) * SG_N;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const uint has_bias = params.flags & 1u;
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
        muse_store_pc_32x64_interior(cT, x_scales, w_scales + (size_t)block_n, bias, out, params.n, has_bias, block_m, block_n, static_cast<uint>(block_n), simd_lane);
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

kernel void muse_matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_stacked [[buffer(2)]],
    device const float* s_stacked [[buffer(3)]],
    device float* out0 [[buffer(4)]],
    device float* out1 [[buffer(5)]],
    device float* out2 [[buffer(6)]],
    device float* out3 [[buffer(7)]],
    constant MuseW8A8NarrowStacked4Params& params [[buffer(8)]],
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
    const uint2 tile = (tiles_y >= 8u)
        ? muse_swizzle_tile_m4(tg_id, tiles_x, tiles_y)
        : muse_swizzle_tile_8x8(tg_id, tiles_x, tiles_y);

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
        muse_store_pc_32x64_interior(cT, x_scales, ws_slice, out0, dst, dst_stride, 0u, block_m, block_n, dst_col_base, simd_lane);
        return;
    }

    auto mA = tA.slice(0, block_m);
    auto mB = tB.slice(0, block_n);
    auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op_full.run(mA, mB, cT);

    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const float xs_lane = (lane_gm < params.m) ? x_scales[lane_gm] : 0.0f;

    const uint16_t cap = cT.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        const bool valid = cT.is_valid_element(i);
        auto idx = cT.get_multidimensional_index(i);
        const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
        const float xs_v = simd_shuffle(xs_lane, r);
        if (valid) {
            const uint gn = static_cast<uint>(block_n + idx[0]);
            const uint gm = static_cast<uint>(block_m + idx[1]);
            if (gn < total_n && gm < params.m) {
                uint g_si = 0u;
                uint g_local = gn;
                if (gn < n0_lim) { g_si = 0u; g_local = gn; }
                else if (gn < n1_lim) { g_si = 1u; g_local = gn - n0_lim; }
                else if (gn < n2_lim) { g_si = 2u; g_local = gn - n1_lim; }
                else { g_si = 3u; g_local = gn - n2_lim; }
                const float ws = s_stacked[(size_t)params.scale_offsets[g_si] + (size_t)g_local];
                device float* dst = contiguous_out
                    ? out0
                    : ((g_si == 0u) ? out0 : ((g_si == 1u) ? out1 : ((g_si == 2u) ? out2 : out3)));
                const uint dst_col = contiguous_out ? gn : g_local;
                const uint dst_stride = contiguous_out ? total_n : params.slice_rows[g_si];
                dst[(size_t)gm * (size_t)dst_stride + (size_t)dst_col] = float(cT[i]) * (xs_v * ws);
            }
        }
    }
}

// ============================================================================
// 3b4b. Paired Fused-SwiGLU FP16 Prefill NAX GEMM (`64x64` output = `64x128` effective W)
//       SG 0/2 compute gate[32x64] -> 16 KiB TG SRAM; SG 1/3 compute up[32x64] sharing sA in L1/L2,
//       fuse `clamp(silu(gate)*up, -65504, 65504)` in registers, and store `half4` [M, FF].
//       Cuts 327 MB FP32 gate+up write + 327 MB read -> 81.8 MB FP16 write+read (75% DRAM cut!).
// ============================================================================

template <int MR, int NC, typename CoopT>
static inline bool muse_nax_is_canonical_ct_layout(thread const CoopT& cT, uint simd_lane) {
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

struct MuseSwigluPrefillParams {
    uint m;
    uint ff;
    uint k;
    uint gate_scale_offset;
    uint up_scale_offset;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void muse_matmul_i8_w8a8_nax_pc_swiglu_64x128_f16out(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_stacked [[buffer(2)]],
    device const float* s_stacked [[buffer(3)]],
    device half* out_f16 [[buffer(4)]],
    constant MuseSwigluPrefillParams& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 64;
    constexpr int SG_M = 32;
    constexpr int SG_N = 64;

    const uint tiles_x = (params.ff + 63u) >> 6;
    const uint tiles_y = (params.m + 63u) >> 6;
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) return;

    const uint2 tile = (tiles_y >= 8u)
        ? muse_swizzle_tile_m4(tg_id, tiles_x, tiles_y)
        : muse_swizzle_tile_8x8(tg_id, tiles_x, tiles_y);

    const uint sg_m_idx = simd_id >> 1;
    const bool is_up = (simd_id & 1u) != 0u;
    const int tg_m0 = static_cast<int>(tile.y) * TILE_M;
    const int block_m = tg_m0 + static_cast<int>(sg_m_idx) * SG_M;
    const int block_n = static_cast<int>(tile.x) * TILE_N;
    const int M = static_cast<int>(params.m);
    const int FF = static_cast<int>(params.ff);
    const int K = static_cast<int>(params.k);
    const int w_row_base = is_up ? (FF + block_n) : block_n;

    threadgroup float tg_gate[2][32u * 64u]; // 16 KiB -> 2 TGs/core

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, FF * 2));

    device const float* ws_base = s_stacked + (size_t)(is_up ? params.up_scale_offset : params.gate_scale_offset);
    const size_t ff_u = (size_t)params.ff;

    // Uniform TG-level interior split so ONLY ONE cooperative tensor (64 int32 regs, not 128!) is live per SG!
    if (tg_m0 + TILE_M <= M && block_n + TILE_N <= FF) {
        auto sA = tA.template slice<dynamic_extent, SG_M>(0, block_m);
        auto sB = tB.template slice<dynamic_extent, SG_N>(0, w_row_base);
        auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
        op_full.run(sA, sB, cT);

        const float xs_lane = x_scales[static_cast<uint>(block_m) + simd_lane];
        const float ws_lo = ws_base[static_cast<uint>(block_n) + simd_lane];
        const float ws_hi = ws_base[static_cast<uint>(block_n) + 32u + simd_lane];

        if (!is_up) {
            if (muse_nax_is_canonical_ct_layout<2, 4>(cT, simd_lane)) {
                const ushort r0 = static_cast<ushort>(((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u));
                const ushort c0 = static_cast<ushort>(((simd_lane & 1u) << 2) | (simd_lane & 8u));
                const float xs0 = simd_shuffle(xs_lane, r0);
                const float xs1 = simd_shuffle(xs_lane, r0 + 8u);
                const float xs2 = simd_shuffle(xs_lane, r0 + 16u);
                const float xs3 = simd_shuffle(xs_lane, r0 + 24u);
                threadgroup float* g_r0 = tg_gate[sg_m_idx] + static_cast<uint>(r0) * 64u + static_cast<uint>(c0);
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
                    const uint co = static_cast<uint>(nc) * 16u;
                    *reinterpret_cast<threadgroup float4*>(g_r0 + co) =
                        float4(float(cT[b0 + 0u]), float(cT[b0 + 1u]), float(cT[b0 + 2u]), float(cT[b0 + 3u])) * (xs0 * wv);
                    *reinterpret_cast<threadgroup float4*>(g_r0 + 8u * 64u + co) =
                        float4(float(cT[b0 + 4u]), float(cT[b0 + 5u]), float(cT[b0 + 6u]), float(cT[b0 + 7u])) * (xs1 * wv);
                    *reinterpret_cast<threadgroup float4*>(g_r0 + 16u * 64u + co) =
                        float4(float(cT[b1 + 0u]), float(cT[b1 + 1u]), float(cT[b1 + 2u]), float(cT[b1 + 3u])) * (xs2 * wv);
                    *reinterpret_cast<threadgroup float4*>(g_r0 + 24u * 64u + co) =
                        float4(float(cT[b1 + 4u]), float(cT[b1 + 5u]), float(cT[b1 + 6u]), float(cT[b1 + 7u])) * (xs3 * wv);
                }
            } else {
                const uint16_t cap = cT.get_capacity();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < cap; ++i) {
                    const bool valid = cT.is_valid_element(i);
                    auto idx = cT.get_multidimensional_index(i);
                    const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                    const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                    const float xs_v = simd_shuffle(xs_lane, r);
                    const float ws_v = (c < 32u) ? simd_shuffle(ws_lo, c & 31u) : simd_shuffle(ws_hi, c & 31u);
                    if (valid) tg_gate[sg_m_idx][static_cast<uint>(r) * 64u + static_cast<uint>(c)] = float(cT[i]) * (xs_v * ws_v);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!is_up) return;

        if (muse_nax_is_canonical_ct_layout<2, 4>(cT, simd_lane)) {
            const ushort r0 = static_cast<ushort>(((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u));
            const ushort c0 = static_cast<ushort>(((simd_lane & 1u) << 2) | (simd_lane & 8u));
            const float xs0 = simd_shuffle(xs_lane, r0);
            const float xs1 = simd_shuffle(xs_lane, r0 + 8u);
            const float xs2 = simd_shuffle(xs_lane, r0 + 16u);
            const float xs3 = simd_shuffle(xs_lane, r0 + 24u);
            threadgroup const float* g_r0 = tg_gate[sg_m_idx] + static_cast<uint>(r0) * 64u + static_cast<uint>(c0);
            device half* out_r0 = out_f16 + (size_t)(block_m + static_cast<int>(r0)) * ff_u + (size_t)(static_cast<uint>(block_n) + static_cast<uint>(c0));
            device half* out_r1 = out_r0 + 8u * ff_u;
            device half* out_r2 = out_r0 + 16u * ff_u;
            device half* out_r3 = out_r0 + 24u * ff_u;
            const bool aligned4 = ((params.ff & 3u) == 0u);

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
                const uint co = static_cast<uint>(nc) * 16u;
                const float4 g0 = *reinterpret_cast<threadgroup const float4*>(g_r0 + co);
                const float4 g1 = *reinterpret_cast<threadgroup const float4*>(g_r0 + 8u * 64u + co);
                const float4 g2 = *reinterpret_cast<threadgroup const float4*>(g_r0 + 16u * 64u + co);
                const float4 g3 = *reinterpret_cast<threadgroup const float4*>(g_r0 + 24u * 64u + co);
                const float4 u0 = float4(float(cT[b0 + 0u]), float(cT[b0 + 1u]), float(cT[b0 + 2u]), float(cT[b0 + 3u])) * (xs0 * wv);
                const float4 u1 = float4(float(cT[b0 + 4u]), float(cT[b0 + 5u]), float(cT[b0 + 6u]), float(cT[b0 + 7u])) * (xs1 * wv);
                const float4 u2 = float4(float(cT[b1 + 0u]), float(cT[b1 + 1u]), float(cT[b1 + 2u]), float(cT[b1 + 3u])) * (xs2 * wv);
                const float4 u3 = float4(float(cT[b1 + 4u]), float(cT[b1 + 5u]), float(cT[b1 + 6u]), float(cT[b1 + 7u])) * (xs3 * wv);
                const half4 h0 = half4(clamp((g0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F))) * u0, float4(-65504.0f), float4(65504.0f)));
                const half4 h1 = half4(clamp((g1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F))) * u1, float4(-65504.0f), float4(65504.0f)));
                const half4 h2 = half4(clamp((g2 / (float4(1.0f) + exp2(-g2 * M_LOG2E_F))) * u2, float4(-65504.0f), float4(65504.0f)));
                const half4 h3 = half4(clamp((g3 / (float4(1.0f) + exp2(-g3 * M_LOG2E_F))) * u3, float4(-65504.0f), float4(65504.0f)));
                if (aligned4) {
                    *reinterpret_cast<device half4*>(out_r0 + co) = h0;
                    *reinterpret_cast<device half4*>(out_r1 + co) = h1;
                    *reinterpret_cast<device half4*>(out_r2 + co) = h2;
                    *reinterpret_cast<device half4*>(out_r3 + co) = h3;
                } else {
                    *(device packed_half4*)(out_r0 + co) = packed_half4(h0);
                    *(device packed_half4*)(out_r1 + co) = packed_half4(h1);
                    *(device packed_half4*)(out_r2 + co) = packed_half4(h2);
                    *(device packed_half4*)(out_r3 + co) = packed_half4(h3);
                }
            }
            return;
        }
        const uint16_t cap = cT.get_capacity();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < cap; ++i) {
            const bool valid = cT.is_valid_element(i);
            auto idx = cT.get_multidimensional_index(i);
            const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
            const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
            const float xs_v = simd_shuffle(xs_lane, r);
            const float ws_v = (c < 32u) ? simd_shuffle(ws_lo, c & 31u) : simd_shuffle(ws_hi, c & 31u);
            if (valid) {
                const float g = tg_gate[sg_m_idx][static_cast<uint>(r) * 64u + static_cast<uint>(c)];
                const float u = float(cT[i]) * (xs_v * ws_v);
                const float s = (g / (1.0f + exp2(-g * M_LOG2E_F))) * u;
                out_f16[(size_t)(block_m + static_cast<int>(r)) * ff_u + (size_t)(block_n + static_cast<int>(c))] =
                    half(clamp(s, -65504.0f, 65504.0f));
            }
        }
        return;
    }

    // Boundary TG path (at most 1 tile along M or FF)
    const bool active = (block_m < M && block_n < FF);
    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const uint lane_gn_lo = static_cast<uint>(block_n) + simd_lane;
    const uint lane_gn_hi = lane_gn_lo + 32u;
    const float xs_lane = (active && lane_gm < params.m) ? x_scales[lane_gm] : 0.0f;
    const float ws_lo = (active && lane_gn_lo < params.ff) ? ws_base[lane_gn_lo] : 0.0f;
    const float ws_hi = (active && lane_gn_hi < params.ff) ? ws_base[lane_gn_hi] : 0.0f;

    auto mA_decl = tA.slice(0, 0);
    auto mB_decl = tB.slice(0, 0);
    auto cT_bnd = op_full.template get_destination_cooperative_tensor<decltype(mA_decl), decltype(mB_decl), int32_t>();
    if (active) {
        auto mA = tA.slice(0, block_m);
        auto mB = tB.slice(0, w_row_base);
        op_full.run(mA, mB, cT_bnd);
        if (!is_up) {
            const uint16_t cap = cT_bnd.get_capacity();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < cap; ++i) {
                const bool valid = cT_bnd.is_valid_element(i);
                auto idx = cT_bnd.get_multidimensional_index(i);
                const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const float ws_v = (c < 32u) ? simd_shuffle(ws_lo, c & 31u) : simd_shuffle(ws_hi, c & 31u);
                if (valid && static_cast<uint>(r) < 32u && static_cast<uint>(c) < 64u) {
                    tg_gate[sg_m_idx][static_cast<uint>(r) * 64u + static_cast<uint>(c)] = float(cT_bnd[i]) * (xs_v * ws_v);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active || !is_up) return;

    const uint16_t cap = cT_bnd.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < cap; ++i) {
        const bool valid = cT_bnd.is_valid_element(i);
        auto idx = cT_bnd.get_multidimensional_index(i);
        const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
        const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
        const float xs_v = simd_shuffle(xs_lane, r);
        const float ws_v = (c < 32u) ? simd_shuffle(ws_lo, c & 31u) : simd_shuffle(ws_hi, c & 31u);
        if (valid) {
            const uint gm = static_cast<uint>(block_m) + static_cast<uint>(r);
            const uint gn = static_cast<uint>(block_n) + static_cast<uint>(c);
            if (gm < params.m && gn < params.ff) {
                const float g = tg_gate[sg_m_idx][static_cast<uint>(r) * 64u + static_cast<uint>(c)];
                const float u = float(cT_bnd[i]) * (xs_v * ws_v);
                const float s = (g / (1.0f + exp2(-g * M_LOG2E_F))) * u;
                out_f16[(size_t)gm * ff_u + (size_t)gn] = half(clamp(s, -65504.0f, 65504.0f));
            }
        }
    }
}

// ============================================================================
// 3b5. Fused Zero-DRAM-Logits Split-K LM Head + Argmax (`M = 1..64`)
//      & Fused Creative LM Head (Softcap + Tile-Max + Tile-SumExp)
// ============================================================================

struct MuseLmHeadArgmaxParams {
    uint m;
    uint n;
    uint k;
    uint num_tiles_n; // ceil(n / 32)
    uint flags;       // bit 1: x_padded_16
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void muse_lm_head_argmax_splitk_16x32_sg8_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device float* part_vals [[buffer(4)]], // [M, num_tiles_n]
    device uint* part_ids [[buffer(5)]],   // [M, num_tiles_n]
    constant MuseLmHeadArgmaxParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = 64;
    constexpr uint NUM_SGS = 8u;
    constexpr uint TILE_ELEMS = 16u * 32u;

    const uint tile_x = tg_id.x;
    const int block_n = static_cast<int>(tile_x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const bool x_padded_flag = (params.flags & 2u) != 0u;
    const int M_eff = x_padded_flag ? ((M + TILE_M - 1) & ~(TILE_M - 1)) : M;
    const uint num_k64 = params.k >> 6;

    threadgroup int32_t tg_partials[NUM_SGS * TILE_ELEMS];
    threadgroup int32_t* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    if (block_m + TILE_M <= M_eff && block_n + TILE_N <= N) {
        constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
        mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;
        const uint k0_safe_blk = (simd_id < num_k64) ? simd_id : 0u;
        auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
        auto sA0 = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(k0_safe_blk * 64u), block_m);
        auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(k0_safe_blk * 64u), block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
        if (simd_id < num_k64) {
            op_mul.run(sA0, sB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k64; g += NUM_SGS) {
                const int k0 = static_cast<int>(g * 64u);
                auto sA = tA.template slice<BLOCK_K, TILE_M>(k0, block_m);
                auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
                op_mac.run(sA, sB, cT);
            }
            auto tPart = tensor<threadgroup int32_t, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
                sg_dst, extents<int32_t, TILE_N, TILE_M>());
            cT.store(tPart);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
        }
    } else {
        constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, BLOCK_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
        mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;
        const uint k0_safe_blk = (simd_id < num_k64) ? simd_id : 0u;
        const size_t k0_init = (size_t)k0_safe_blk * (size_t)BLOCK_K;
        auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
        auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
        auto mA0 = tA0.slice(0, block_m);
        auto mB0 = tB0.slice(0, block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
        if (simd_id < num_k64) {
            op_mul.run(mA0, mB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k64; g += NUM_SGS) {
                const size_t k0 = (size_t)g * (size_t)BLOCK_K;
                auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(x_i8 + k0), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
                auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_i8 + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
                auto mA = tAg.slice(0, block_m);
                auto mB = tBg.slice(0, block_n);
                op_mac.run(mA, mB, cT);
            }
            #pragma clang loop unroll(full)
            for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
            simdgroup_barrier(mem_flags::mem_threadgroup);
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
            #pragma clang loop unroll(full)
            for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = simd_lane;
    const uint gn = static_cast<uint>(block_n) + col;
    const bool valid_col = (gn < params.n);
    const float ws = valid_col ? w_scales[gn] : 0.0f;

    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint r = simd_id + pass * 8u;
        const uint gm = static_cast<uint>(block_m) + r;
        if (gm < params.m) {
            const uint off = r * 32u + col;
            const int32_t tot = ((tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                                 (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off])) +
                                ((tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                                 (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]));
            const float val = valid_col ? (float(tot) * (x_scales[gm] * ws)) : -INFINITY;
            const float gm_v = simd_max(val);
            const uint gi = simd_min((val == gm_v) ? gn : 0xffffffffu);
            if (simd_lane == 0u) {
                const ulong idx = (ulong)gm * (ulong)params.num_tiles_n + (ulong)tile_x;
                part_vals[idx] = gm_v;
                part_ids[idx] = gi;
            }
        }
    }
}

static inline void muse_best4_argmax(float4 v, uint base_id, uint n_lim, bool int_n, thread float& bv, thread uint& bi) {
    const float x0 = (int_n || base_id + 0u < n_lim) ? v.x : -INFINITY;
    const float x1 = (int_n || base_id + 1u < n_lim) ? v.y : -INFINITY;
    const float x2 = (int_n || base_id + 2u < n_lim) ? v.z : -INFINITY;
    const float x3 = (int_n || base_id + 3u < n_lim) ? v.w : -INFINITY;
    bv = x0;
    bi = (int_n || base_id + 0u < n_lim) ? (base_id + 0u) : 0xffffffffu;
    if (x1 > bv || (x1 == bv && (base_id + 1u) < bi)) { bv = x1; bi = base_id + 1u; }
    if (x2 > bv || (x2 == bv && (base_id + 2u) < bi)) { bv = x2; bi = base_id + 2u; }
    if (x3 > bv || (x3 == bv && (base_id + 3u) < bi)) { bv = x3; bi = base_id + 3u; }
}

static inline void muse_reduce_store_argmax_canonical(
    float4 v0, float4 v1, float4 v2, float4 v3,
    uint gm, uint gn_base, bool interior_n,
    uint m_lim, uint n_lim, uint num_tiles_n, uint tile_x, uint simd_lane,
    device float* part_vals, device uint* part_ids
) {
    float b0, b1, b2, b3;
    uint i0, i1, i2, i3;
    muse_best4_argmax(v0, gn_base + 0u, n_lim, interior_n, b0, i0);
    muse_best4_argmax(v1, gn_base + 16u, n_lim, interior_n, b1, i1);
    muse_best4_argmax(v2, gn_base + 32u, n_lim, interior_n, b2, i2);
    muse_best4_argmax(v3, gn_base + 48u, n_lim, interior_n, b3, i3);
    if (b1 > b0 || (b1 == b0 && i1 < i0)) { b0 = b1; i0 = i1; }
    if (b3 > b2 || (b3 == b2 && i3 < i2)) { b2 = b3; i2 = i3; }
    if (b2 > b0 || (b2 == b0 && i2 < i0)) { b0 = b2; i0 = i2; }

    const float pb1 = simd_shuffle_xor(b0, 1u);
    const uint pi1 = simd_shuffle_xor(i0, 1u);
    if (pb1 > b0 || (pb1 == b0 && pi1 < i0)) { b0 = pb1; i0 = pi1; }
    const float pb8 = simd_shuffle_xor(b0, 8u);
    const uint pi8 = simd_shuffle_xor(i0, 8u);
    if (pb8 > b0 || (pb8 == b0 && pi8 < i0)) { b0 = pb8; i0 = pi8; }

    if ((simd_lane & 9u) == 0u && gm < m_lim) {
        const ulong idx = (ulong)gm * (ulong)num_tiles_n + (ulong)tile_x;
        part_vals[idx] = b0;
        part_ids[idx] = i0;
    }
}

template <typename CoopT>
static inline void muse_lm_head_argmax_32x64_epilogue(
    thread const CoopT& cT,
    bool interior_n,
    device const float* x_scales,
    device const float* w_scales,
    device float* part_vals,
    device uint* part_ids,
    constant MuseLmHeadArgmaxParams& params,
    threadgroup float* sg_row_fb,
    uint tile_x,
    int sg_m0,
    int block_n,
    float xs_lane,
    float ws_lo,
    float ws_hi,
    uint lane_gn0,
    uint lane_gn1,
    uint simd_lane
) {
    if (muse_nax_is_canonical_ct_layout<2, 4>(cT, simd_lane)) {
        const ushort r0 = static_cast<ushort>(((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u));
        const ushort c0 = static_cast<ushort>(((simd_lane & 1u) << 2) | (simd_lane & 8u));
        const float xs0 = simd_shuffle(xs_lane, r0);
        const float xs1 = simd_shuffle(xs_lane, r0 + 8u);
        const float xs2 = simd_shuffle(xs_lane, r0 + 16u);
        const float xs3 = simd_shuffle(xs_lane, r0 + 24u);
        float4 wv[4];
        #pragma clang loop unroll(full)
        for (uint16_t nc = 0u; nc < 4u; ++nc) {
            const float ws_src = (nc < 2u) ? ws_lo : ws_hi;
            const ushort cb = c0 + static_cast<ushort>((nc & 1u) * 16u);
            wv[nc] = float4(
                simd_shuffle(ws_src, cb + 0u), simd_shuffle(ws_src, cb + 1u),
                simd_shuffle(ws_src, cb + 2u), simd_shuffle(ws_src, cb + 3u));
        }
        const uint gn_base = static_cast<uint>(block_n) + static_cast<uint>(c0);
        muse_reduce_store_argmax_canonical(
            float4(float(cT[0]), float(cT[1]), float(cT[2]), float(cT[3])) * (xs0 * wv[0]),
            float4(float(cT[8]), float(cT[9]), float(cT[10]), float(cT[11])) * (xs0 * wv[1]),
            float4(float(cT[16]), float(cT[17]), float(cT[18]), float(cT[19])) * (xs0 * wv[2]),
            float4(float(cT[24]), float(cT[25]), float(cT[26]), float(cT[27])) * (xs0 * wv[3]),
            static_cast<uint>(sg_m0) + static_cast<uint>(r0), gn_base, interior_n,
            params.m, params.n, params.num_tiles_n, tile_x, simd_lane, part_vals, part_ids);
        muse_reduce_store_argmax_canonical(
            float4(float(cT[4]), float(cT[5]), float(cT[6]), float(cT[7])) * (xs1 * wv[0]),
            float4(float(cT[12]), float(cT[13]), float(cT[14]), float(cT[15])) * (xs1 * wv[1]),
            float4(float(cT[20]), float(cT[21]), float(cT[22]), float(cT[23])) * (xs1 * wv[2]),
            float4(float(cT[28]), float(cT[29]), float(cT[30]), float(cT[31])) * (xs1 * wv[3]),
            static_cast<uint>(sg_m0) + static_cast<uint>(r0) + 8u, gn_base, interior_n,
            params.m, params.n, params.num_tiles_n, tile_x, simd_lane, part_vals, part_ids);
        muse_reduce_store_argmax_canonical(
            float4(float(cT[32]), float(cT[33]), float(cT[34]), float(cT[35])) * (xs2 * wv[0]),
            float4(float(cT[40]), float(cT[41]), float(cT[42]), float(cT[43])) * (xs2 * wv[1]),
            float4(float(cT[48]), float(cT[49]), float(cT[50]), float(cT[51])) * (xs2 * wv[2]),
            float4(float(cT[56]), float(cT[57]), float(cT[58]), float(cT[59])) * (xs2 * wv[3]),
            static_cast<uint>(sg_m0) + static_cast<uint>(r0) + 16u, gn_base, interior_n,
            params.m, params.n, params.num_tiles_n, tile_x, simd_lane, part_vals, part_ids);
        muse_reduce_store_argmax_canonical(
            float4(float(cT[36]), float(cT[37]), float(cT[38]), float(cT[39])) * (xs3 * wv[0]),
            float4(float(cT[44]), float(cT[45]), float(cT[46]), float(cT[47])) * (xs3 * wv[1]),
            float4(float(cT[52]), float(cT[53]), float(cT[54]), float(cT[55])) * (xs3 * wv[2]),
            float4(float(cT[60]), float(cT[61]), float(cT[62]), float(cT[63])) * (xs3 * wv[3]),
            static_cast<uint>(sg_m0) + static_cast<uint>(r0) + 24u, gn_base, interior_n,
            params.m, params.n, params.num_tiles_n, tile_x, simd_lane, part_vals, part_ids);
        return;
    }
    const uint rows_valid = min(32u, params.m - static_cast<uint>(sg_m0));
    const uint16_t cap = cT.get_capacity();
    for (uint r = 0u; r < rows_valid; ++r) {
        sg_row_fb[simd_lane] = -INFINITY;
        sg_row_fb[simd_lane + 32u] = -INFINITY;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float xs = x_scales[static_cast<uint>(sg_m0) + r];
        for (uint16_t i = 0u; i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                if (static_cast<uint>(idx[1]) == r) {
                    const uint c = static_cast<uint>(idx[0]);
                    const uint gn = static_cast<uint>(block_n) + c;
                    if (c < 64u && gn < params.n) {
                        sg_row_fb[c] = float(cT[i]) * (xs * w_scales[gn]);
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float v0 = sg_row_fb[simd_lane];
        const float v1 = sg_row_fb[simd_lane + 32u];
        const bool p1 = (v1 > v0);
        const float bv = p1 ? v1 : v0;
        const uint bi = p1 ? lane_gn1 : lane_gn0;
        const float rmax = simd_max(bv);
        const uint rid = simd_min((bv == rmax) ? bi : 0xffffffffu);
        if (simd_lane == 0u) {
            const ulong idx = (ulong)(static_cast<uint>(sg_m0) + r) * (ulong)params.num_tiles_n + (ulong)tile_x;
            part_vals[idx] = rmax;
            part_ids[idx] = rid;
        }
    }
}

// Zero-SRAM, zero-barrier single-read LM head + argmax for M=17..32 (`32x64`, 1 SG)
// and M=33..64 (`64x64`, 2 SGs): halves x_i8 L2 reads & Stage-2 partials (`202048 % 64 == 0`),
// using in-register canonical 32x64 SIMD reduction (`xor 1` + `xor 8`).
static inline void muse_lm_head_argmax_32x64_sg_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* w_i8,
    device const float* w_scales,
    device float* part_vals,
    device uint* part_ids,
    constant MuseLmHeadArgmaxParams& params,
    threadgroup float* sg_row_fb,
    uint tile_x,
    int sg_m0,
    int block_n,
    int M_eff,
    uint simd_lane
) {
    constexpr int SG_M = 32;
    constexpr int TILE_N = 64;

    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (sg_m0 >= M || block_n >= N) return;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, TILE_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    const uint lane_gm = static_cast<uint>(sg_m0) + simd_lane;
    const uint lane_gn0 = static_cast<uint>(block_n) + simd_lane;
    const uint lane_gn1 = lane_gn0 + 32u;
    const float xs_lane = (lane_gm < params.m) ? x_scales[lane_gm] : 0.0f;
    const float ws_lo = (lane_gn0 < params.n) ? w_scales[lane_gn0] : 0.0f;
    const float ws_hi = (lane_gn1 < params.n) ? w_scales[lane_gn1] : 0.0f;

    if (sg_m0 + SG_M <= M_eff && block_n + TILE_N <= N) {
        auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
        auto sA = tA.template slice<dynamic_extent, SG_M>(0, sg_m0);
        auto sB = tB.template slice<dynamic_extent, TILE_N>(0, block_n);
        auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
        op_full.run(sA, sB, cT);
        muse_lm_head_argmax_32x64_epilogue(
            cT, true, x_scales, w_scales, part_vals, part_ids, params, sg_row_fb,
            tile_x, sg_m0, block_n, xs_lane, ws_lo, ws_hi, lane_gn0, lane_gn1, simd_lane);
        return;
    }

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
    auto mA = tA.slice(0, sg_m0);
    auto mB = tB.slice(0, block_n);
    auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op_full.run(mA, mB, cT);
    muse_lm_head_argmax_32x64_epilogue(
        cT, false, x_scales, w_scales, part_vals, part_ids, params, sg_row_fb,
        tile_x, sg_m0, block_n, xs_lane, ws_lo, ws_hi, lane_gn0, lane_gn1, simd_lane);
}

kernel void muse_lm_head_argmax_32x64_sg1_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device float* part_vals [[buffer(4)]],
    device uint* part_ids [[buffer(5)]],
    constant MuseLmHeadArgmaxParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    const bool x_padded_flag = (params.flags & 2u) != 0u;
    const int M = static_cast<int>(params.m);
    const int M_eff = x_padded_flag ? ((M + 31) & ~31) : M;
    threadgroup float sg_row_fb[64];
    muse_lm_head_argmax_32x64_sg_impl(
        x_i8, x_scales, w_i8, w_scales, part_vals, part_ids, params, sg_row_fb,
        tg_id.x, static_cast<int>(tg_id.y) * 32, static_cast<int>(tg_id.x) * 64, M_eff, simd_lane);
}

kernel void muse_lm_head_argmax_64x64_sg2_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device float* part_vals [[buffer(4)]],
    device uint* part_ids [[buffer(5)]],
    constant MuseLmHeadArgmaxParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const bool x_padded_flag = (params.flags & 2u) != 0u;
    const int M = static_cast<int>(params.m);
    const int M_eff = x_padded_flag ? ((M + 63) & ~63) : M;
    threadgroup float tg_row_fb[2][64];
    muse_lm_head_argmax_32x64_sg_impl(
        x_i8, x_scales, w_i8, w_scales, part_vals, part_ids, params, tg_row_fb[simd_id],
        tg_id.x, static_cast<int>(tg_id.y) * 64 + static_cast<int>(simd_id) * 32, static_cast<int>(tg_id.x) * 64, M_eff, simd_lane);
}

// ============================================================================
// 3b6. Dual-FP16 (`hi + lo`) Exact LM Head + Argmax (`M = 1..8`, BLOCK_K = 64)
//      & Fused Creative LM Head (Softcap + Tile-Max + Tile-SumExp, `M = 1..64`)
// ============================================================================

static constant constexpr float MUSE_DUAL_FP16_LO_INV_SCALE = 0.00048828125f; // 2^-11 exact

static inline float muse_nax_logit_post(float v, float mult, float sc) {
    if (mult > 0.0f) {
        v *= mult;
        if (sc > 0.0f) v = sc * tanh(v / sc);
    }
    return v;
}

static inline float4 muse_nax_logit_post4(float4 v, float mult, float sc) {
    if (mult > 0.0f) {
        v *= mult;
        if (sc > 0.0f) v = sc * tanh(v / sc);
    }
    return v;
}

struct MuseLmHeadTopKStatsParams {
    uint m;
    uint n;
    uint k;
    uint num_tiles_n;
    uint flags;       // bit 1: x_padded
    float inv_temp;
    float output_mult;
    float softcap;
};

template <uint NUM_SGS, bool EMIT_LOGITS_STATS>
static inline void muse_lm_head_dualfp16_16x32_impl(
    device const half* x_dual,
    device const int8_t* w_i8,
    device const float* w_scales,
    device float* logits_out,
    device float* part_a, // argmax: part_vals; topk_stats: tile_max
    device void* part_b,  // argmax: uint* part_ids; topk_stats: float* tile_sum_exp
    uint m_u,
    uint n_u,
    uint k_u,
    uint num_tiles_n,
    uint flags,
    float inv_temp,
    float output_mult,
    float softcap,
    threadgroup float* tg_partials,
    uint tile_x,
    uint simd_lane,
    uint simd_id
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = 64;
    constexpr uint TILE_ELEMS = 16u * 32u;

    const int block_n = static_cast<int>(tile_x) * TILE_N;
    const int N = static_cast<int>(n_u);
    const int K = static_cast<int>(k_u);
    if (m_u == 0u || m_u > 8u || block_n >= N || K <= 0) return;

    const bool x_padded_flag = (flags & 2u) != 0u;
    const int M_dual = static_cast<int>(m_u * 2u);
    const int M_eff = x_padded_flag ? TILE_M : M_dual;
    const uint num_k64 = k_u >> 6;

    threadgroup float* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    if (simd_id < num_k64) {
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
                const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
            auto sA0 = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(simd_id * 64u), 0);
            auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(simd_id * 64u), block_n);
            auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
            op_mul.run(sA0, sB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k64; g += NUM_SGS) {
                const int k0 = static_cast<int>(g * 64u);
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
                const_cast<device half*>(x_dual + k0_init), dextents<int32_t, 2>(BLOCK_K, M_dual), array<int32_t, 2>{1, K});
            auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
            auto mA0 = tA0.slice(0, 0);
            auto mB0 = tB0.slice(0, block_n);
            auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
            op_mul.run(mA0, mB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k64; g += NUM_SGS) {
                const size_t k0 = (size_t)g * (size_t)BLOCK_K;
                auto tAg = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device half*>(x_dual + k0), dextents<int32_t, 2>(BLOCK_K, M_dual), array<int32_t, 2>{1, K});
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
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < cap; ++i) {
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
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = simd_lane;
    const uint gn = static_cast<uint>(block_n) + col;
    const bool valid_col = (gn < n_u);
    const float ws = valid_col ? w_scales[gn] : 0.0f;
    constexpr uint ROW_ITERS = (NUM_SGS == 8u) ? 1u : 2u;
    const float inv_temp_log2e = inv_temp * M_LOG2E_F;

    #pragma clang loop unroll(full)
    for (uint it = 0u; it < ROW_ITERS; ++it) {
        const uint r = simd_id + it * NUM_SGS;
        if (r < m_u) {
            const uint off_hi = r * 32u + col;
            const uint off_lo = (r + m_u) * 32u + col;
            float y_hi = (tg_partials[0u * TILE_ELEMS + off_hi] + tg_partials[1u * TILE_ELEMS + off_hi]) +
                         (tg_partials[2u * TILE_ELEMS + off_hi] + tg_partials[3u * TILE_ELEMS + off_hi]);
            float y_lo = (tg_partials[0u * TILE_ELEMS + off_lo] + tg_partials[1u * TILE_ELEMS + off_lo]) +
                         (tg_partials[2u * TILE_ELEMS + off_lo] + tg_partials[3u * TILE_ELEMS + off_lo]);
            if (NUM_SGS == 8u) {
                y_hi += (tg_partials[4u * TILE_ELEMS + off_hi] + tg_partials[5u * TILE_ELEMS + off_hi]) +
                        (tg_partials[6u * TILE_ELEMS + off_hi] + tg_partials[7u * TILE_ELEMS + off_hi]);
                y_lo += (tg_partials[4u * TILE_ELEMS + off_lo] + tg_partials[5u * TILE_ELEMS + off_lo]) +
                        (tg_partials[6u * TILE_ELEMS + off_lo] + tg_partials[7u * TILE_ELEMS + off_lo]);
            }
            const float raw = fma(y_lo, MUSE_DUAL_FP16_LO_INV_SCALE, y_hi) * ws;
            const ulong tidx = (ulong)r * (ulong)num_tiles_n + (ulong)tile_x;
            if (EMIT_LOGITS_STATS) {
                const float val = valid_col ? muse_nax_logit_post(raw, output_mult, softcap) : -INFINITY;
                if (valid_col) {
                    logits_out[(ulong)r * (ulong)n_u + (ulong)gn] = val;
                }
                const bool any_nf = simd_any(valid_col && !isfinite(val));
                const float tmax = simd_max(val);
                const float tse = simd_sum(valid_col ? exp2((val - tmax) * inv_temp_log2e) : 0.0f);
                if (simd_lane == 0u) {
                    part_a[tidx] = any_nf ? NAN : tmax;
                    reinterpret_cast<device float*>(part_b)[tidx] = any_nf ? 0.0f : tse;
                }
            } else {
                const float val = valid_col ? raw : -INFINITY;
                const float gm_v = simd_max(val);
                const uint gi = simd_min((val == gm_v) ? gn : 0xffffffffu);
                if (simd_lane == 0u) {
                    part_a[tidx] = gm_v;
                    reinterpret_cast<device uint*>(part_b)[tidx] = gi;
                }
            }
        }
    }
}

kernel void muse_lm_head_argmax_dualfp16_16x32_sg8_f32(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* part_vals [[buffer(3)]],
    device uint* part_ids [[buffer(4)]],
    constant MuseLmHeadArgmaxParams& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 16u * 32u];
    muse_lm_head_dualfp16_16x32_impl<8u, false>(
        x_dual, w_i8, w_scales, part_vals, part_vals, part_ids,
        params.m, params.n, params.k, params.num_tiles_n, params.flags,
        1.0f, 0.0f, 0.0f, tg_partials, tg_id.x, simd_lane, simd_id);
}

kernel void muse_lm_head_argmax_dualfp16_16x32_sg4_f32(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* part_vals [[buffer(3)]],
    device uint* part_ids [[buffer(4)]],
    constant MuseLmHeadArgmaxParams& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 16u * 32u];
    muse_lm_head_dualfp16_16x32_impl<4u, false>(
        x_dual, w_i8, w_scales, part_vals, part_vals, part_ids,
        params.m, params.n, params.k, params.num_tiles_n, params.flags,
        1.0f, 0.0f, 0.0f, tg_partials, tg_id.x, simd_lane, simd_id);
}

kernel void muse_lm_head_topk_stats_dualfp16_16x32_sg8_f32(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* logits_out [[buffer(3)]],
    device float* tile_max [[buffer(4)]],
    device float* tile_sum_exp [[buffer(5)]],
    constant MuseLmHeadTopKStatsParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[8u * 16u * 32u];
    muse_lm_head_dualfp16_16x32_impl<8u, true>(
        x_dual, w_i8, w_scales, logits_out, tile_max, tile_sum_exp,
        params.m, params.n, params.k, params.num_tiles_n, params.flags,
        params.inv_temp, params.output_mult, params.softcap, tg_partials, tg_id.x, simd_lane, simd_id);
}

kernel void muse_lm_head_topk_stats_dualfp16_16x32_sg4_f32(
    device const half* x_dual [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* logits_out [[buffer(3)]],
    device float* tile_max [[buffer(4)]],
    device float* tile_sum_exp [[buffer(5)]],
    constant MuseLmHeadTopKStatsParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_partials[4u * 16u * 32u];
    muse_lm_head_dualfp16_16x32_impl<4u, true>(
        x_dual, w_i8, w_scales, logits_out, tile_max, tile_sum_exp,
        params.m, params.n, params.k, params.num_tiles_n, params.flags,
        params.inv_temp, params.output_mult, params.softcap, tg_partials, tg_id.x, simd_lane, simd_id);
}

kernel void muse_lm_head_topk_stats_w8a8_16x32_sg8_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device float* logits_out [[buffer(4)]],
    device float* tile_max [[buffer(5)]],
    device float* tile_sum_exp [[buffer(6)]],
    constant MuseLmHeadTopKStatsParams& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = 64;
    constexpr uint NUM_SGS = 8u;
    constexpr uint TILE_ELEMS = 16u * 32u;

    const uint tile_x = tg_id.x;
    const int block_n = static_cast<int>(tile_x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const bool x_padded_flag = (params.flags & 2u) != 0u;
    const int M_eff = x_padded_flag ? ((M + TILE_M - 1) & ~(TILE_M - 1)) : M;
    const uint num_k64 = params.k >> 6;

    threadgroup int32_t tg_partials[NUM_SGS * TILE_ELEMS];
    threadgroup int32_t* sg_dst = tg_partials + simd_id * TILE_ELEMS;

    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, TILE_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, TILE_N, BLOCK_K, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
    mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

    if (block_m + TILE_M <= M_eff && block_n + TILE_N <= N) {
        const uint k0_safe_blk = (simd_id < num_k64) ? simd_id : 0u;
        auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
        auto sA0 = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(k0_safe_blk * 64u), block_m);
        auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(k0_safe_blk * 64u), block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
        if (simd_id < num_k64) {
            op_mul.run(sA0, sB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k64; g += NUM_SGS) {
                const int k0 = static_cast<int>(g * 64u);
                auto sA = tA.template slice<BLOCK_K, TILE_M>(k0, block_m);
                auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
                op_mac.run(sA, sB, cT);
            }
            auto tPart = tensor<threadgroup int32_t, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
                sg_dst, extents<int32_t, TILE_N, TILE_M>());
            cT.store(tPart);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
        }
    } else {
        const uint k0_safe_blk = (simd_id < num_k64) ? simd_id : 0u;
        const size_t k0_init = (size_t)k0_safe_blk * (size_t)BLOCK_K;
        auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
        auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
        auto mA0 = tA0.slice(0, block_m);
        auto mB0 = tB0.slice(0, block_n);
        auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
        if (simd_id < num_k64) {
            op_mul.run(mA0, mB0, cT);
            for (uint g = simd_id + NUM_SGS; g < num_k64; g += NUM_SGS) {
                const size_t k0 = (size_t)g * (size_t)BLOCK_K;
                auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(x_i8 + k0), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
                auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_i8 + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
                auto mA = tAg.slice(0, block_m);
                auto mB = tBg.slice(0, block_n);
                op_mac.run(mA, mB, cT);
            }
            #pragma clang loop unroll(full)
            for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint16_t cap = cT.get_capacity();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    const uint r = static_cast<uint>(idx[1]);
                    const uint c = static_cast<uint>(idx[0]);
                    if (r < 16u && c < 32u) sg_dst[r * 32u + c] = cT[i];
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = simd_lane;
    const uint gn = static_cast<uint>(block_n) + col;
    const bool valid_col = (gn < params.n);
    const float ws = valid_col ? w_scales[gn] : 0.0f;
    const float inv_temp_log2e = params.inv_temp * M_LOG2E_F;

    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint r = simd_id + pass * 8u;
        const uint gm = static_cast<uint>(block_m) + r;
        if (gm < params.m) {
            const uint off = r * 32u + col;
            const int32_t tot = ((tg_partials[0u * TILE_ELEMS + off] + tg_partials[1u * TILE_ELEMS + off]) +
                                 (tg_partials[2u * TILE_ELEMS + off] + tg_partials[3u * TILE_ELEMS + off])) +
                                ((tg_partials[4u * TILE_ELEMS + off] + tg_partials[5u * TILE_ELEMS + off]) +
                                 (tg_partials[6u * TILE_ELEMS + off] + tg_partials[7u * TILE_ELEMS + off]));
            const float raw = float(tot) * (x_scales[gm] * ws);
            const float val = valid_col ? muse_nax_logit_post(raw, params.output_mult, params.softcap) : -INFINITY;
            if (valid_col) {
                logits_out[(ulong)gm * (ulong)params.n + (ulong)gn] = val;
            }
            const bool any_nf = simd_any(valid_col && !isfinite(val));
            const float tmax = simd_max(val);
            const float tse = simd_sum(valid_col ? exp2((val - tmax) * inv_temp_log2e) : 0.0f);
            if (simd_lane == 0u) {
                const ulong tidx = (ulong)gm * (ulong)params.num_tiles_n + (ulong)tile_x;
                tile_max[tidx] = any_nf ? NAN : tmax;
                tile_sum_exp[tidx] = any_nf ? 0.0f : tse;
            }
        }
    }
}

static inline void muse_store4_checked(device float* p, uint base_c, uint n_lim, float4 vv) {
    if (base_c + 0u < n_lim) p[0] = vv.x;
    if (base_c + 1u < n_lim) p[1] = vv.y;
    if (base_c + 2u < n_lim) p[2] = vv.z;
    if (base_c + 3u < n_lim) p[3] = vv.w;
}

static inline float4 muse_mask_max_nf4(float4 vv, uint base_c, uint n_lim, bool interior_n, thread uint& nf) {
    if (interior_n) {
        if (!isfinite(vv.x) || !isfinite(vv.y) || !isfinite(vv.z) || !isfinite(vv.w)) nf = 1u;
        return vv;
    }
    float4 out = float4(-INFINITY);
    if (base_c + 0u < n_lim) { if (!isfinite(vv.x)) nf = 1u; out.x = vv.x; }
    if (base_c + 1u < n_lim) { if (!isfinite(vv.y)) nf = 1u; out.y = vv.y; }
    if (base_c + 2u < n_lim) { if (!isfinite(vv.z)) nf = 1u; out.z = vv.z; }
    if (base_c + 3u < n_lim) { if (!isfinite(vv.w)) nf = 1u; out.w = vv.w; }
    return out;
}

static inline float muse_sum_exp4(float4 mv, float tmax, float inv_temp_log2e) {
    const float4 e = select(float4(0.0f), exp2((mv - tmax) * inv_temp_log2e), mv > float4(-INFINITY));
    return (e.x + e.y) + (e.z + e.w);
}

static inline void muse_process_topk_stats_row_canonical(
    float4 r0, float4 r1, float4 r2, float4 r3,
    uint gm, uint gn_base, bool interior_n, bool aligned4,
    constant MuseLmHeadTopKStatsParams& params,
    float inv_temp_log2e, uint tile_x, uint simd_lane,
    device float* logits_out, device float* tile_max, device float* tile_sum_exp
) {
    const float4 v0 = muse_nax_logit_post4(r0, params.output_mult, params.softcap);
    const float4 v1 = muse_nax_logit_post4(r1, params.output_mult, params.softcap);
    const float4 v2 = muse_nax_logit_post4(r2, params.output_mult, params.softcap);
    const float4 v3 = muse_nax_logit_post4(r3, params.output_mult, params.softcap);

    const bool row_valid = (gm < params.m);
    if (row_valid) {
        device float* dst = logits_out + (ulong)gm * (ulong)params.n + (ulong)gn_base;
        if (interior_n && aligned4) {
            *reinterpret_cast<device float4*>(dst + 0u) = v0;
            *reinterpret_cast<device float4*>(dst + 16u) = v1;
            *reinterpret_cast<device float4*>(dst + 32u) = v2;
            *reinterpret_cast<device float4*>(dst + 48u) = v3;
        } else {
            muse_store4_checked(dst + 0u, gn_base + 0u, params.n, v0);
            muse_store4_checked(dst + 16u, gn_base + 16u, params.n, v1);
            muse_store4_checked(dst + 32u, gn_base + 32u, params.n, v2);
            muse_store4_checked(dst + 48u, gn_base + 48u, params.n, v3);
        }
    }

    uint nf = 0u;
    const float4 m0 = muse_mask_max_nf4(v0, gn_base + 0u, params.n, interior_n, nf);
    const float4 m1 = muse_mask_max_nf4(v1, gn_base + 16u, params.n, interior_n, nf);
    const float4 m2 = muse_mask_max_nf4(v2, gn_base + 32u, params.n, interior_n, nf);
    const float4 m3 = muse_mask_max_nf4(v3, gn_base + 48u, params.n, interior_n, nf);

    nf |= simd_shuffle_xor(nf, 1u);
    nf |= simd_shuffle_xor(nf, 8u);

    const float4 mx = max(max(m0, m1), max(m2, m3));
    float tmax = max(max(mx.x, mx.y), max(mx.z, mx.w));
    tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
    tmax = max(tmax, simd_shuffle_xor(tmax, 8u));

    float lse = (muse_sum_exp4(m0, tmax, inv_temp_log2e) + muse_sum_exp4(m1, tmax, inv_temp_log2e)) +
                (muse_sum_exp4(m2, tmax, inv_temp_log2e) + muse_sum_exp4(m3, tmax, inv_temp_log2e));
    lse += simd_shuffle_xor(lse, 1u);
    lse += simd_shuffle_xor(lse, 8u);

    if ((simd_lane & 9u) == 0u && row_valid) {
        const ulong tidx = (ulong)gm * (ulong)params.num_tiles_n + (ulong)tile_x;
        tile_max[tidx] = (nf != 0u) ? NAN : tmax;
        tile_sum_exp[tidx] = (nf != 0u) ? 0.0f : lse;
    }
}

template <typename CoopT>
static inline void muse_lm_head_topk_stats_32x64_epilogue(
    thread const CoopT& cT,
    bool interior_n,
    device const float* x_scales,
    device const float* w_scales,
    device float* logits_out,
    device float* tile_max,
    device float* tile_sum_exp,
    constant MuseLmHeadTopKStatsParams& params,
    threadgroup float* sg_row_fb,
    uint tile_x,
    int sg_m0,
    int block_n,
    float xs_lane,
    float ws_lo,
    float ws_hi,
    uint lane_gn0,
    uint lane_gn1,
    uint simd_lane
) {
    const float inv_temp_log2e = params.inv_temp * M_LOG2E_F;
    const bool aligned4 = ((params.n & 3u) == 0u);
    if (muse_nax_is_canonical_ct_layout<2, 4>(cT, simd_lane)) {
        const ushort r0 = static_cast<ushort>(((simd_lane >> 1) & 3u) | ((simd_lane >> 2) & 4u));
        const ushort c0 = static_cast<ushort>(((simd_lane & 1u) << 2) | (simd_lane & 8u));
        const float xs0 = simd_shuffle(xs_lane, r0);
        const float xs1 = simd_shuffle(xs_lane, r0 + 8u);
        const float xs2 = simd_shuffle(xs_lane, r0 + 16u);
        const float xs3 = simd_shuffle(xs_lane, r0 + 24u);
        float4 wv[4];
        #pragma clang loop unroll(full)
        for (uint16_t nc = 0u; nc < 4u; ++nc) {
            const float ws_src = (nc < 2u) ? ws_lo : ws_hi;
            const ushort cb = c0 + static_cast<ushort>((nc & 1u) * 16u);
            wv[nc] = float4(
                simd_shuffle(ws_src, cb + 0u), simd_shuffle(ws_src, cb + 1u),
                simd_shuffle(ws_src, cb + 2u), simd_shuffle(ws_src, cb + 3u));
        }
        const uint gn_base = static_cast<uint>(block_n) + static_cast<uint>(c0);
        muse_process_topk_stats_row_canonical(
            float4(float(cT[0]), float(cT[1]), float(cT[2]), float(cT[3])) * (xs0 * wv[0]),
            float4(float(cT[8]), float(cT[9]), float(cT[10]), float(cT[11])) * (xs0 * wv[1]),
            float4(float(cT[16]), float(cT[17]), float(cT[18]), float(cT[19])) * (xs0 * wv[2]),
            float4(float(cT[24]), float(cT[25]), float(cT[26]), float(cT[27])) * (xs0 * wv[3]),
            static_cast<uint>(sg_m0) + static_cast<uint>(r0), gn_base, interior_n, aligned4,
            params, inv_temp_log2e, tile_x, simd_lane, logits_out, tile_max, tile_sum_exp);
        muse_process_topk_stats_row_canonical(
            float4(float(cT[4]), float(cT[5]), float(cT[6]), float(cT[7])) * (xs1 * wv[0]),
            float4(float(cT[12]), float(cT[13]), float(cT[14]), float(cT[15])) * (xs1 * wv[1]),
            float4(float(cT[20]), float(cT[21]), float(cT[22]), float(cT[23])) * (xs1 * wv[2]),
            float4(float(cT[28]), float(cT[29]), float(cT[30]), float(cT[31])) * (xs1 * wv[3]),
            static_cast<uint>(sg_m0) + static_cast<uint>(r0) + 8u, gn_base, interior_n, aligned4,
            params, inv_temp_log2e, tile_x, simd_lane, logits_out, tile_max, tile_sum_exp);
        muse_process_topk_stats_row_canonical(
            float4(float(cT[32]), float(cT[33]), float(cT[34]), float(cT[35])) * (xs2 * wv[0]),
            float4(float(cT[40]), float(cT[41]), float(cT[42]), float(cT[43])) * (xs2 * wv[1]),
            float4(float(cT[48]), float(cT[49]), float(cT[50]), float(cT[51])) * (xs2 * wv[2]),
            float4(float(cT[56]), float(cT[57]), float(cT[58]), float(cT[59])) * (xs2 * wv[3]),
            static_cast<uint>(sg_m0) + static_cast<uint>(r0) + 16u, gn_base, interior_n, aligned4,
            params, inv_temp_log2e, tile_x, simd_lane, logits_out, tile_max, tile_sum_exp);
        muse_process_topk_stats_row_canonical(
            float4(float(cT[36]), float(cT[37]), float(cT[38]), float(cT[39])) * (xs3 * wv[0]),
            float4(float(cT[44]), float(cT[45]), float(cT[46]), float(cT[47])) * (xs3 * wv[1]),
            float4(float(cT[52]), float(cT[53]), float(cT[54]), float(cT[55])) * (xs3 * wv[2]),
            float4(float(cT[60]), float(cT[61]), float(cT[62]), float(cT[63])) * (xs3 * wv[3]),
            static_cast<uint>(sg_m0) + static_cast<uint>(r0) + 24u, gn_base, interior_n, aligned4,
            params, inv_temp_log2e, tile_x, simd_lane, logits_out, tile_max, tile_sum_exp);
        return;
    }
    const uint rows_valid = min(32u, params.m - static_cast<uint>(sg_m0));
    const uint16_t cap = cT.get_capacity();
    for (uint r = 0u; r < rows_valid; ++r) {
        sg_row_fb[simd_lane] = -INFINITY;
        sg_row_fb[simd_lane + 32u] = -INFINITY;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint gm = static_cast<uint>(sg_m0) + r;
        const float xs = x_scales[gm];
        for (uint16_t i = 0u; i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                if (static_cast<uint>(idx[1]) == r) {
                    const uint c = static_cast<uint>(idx[0]);
                    const uint gn = static_cast<uint>(block_n) + c;
                    if (c < 64u && gn < params.n) {
                        const float val = muse_nax_logit_post(float(cT[i]) * (xs * w_scales[gn]), params.output_mult, params.softcap);
                        logits_out[(ulong)gm * (ulong)params.n + (ulong)gn] = val;
                        sg_row_fb[c] = val;
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const bool vc0 = (lane_gn0 < params.n);
        const bool vc1 = (lane_gn1 < params.n);
        const float v0 = vc0 ? sg_row_fb[simd_lane] : -INFINITY;
        const float v1 = vc1 ? sg_row_fb[simd_lane + 32u] : -INFINITY;
        const bool any_nf = simd_any((vc0 && !isfinite(v0)) || (vc1 && !isfinite(v1)));
        const float tmax = simd_max(max(v0, v1));
        const float tse = simd_sum(
            (vc0 ? exp2((v0 - tmax) * inv_temp_log2e) : 0.0f) +
            (vc1 ? exp2((v1 - tmax) * inv_temp_log2e) : 0.0f));
        if (simd_lane == 0u) {
            const ulong tidx = (ulong)gm * (ulong)params.num_tiles_n + (ulong)tile_x;
            tile_max[tidx] = any_nf ? NAN : tmax;
            tile_sum_exp[tidx] = any_nf ? 0.0f : tse;
        }
    }
}

static inline void muse_lm_head_topk_stats_w8a8_32x64_sg_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* w_i8,
    device const float* w_scales,
    device float* logits_out,
    device float* tile_max,
    device float* tile_sum_exp,
    constant MuseLmHeadTopKStatsParams& params,
    threadgroup float* sg_row_fb,
    uint tile_x,
    int sg_m0,
    int block_n,
    int M_eff,
    uint simd_lane
) {
    constexpr int SG_M = 32;
    constexpr int TILE_N = 64;

    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (sg_m0 >= M || block_n >= N) return;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, TILE_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    const uint lane_gm = static_cast<uint>(sg_m0) + simd_lane;
    const uint lane_gn0 = static_cast<uint>(block_n) + simd_lane;
    const uint lane_gn1 = lane_gn0 + 32u;
    const float xs_lane = (lane_gm < params.m) ? x_scales[lane_gm] : 0.0f;
    const float ws_lo = (lane_gn0 < params.n) ? w_scales[lane_gn0] : 0.0f;
    const float ws_hi = (lane_gn1 < params.n) ? w_scales[lane_gn1] : 0.0f;

    if (sg_m0 + SG_M <= M_eff && block_n + TILE_N <= N) {
        auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
        auto sA = tA.template slice<dynamic_extent, SG_M>(0, sg_m0);
        auto sB = tB.template slice<dynamic_extent, TILE_N>(0, block_n);
        auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
        op_full.run(sA, sB, cT);
        muse_lm_head_topk_stats_32x64_epilogue(
            cT, true, x_scales, w_scales, logits_out, tile_max, tile_sum_exp, params, sg_row_fb,
            tile_x, sg_m0, block_n, xs_lane, ws_lo, ws_hi, lane_gn0, lane_gn1, simd_lane);
        return;
    }

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
    auto mA = tA.slice(0, sg_m0);
    auto mB = tB.slice(0, block_n);
    auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op_full.run(mA, mB, cT);
    muse_lm_head_topk_stats_32x64_epilogue(
        cT, false, x_scales, w_scales, logits_out, tile_max, tile_sum_exp, params, sg_row_fb,
        tile_x, sg_m0, block_n, xs_lane, ws_lo, ws_hi, lane_gn0, lane_gn1, simd_lane);
}

kernel void muse_lm_head_topk_stats_w8a8_32x64_sg1_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device float* logits_out [[buffer(4)]],
    device float* tile_max [[buffer(5)]],
    device float* tile_sum_exp [[buffer(6)]],
    constant MuseLmHeadTopKStatsParams& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    const bool x_padded_flag = (params.flags & 2u) != 0u;
    const int M = static_cast<int>(params.m);
    const int M_eff = x_padded_flag ? ((M + 31) & ~31) : M;
    threadgroup float sg_row_fb[64];
    muse_lm_head_topk_stats_w8a8_32x64_sg_impl(
        x_i8, x_scales, w_i8, w_scales, logits_out, tile_max, tile_sum_exp, params, sg_row_fb,
        tg_id.x, static_cast<int>(tg_id.y) * 32, static_cast<int>(tg_id.x) * 64, M_eff, simd_lane);
}

kernel void muse_lm_head_topk_stats_w8a8_64x64_sg2_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device float* logits_out [[buffer(4)]],
    device float* tile_max [[buffer(5)]],
    device float* tile_sum_exp [[buffer(6)]],
    constant MuseLmHeadTopKStatsParams& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const bool x_padded_flag = (params.flags & 2u) != 0u;
    const int M = static_cast<int>(params.m);
    const int M_eff = x_padded_flag ? ((M + 63) & ~63) : M;
    threadgroup float tg_row_fb[2][64];
    muse_lm_head_topk_stats_w8a8_32x64_sg_impl(
        x_i8, x_scales, w_i8, w_scales, logits_out, tile_max, tile_sum_exp, params, tg_row_fb[simd_id],
        tg_id.x, static_cast<int>(tg_id.y) * 64 + static_cast<int>(simd_id) * 32, static_cast<int>(tg_id.x) * 64, M_eff, simd_lane);
}
#endif

struct MuseSiluFwhtParams {
    uint seq_len;
    uint dim;
    uint num_blocks;
    uint seed;
};

// ============================================================================
// 3c. Vectorized Single-Pass Fused Split-K Reduce + Sigmoid Gate + FWHT-256
//     - F32 variant: Grid = (num_blocks, seq_len, 1), TG = (32, 1, 1) -> spreads 16 TGs across GPU at M=1!
//     - I8-PC variant: Grid = (seq_len, 1, 1), TG = (num_blocks * 32, 1, 1) -> single-pass row amax!
//     - Single-pass SiLU*Up + FWHT-256 + I8-PC quantize (eliminates 2-pass DRAM round-trip for M<=64!)
// ============================================================================

// Single-pass register-resident SiLU(gate) * up + signed FWHT-256 + per-row I8-PC quantize!
// Grid = (seq_len, 1, 1), TG = (num_sgs * 32, 1, 1) where num_sgs = ceil(num_blocks / 3) <= 32
// (e.g. Muse FF=19968 -> 78 blocks -> 26 SGs x 3 blocks/SG = 832 threads, ZERO x_rot DRAM round-trip!).
kernel void muse_silu_mul_fwht_i8_pc(
    device const float* gate_buf [[buffer(0)]],
    device const float* up_buf [[buffer(1)]],
    device char* out_i8 [[buffer(2)]],
    device float* out_scales [[buffer(3)]],
    constant MuseSiluFwhtParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.seq_len) return;
    const ulong row_base = ulong(row) * ulong(p.dim);

    float v[3][8];
    float local_amax = 0.0f;
    uint cnt = 0u;
    for (uint b = sg_id; b < p.num_blocks && cnt < 3u; b += num_sgs, ++cnt) {
        const uint c0 = b * 256u + lane * 8u;
        const ulong off = row_base + ulong(c0);
        const float4 g0 = *reinterpret_cast<device const float4*>(gate_buf + off);
        const float4 g1 = *reinterpret_cast<device const float4*>(gate_buf + off + 4ul);
        const float4 u0 = *reinterpret_cast<device const float4*>(up_buf + off);
        const float4 u1 = *reinterpret_cast<device const float4*>(up_buf + off + 4ul);
        const float4 s0 = (g0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F))) * u0;
        const float4 s1 = (g1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F))) * u1;

        v[cnt][0] = s0.x * hadamard_sign_f32(c0 + 0u, p.seed);
        v[cnt][1] = s0.y * hadamard_sign_f32(c0 + 1u, p.seed);
        v[cnt][2] = s0.z * hadamard_sign_f32(c0 + 2u, p.seed);
        v[cnt][3] = s0.w * hadamard_sign_f32(c0 + 3u, p.seed);
        v[cnt][4] = s1.x * hadamard_sign_f32(c0 + 4u, p.seed);
        v[cnt][5] = s1.y * hadamard_sign_f32(c0 + 5u, p.seed);
        v[cnt][6] = s1.z * hadamard_sign_f32(c0 + 6u, p.seed);
        v[cnt][7] = s1.w * hadamard_sign_f32(c0 + 7u, p.seed);
        fwht256_simd32(v[cnt], lane);

        const float m0 = max(max(fabs(v[cnt][0]), fabs(v[cnt][1])), max(fabs(v[cnt][2]), fabs(v[cnt][3])));
        const float m1 = max(max(fabs(v[cnt][4]), fabs(v[cnt][5])), max(fabs(v[cnt][6]), fabs(v[cnt][7])));
        local_amax = max(local_amax, max(m0, m1));
    }

    const float sg_amax = simd_max(local_amax);
    threadgroup float smem[32];
    if (lane == 0u) smem[sg_id] = sg_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float a = (lane < num_sgs) ? smem[lane] : 0.0f;
        const float row_amax = simd_max(a);
        if (lane == 0u) {
            out_scales[row] = row_amax / 127.0f;
            smem[0] = refract_safe_inv_scale_i8(row_amax);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = smem[0];

    cnt = 0u;
    for (uint b = sg_id; b < p.num_blocks && cnt < 3u; b += num_sgs, ++cnt) {
        const uint c0 = b * 256u + lane * 8u;
        const ulong off = row_base + ulong(c0);
        const float4 vf0 = float4(v[cnt][0], v[cnt][1], v[cnt][2], v[cnt][3]);
        const float4 vf1 = float4(v[cnt][4], v[cnt][5], v[cnt][6], v[cnt][7]);
        *reinterpret_cast<device char4*>(out_i8 + off) =
            char4(clamp(rint(vf0 * inv_sc), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device char4*>(out_i8 + off + 4ul) =
            char4(clamp(rint(vf1 * inv_sc), float4(-127.0f), float4(127.0f)));
    }
}

// 1-input FP16 signed FWHT-256 + per-row I8-PC quantize (pairs with `muse_matmul_i8_w8a8_nax_pc_swiglu_64x128_f16out`).
// Reads 4x less DRAM than FP32 `gate+up` (`81.8 MB` vs `327.2 MB` @ M=2048) with zero SiLU ALU.
kernel void muse_fwht_i8_pc_f16(
    device const half* in_f16 [[buffer(0)]],
    device char* out_i8 [[buffer(1)]],
    device float* out_scales [[buffer(2)]],
    constant MuseSiluFwhtParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.seq_len) return;
    const ulong row_base = ulong(row) * ulong(p.dim);

    float v[3][8];
    float local_amax = 0.0f;
    uint cnt = 0u;
    for (uint b = sg_id; b < p.num_blocks && cnt < 3u; b += num_sgs, ++cnt) {
        const uint c0 = b * 256u + lane * 8u;
        const ulong off = row_base + ulong(c0);
        const float4 s0 = float4(*reinterpret_cast<device const half4*>(in_f16 + off));
        const float4 s1 = float4(*reinterpret_cast<device const half4*>(in_f16 + off + 4ul));

        v[cnt][0] = s0.x * hadamard_sign_f32(c0 + 0u, p.seed);
        v[cnt][1] = s0.y * hadamard_sign_f32(c0 + 1u, p.seed);
        v[cnt][2] = s0.z * hadamard_sign_f32(c0 + 2u, p.seed);
        v[cnt][3] = s0.w * hadamard_sign_f32(c0 + 3u, p.seed);
        v[cnt][4] = s1.x * hadamard_sign_f32(c0 + 4u, p.seed);
        v[cnt][5] = s1.y * hadamard_sign_f32(c0 + 5u, p.seed);
        v[cnt][6] = s1.z * hadamard_sign_f32(c0 + 6u, p.seed);
        v[cnt][7] = s1.w * hadamard_sign_f32(c0 + 7u, p.seed);
        fwht256_simd32(v[cnt], lane);

        const float m0 = max(max(fabs(v[cnt][0]), fabs(v[cnt][1])), max(fabs(v[cnt][2]), fabs(v[cnt][3])));
        const float m1 = max(max(fabs(v[cnt][4]), fabs(v[cnt][5])), max(fabs(v[cnt][6]), fabs(v[cnt][7])));
        local_amax = max(local_amax, max(m0, m1));
    }

    const float sg_amax = simd_max(local_amax);
    threadgroup float smem[32];
    if (lane == 0u) smem[sg_id] = sg_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float a = (lane < num_sgs) ? smem[lane] : 0.0f;
        const float row_amax = simd_max(a);
        if (lane == 0u) {
            out_scales[row] = row_amax / 127.0f;
            smem[0] = refract_safe_inv_scale_i8(row_amax);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = smem[0];

    cnt = 0u;
    for (uint b = sg_id; b < p.num_blocks && cnt < 3u; b += num_sgs, ++cnt) {
        const uint c0 = b * 256u + lane * 8u;
        const ulong off = row_base + ulong(c0);
        const float4 vf0 = float4(v[cnt][0], v[cnt][1], v[cnt][2], v[cnt][3]);
        const float4 vf1 = float4(v[cnt][4], v[cnt][5], v[cnt][6], v[cnt][7]);
        *reinterpret_cast<device char4*>(out_i8 + off) =
            char4(clamp(rint(vf0 * inv_sc), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device char4*>(out_i8 + off + 4ul) =
            char4(clamp(rint(vf1 * inv_sc), float4(-127.0f), float4(127.0f)));
    }
}

struct MuseReduceGateFwhtParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint num_splits;
    uint q_dim;
    uint num_blocks;
    uint seed;
    uint _pad0;
};

kernel void muse_sdpa_reduce_gate_fwht_f32(
    device const float* partial_out [[buffer(0)]],
    device const float* partial_m [[buffer(1)]],
    device const float* partial_l [[buffer(2)]],
    device const float* gate_buf [[buffer(3)]],
    device float* out_rot [[buffer(4)]],
    constant MuseReduceGateFwhtParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint blk_id = tg_pos.x;
    const uint qi = tg_pos.y;
    if (qi >= p.seq_len || blk_id >= p.num_blocks) return;
    const uint c0 = blk_id * 256u + lane * 8u;
    const uint hi = c0 / p.head_dim;
    const uint d0 = c0 - hi * p.head_dim;

    const ulong base_ml = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(p.num_splits);
    float m_max = -INFINITY;
    for (uint sp = 0; sp < p.num_splits; ++sp) {
        m_max = max(m_max, partial_m[base_ml + sp]);
    }

    float l_sum = 0.0f;
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    for (uint sp = 0; sp < p.num_splits; ++sp) {
        const float l_sp = partial_l[base_ml + sp];
        if (l_sp > 0.0f) {
            const float w = exp2((partial_m[base_ml + sp] - m_max) * M_LOG2E_F);
            l_sum += l_sp * w;
            const ulong po_off = (base_ml + sp) * ulong(p.head_dim) + ulong(d0);
            a0 = fma(w, *reinterpret_cast<device const float4*>(partial_out + po_off), a0);
            a1 = fma(w, *reinterpret_cast<device const float4*>(partial_out + po_off + 4u), a1);
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    const ulong row_base = ulong(qi) * ulong(p.q_dim);
    const float4 g0 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0));
    const float4 g1 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0) + 4ul);
    const float4 s0 = (a0 * inv_l) / (float4(1.0f) + exp2(-g0 * M_LOG2E_F));
    const float4 s1 = (a1 * inv_l) / (float4(1.0f) + exp2(-g1 * M_LOG2E_F));

    float v[8] = {
        s0.x * hadamard_sign_f32(c0 + 0u, p.seed),
        s0.y * hadamard_sign_f32(c0 + 1u, p.seed),
        s0.z * hadamard_sign_f32(c0 + 2u, p.seed),
        s0.w * hadamard_sign_f32(c0 + 3u, p.seed),
        s1.x * hadamard_sign_f32(c0 + 4u, p.seed),
        s1.y * hadamard_sign_f32(c0 + 5u, p.seed),
        s1.z * hadamard_sign_f32(c0 + 6u, p.seed),
        s1.w * hadamard_sign_f32(c0 + 7u, p.seed),
    };
    fwht256_simd32(v, lane);
    *reinterpret_cast<device float4*>(out_rot + row_base + ulong(c0)) = float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<device float4*>(out_rot + row_base + ulong(c0) + 4ul) = float4(v[4], v[5], v[6], v[7]);
}

kernel void muse_sdpa_reduce_gate_fwht_i8_pc(
    device const float* partial_out [[buffer(0)]],
    device const float* partial_m [[buffer(1)]],
    device const float* partial_l [[buffer(2)]],
    device const float* gate_buf [[buffer(3)]],
    device char* out_i8 [[buffer(4)]],
    device float* out_scales [[buffer(5)]],
    constant MuseReduceGateFwhtParams& p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint qi [[threadgroup_position_in_grid]]
) {
    if (qi >= p.seq_len || sg_id >= p.num_blocks) return;
    const uint c0 = sg_id * 256u + lane * 8u;
    const uint hi = c0 / p.head_dim;
    const uint d0 = c0 - hi * p.head_dim;

    const ulong base_ml = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(p.num_splits);
    float m_max = -INFINITY;
    for (uint sp = 0; sp < p.num_splits; ++sp) {
        m_max = max(m_max, partial_m[base_ml + sp]);
    }

    float l_sum = 0.0f;
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    for (uint sp = 0; sp < p.num_splits; ++sp) {
        const float l_sp = partial_l[base_ml + sp];
        if (l_sp > 0.0f) {
            const float w = exp2((partial_m[base_ml + sp] - m_max) * M_LOG2E_F);
            l_sum += l_sp * w;
            const ulong po_off = (base_ml + sp) * ulong(p.head_dim) + ulong(d0);
            a0 = fma(w, *reinterpret_cast<device const float4*>(partial_out + po_off), a0);
            a1 = fma(w, *reinterpret_cast<device const float4*>(partial_out + po_off + 4u), a1);
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    const ulong row_base = ulong(qi) * ulong(p.q_dim);
    const float4 g0 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0));
    const float4 g1 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0) + 4ul);
    const float4 s0 = (a0 * inv_l) / (float4(1.0f) + exp2(-g0 * M_LOG2E_F));
    const float4 s1 = (a1 * inv_l) / (float4(1.0f) + exp2(-g1 * M_LOG2E_F));

    float v[8] = {
        s0.x * hadamard_sign_f32(c0 + 0u, p.seed),
        s0.y * hadamard_sign_f32(c0 + 1u, p.seed),
        s0.z * hadamard_sign_f32(c0 + 2u, p.seed),
        s0.w * hadamard_sign_f32(c0 + 3u, p.seed),
        s1.x * hadamard_sign_f32(c0 + 4u, p.seed),
        s1.y * hadamard_sign_f32(c0 + 5u, p.seed),
        s1.z * hadamard_sign_f32(c0 + 6u, p.seed),
        s1.w * hadamard_sign_f32(c0 + 7u, p.seed),
    };
    fwht256_simd32(v, lane);

    const float4 vf0 = float4(v[0], v[1], v[2], v[3]);
    const float4 vf1 = float4(v[4], v[5], v[6], v[7]);
    const float local_amax = max(
        max(max(fabs(vf0.x), fabs(vf0.y)), max(fabs(vf0.z), fabs(vf0.w))),
        max(max(fabs(vf1.x), fabs(vf1.y)), max(fabs(vf1.z), fabs(vf1.w))));
    const float sg_amax = simd_max(local_amax);

    threadgroup float smem[32];
    if (lane == 0u) smem[sg_id] = sg_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float a = (lane < p.num_blocks) ? smem[lane] : 0.0f;
        const float row_amax = simd_max(a);
        if (lane == 0u) {
            out_scales[qi] = row_amax / 127.0f;
            smem[0] = refract_safe_inv_scale_i8(row_amax);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = smem[0];

    *reinterpret_cast<device char4*>(out_i8 + row_base + ulong(c0)) =
        char4(clamp(rint(vf0 * inv_sc), float4(-127.0f), float4(127.0f)));
    *reinterpret_cast<device char4*>(out_i8 + row_base + ulong(c0) + 4ul) =
        char4(clamp(rint(vf1 * inv_sc), float4(-127.0f), float4(127.0f)));
}

// Parallel 2-stage L2-resident Split-K SDPA Reduce + Sigmoid Gate + FWHT-256 + I8-PC:
// Stage 1: Grid = (num_blocks, seq_len, 1), TG = (32, 1, 1) -> 256 TGs @ M=16 (100% GPU util across 40 cores!)
kernel void muse_sdpa_reduce_gate_fwht_stage1_f32(
    device const float* partial_out [[buffer(0)]],
    device const float* partial_m [[buffer(1)]],
    device const float* partial_l [[buffer(2)]],
    device const float* gate_buf [[buffer(3)]],
    device float* out_rot [[buffer(4)]],
    device float* part_amax [[buffer(5)]],
    constant MuseReduceGateFwhtParams& p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint blk_id = tg_pos.x;
    const uint qi = tg_pos.y;
    if (qi >= p.seq_len || blk_id >= p.num_blocks) return;
    const uint c0 = blk_id * 256u + lane * 8u;
    const uint hi = c0 / p.head_dim;
    const uint d0 = c0 - hi * p.head_dim;

    const ulong base_ml = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(p.num_splits);
    float m_max = -INFINITY;
    for (uint sp = 0; sp < p.num_splits; ++sp) {
        m_max = max(m_max, partial_m[base_ml + sp]);
    }

    float l_sum = 0.0f;
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    for (uint sp = 0; sp < p.num_splits; ++sp) {
        const float l_sp = partial_l[base_ml + sp];
        if (l_sp > 0.0f) {
            const float w = exp2((partial_m[base_ml + sp] - m_max) * M_LOG2E_F);
            l_sum += l_sp * w;
            const ulong po_off = (base_ml + sp) * ulong(p.head_dim) + ulong(d0);
            a0 = fma(w, *reinterpret_cast<device const float4*>(partial_out + po_off), a0);
            a1 = fma(w, *reinterpret_cast<device const float4*>(partial_out + po_off + 4u), a1);
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    const ulong row_base = ulong(qi) * ulong(p.q_dim);
    const float4 g0 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0));
    const float4 g1 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0) + 4ul);
    const float4 s0 = (a0 * inv_l) / (float4(1.0f) + exp2(-g0 * M_LOG2E_F));
    const float4 s1 = (a1 * inv_l) / (float4(1.0f) + exp2(-g1 * M_LOG2E_F));

    float v[8] = {
        s0.x * hadamard_sign_f32(c0 + 0u, p.seed),
        s0.y * hadamard_sign_f32(c0 + 1u, p.seed),
        s0.z * hadamard_sign_f32(c0 + 2u, p.seed),
        s0.w * hadamard_sign_f32(c0 + 3u, p.seed),
        s1.x * hadamard_sign_f32(c0 + 4u, p.seed),
        s1.y * hadamard_sign_f32(c0 + 5u, p.seed),
        s1.z * hadamard_sign_f32(c0 + 6u, p.seed),
        s1.w * hadamard_sign_f32(c0 + 7u, p.seed),
    };
    fwht256_simd32(v, lane);
    const float4 vf0 = float4(v[0], v[1], v[2], v[3]);
    const float4 vf1 = float4(v[4], v[5], v[6], v[7]);
    *reinterpret_cast<device float4*>(out_rot + row_base + ulong(c0)) = vf0;
    *reinterpret_cast<device float4*>(out_rot + row_base + ulong(c0) + 4ul) = vf1;

    const float local_amax = max(
        max(max(fabs(vf0.x), fabs(vf0.y)), max(fabs(vf0.z), fabs(vf0.w))),
        max(max(fabs(vf1.x), fabs(vf1.y)), max(fabs(vf1.z), fabs(vf1.w))));
    const float blk_amax = simd_max(local_amax);
    if (lane == 0u) {
        part_amax[ulong(qi) * ulong(p.num_blocks) + ulong(blk_id)] = blk_amax;
    }
}

// Stage 2: Grid = (num_blocks, seq_len, 1), TG = (32, 1, 1) -> zero-barrier L2-resident I8-PC quantize!
kernel void muse_quantize_rot_i8_pc_from_amax(
    device const float* in_rot [[buffer(0)]],
    device const float* part_amax [[buffer(1)]],
    device char* out_i8 [[buffer(2)]],
    device float* out_scales [[buffer(3)]],
    constant MuseReduceGateFwhtParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint blk_id = tg_pos.x;
    const uint qi = tg_pos.y;
    if (qi >= p.seq_len || blk_id >= p.num_blocks) return;

    const ulong amax_base = ulong(qi) * ulong(p.num_blocks);
    float a = 0.0f;
    for (uint b = lane; b < p.num_blocks; b += 32u) {
        a = max(a, part_amax[amax_base + ulong(b)]);
    }
    const float row_amax = simd_max(a);
    if (blk_id == 0u && lane == 0u) {
        out_scales[qi] = row_amax / 127.0f;
    }
    const float inv_sc = refract_safe_inv_scale_i8(row_amax);
    const ulong off = ulong(qi) * ulong(p.q_dim) + ulong(blk_id * 256u + lane * 8u);
    const float4 vf0 = *reinterpret_cast<device const float4*>(in_rot + off);
    const float4 vf1 = *reinterpret_cast<device const float4*>(in_rot + off + 4ul);
    *reinterpret_cast<device char4*>(out_i8 + off) =
        char4(clamp(rint(vf0 * inv_sc), float4(-127.0f), float4(127.0f)));
    *reinterpret_cast<device char4*>(out_i8 + off + 4ul) =
        char4(clamp(rint(vf1 * inv_sc), float4(-127.0f), float4(127.0f)));
}

static constant constexpr float MUSE_DUAL_FP16_LO_SCALE = 2048.0f;

static inline void muse_split_dualfp16_f4(float4 v, thread half4& out_hi, thread half4& out_lo) {
    const float4 vc = clamp(v, float4(-65504.0f), float4(65504.0f));
    const half4 hi = half4(vc);
    const float4 rem = vc - float4(hi);
    out_hi = hi;
    out_lo = half4(rem * MUSE_DUAL_FP16_LO_SCALE);
}

// 1-pass Split-K SDPA Reduce + Sigmoid Gate + FWHT-256 + Dual-FP16 pack (`M = 1..8`):
// Grid = (num_blocks, seq_len, 1), TG = (32, 1, 1) -> 16*M TGs, eliminates Stage 2 + 52 barriers!
kernel void muse_sdpa_reduce_gate_fwht_dualfp16(
    device const float* partial_out [[buffer(0)]],
    device const float* partial_m [[buffer(1)]],
    device const float* partial_l [[buffer(2)]],
    device const float* gate_buf [[buffer(3)]],
    device half* out_dual [[buffer(4)]],
    constant MuseReduceGateFwhtParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint blk_id = tg_pos.x;
    const uint qi = tg_pos.y;
    if (qi >= p.seq_len || blk_id >= p.num_blocks || p.seq_len > 8u) return;
    const uint c0 = blk_id * 256u + lane * 8u;
    const uint hi = c0 / p.head_dim;
    const uint d0 = c0 - hi * p.head_dim;

    const ulong base_ml = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(p.num_splits);
    float m_max = -INFINITY;
    for (uint sp = 0; sp < p.num_splits; ++sp) {
        m_max = max(m_max, partial_m[base_ml + sp]);
    }

    float l_sum = 0.0f;
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    for (uint sp = 0; sp < p.num_splits; ++sp) {
        const float l_sp = partial_l[base_ml + sp];
        if (l_sp > 0.0f) {
            const float w = exp2((partial_m[base_ml + sp] - m_max) * M_LOG2E_F);
            l_sum += l_sp * w;
            const ulong po_off = (base_ml + sp) * ulong(p.head_dim) + ulong(d0);
            a0 = fma(w, *reinterpret_cast<device const float4*>(partial_out + po_off), a0);
            a1 = fma(w, *reinterpret_cast<device const float4*>(partial_out + po_off + 4u), a1);
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    const ulong row_base = ulong(qi) * ulong(p.q_dim);
    const float4 g0 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0));
    const float4 g1 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0) + 4ul);
    const float4 s0 = (a0 * inv_l) / (float4(1.0f) + exp2(-g0 * M_LOG2E_F));
    const float4 s1 = (a1 * inv_l) / (float4(1.0f) + exp2(-g1 * M_LOG2E_F));

    float v[8] = {
        s0.x * hadamard_sign_f32(c0 + 0u, p.seed),
        s0.y * hadamard_sign_f32(c0 + 1u, p.seed),
        s0.z * hadamard_sign_f32(c0 + 2u, p.seed),
        s0.w * hadamard_sign_f32(c0 + 3u, p.seed),
        s1.x * hadamard_sign_f32(c0 + 4u, p.seed),
        s1.y * hadamard_sign_f32(c0 + 5u, p.seed),
        s1.z * hadamard_sign_f32(c0 + 6u, p.seed),
        s1.w * hadamard_sign_f32(c0 + 7u, p.seed),
    };
    fwht256_simd32(v, lane);

    half4 hi0, lo0, hi1, lo1;
    muse_split_dualfp16_f4(float4(v[0], v[1], v[2], v[3]), hi0, lo0);
    muse_split_dualfp16_f4(float4(v[4], v[5], v[6], v[7]), hi1, lo1);
    const ulong hi_off = row_base + ulong(c0);
    const ulong lo_off = ulong(p.seq_len + qi) * ulong(p.q_dim) + ulong(c0);
    *reinterpret_cast<device half4*>(out_dual + hi_off) = hi0;
    *reinterpret_cast<device half4*>(out_dual + hi_off + 4ul) = hi1;
    *reinterpret_cast<device half4*>(out_dual + lo_off) = lo0;
    *reinterpret_cast<device half4*>(out_dual + lo_off + 4ul) = lo1;
}

// ============================================================================
// 3c. Normalized FP16 Partial + Interleaved float2(m_log2, l) Reduce-Gate-FWHT Family,
//     High-Occupancy M=1 4-SG Parallel Reduce, Single-Dispatch Batched Reduce (B=2..8),
//     and Fast FP16 -> FWHT-256 -> I8-PC Quantizer (for Gated FP16 Prefill Epilogue!)
// ============================================================================

// Direct Split-K reduce from normalized `half` partial_out + `float2(m_log2, l)` partial_ml -> FP32 `attn_out`
kernel void muse_sdpa_reduce_f16(
    device const half* partial_out [[buffer(0)]],
    device const float2* partial_ml [[buffer(1)]],
    device float* attn_out [[buffer(2)]],
    constant MuseSdpaParams& p [[buffer(3)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint hi = tg_pos.x;
    const uint qi = tg_pos.y;
    if (hi >= p.n_heads || qi >= p.seq_len) return;

    const ulong base_ml = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(p.num_splits);
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        const float2 ml = partial_ml[base_ml + sp];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }

    const ulong dst_base = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * 128ul;
    float l_sum = 0.0f;
    float4 acc = float4(0.0f);
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        const float2 ml = partial_ml[base_ml + sp];
        if (ml.y > 0.0f) {
            const float wl = ml.y * exp2(ml.x - m_max);
            l_sum += wl;
            const half4 h = reinterpret_cast<device const half4*>(partial_out + (base_ml + sp) * 128ul)[lane];
            acc = fma(wl, float4(h), acc);
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    reinterpret_cast<device float4*>(attn_out + dst_base)[lane] = acc * inv_l;
}

// 1-SG/block Reduce + Sigmoid Gate + FWHT-256 -> FP32 `out_rot` from normalized FP16 partials
kernel void muse_sdpa_reduce_gate_fwht_f32_from_f16(
    device const half* partial_out [[buffer(0)]],
    device const float2* partial_ml [[buffer(1)]],
    device const float* gate_buf [[buffer(2)]],
    device float* out_rot [[buffer(3)]],
    constant MuseReduceGateFwhtParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint blk_id = tg_pos.x;
    const uint qi = tg_pos.y;
    if (qi >= p.seq_len || blk_id >= p.num_blocks) return;
    const uint c0 = blk_id * 256u + lane * 8u;
    const uint hi = c0 / p.head_dim;
    const uint d0 = c0 - hi * p.head_dim;

    const ulong base_ml = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(p.num_splits);
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        const float2 ml = partial_ml[base_ml + sp];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }

    float l_sum = 0.0f;
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        const float2 ml = partial_ml[base_ml + sp];
        if (ml.y > 0.0f) {
            const float wl = ml.y * exp2(ml.x - m_max);
            l_sum += wl;
            const ulong po_off = (base_ml + sp) * ulong(p.head_dim) + ulong(d0);
            const half4 h0 = *reinterpret_cast<device const half4*>(partial_out + po_off);
            const half4 h1 = *reinterpret_cast<device const half4*>(partial_out + po_off + 4ul);
            a0 = fma(wl, float4(h0), a0);
            a1 = fma(wl, float4(h1), a1);
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    const ulong row_base = ulong(qi) * ulong(p.q_dim);
    const float4 g0 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0));
    const float4 g1 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0) + 4ul);
    const float4 s0 = (a0 * inv_l) / (float4(1.0f) + exp2(-g0 * M_LOG2E_F));
    const float4 s1 = (a1 * inv_l) / (float4(1.0f) + exp2(-g1 * M_LOG2E_F));

    float v[8] = {
        s0.x * hadamard_sign_f32(c0 + 0u, p.seed),
        s0.y * hadamard_sign_f32(c0 + 1u, p.seed),
        s0.z * hadamard_sign_f32(c0 + 2u, p.seed),
        s0.w * hadamard_sign_f32(c0 + 3u, p.seed),
        s1.x * hadamard_sign_f32(c0 + 4u, p.seed),
        s1.y * hadamard_sign_f32(c0 + 5u, p.seed),
        s1.z * hadamard_sign_f32(c0 + 6u, p.seed),
        s1.w * hadamard_sign_f32(c0 + 7u, p.seed),
    };
    fwht256_simd32(v, lane);
    *reinterpret_cast<device float4*>(out_rot + row_base + ulong(c0)) = float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<device float4*>(out_rot + row_base + ulong(c0) + 4ul) = float4(v[4], v[5], v[6], v[7]);
}

// 1-SG/block Reduce + Sigmoid Gate + FWHT-256 -> Dual-FP16 `out_dual` (`M = 1..8`) from normalized FP16 partials
kernel void muse_sdpa_reduce_gate_fwht_dualfp16_from_f16(
    device const half* partial_out [[buffer(0)]],
    device const float2* partial_ml [[buffer(1)]],
    device const float* gate_buf [[buffer(2)]],
    device half* out_dual [[buffer(3)]],
    constant MuseReduceGateFwhtParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint blk_id = tg_pos.x;
    const uint qi = tg_pos.y;
    if (qi >= p.seq_len || blk_id >= p.num_blocks || p.seq_len > 8u) return;
    const uint c0 = blk_id * 256u + lane * 8u;
    const uint hi = c0 / p.head_dim;
    const uint d0 = c0 - hi * p.head_dim;

    const ulong base_ml = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(p.num_splits);
    float4 o0, o1;
    if (p.num_splits == 1u) {
        const ulong po_off = base_ml * ulong(p.head_dim) + ulong(d0);
        o0 = float4(*reinterpret_cast<device const half4*>(partial_out + po_off));
        o1 = float4(*reinterpret_cast<device const half4*>(partial_out + po_off + 4ul));
    } else {
        float m_max = -INFINITY;
        for (uint sp = 0u; sp < p.num_splits; ++sp) {
            const float2 ml = partial_ml[base_ml + sp];
            if (ml.y > 0.0f) m_max = max(m_max, ml.x);
        }
        float l_sum = 0.0f;
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        for (uint sp = 0u; sp < p.num_splits; ++sp) {
            const float2 ml = partial_ml[base_ml + sp];
            if (ml.y > 0.0f) {
                const float wl = ml.y * exp2(ml.x - m_max);
                l_sum += wl;
                const ulong po_off = (base_ml + sp) * ulong(p.head_dim) + ulong(d0);
                a0 = fma(wl, float4(*reinterpret_cast<device const half4*>(partial_out + po_off)), a0);
                a1 = fma(wl, float4(*reinterpret_cast<device const half4*>(partial_out + po_off + 4ul)), a1);
            }
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        o0 = a0 * inv_l;
        o1 = a1 * inv_l;
    }

    const ulong row_base = ulong(qi) * ulong(p.q_dim);
    const float4 g0 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0));
    const float4 g1 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0) + 4ul);
    const float4 s0 = o0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F));
    const float4 s1 = o1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F));

    float v[8] = {
        s0.x * hadamard_sign_f32(c0 + 0u, p.seed),
        s0.y * hadamard_sign_f32(c0 + 1u, p.seed),
        s0.z * hadamard_sign_f32(c0 + 2u, p.seed),
        s0.w * hadamard_sign_f32(c0 + 3u, p.seed),
        s1.x * hadamard_sign_f32(c0 + 4u, p.seed),
        s1.y * hadamard_sign_f32(c0 + 5u, p.seed),
        s1.z * hadamard_sign_f32(c0 + 6u, p.seed),
        s1.w * hadamard_sign_f32(c0 + 7u, p.seed),
    };
    fwht256_simd32(v, lane);

    half4 hi0, lo0, hi1, lo1;
    muse_split_dualfp16_f4(float4(v[0], v[1], v[2], v[3]), hi0, lo0);
    muse_split_dualfp16_f4(float4(v[4], v[5], v[6], v[7]), hi1, lo1);
    const ulong hi_off = row_base + ulong(c0);
    const ulong lo_off = ulong(p.seq_len + qi) * ulong(p.q_dim) + ulong(c0);
    *reinterpret_cast<device half4*>(out_dual + hi_off) = hi0;
    *reinterpret_cast<device half4*>(out_dual + hi_off + 4ul) = hi1;
    *reinterpret_cast<device half4*>(out_dual + lo_off) = lo0;
    *reinterpret_cast<device half4*>(out_dual + lo_off + 4ul) = lo1;
}

// High-Occupancy 4-SG/block Parallel Split-K Reduce + Gate + FWHT-256 for M=1 (`num_splits >= 16`)!
// Puts 64 SGs across all 40 M5 Max cores & cuts the 64-split reduction loop 4x (64 -> 16 iters).
// Grid = (num_blocks, seq_len, 1), TG = (128, 1, 1). Requires head_dim == 128 (2 heads/block).
kernel void muse_sdpa_reduce_gate_fwht_f32_par4_from_f16(
    device const half* partial_out [[buffer(0)]],
    device const float2* partial_ml [[buffer(1)]],
    device const float* gate_buf [[buffer(2)]],
    device float* out_rot [[buffer(3)]],
    constant MuseReduceGateFwhtParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint blk_id = tg_pos.x;
    const uint qi = tg_pos.y;
    if (qi >= p.seq_len || blk_id >= p.num_blocks) return;

    const uint c0 = blk_id * 256u + lane * 8u;
    const uint h_in_blk = lane >> 4; // 0 for lanes 0..15, 1 for lanes 16..31
    const uint hi = blk_id * 2u + h_in_blk;
    const uint d0 = (lane & 15u) * 8u;
    const ulong base_ml = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(p.num_splits);

    float m_sg = -INFINITY;
    for (uint sp = sg_id; sp < p.num_splits; sp += 4u) {
        const float2 ml = partial_ml[base_ml + sp];
        if (ml.y > 0.0f) m_sg = max(m_sg, ml.x);
    }
    float l_sg = 0.0f;
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    for (uint sp = sg_id; sp < p.num_splits; sp += 4u) {
        const float2 ml = partial_ml[base_ml + sp];
        if (ml.y > 0.0f) {
            const float wl = ml.y * exp2(ml.x - m_sg);
            l_sg += wl;
            const ulong po_off = (base_ml + sp) * 128ul + ulong(d0);
            const half4 h0 = *reinterpret_cast<device const half4*>(partial_out + po_off);
            const half4 h1 = *reinterpret_cast<device const half4*>(partial_out + po_off + 4ul);
            a0 = fma(wl, float4(h0), a0);
            a1 = fma(wl, float4(h1), a1);
        }
    }

    threadgroup float2 tg_ml[4][2];
    threadgroup float4 tg_a0[4][32];
    threadgroup float4 tg_a1[4][32];
    if ((lane & 15u) == 0u) {
        tg_ml[sg_id][h_in_blk] = (l_sg > 0.0f) ? float2(m_sg, l_sg) : float2(-INFINITY, 0.0f);
    }
    tg_a0[sg_id][lane] = a0;
    tg_a1[sg_id][lane] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id != 0u) return;

    float m_max = -INFINITY;
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        const float2 ml = tg_ml[s][h_in_blk];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }
    float l_sum = 0.0f;
    float4 fa0 = float4(0.0f);
    float4 fa1 = float4(0.0f);
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        const float2 ml = tg_ml[s][h_in_blk];
        if (ml.y > 0.0f) {
            const float w = exp2(ml.x - m_max);
            l_sum += ml.y * w;
            fa0 = fma(w, tg_a0[s][lane], fa0);
            fa1 = fma(w, tg_a1[s][lane], fa1);
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    const ulong row_base = ulong(qi) * ulong(p.q_dim);
    const float4 g0 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0));
    const float4 g1 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0) + 4ul);
    const float4 s0 = (fa0 * inv_l) / (float4(1.0f) + exp2(-g0 * M_LOG2E_F));
    const float4 s1 = (fa1 * inv_l) / (float4(1.0f) + exp2(-g1 * M_LOG2E_F));

    float v[8] = {
        s0.x * hadamard_sign_f32(c0 + 0u, p.seed),
        s0.y * hadamard_sign_f32(c0 + 1u, p.seed),
        s0.z * hadamard_sign_f32(c0 + 2u, p.seed),
        s0.w * hadamard_sign_f32(c0 + 3u, p.seed),
        s1.x * hadamard_sign_f32(c0 + 4u, p.seed),
        s1.y * hadamard_sign_f32(c0 + 5u, p.seed),
        s1.z * hadamard_sign_f32(c0 + 6u, p.seed),
        s1.w * hadamard_sign_f32(c0 + 7u, p.seed),
    };
    fwht256_simd32(v, lane);
    *reinterpret_cast<device float4*>(out_rot + row_base + ulong(c0)) = float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<device float4*>(out_rot + row_base + ulong(c0) + 4ul) = float4(v[4], v[5], v[6], v[7]);
}

// Single-pass Reduce + Sigmoid Gate + FWHT-256 + I8-PC from normalized FP16 partials
// Grid = (seq_len, 1, 1), TG = (num_blocks * 32, 1, 1)
kernel void muse_sdpa_reduce_gate_fwht_i8_pc_from_f16(
    device const half* partial_out [[buffer(0)]],
    device const float2* partial_ml [[buffer(1)]],
    device const float* gate_buf [[buffer(2)]],
    device char* out_i8 [[buffer(3)]],
    device float* out_scales [[buffer(4)]],
    constant MuseReduceGateFwhtParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint qi [[threadgroup_position_in_grid]]
) {
    if (qi >= p.seq_len || sg_id >= p.num_blocks) return;
    const uint c0 = sg_id * 256u + lane * 8u;
    const uint hi = c0 / p.head_dim;
    const uint d0 = c0 - hi * p.head_dim;

    const ulong base_ml = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(p.num_splits);
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        const float2 ml = partial_ml[base_ml + sp];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }

    float l_sum = 0.0f;
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        const float2 ml = partial_ml[base_ml + sp];
        if (ml.y > 0.0f) {
            const float wl = ml.y * exp2(ml.x - m_max);
            l_sum += wl;
            const ulong po_off = (base_ml + sp) * ulong(p.head_dim) + ulong(d0);
            const half4 h0 = *reinterpret_cast<device const half4*>(partial_out + po_off);
            const half4 h1 = *reinterpret_cast<device const half4*>(partial_out + po_off + 4ul);
            a0 = fma(wl, float4(h0), a0);
            a1 = fma(wl, float4(h1), a1);
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    const ulong row_base = ulong(qi) * ulong(p.q_dim);
    const float4 g0 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0));
    const float4 g1 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0) + 4ul);
    const float4 s0 = (a0 * inv_l) / (float4(1.0f) + exp2(-g0 * M_LOG2E_F));
    const float4 s1 = (a1 * inv_l) / (float4(1.0f) + exp2(-g1 * M_LOG2E_F));

    float v[8] = {
        s0.x * hadamard_sign_f32(c0 + 0u, p.seed),
        s0.y * hadamard_sign_f32(c0 + 1u, p.seed),
        s0.z * hadamard_sign_f32(c0 + 2u, p.seed),
        s0.w * hadamard_sign_f32(c0 + 3u, p.seed),
        s1.x * hadamard_sign_f32(c0 + 4u, p.seed),
        s1.y * hadamard_sign_f32(c0 + 5u, p.seed),
        s1.z * hadamard_sign_f32(c0 + 6u, p.seed),
        s1.w * hadamard_sign_f32(c0 + 7u, p.seed),
    };
    fwht256_simd32(v, lane);

    const float4 vf0 = float4(v[0], v[1], v[2], v[3]);
    const float4 vf1 = float4(v[4], v[5], v[6], v[7]);
    const float local_amax = max(
        max(max(fabs(vf0.x), fabs(vf0.y)), max(fabs(vf0.z), fabs(vf0.w))),
        max(max(fabs(vf1.x), fabs(vf1.y)), max(fabs(vf1.z), fabs(vf1.w))));
    const float sg_amax = simd_max(local_amax);

    threadgroup float smem[32];
    if (lane == 0u) smem[sg_id] = sg_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float a = (lane < p.num_blocks) ? smem[lane] : 0.0f;
        const float row_amax = simd_max(a);
        if (lane == 0u) {
            out_scales[qi] = row_amax / 127.0f;
            smem[0] = refract_safe_inv_scale_i8(row_amax);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = smem[0];

    *reinterpret_cast<device char4*>(out_i8 + row_base + ulong(c0)) =
        char4(clamp(rint(vf0 * inv_sc), float4(-127.0f), float4(127.0f)));
    *reinterpret_cast<device char4*>(out_i8 + row_base + ulong(c0) + 4ul) =
        char4(clamp(rint(vf1 * inv_sc), float4(-127.0f), float4(127.0f)));
}

// Parallel 2-stage Stage-1 from normalized FP16 partials (pairs with `muse_quantize_rot_i8_pc_from_amax`)
kernel void muse_sdpa_reduce_gate_fwht_stage1_f16(
    device const half* partial_out [[buffer(0)]],
    device const float2* partial_ml [[buffer(1)]],
    device const float* gate_buf [[buffer(2)]],
    device float* out_rot [[buffer(3)]],
    device float* part_amax [[buffer(4)]],
    constant MuseReduceGateFwhtParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint blk_id = tg_pos.x;
    const uint qi = tg_pos.y;
    if (qi >= p.seq_len || blk_id >= p.num_blocks) return;
    const uint c0 = blk_id * 256u + lane * 8u;
    const uint hi = c0 / p.head_dim;
    const uint d0 = c0 - hi * p.head_dim;

    const ulong base_ml = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(p.num_splits);
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        const float2 ml = partial_ml[base_ml + sp];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }

    float l_sum = 0.0f;
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        const float2 ml = partial_ml[base_ml + sp];
        if (ml.y > 0.0f) {
            const float wl = ml.y * exp2(ml.x - m_max);
            l_sum += wl;
            const ulong po_off = (base_ml + sp) * ulong(p.head_dim) + ulong(d0);
            const half4 h0 = *reinterpret_cast<device const half4*>(partial_out + po_off);
            const half4 h1 = *reinterpret_cast<device const half4*>(partial_out + po_off + 4ul);
            a0 = fma(wl, float4(h0), a0);
            a1 = fma(wl, float4(h1), a1);
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    const ulong row_base = ulong(qi) * ulong(p.q_dim);
    const float4 g0 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0));
    const float4 g1 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0) + 4ul);
    const float4 s0 = (a0 * inv_l) / (float4(1.0f) + exp2(-g0 * M_LOG2E_F));
    const float4 s1 = (a1 * inv_l) / (float4(1.0f) + exp2(-g1 * M_LOG2E_F));

    float v[8] = {
        s0.x * hadamard_sign_f32(c0 + 0u, p.seed),
        s0.y * hadamard_sign_f32(c0 + 1u, p.seed),
        s0.z * hadamard_sign_f32(c0 + 2u, p.seed),
        s0.w * hadamard_sign_f32(c0 + 3u, p.seed),
        s1.x * hadamard_sign_f32(c0 + 4u, p.seed),
        s1.y * hadamard_sign_f32(c0 + 5u, p.seed),
        s1.z * hadamard_sign_f32(c0 + 6u, p.seed),
        s1.w * hadamard_sign_f32(c0 + 7u, p.seed),
    };
    fwht256_simd32(v, lane);
    const float4 vf0 = float4(v[0], v[1], v[2], v[3]);
    const float4 vf1 = float4(v[4], v[5], v[6], v[7]);
    *reinterpret_cast<device float4*>(out_rot + row_base + ulong(c0)) = vf0;
    *reinterpret_cast<device float4*>(out_rot + row_base + ulong(c0) + 4ul) = vf1;

    const float local_amax = max(
        max(max(fabs(vf0.x), fabs(vf0.y)), max(fabs(vf0.z), fabs(vf0.w))),
        max(max(fabs(vf1.x), fabs(vf1.y)), max(fabs(vf1.z), fabs(vf1.w))));
    const float blk_amax = simd_max(local_amax);
    if (lane == 0u) {
        part_amax[ulong(qi) * ulong(p.num_blocks) + ulong(blk_id)] = blk_amax;
    }
}

// Single-dispatch Batched Reduce + Fast exp2 Sigmoid Gate + FWHT-256 + I8-PC across B=2..8 heterogeneous slots!
// Handles mixed `num_splits == 1` (zero split loop!) and `num_splits > 1` in ONE dispatch.
// Grid = (total_m, 1, 1), TG = (num_blocks * 32, 1, 1)
kernel void muse_sdpa_reduce_gate_fwht_i8_batch_f16(
    device const half* partial_out [[buffer(0)]],
    device const float2* partial_ml [[buffer(1)]],
    device const float* gate_buf [[buffer(2)]],
    device char* out_i8 [[buffer(3)]],
    device float* out_scales [[buffer(4)]],
    constant MuseReduceGateFwhtParams& p [[buffer(5)]],
    constant MuseBatchSlotDesc* slots [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint qi_global [[threadgroup_position_in_grid]]
) {
    if (qi_global >= p.seq_len || sg_id >= p.num_blocks) return;
    const uint batch_size = p._pad0;
    uint bi = 0u;
    for (uint b = 0u; b < batch_size; ++b) {
        if (qi_global >= slots[b].row_off && qi_global < slots[b].row_off + slots[b].q_len) {
            bi = b;
            break;
        }
    }
    const MuseBatchSlotDesc desc = slots[bi];
    const uint qi_local = qi_global - desc.row_off;
    const uint n_sp = max(1u, desc.num_splits);

    const uint c0 = sg_id * 256u + lane * 8u;
    const uint hi = c0 / p.head_dim;
    const uint d0 = c0 - hi * p.head_dim;
    const ulong base_ml = ulong(desc.po_row_off) * ulong(p.n_heads)
        + (ulong(qi_local) * ulong(p.n_heads) + ulong(hi)) * ulong(n_sp);

    float4 o0, o1;
    if (n_sp == 1u) {
        const ulong po_off = base_ml * ulong(p.head_dim) + ulong(d0);
        o0 = float4(*reinterpret_cast<device const half4*>(partial_out + po_off));
        o1 = float4(*reinterpret_cast<device const half4*>(partial_out + po_off + 4ul));
    } else {
        float m_max = -INFINITY;
        for (uint sp = 0u; sp < n_sp; ++sp) {
            const float2 ml = partial_ml[base_ml + sp];
            if (ml.y > 0.0f) m_max = max(m_max, ml.x);
        }
        float l_sum = 0.0f;
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        for (uint sp = 0u; sp < n_sp; ++sp) {
            const float2 ml = partial_ml[base_ml + sp];
            if (ml.y > 0.0f) {
                const float wl = ml.y * exp2(ml.x - m_max);
                l_sum += wl;
                const ulong po_off = (base_ml + sp) * ulong(p.head_dim) + ulong(d0);
                a0 = fma(wl, float4(*reinterpret_cast<device const half4*>(partial_out + po_off)), a0);
                a1 = fma(wl, float4(*reinterpret_cast<device const half4*>(partial_out + po_off + 4ul)), a1);
            }
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        o0 = a0 * inv_l;
        o1 = a1 * inv_l;
    }

    const ulong row_base = ulong(qi_global) * ulong(p.q_dim);
    const float4 g0 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0));
    const float4 g1 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0) + 4ul);
    const float4 s0 = o0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F));
    const float4 s1 = o1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F));

    float v[8] = {
        s0.x * hadamard_sign_f32(c0 + 0u, p.seed),
        s0.y * hadamard_sign_f32(c0 + 1u, p.seed),
        s0.z * hadamard_sign_f32(c0 + 2u, p.seed),
        s0.w * hadamard_sign_f32(c0 + 3u, p.seed),
        s1.x * hadamard_sign_f32(c0 + 4u, p.seed),
        s1.y * hadamard_sign_f32(c0 + 5u, p.seed),
        s1.z * hadamard_sign_f32(c0 + 6u, p.seed),
        s1.w * hadamard_sign_f32(c0 + 7u, p.seed),
    };
    fwht256_simd32(v, lane);

    const float4 vf0 = float4(v[0], v[1], v[2], v[3]);
    const float4 vf1 = float4(v[4], v[5], v[6], v[7]);
    const float local_amax = max(
        max(max(fabs(vf0.x), fabs(vf0.y)), max(fabs(vf0.z), fabs(vf0.w))),
        max(max(fabs(vf1.x), fabs(vf1.y)), max(fabs(vf1.z), fabs(vf1.w))));
    const float sg_amax = simd_max(local_amax);

    threadgroup float smem[32];
    if (lane == 0u) smem[sg_id] = sg_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float a = (lane < p.num_blocks) ? smem[lane] : 0.0f;
        const float row_amax = simd_max(a);
        if (lane == 0u) {
            out_scales[qi_global] = row_amax / 127.0f;
            smem[0] = refract_safe_inv_scale_i8(row_amax);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = smem[0];

    *reinterpret_cast<device char4*>(out_i8 + row_base + ulong(c0)) =
        char4(clamp(rint(vf0 * inv_sc), float4(-127.0f), float4(127.0f)));
    *reinterpret_cast<device char4*>(out_i8 + row_base + ulong(c0) + 4ul) =
        char4(clamp(rint(vf1 * inv_sc), float4(-127.0f), float4(127.0f)));
}

// Single-dispatch Batched Reduce + Fast exp2 Sigmoid Gate + FWHT-256 -> FP32 `out_rot` (for non-i8 / M=1 batch)
kernel void muse_sdpa_reduce_gate_fwht_f32_batch_f16(
    device const half* partial_out [[buffer(0)]],
    device const float2* partial_ml [[buffer(1)]],
    device const float* gate_buf [[buffer(2)]],
    device float* out_rot [[buffer(3)]],
    constant MuseReduceGateFwhtParams& p [[buffer(4)]],
    constant MuseBatchSlotDesc* slots [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint blk_id = tg_pos.x;
    const uint qi_global = tg_pos.y;
    if (qi_global >= p.seq_len || blk_id >= p.num_blocks) return;
    const uint batch_size = p._pad0;
    uint bi = 0u;
    for (uint b = 0u; b < batch_size; ++b) {
        if (qi_global >= slots[b].row_off && qi_global < slots[b].row_off + slots[b].q_len) {
            bi = b;
            break;
        }
    }
    const MuseBatchSlotDesc desc = slots[bi];
    const uint qi_local = qi_global - desc.row_off;
    const uint n_sp = max(1u, desc.num_splits);

    const uint c0 = blk_id * 256u + lane * 8u;
    const uint hi = c0 / p.head_dim;
    const uint d0 = c0 - hi * p.head_dim;
    const ulong base_ml = ulong(desc.po_row_off) * ulong(p.n_heads)
        + (ulong(qi_local) * ulong(p.n_heads) + ulong(hi)) * ulong(n_sp);

    float4 o0, o1;
    if (n_sp == 1u) {
        const ulong po_off = base_ml * ulong(p.head_dim) + ulong(d0);
        o0 = float4(*reinterpret_cast<device const half4*>(partial_out + po_off));
        o1 = float4(*reinterpret_cast<device const half4*>(partial_out + po_off + 4ul));
    } else {
        float m_max = -INFINITY;
        for (uint sp = 0u; sp < n_sp; ++sp) {
            const float2 ml = partial_ml[base_ml + sp];
            if (ml.y > 0.0f) m_max = max(m_max, ml.x);
        }
        float l_sum = 0.0f;
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        for (uint sp = 0u; sp < n_sp; ++sp) {
            const float2 ml = partial_ml[base_ml + sp];
            if (ml.y > 0.0f) {
                const float wl = ml.y * exp2(ml.x - m_max);
                l_sum += wl;
                const ulong po_off = (base_ml + sp) * ulong(p.head_dim) + ulong(d0);
                a0 = fma(wl, float4(*reinterpret_cast<device const half4*>(partial_out + po_off)), a0);
                a1 = fma(wl, float4(*reinterpret_cast<device const half4*>(partial_out + po_off + 4ul)), a1);
            }
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        o0 = a0 * inv_l;
        o1 = a1 * inv_l;
    }

    const ulong row_base = ulong(qi_global) * ulong(p.q_dim);
    const float4 g0 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0));
    const float4 g1 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0) + 4ul);
    const float4 s0 = o0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F));
    const float4 s1 = o1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F));

    float v[8] = {
        s0.x * hadamard_sign_f32(c0 + 0u, p.seed),
        s0.y * hadamard_sign_f32(c0 + 1u, p.seed),
        s0.z * hadamard_sign_f32(c0 + 2u, p.seed),
        s0.w * hadamard_sign_f32(c0 + 3u, p.seed),
        s1.x * hadamard_sign_f32(c0 + 4u, p.seed),
        s1.y * hadamard_sign_f32(c0 + 5u, p.seed),
        s1.z * hadamard_sign_f32(c0 + 6u, p.seed),
        s1.w * hadamard_sign_f32(c0 + 7u, p.seed),
    };
    fwht256_simd32(v, lane);
    *reinterpret_cast<device float4*>(out_rot + row_base + ulong(c0)) = float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<device float4*>(out_rot + row_base + ulong(c0) + 4ul) = float4(v[4], v[5], v[6], v[7]);
}

// Single-dispatch Batched Reduce + Fast exp2 Sigmoid Gate + FWHT-256 -> Dual-FP16 `out_dual` (`total_m <= 8`)
kernel void muse_sdpa_reduce_gate_fwht_dualfp16_batch_f16(
    device const half* partial_out [[buffer(0)]],
    device const float2* partial_ml [[buffer(1)]],
    device const float* gate_buf [[buffer(2)]],
    device half* out_dual [[buffer(3)]],
    constant MuseReduceGateFwhtParams& p [[buffer(4)]],
    constant MuseBatchSlotDesc* slots [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint blk_id = tg_pos.x;
    const uint qi_global = tg_pos.y;
    if (qi_global >= p.seq_len || blk_id >= p.num_blocks || p.seq_len > 8u) return;
    const uint batch_size = p._pad0;
    uint bi = 0u;
    for (uint b = 0u; b < batch_size; ++b) {
        if (qi_global >= slots[b].row_off && qi_global < slots[b].row_off + slots[b].q_len) {
            bi = b;
            break;
        }
    }
    const MuseBatchSlotDesc desc = slots[bi];
    const uint qi_local = qi_global - desc.row_off;
    const uint n_sp = max(1u, desc.num_splits);

    const uint c0 = blk_id * 256u + lane * 8u;
    const uint hi = c0 / p.head_dim;
    const uint d0 = c0 - hi * p.head_dim;
    const ulong base_ml = ulong(desc.po_row_off) * ulong(p.n_heads)
        + (ulong(qi_local) * ulong(p.n_heads) + ulong(hi)) * ulong(n_sp);

    float4 o0, o1;
    if (n_sp == 1u) {
        const ulong po_off = base_ml * ulong(p.head_dim) + ulong(d0);
        o0 = float4(*reinterpret_cast<device const half4*>(partial_out + po_off));
        o1 = float4(*reinterpret_cast<device const half4*>(partial_out + po_off + 4ul));
    } else {
        float m_max = -INFINITY;
        for (uint sp = 0u; sp < n_sp; ++sp) {
            const float2 ml = partial_ml[base_ml + sp];
            if (ml.y > 0.0f) m_max = max(m_max, ml.x);
        }
        float l_sum = 0.0f;
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        for (uint sp = 0u; sp < n_sp; ++sp) {
            const float2 ml = partial_ml[base_ml + sp];
            if (ml.y > 0.0f) {
                const float wl = ml.y * exp2(ml.x - m_max);
                l_sum += wl;
                const ulong po_off = (base_ml + sp) * ulong(p.head_dim) + ulong(d0);
                a0 = fma(wl, float4(*reinterpret_cast<device const half4*>(partial_out + po_off)), a0);
                a1 = fma(wl, float4(*reinterpret_cast<device const half4*>(partial_out + po_off + 4ul)), a1);
            }
        }
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        o0 = a0 * inv_l;
        o1 = a1 * inv_l;
    }

    const ulong row_base = ulong(qi_global) * ulong(p.q_dim);
    const float4 g0 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0));
    const float4 g1 = *reinterpret_cast<device const float4*>(gate_buf + row_base + ulong(c0) + 4ul);
    const float4 s0 = o0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F));
    const float4 s1 = o1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F));

    float v[8] = {
        s0.x * hadamard_sign_f32(c0 + 0u, p.seed),
        s0.y * hadamard_sign_f32(c0 + 1u, p.seed),
        s0.z * hadamard_sign_f32(c0 + 2u, p.seed),
        s0.w * hadamard_sign_f32(c0 + 3u, p.seed),
        s1.x * hadamard_sign_f32(c0 + 4u, p.seed),
        s1.y * hadamard_sign_f32(c0 + 5u, p.seed),
        s1.z * hadamard_sign_f32(c0 + 6u, p.seed),
        s1.w * hadamard_sign_f32(c0 + 7u, p.seed),
    };
    fwht256_simd32(v, lane);

    half4 hi0, lo0, hi1, lo1;
    muse_split_dualfp16_f4(float4(v[0], v[1], v[2], v[3]), hi0, lo0);
    muse_split_dualfp16_f4(float4(v[4], v[5], v[6], v[7]), hi1, lo1);
    const ulong hi_off = row_base + ulong(c0);
    const ulong lo_off = ulong(p.seq_len + qi_global) * ulong(p.q_dim) + ulong(c0);
    *reinterpret_cast<device half4*>(out_dual + hi_off) = hi0;
    *reinterpret_cast<device half4*>(out_dual + hi_off + 4ul) = hi1;
    *reinterpret_cast<device half4*>(out_dual + lo_off) = lo0;
    *reinterpret_cast<device half4*>(out_dual + lo_off + 4ul) = lo1;
}

// Fast 1-input FP16 -> Signed FWHT-256 -> I8-PC quantizer (pairs with gated FP16 prefill SDPA epilogue!).
// Cuts prefill DRAM reads 4x vs `sigmoid_gate_fwht_quantize_i8_pc_f32` (16.8 MB vs 67.1 MB/layer at M=2048).
// Grid = (seq_len, 1, 1), TG = (min(num_blocks, 8) * 32, 1, 1) -> 2 blocks/SG (8 SGs = 256t @ q_dim=4096).
kernel void muse_fwht_quantize_i8_pc_f16(
    device const half* in_f16 [[buffer(0)]],
    device char* out_i8 [[buffer(1)]],
    device float* out_scales [[buffer(2)]],
    constant MuseReduceGateFwhtParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]],
    uint qi [[threadgroup_position_in_grid]]
) {
    if (qi >= p.seq_len) return;
    const ulong row_base = ulong(qi) * ulong(p.q_dim);

    float v[4][8];
    float local_amax = 0.0f;
    uint nb = 0u;
    for (uint blk = sg_id; blk < p.num_blocks && nb < 4u; blk += num_sgs, ++nb) {
        const uint c0 = blk * 256u + lane * 8u;
        const float4 s0 = float4(*reinterpret_cast<device const half4*>(in_f16 + row_base + ulong(c0)));
        const float4 s1 = float4(*reinterpret_cast<device const half4*>(in_f16 + row_base + ulong(c0) + 4ul));
        v[nb][0] = s0.x * hadamard_sign_f32(c0 + 0u, p.seed);
        v[nb][1] = s0.y * hadamard_sign_f32(c0 + 1u, p.seed);
        v[nb][2] = s0.z * hadamard_sign_f32(c0 + 2u, p.seed);
        v[nb][3] = s0.w * hadamard_sign_f32(c0 + 3u, p.seed);
        v[nb][4] = s1.x * hadamard_sign_f32(c0 + 4u, p.seed);
        v[nb][5] = s1.y * hadamard_sign_f32(c0 + 5u, p.seed);
        v[nb][6] = s1.z * hadamard_sign_f32(c0 + 6u, p.seed);
        v[nb][7] = s1.w * hadamard_sign_f32(c0 + 7u, p.seed);
        fwht256_simd32(v[nb], lane);
        const float m0 = max(max(fabs(v[nb][0]), fabs(v[nb][1])), max(fabs(v[nb][2]), fabs(v[nb][3])));
        const float m1 = max(max(fabs(v[nb][4]), fabs(v[nb][5])), max(fabs(v[nb][6]), fabs(v[nb][7])));
        local_amax = max(local_amax, max(m0, m1));
    }

    const float sg_amax = simd_max(local_amax);
    threadgroup float smem[32];
    if (lane == 0u) smem[sg_id] = sg_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float a = (lane < num_sgs) ? smem[lane] : 0.0f;
        const float row_amax = simd_max(a);
        if (lane == 0u) {
            out_scales[qi] = row_amax / 127.0f;
            smem[0] = refract_safe_inv_scale_i8(row_amax);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = smem[0];

    nb = 0u;
    for (uint blk = sg_id; blk < p.num_blocks && nb < 4u; blk += num_sgs, ++nb) {
        const uint c0 = blk * 256u + lane * 8u;
        const float4 vf0 = float4(v[nb][0], v[nb][1], v[nb][2], v[nb][3]);
        const float4 vf1 = float4(v[nb][4], v[nb][5], v[nb][6], v[nb][7]);
        *reinterpret_cast<device char4*>(out_i8 + row_base + ulong(c0)) =
            char4(clamp(rint(vf0 * inv_sc), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device char4*>(out_i8 + row_base + ulong(c0) + 4ul) =
            char4(clamp(rint(vf1 * inv_sc), float4(-127.0f), float4(127.0f)));
    }
}

// ============================================================================
// 4. Vectorized Post-Norm (`post_norm_eps = 1e-8`) + Residual Add, Fused Pre-Norm+FWHT,
//    Final Logit Scale+Softcap & Fast GPU Greedy Argmax
// ============================================================================

struct MusePostNormParams {
    uint seq_len;
    uint hidden_size;
    float eps;
    uint _pad0;
};

struct MuseFusedPostPreNormParams {
    uint seq_len;
    uint hidden_size;
    uint num_blocks;
    uint seed;
    float post_eps;
    float pre_eps;
    uint _pad0;
    uint _pad1;
};

// Low-register vectorized fused Post-Norm + Residual Add + Next Pre-Norm + FWHT-256 (FP32 rotated).
// Supports 2 blocks/SG (13 SGs = 416 threads for D=6656); overlaps branch+residual DRAM reads before
// barrier 1 and uses separate TG reduction arrays so multi-SG reductions are 100% race-free.
kernel void muse_post_norm_res_pre_norm_rot_f32(
    device float* residual [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* post_norm_w [[buffer(2)]],
    device const float* pre_norm_w [[buffer(3)]],
    device float* out_rot [[buffer(4)]],
    constant MuseFusedPostPreNormParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.seq_len) return;
    const ulong row_base = ulong(row) * ulong(p.hidden_size);

    float4 x0[2], x1[2], r0[2], r1[2];
    float local_sq_b = 0.0f;
    uint cnt = 0u;
    for (uint b = sg_id; b < p.num_blocks && cnt < 2u; b += num_sgs, ++cnt) {
        const uint c0 = b * 256u + lane * 8u;
        const ulong off = row_base + ulong(c0);
        x0[cnt] = *reinterpret_cast<device const float4*>(branch + off);
        x1[cnt] = *reinterpret_cast<device const float4*>(branch + off + 4ul);
        r0[cnt] = *reinterpret_cast<device const float4*>(residual + off);
        r1[cnt] = *reinterpret_cast<device const float4*>(residual + off + 4ul);
        local_sq_b += dot(x0[cnt], x0[cnt]) + dot(x1[cnt], x1[cnt]);
    }

    threadgroup float smem_post[32];
    threadgroup float smem_pre[32];
    const float sg_sq_b = simd_sum(local_sq_b);
    if (lane == 0u) smem_post[sg_id] = sg_sq_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float v = (lane < num_sgs) ? smem_post[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) smem_post[0] = rsqrt(tot / float(p.hidden_size) + p.post_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_post = smem_post[0];

    float local_sq_h = 0.0f;
    cnt = 0u;
    for (uint b = sg_id; b < p.num_blocks && cnt < 2u; b += num_sgs, ++cnt) {
        const uint c0 = b * 256u + lane * 8u;
        const ulong off = row_base + ulong(c0);
        const float4 pw0 = *reinterpret_cast<device const float4*>(post_norm_w + ulong(c0));
        const float4 pw1 = *reinterpret_cast<device const float4*>(post_norm_w + ulong(c0) + 4ul);
        x0[cnt] = fma(x0[cnt] * inv_rms_post, pw0, r0[cnt]);
        x1[cnt] = fma(x1[cnt] * inv_rms_post, pw1, r1[cnt]);
        *reinterpret_cast<device float4*>(residual + off) = x0[cnt];
        *reinterpret_cast<device float4*>(residual + off + 4ul) = x1[cnt];
        local_sq_h += dot(x0[cnt], x0[cnt]) + dot(x1[cnt], x1[cnt]);
    }

    const float sg_sq_h = simd_sum(local_sq_h);
    if (lane == 0u) smem_pre[sg_id] = sg_sq_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float v = (lane < num_sgs) ? smem_pre[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) smem_pre[0] = rsqrt(tot / float(p.hidden_size) + p.pre_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_pre = smem_pre[0];

    cnt = 0u;
    for (uint b = sg_id; b < p.num_blocks && cnt < 2u; b += num_sgs, ++cnt) {
        const uint c0 = b * 256u + lane * 8u;
        const ulong off = row_base + ulong(c0);
        const float4 nw0 = *reinterpret_cast<device const float4*>(pre_norm_w + ulong(c0));
        const float4 nw1 = *reinterpret_cast<device const float4*>(pre_norm_w + ulong(c0) + 4ul);
        const float4 n0 = x0[cnt] * (inv_rms_pre * nw0);
        const float4 n1 = x1[cnt] * (inv_rms_pre * nw1);
        float v[8] = {
            n0.x * hadamard_sign_f32(c0 + 0u, p.seed),
            n0.y * hadamard_sign_f32(c0 + 1u, p.seed),
            n0.z * hadamard_sign_f32(c0 + 2u, p.seed),
            n0.w * hadamard_sign_f32(c0 + 3u, p.seed),
            n1.x * hadamard_sign_f32(c0 + 4u, p.seed),
            n1.y * hadamard_sign_f32(c0 + 5u, p.seed),
            n1.z * hadamard_sign_f32(c0 + 6u, p.seed),
            n1.w * hadamard_sign_f32(c0 + 7u, p.seed),
        };
        fwht256_simd32(v, lane);
        *reinterpret_cast<device float4*>(out_rot + off) = float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<device float4*>(out_rot + off + 4ul) = float4(v[4], v[5], v[6], v[7]);
    }
}

// Low-register vectorized fused Post-Norm + Residual Add + Next Pre-Norm + FWHT-256 + Per-Row I8 Quantize.
// Overlaps branch+residual DRAM reads before barrier 1, reuses `x0/x1` across stages, and uses 3 separate
// TG reduction arrays so multi-SG reductions (13 SGs at D=6656) are 100% race-free.
kernel void muse_post_norm_res_pre_norm_i8_pc(
    device float* residual [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* post_norm_w [[buffer(2)]],
    device const float* pre_norm_w [[buffer(3)]],
    device char* out_i8 [[buffer(4)]],
    device float* out_scales [[buffer(5)]],
    constant MuseFusedPostPreNormParams& p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.seq_len) return;
    const ulong row_base = ulong(row) * ulong(p.hidden_size);

    float4 x0[2], x1[2], r0[2], r1[2];
    float local_sq_b = 0.0f;
    uint cnt = 0u;
    for (uint b = sg_id; b < p.num_blocks && cnt < 2u; b += num_sgs, ++cnt) {
        const uint c0 = b * 256u + lane * 8u;
        const ulong off = row_base + ulong(c0);
        x0[cnt] = *reinterpret_cast<device const float4*>(branch + off);
        x1[cnt] = *reinterpret_cast<device const float4*>(branch + off + 4ul);
        r0[cnt] = *reinterpret_cast<device const float4*>(residual + off);
        r1[cnt] = *reinterpret_cast<device const float4*>(residual + off + 4ul);
        local_sq_b += dot(x0[cnt], x0[cnt]) + dot(x1[cnt], x1[cnt]);
    }

    threadgroup float smem_post[32];
    threadgroup float smem_pre[32];
    threadgroup float smem_amax[32];
    const float sg_sq_b = simd_sum(local_sq_b);
    if (lane == 0u) smem_post[sg_id] = sg_sq_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float v = (lane < num_sgs) ? smem_post[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) smem_post[0] = rsqrt(tot / float(p.hidden_size) + p.post_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_post = smem_post[0];

    float local_sq_h = 0.0f;
    cnt = 0u;
    for (uint b = sg_id; b < p.num_blocks && cnt < 2u; b += num_sgs, ++cnt) {
        const uint c0 = b * 256u + lane * 8u;
        const ulong off = row_base + ulong(c0);
        const float4 pw0 = *reinterpret_cast<device const float4*>(post_norm_w + ulong(c0));
        const float4 pw1 = *reinterpret_cast<device const float4*>(post_norm_w + ulong(c0) + 4ul);
        x0[cnt] = fma(x0[cnt] * inv_rms_post, pw0, r0[cnt]);
        x1[cnt] = fma(x1[cnt] * inv_rms_post, pw1, r1[cnt]);
        *reinterpret_cast<device float4*>(residual + off) = x0[cnt];
        *reinterpret_cast<device float4*>(residual + off + 4ul) = x1[cnt];
        local_sq_h += dot(x0[cnt], x0[cnt]) + dot(x1[cnt], x1[cnt]);
    }

    const float sg_sq_h = simd_sum(local_sq_h);
    if (lane == 0u) smem_pre[sg_id] = sg_sq_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float v = (lane < num_sgs) ? smem_pre[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) smem_pre[0] = rsqrt(tot / float(p.hidden_size) + p.pre_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_pre = smem_pre[0];

    float local_amax = 0.0f;
    cnt = 0u;
    for (uint b = sg_id; b < p.num_blocks && cnt < 2u; b += num_sgs, ++cnt) {
        const uint c0 = b * 256u + lane * 8u;
        const float4 nw0 = *reinterpret_cast<device const float4*>(pre_norm_w + ulong(c0));
        const float4 nw1 = *reinterpret_cast<device const float4*>(pre_norm_w + ulong(c0) + 4ul);
        const float4 n0 = x0[cnt] * (inv_rms_pre * nw0);
        const float4 n1 = x1[cnt] * (inv_rms_pre * nw1);
        float v[8] = {
            n0.x * hadamard_sign_f32(c0 + 0u, p.seed),
            n0.y * hadamard_sign_f32(c0 + 1u, p.seed),
            n0.z * hadamard_sign_f32(c0 + 2u, p.seed),
            n0.w * hadamard_sign_f32(c0 + 3u, p.seed),
            n1.x * hadamard_sign_f32(c0 + 4u, p.seed),
            n1.y * hadamard_sign_f32(c0 + 5u, p.seed),
            n1.z * hadamard_sign_f32(c0 + 6u, p.seed),
            n1.w * hadamard_sign_f32(c0 + 7u, p.seed),
        };
        fwht256_simd32(v, lane);
        x0[cnt] = float4(v[0], v[1], v[2], v[3]);
        x1[cnt] = float4(v[4], v[5], v[6], v[7]);
        const float am = max(
            max(max(fabs(x0[cnt].x), fabs(x0[cnt].y)), max(fabs(x0[cnt].z), fabs(x0[cnt].w))),
            max(max(fabs(x1[cnt].x), fabs(x1[cnt].y)), max(fabs(x1[cnt].z), fabs(x1[cnt].w))));
        local_amax = max(local_amax, am);
    }

    const float sg_amax = simd_max(local_amax);
    if (lane == 0u) smem_amax[sg_id] = sg_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float a = (lane < num_sgs) ? smem_amax[lane] : 0.0f;
        const float row_amax = simd_max(a);
        if (lane == 0u) {
            out_scales[row] = row_amax / 127.0f;
            smem_amax[0] = refract_safe_inv_scale_i8(row_amax);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = smem_amax[0];

    cnt = 0u;
    for (uint b = sg_id; b < p.num_blocks && cnt < 2u; b += num_sgs, ++cnt) {
        const uint c0 = b * 256u + lane * 8u;
        const ulong off = row_base + ulong(c0);
        *reinterpret_cast<device char4*>(out_i8 + off) =
            char4(clamp(rint(x0[cnt] * inv_sc), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device char4*>(out_i8 + off + 4ul) =
            char4(clamp(rint(x1[cnt] * inv_sc), float4(-127.0f), float4(127.0f)));
    }
}

// 1-pass Fused Post-Norm + Residual Add + Next Pre-Norm + FWHT-256 + Dual-FP16 Pack (`M = 1..8`).
// Drops 2 TG barriers (4 -> 2) & `smem_amax` vs W8A8-PC while preserving FP32-grade precision!
kernel void muse_post_norm_res_pre_norm_dualfp16(
    device float* residual [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* post_norm_w [[buffer(2)]],
    device const float* pre_norm_w [[buffer(3)]],
    device half* out_dual [[buffer(4)]],
    constant MuseFusedPostPreNormParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.seq_len || p.seq_len > 8u) return;
    const ulong row_base = ulong(row) * ulong(p.hidden_size);

    float4 x0[2], x1[2], r0[2], r1[2];
    float local_sq_b = 0.0f;
    uint cnt = 0u;
    for (uint b = sg_id; b < p.num_blocks && cnt < 2u; b += num_sgs, ++cnt) {
        const uint c0 = b * 256u + lane * 8u;
        const ulong off = row_base + ulong(c0);
        x0[cnt] = *reinterpret_cast<device const float4*>(branch + off);
        x1[cnt] = *reinterpret_cast<device const float4*>(branch + off + 4ul);
        r0[cnt] = *reinterpret_cast<device const float4*>(residual + off);
        r1[cnt] = *reinterpret_cast<device const float4*>(residual + off + 4ul);
        local_sq_b += dot(x0[cnt], x0[cnt]) + dot(x1[cnt], x1[cnt]);
    }

    threadgroup float smem_post[32];
    threadgroup float smem_pre[32];
    const float sg_sq_b = simd_sum(local_sq_b);
    if (lane == 0u) smem_post[sg_id] = sg_sq_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float v = (lane < num_sgs) ? smem_post[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) smem_post[0] = rsqrt(tot / float(p.hidden_size) + p.post_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_post = smem_post[0];

    float local_sq_h = 0.0f;
    cnt = 0u;
    for (uint b = sg_id; b < p.num_blocks && cnt < 2u; b += num_sgs, ++cnt) {
        const uint c0 = b * 256u + lane * 8u;
        const ulong off = row_base + ulong(c0);
        const float4 pw0 = *reinterpret_cast<device const float4*>(post_norm_w + ulong(c0));
        const float4 pw1 = *reinterpret_cast<device const float4*>(post_norm_w + ulong(c0) + 4ul);
        x0[cnt] = fma(x0[cnt] * inv_rms_post, pw0, r0[cnt]);
        x1[cnt] = fma(x1[cnt] * inv_rms_post, pw1, r1[cnt]);
        *reinterpret_cast<device float4*>(residual + off) = x0[cnt];
        *reinterpret_cast<device float4*>(residual + off + 4ul) = x1[cnt];
        local_sq_h += dot(x0[cnt], x0[cnt]) + dot(x1[cnt], x1[cnt]);
    }

    const float sg_sq_h = simd_sum(local_sq_h);
    if (lane == 0u) smem_pre[sg_id] = sg_sq_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float v = (lane < num_sgs) ? smem_pre[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) smem_pre[0] = rsqrt(tot / float(p.hidden_size) + p.pre_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_pre = smem_pre[0];

    const ulong lo_row_base = ulong(p.seq_len + row) * ulong(p.hidden_size);
    cnt = 0u;
    for (uint b = sg_id; b < p.num_blocks && cnt < 2u; b += num_sgs, ++cnt) {
        const uint c0 = b * 256u + lane * 8u;
        const float4 nw0 = *reinterpret_cast<device const float4*>(pre_norm_w + ulong(c0));
        const float4 nw1 = *reinterpret_cast<device const float4*>(pre_norm_w + ulong(c0) + 4ul);
        const float4 n0 = x0[cnt] * (inv_rms_pre * nw0);
        const float4 n1 = x1[cnt] * (inv_rms_pre * nw1);
        float v[8] = {
            n0.x * hadamard_sign_f32(c0 + 0u, p.seed),
            n0.y * hadamard_sign_f32(c0 + 1u, p.seed),
            n0.z * hadamard_sign_f32(c0 + 2u, p.seed),
            n0.w * hadamard_sign_f32(c0 + 3u, p.seed),
            n1.x * hadamard_sign_f32(c0 + 4u, p.seed),
            n1.y * hadamard_sign_f32(c0 + 5u, p.seed),
            n1.z * hadamard_sign_f32(c0 + 6u, p.seed),
            n1.w * hadamard_sign_f32(c0 + 7u, p.seed),
        };
        fwht256_simd32(v, lane);
        half4 hi0, lo0, hi1, lo1;
        muse_split_dualfp16_f4(float4(v[0], v[1], v[2], v[3]), hi0, lo0);
        muse_split_dualfp16_f4(float4(v[4], v[5], v[6], v[7]), hi1, lo1);
        const ulong hi_off = row_base + ulong(c0);
        const ulong lo_off = lo_row_base + ulong(c0);
        *reinterpret_cast<device half4*>(out_dual + hi_off) = hi0;
        *reinterpret_cast<device half4*>(out_dual + hi_off + 4ul) = hi1;
        *reinterpret_cast<device half4*>(out_dual + lo_off) = lo0;
        *reinterpret_cast<device half4*>(out_dual + lo_off + 4ul) = lo1;
    }
}

struct MuseArgmaxParams {
    uint rows;
    uint vocab_size;
    uint num_splits;
    uint _pad1;
};

// Stage 1 of 2-stage Split-V GPU greedy argmax: grid = (num_splits, rows, 1), tg = (256, 1, 1)
// Spreads 202K vocab scan across 32 TGs/row (saturates all 40 M5 Max cores even at M=1!).
kernel void muse_argmax_rows_splitv_stage1_f32(
    device const float* logits [[buffer(0)]],
    device float* partial_v [[buffer(1)]],
    device uint* partial_i [[buffer(2)]],
    constant MuseArgmaxParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint tg_size = tg_size2.x;
    const uint sp = tg_pos.x;
    const uint row = tg_pos.y;
    if (row >= p.rows || sp >= p.num_splits) return;

    const ulong base = ulong(row) * ulong(p.vocab_size);
    const uint chunk = ((p.vocab_size + p.num_splits - 1u) / p.num_splits + 3u) & ~3u;
    const uint v_start = sp * chunk;
    const uint v_end = min(p.vocab_size, v_start + chunk);

    float best_v = -INFINITY;
    uint best_i = 0u;
    if (v_start < v_end) {
        const uint n4_start = v_start >> 2;
        const uint n4_end = v_end >> 2;
        device const float4* lg4 = reinterpret_cast<device const float4*>(logits + base);
        for (uint i = n4_start + tid; i < n4_end; i += tg_size) {
            const float4 v = lg4[i];
            const uint c = i << 2;
            if (v.x > best_v) { best_v = v.x; best_i = c; }
            if (v.y > best_v) { best_v = v.y; best_i = c + 1u; }
            if (v.z > best_v) { best_v = v.z; best_i = c + 2u; }
            if (v.w > best_v) { best_v = v.w; best_i = c + 3u; }
        }
        for (uint c = (n4_end << 2) + tid; c < v_end; c += tg_size) {
            const float v = logits[base + ulong(c)];
            if (v > best_v) { best_v = v; best_i = c; }
        }
    }

    const uint lane = tid & 31u;
    const uint sg_id = tid >> 5;
    const uint num_sgs = (tg_size + 31u) >> 5;
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, ushort(off));
        uint oi = simd_shuffle_down(best_i, ushort(off));
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float smem_v[32];
    threadgroup uint smem_i[32];
    if (lane == 0u) { smem_v[sg_id] = best_v; smem_i[sg_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float bv = (lane < num_sgs) ? smem_v[lane] : -INFINITY;
        uint bi = (lane < num_sgs) ? smem_i[lane] : 0u;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(bv, ushort(off));
            uint oi = simd_shuffle_down(bi, ushort(off));
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            const ulong out_idx = ulong(row) * ulong(p.num_splits) + ulong(sp);
            partial_v[out_idx] = bv;
            partial_i[out_idx] = bi;
        }
    }
}

// Stage 2 of 2-stage Split-V GPU greedy argmax: grid = (rows, 1, 1), tg = (32, 1, 1)
kernel void muse_argmax_rows_splitv_stage2_f32(
    device const float* partial_v [[buffer(0)]],
    device const uint* partial_i [[buffer(1)]],
    device uint* out_tokens [[buffer(2)]],
    constant MuseArgmaxParams& p [[buffer(3)]],
    uint lane [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.rows) return;
    const ulong base = ulong(row) * ulong(p.num_splits);
    float bv = (lane < p.num_splits) ? partial_v[base + ulong(lane)] : -INFINITY;
    uint bi = (lane < p.num_splits) ? partial_i[base + ulong(lane)] : 0u;
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bv, ushort(off));
        uint oi = simd_shuffle_down(bi, ushort(off));
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) out_tokens[row] = bi;
}

// Reduces arbitrary-length `num_splits` (e.g. 6,314 tiles from fused LM head argmax) -> 1 u32/row.
// Grid = (rows, 1, 1), TG = (256, 1, 1).
kernel void muse_argmax_reduce_partials_f32(
    device const float* partial_v [[buffer(0)]],
    device const uint* partial_i [[buffer(1)]],
    device uint* out_tokens [[buffer(2)]],
    constant MuseArgmaxParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.rows) return;
    const ulong base = ulong(row) * ulong(p.num_splits);
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint i = tid; i < p.num_splits; i += tg_size) {
        const float v = partial_v[base + ulong(i)];
        const uint id = partial_i[base + ulong(i)];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
    const uint lane = tid & 31u;
    const uint sg_id = tid >> 5;
    const uint num_sgs = (tg_size + 31u) >> 5;
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_down(bv, ushort(off));
        const uint oi = simd_shuffle_down(bi, ushort(off));
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float smem_v[32];
    threadgroup uint smem_i[32];
    if (lane == 0u) { smem_v[sg_id] = bv; smem_i[sg_id] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float fv = (lane < num_sgs) ? smem_v[lane] : -INFINITY;
        uint fi = (lane < num_sgs) ? smem_i[lane] : 0xffffffffu;
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_down(fv, ushort(off));
            const uint oi = simd_shuffle_down(fi, ushort(off));
            if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
        }
        if (lane == 0u) out_tokens[row] = (fi == 0xffffffffu) ? 0u : fi;
    }
}

// Fast vectorized GPU greedy argmax per row: grid = (rows, 1, 1), tg = (256, 1, 1).
kernel void muse_argmax_rows_f32(
    device const float* logits [[buffer(0)]],
    device uint* out_tokens [[buffer(1)]],
    constant MuseArgmaxParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.rows) return;
    const ulong base = ulong(row) * ulong(p.vocab_size);
    float best_v = -INFINITY;
    uint best_i = 0u;

    const uint n4 = p.vocab_size >> 2;
    device const float4* lg4 = reinterpret_cast<device const float4*>(logits + base);
    for (uint i = tid; i < n4; i += tg_size) {
        const float4 v = lg4[i];
        const uint c = i << 2;
        if (v.x > best_v) { best_v = v.x; best_i = c; }
        if (v.y > best_v) { best_v = v.y; best_i = c + 1u; }
        if (v.z > best_v) { best_v = v.z; best_i = c + 2u; }
        if (v.w > best_v) { best_v = v.w; best_i = c + 3u; }
    }
    for (uint c = (n4 << 2) + tid; c < p.vocab_size; c += tg_size) {
        const float v = logits[base + ulong(c)];
        if (v > best_v) {
            best_v = v;
            best_i = c;
        }
    }

    const uint lane = tid & 31u;
    const uint sg_id = tid >> 5;
    const uint num_sgs = (tg_size + 31u) >> 5;
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, ushort(off));
        uint oi = simd_shuffle_down(best_i, ushort(off));
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float smem_v[32];
    threadgroup uint smem_i[32];
    if (lane == 0u) {
        smem_v[sg_id] = best_v;
        smem_i[sg_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float bv = (lane < num_sgs) ? smem_v[lane] : -INFINITY;
        uint bi = (lane < num_sgs) ? smem_i[lane] : 0u;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(bv, ushort(off));
            uint oi = simd_shuffle_down(bi, ushort(off));
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) out_tokens[row] = bi;
    }
}

kernel void muse_post_norm_add_residual(
    device float* residual [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    constant MusePostNormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.seq_len) return;
    ulong base = ulong(row) * ulong(p.hidden_size);

    float sum_sq = 0.0f;
    if ((p.hidden_size & 3u) == 0u) {
        const uint n4 = p.hidden_size >> 2;
        device const float4* b4 = reinterpret_cast<device const float4*>(branch + base);
        for (uint i = tid; i < n4; i += tg_size) {
            const float4 v = b4[i];
            sum_sq += dot(v, v);
        }
    } else {
        for (uint c = tid; c < p.hidden_size; c += tg_size) {
            float v = branch[base + c];
            sum_sq += v * v;
        }
    }

    threadgroup float smem[32];
    float sg_sum = simd_sum(sum_sq);
    uint sg_id = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) smem[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sgs = (tg_size + 31u) >> 5;
    if (sg_id == 0u) {
        float val = (lane < num_sgs) ? smem[lane] : 0.0f;
        float total_sq = simd_sum(val);
        if (lane == 0u) smem[0] = rsqrt(total_sq / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = smem[0];

    if ((p.hidden_size & 3u) == 0u) {
        const uint n4 = p.hidden_size >> 2;
        device float4* r4 = reinterpret_cast<device float4*>(residual + base);
        device const float4* b4 = reinterpret_cast<device const float4*>(branch + base);
        device const float4* w4 = reinterpret_cast<device const float4*>(norm_w);
        for (uint i = tid; i < n4; i += tg_size) {
            r4[i] = fma(b4[i] * inv_rms, w4[i], r4[i]);
        }
    } else {
        for (uint c = tid; c < p.hidden_size; c += tg_size) {
            residual[base + c] += branch[base + c] * inv_rms * norm_w[c];
        }
    }
}

struct MuseLogitPostParams {
    uint count;
    float output_multiplier;
    float softcap;
    uint _pad0;
};

kernel void muse_logit_scale_softcap(
    device float* logits [[buffer(0)]],
    constant MuseLogitPostParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint idx = gid << 2;
    if (idx + 3u < p.count) {
        device float4* p4 = reinterpret_cast<device float4*>(logits + ulong(idx));
        float4 v = (*p4) * p.output_multiplier;
        if (p.softcap > 0.0f) {
            v = p.softcap * tanh(v / p.softcap);
        }
        *p4 = v;
    } else {
        for (uint i = idx; i < p.count && i < idx + 4u; ++i) {
            float v = logits[ulong(i)] * p.output_multiplier;
            if (p.softcap > 0.0f) {
                v = p.softcap * tanh(v / p.softcap);
            }
            logits[ulong(i)] = v;
        }
    }
}

// Copy tapped layer hidden states into `[seq_len, num_taps, hidden_size]` at tap index `tap_idx`.
struct MuseTapCopyParams {
    uint seq_len;
    uint hidden_size;
    uint num_taps;
    uint tap_idx;
};

kernel void muse_copy_tap_hidden(
    device const float* src_h [[buffer(0)]],
    device float* dst_taps [[buffer(1)]],
    constant MuseTapCopyParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.seq_len || col >= p.hidden_size) return;
    ulong dst_off = (ulong(row) * ulong(p.num_taps) + ulong(p.tap_idx)) * ulong(p.hidden_size) + ulong(col);
    dst_taps[dst_off] = src_h[ulong(row) * ulong(p.hidden_size) + ulong(col)];
}

// ============================================================================
// 5. Vision Tower Kernels (Patch+Pos+LN, LayerNorm, 2D RoPE, Window/Full SDPA, GELU, PixelShuffle, Scaleless RMSNorm)
// ============================================================================

struct MuseVisPatchParams {
    uint num_patches;
    uint patch_in;
    uint dv;
    uint gh;
    uint gw;
    uint pos_h;
    uint pos_w;
    uint use_ij;
    float ln_eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Grid = (num_patches, 1, 1), tg = (256, 1, 1): patch_embed + ij bilinear pos_embed + ln_pre
kernel void muse_vision_patch_pos_ln(
    device const float* patches [[buffer(0)]],       // [num_patches, patch_in]
    device const half* patch_w [[buffer(1)]],        // [dv, patch_in]
    device const half* pos_table [[buffer(2)]],      // [pos_h * pos_w, dv]
    device const float* ln_w [[buffer(3)]],          // [dv]
    device const float* ln_b [[buffer(4)]],          // [dv]
    device float* out_h [[buffer(5)]],               // [num_patches, dv]
    constant MuseVisPatchParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint patch_idx [[threadgroup_position_in_grid]]
) {
    if (patch_idx >= p.num_patches) return;
    uint r = patch_idx / p.gw;
    uint c = patch_idx % p.gw;

    float y_raw = (float(r) + 0.5f) * float(p.pos_h) / float(p.gh) - 0.5f;
    float y_clamped = clamp(y_raw, 0.0f, float(p.pos_h - 1u));
    uint y0 = uint(floor(y_clamped));
    uint y1 = min(y0 + 1u, p.pos_h - 1u);
    float wy = y_clamped - float(y0);

    float x_raw = (float(c) + 0.5f) * float(p.pos_w) / float(p.gw) - 0.5f;
    float x_clamped = clamp(x_raw, 0.0f, float(p.pos_w - 1u));
    uint x0 = uint(floor(x_clamped));
    uint x1 = min(x0 + 1u, p.pos_w - 1u);
    float wx = x_clamped - float(x0);

    float w00 = (1.0f - wy) * (1.0f - wx);
    float w01 = (1.0f - wy) * wx;
    float w10 = wy * (1.0f - wx);
    float w11 = wy * wx;

    uint idx00 = (p.use_ij != 0u) ? (y0 * p.pos_w + x0) : (x0 * p.pos_h + y0);
    uint idx01 = (p.use_ij != 0u) ? (y0 * p.pos_w + x1) : (x1 * p.pos_h + y0);
    uint idx10 = (p.use_ij != 0u) ? (y1 * p.pos_w + x0) : (x0 * p.pos_h + y1);
    uint idx11 = (p.use_ij != 0u) ? (y1 * p.pos_w + x1) : (x1 * p.pos_h + y1);

    ulong p_in_base = ulong(patch_idx) * ulong(p.patch_in);
    ulong out_base = ulong(patch_idx) * ulong(p.dv);

    float sum = 0.0f;
    const bool pin_vec4 = ((p.patch_in & 3u) == 0u);
    const uint pin4 = p.patch_in >> 2;
    device const float4* p_in4 = reinterpret_cast<device const float4*>(patches + p_in_base);
    for (uint o = tid; o < p.dv; o += tg_size) {
        float acc = 0.0f;
        ulong w_base = ulong(o) * ulong(p.patch_in);
        if (pin_vec4) {
            device const half4* w4 = reinterpret_cast<device const half4*>(patch_w + w_base);
            for (uint k4 = 0; k4 < pin4; ++k4) {
                acc += dot(float4(w4[k4]), p_in4[k4]);
            }
        } else {
            for (uint k = 0; k < p.patch_in; ++k) {
                acc += float(patch_w[w_base + k]) * patches[p_in_base + k];
            }
        }
        float pe = w00 * float(pos_table[ulong(idx00) * p.dv + o])
                 + w01 * float(pos_table[ulong(idx01) * p.dv + o])
                 + w10 * float(pos_table[ulong(idx10) * p.dv + o])
                 + w11 * float(pos_table[ulong(idx11) * p.dv + o]);
        float val = acc + pe;
        out_h[out_base + o] = val;
        sum += val;
    }

    threadgroup float smem[32];
    uint sg_id = tid >> 5;
    uint lane = tid & 31u;
    uint num_sgs = (tg_size + 31u) >> 5;

    float sg_s = simd_sum(sum);
    if (lane == 0u) smem[sg_id] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < num_sgs) ? smem[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0u) smem[0] = tot / float(p.dv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = smem[0];

    float var_sum = 0.0f;
    for (uint o = tid; o < p.dv; o += tg_size) {
        float diff = out_h[out_base + o] - mean;
        var_sum += diff * diff;
    }
    float sg_v = simd_sum(var_sum);
    if (lane == 0u) smem[sg_id] = sg_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < num_sgs) ? smem[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0u) smem[0] = rsqrt(tot / float(p.dv) + p.ln_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = smem[0];

    for (uint o = tid; o < p.dv; o += tg_size) {
        out_h[out_base + o] = (out_h[out_base + o] - mean) * inv_std * ln_w[o] + ln_b[o];
    }
}

// Coalesced 2D-tiled FP32-accumulated Patch Embedding GEMM (`64x64`, `BK=32`, 12 KiB SRAM, 64x weight reuse):
// Eliminates the 2,352-byte uncoalesced stride in `muse_vision_patch_pos_ln` (~64x less DRAM traffic!).
// Grid = (ceil(dv / 64), ceil(num_patches / 64), 1), TG = (16, 16, 1)
kernel void muse_vision_patch_gemm_f16_f32(
    device const float* patches [[buffer(0)]],       // [num_patches, patch_in]
    device const half* patch_w [[buffer(1)]],        // [dv, patch_in]
    device float* out_h [[buffer(2)]],               // [num_patches, dv]
    constant MuseVisPatchParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]
) {
    const uint p_base = tg_id.y * 64u;
    const uint o_base = tg_id.x * 64u;
    if (p_base >= p.num_patches || o_base >= p.dv) return;

    const uint tid = lid.y * 16u + lid.x; // 0..255
    const uint load_row = tid >> 2;       // 0..63
    const uint load_k0  = (tid & 3u) * 8u; // 0, 8, 16, 24

    threadgroup float p_tile[64][32]; // 8,192 B
    threadgroup half  w_tile[64][32]; // 4,096 B

    float acc[4][4];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) acc[r][c] = 0.0f;
    }

    const uint gp = p_base + load_row;
    const uint go = o_base + load_row;
    const bool gp_ok = (gp < p.num_patches);
    const bool go_ok = (go < p.dv);
    const ulong gp_base = ulong(gp) * ulong(p.patch_in);
    const ulong go_base = ulong(go) * ulong(p.patch_in);
    const bool pin_vec4 = ((p.patch_in & 3u) == 0u);

    for (uint k0 = 0u; k0 < p.patch_in; k0 += 32u) {
        const uint k_idx = k0 + load_k0;
        if (gp_ok && pin_vec4 && k_idx + 8u <= p.patch_in) {
            *reinterpret_cast<threadgroup float4*>(&p_tile[load_row][load_k0]) =
                *reinterpret_cast<device const float4*>(patches + gp_base + ulong(k_idx));
            *reinterpret_cast<threadgroup float4*>(&p_tile[load_row][load_k0 + 4u]) =
                *reinterpret_cast<device const float4*>(patches + gp_base + ulong(k_idx + 4u));
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                const uint kk = k_idx + j;
                p_tile[load_row][load_k0 + j] = (gp_ok && kk < p.patch_in) ? patches[gp_base + ulong(kk)] : 0.0f;
            }
        }

        if (go_ok && pin_vec4 && k_idx + 8u <= p.patch_in) {
            *reinterpret_cast<threadgroup half4*>(&w_tile[load_row][load_k0]) =
                *reinterpret_cast<device const half4*>(patch_w + go_base + ulong(k_idx));
            *reinterpret_cast<threadgroup half4*>(&w_tile[load_row][load_k0 + 4u]) =
                *reinterpret_cast<device const half4*>(patch_w + go_base + ulong(k_idx + 4u));
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                const uint kk = k_idx + j;
                w_tile[load_row][load_k0 + j] = (go_ok && kk < p.patch_in) ? patch_w[go_base + ulong(kk)] : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint r0 = lid.y * 4u;
        const uint c0 = lid.x * 4u;
        for (uint kk = 0u; kk < 32u; ++kk) {
            const float a0 = p_tile[r0 + 0u][kk];
            const float a1 = p_tile[r0 + 1u][kk];
            const float a2 = p_tile[r0 + 2u][kk];
            const float a3 = p_tile[r0 + 3u][kk];
            const float4 bv = float4(
                float(w_tile[c0 + 0u][kk]),
                float(w_tile[c0 + 1u][kk]),
                float(w_tile[c0 + 2u][kk]),
                float(w_tile[c0 + 3u][kk]));
            acc[0][0] = fma(a0, bv.x, acc[0][0]); acc[0][1] = fma(a0, bv.y, acc[0][1]);
            acc[0][2] = fma(a0, bv.z, acc[0][2]); acc[0][3] = fma(a0, bv.w, acc[0][3]);
            acc[1][0] = fma(a1, bv.x, acc[1][0]); acc[1][1] = fma(a1, bv.y, acc[1][1]);
            acc[1][2] = fma(a1, bv.z, acc[1][2]); acc[1][3] = fma(a1, bv.w, acc[1][3]);
            acc[2][0] = fma(a2, bv.x, acc[2][0]); acc[2][1] = fma(a2, bv.y, acc[2][1]);
            acc[2][2] = fma(a2, bv.z, acc[2][2]); acc[2][3] = fma(a2, bv.w, acc[2][3]);
            acc[3][0] = fma(a3, bv.x, acc[3][0]); acc[3][1] = fma(a3, bv.y, acc[3][1]);
            acc[3][2] = fma(a3, bv.z, acc[3][2]); acc[3][3] = fma(a3, bv.w, acc[3][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out_r0 = p_base + lid.y * 4u;
    const uint out_c0 = o_base + lid.x * 4u;
    const bool vec4_out = ((p.dv & 3u) == 0u) && (out_c0 + 4u <= p.dv);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        const uint gr = out_r0 + r;
        if (gr < p.num_patches) {
            if (vec4_out) {
                *reinterpret_cast<device float4*>(out_h + ulong(gr) * ulong(p.dv) + ulong(out_c0)) =
                    float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
            } else {
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 4u; ++c) {
                    const uint gc = out_c0 + c;
                    if (gc < p.dv) out_h[ulong(gr) * ulong(p.dv) + ulong(gc)] = acc[r][c];
                }
            }
        }
    }
}

// In-place bilinear ij pos_embed add + ln_pre after `muse_vision_patch_gemm_f16_f32`.
// Grid = (num_patches, 1, 1), TG = (256, 1, 1)
kernel void muse_vision_pos_ln_f32(
    device float* h_buf [[buffer(0)]],               // [num_patches, dv] in/out
    device const half* pos_table [[buffer(1)]],      // [pos_h * pos_w, dv]
    device const float* ln_w [[buffer(2)]],          // [dv]
    device const float* ln_b [[buffer(3)]],          // [dv]
    constant MuseVisPatchParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint patch_idx [[threadgroup_position_in_grid]]
) {
    if (patch_idx >= p.num_patches) return;
    const uint r = patch_idx / p.gw;
    const uint c = patch_idx % p.gw;

    const float y_raw = (float(r) + 0.5f) * float(p.pos_h) / float(p.gh) - 0.5f;
    const float y_clamped = clamp(y_raw, 0.0f, float(p.pos_h - 1u));
    const uint y0 = uint(floor(y_clamped));
    const uint y1 = min(y0 + 1u, p.pos_h - 1u);
    const float wy = y_clamped - float(y0);

    const float x_raw = (float(c) + 0.5f) * float(p.pos_w) / float(p.gw) - 0.5f;
    const float x_clamped = clamp(x_raw, 0.0f, float(p.pos_w - 1u));
    const uint x0 = uint(floor(x_clamped));
    const uint x1 = min(x0 + 1u, p.pos_w - 1u);
    const float wx = x_clamped - float(x0);

    const float w00 = (1.0f - wy) * (1.0f - wx);
    const float w01 = (1.0f - wy) * wx;
    const float w10 = wy * (1.0f - wx);
    const float w11 = wy * wx;

    const uint idx00 = (p.use_ij != 0u) ? (y0 * p.pos_w + x0) : (x0 * p.pos_h + y0);
    const uint idx01 = (p.use_ij != 0u) ? (y0 * p.pos_w + x1) : (x1 * p.pos_h + y0);
    const uint idx10 = (p.use_ij != 0u) ? (y1 * p.pos_w + x0) : (x0 * p.pos_h + y1);
    const uint idx11 = (p.use_ij != 0u) ? (y1 * p.pos_w + x1) : (x1 * p.pos_h + y1);

    const ulong out_base = ulong(patch_idx) * ulong(p.dv);
    const bool vec4 = ((p.dv & 3u) == 0u);
    const uint n4 = p.dv >> 2;
    float sum = 0.0f;
    if (vec4) {
        device float4* h4 = reinterpret_cast<device float4*>(h_buf + out_base);
        device const half4* p00 = reinterpret_cast<device const half4*>(pos_table + ulong(idx00) * ulong(p.dv));
        device const half4* p01 = reinterpret_cast<device const half4*>(pos_table + ulong(idx01) * ulong(p.dv));
        device const half4* p10 = reinterpret_cast<device const half4*>(pos_table + ulong(idx10) * ulong(p.dv));
        device const half4* p11 = reinterpret_cast<device const half4*>(pos_table + ulong(idx11) * ulong(p.dv));
        for (uint i = tid; i < n4; i += tg_size) {
            const float4 pe = w00 * float4(p00[i]) + w01 * float4(p01[i]) + w10 * float4(p10[i]) + w11 * float4(p11[i]);
            const float4 v = h4[i] + pe;
            h4[i] = v;
            sum += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (uint o = tid; o < p.dv; o += tg_size) {
            const float pe = w00 * float(pos_table[ulong(idx00) * p.dv + o])
                           + w01 * float(pos_table[ulong(idx01) * p.dv + o])
                           + w10 * float(pos_table[ulong(idx10) * p.dv + o])
                           + w11 * float(pos_table[ulong(idx11) * p.dv + o]);
            const float v = h_buf[out_base + o] + pe;
            h_buf[out_base + o] = v;
            sum += v;
        }
    }

    threadgroup float smem[32];
    const uint sg_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint num_sgs = (tg_size + 31u) >> 5;

    const float sg_s = simd_sum(sum);
    if (lane == 0u) smem[sg_id] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float v = (lane < num_sgs) ? smem[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) smem[0] = tot / float(p.dv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = smem[0];

    float var_sum = 0.0f;
    if (vec4) {
        device const float4* h4 = reinterpret_cast<device const float4*>(h_buf + out_base);
        for (uint i = tid; i < n4; i += tg_size) {
            const float4 d = h4[i] - mean;
            var_sum += dot(d, d);
        }
    } else {
        for (uint o = tid; o < p.dv; o += tg_size) {
            const float d = h_buf[out_base + o] - mean;
            var_sum += d * d;
        }
    }
    const float sg_v = simd_sum(var_sum);
    if (lane == 0u) smem[sg_id] = sg_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float v = (lane < num_sgs) ? smem[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) smem[0] = rsqrt(tot / float(p.dv) + p.ln_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = smem[0];

    if (vec4) {
        device float4* h4 = reinterpret_cast<device float4*>(h_buf + out_base);
        device const float4* w4 = reinterpret_cast<device const float4*>(ln_w);
        device const float4* b4 = reinterpret_cast<device const float4*>(ln_b);
        for (uint i = tid; i < n4; i += tg_size) {
            h4[i] = fma((h4[i] - mean) * inv_std, w4[i], b4[i]);
        }
    } else {
        for (uint o = tid; o < p.dv; o += tg_size) {
            h_buf[out_base + o] = (h_buf[out_base + o] - mean) * inv_std * ln_w[o] + ln_b[o];
        }
    }
}

struct MuseVisLnParams {
    uint rows;
    uint dim;
    float eps;
    uint _pad0;
};

kernel void muse_vision_layernorm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant MuseVisLnParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.dim);
    threadgroup float smem[32];
    uint sg_id = tid >> 5;
    uint lane = tid & 31u;
    uint num_sgs = (tg_size + 31u) >> 5;

    float sum = 0.0f;
    const bool vec4 = ((p.dim & 3u) == 0u);
    const uint n4 = p.dim >> 2;
    if (vec4) {
        device const float4* x4 = reinterpret_cast<device const float4*>(x + base);
        for (uint i = tid; i < n4; i += tg_size) {
            float4 v = x4[i];
            sum += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (uint c = tid; c < p.dim; c += tg_size) sum += x[base + c];
    }
    float sg_s = simd_sum(sum);
    if (lane == 0u) smem[sg_id] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < num_sgs) ? smem[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0u) smem[0] = tot / float(p.dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = smem[0];

    float var_sum = 0.0f;
    if (vec4) {
        device const float4* x4 = reinterpret_cast<device const float4*>(x + base);
        for (uint i = tid; i < n4; i += tg_size) {
            float4 d = x4[i] - mean;
            var_sum += dot(d, d);
        }
    } else {
        for (uint c = tid; c < p.dim; c += tg_size) {
            float d = x[base + c] - mean;
            var_sum += d * d;
        }
    }
    float sg_v = simd_sum(var_sum);
    if (lane == 0u) smem[sg_id] = sg_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < num_sgs) ? smem[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0u) smem[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = smem[0];

    if (vec4) {
        device const float4* x4 = reinterpret_cast<device const float4*>(x + base);
        device const float4* w4 = reinterpret_cast<device const float4*>(w);
        device const float4* b4 = reinterpret_cast<device const float4*>(b);
        device float4* y4 = reinterpret_cast<device float4*>(y + base);
        for (uint i = tid; i < n4; i += tg_size) {
            y4[i] = fma((x4[i] - mean) * inv_std, w4[i], b4[i]);
        }
    } else {
        for (uint c = tid; c < p.dim; c += tg_size) {
            y[base + c] = (x[base + c] - mean) * inv_std * w[c] + b[c];
        }
    }
}

struct MuseVisRopeParams {
    uint num_patches;
    uint gw;
    uint n_heads;
    uint head_dim;
    float rope_theta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// 1-indexed 2D axial RoPE on both Q and K in-place: grid = (n_heads, num_patches, 1), tg = (32, 1, 1)
kernel void muse_vision_2d_rope_f32(
    device float* q_buf [[buffer(0)]],
    device float* k_buf [[buffer(1)]],
    constant MuseVisRopeParams& p [[buffer(2)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    uint hi = tg_pos.x;
    uint patch_idx = tg_pos.y;
    if (hi >= p.n_heads || patch_idx >= p.num_patches) return;

    uint hd = p.head_dim;
    uint half_hd = hd >> 1;
    uint quarter = hd >> 2;
    uint r = patch_idx / p.gw;
    uint c = patch_idx % p.gw;
    float ph = float(r + 1u);
    float pw = float(c + 1u);

    ulong off = (ulong(patch_idx) * ulong(p.n_heads) + ulong(hi)) * ulong(hd);
    for (uint i = lane; i < quarter; i += 32u) {
        float exp_v = float(2u * i) / float(half_hd);
        float inv_f = 1.0f / pow(p.rope_theta, exp_v);

        // [freq_w, freq_h, freq_w, freq_h]: width in 0..quarter-1, height in quarter..half_hd-1
        float ang_w = pw * inv_f;
        float cw;
        float sw = sincos(ang_w, cw);
        float qw0 = q_buf[off + i];
        float qw1 = q_buf[off + i + half_hd];
        q_buf[off + i] = qw0 * cw - qw1 * sw;
        q_buf[off + i + half_hd] = qw0 * sw + qw1 * cw;
        float kw0 = k_buf[off + i];
        float kw1 = k_buf[off + i + half_hd];
        k_buf[off + i] = kw0 * cw - kw1 * sw;
        k_buf[off + i + half_hd] = kw0 * sw + kw1 * cw;

        float ang_h = ph * inv_f;
        float ch;
        float sh = sincos(ang_h, ch);
        float qh0 = q_buf[off + quarter + i];
        float qh1 = q_buf[off + quarter + i + half_hd];
        q_buf[off + quarter + i] = qh0 * ch - qh1 * sh;
        q_buf[off + quarter + i + half_hd] = qh0 * sh + qh1 * ch;
        float kh0 = k_buf[off + quarter + i];
        float kh1 = k_buf[off + quarter + i + half_hd];
        k_buf[off + quarter + i] = kh0 * ch - kh1 * sh;
        k_buf[off + quarter + i + half_hd] = kh0 * sh + kh1 * ch;
    }
}

// Fused Q/K/V bias add + 1-indexed 2D axial RoPE on Q and K (pairs with stacked QKV GEMM!).
// Grid = (n_heads, num_patches, 1), TG = (32, 1, 1)
kernel void muse_vision_qkv_bias_2d_rope_f32(
    device float* q_buf [[buffer(0)]],
    device float* k_buf [[buffer(1)]],
    device float* v_buf [[buffer(2)]],
    device const float* q_bias [[buffer(3)]],
    device const float* k_bias [[buffer(4)]],
    device const float* v_bias [[buffer(5)]],
    constant MuseVisRopeParams& p [[buffer(6)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    const uint hi = tg_pos.x;
    const uint patch_idx = tg_pos.y;
    if (hi >= p.n_heads || patch_idx >= p.num_patches) return;

    const uint hd = p.head_dim;
    const uint half_hd = hd >> 1;
    const uint quarter = hd >> 2;
    const uint r = patch_idx / p.gw;
    const uint c = patch_idx % p.gw;
    const float ph = float(r + 1u);
    const float pw = float(c + 1u);

    const uint head_col0 = hi * hd;
    const ulong off = (ulong(patch_idx) * ulong(p.n_heads) + ulong(hi)) * ulong(hd);

    for (uint j = lane; j < hd; j += 32u) {
        v_buf[off + j] += v_bias[head_col0 + j];
    }

    for (uint i = lane; i < quarter; i += 32u) {
        const float exp_v = float(2u * i) / float(half_hd);
        const float inv_f = 1.0f / pow(p.rope_theta, exp_v);

        const float ang_w = pw * inv_f;
        float cw;
        const float sw = sincos(ang_w, cw);
        const float qw0 = q_buf[off + i] + q_bias[head_col0 + i];
        const float qw1 = q_buf[off + i + half_hd] + q_bias[head_col0 + i + half_hd];
        q_buf[off + i] = qw0 * cw - qw1 * sw;
        q_buf[off + i + half_hd] = qw0 * sw + qw1 * cw;
        const float kw0 = k_buf[off + i] + k_bias[head_col0 + i];
        const float kw1 = k_buf[off + i + half_hd] + k_bias[head_col0 + i + half_hd];
        k_buf[off + i] = kw0 * cw - kw1 * sw;
        k_buf[off + i + half_hd] = kw0 * sw + kw1 * cw;

        const float ang_h = ph * inv_f;
        float ch;
        const float sh = sincos(ang_h, ch);
        const float qh0 = q_buf[off + quarter + i] + q_bias[head_col0 + quarter + i];
        const float qh1 = q_buf[off + quarter + i + half_hd] + q_bias[head_col0 + quarter + i + half_hd];
        q_buf[off + quarter + i] = qh0 * ch - qh1 * sh;
        q_buf[off + quarter + i + half_hd] = qh0 * sh + qh1 * ch;
        const float kh0 = k_buf[off + quarter + i] + k_bias[head_col0 + quarter + i];
        const float kh1 = k_buf[off + quarter + i + half_hd] + k_bias[head_col0 + quarter + i + half_hd];
        k_buf[off + quarter + i] = kh0 * ch - kh1 * sh;
        k_buf[off + quarter + i + half_hd] = kh0 * sh + kh1 * ch;
    }
}

struct MuseVisSdpaParams {
    uint num_patches;
    uint gh;
    uint gw;
    uint n_heads;
    uint head_dim;
    uint win_patches;
    uint is_window;
    float inv_sqrt_hd;
};

// Bidirectional window / full vision attention: grid = (n_heads, num_patches, 1), tg = (32, 1, 1)
kernel void muse_vision_sdpa_f32(
    device const float* q_buf [[buffer(0)]],
    device const float* k_buf [[buffer(1)]],
    device const float* v_buf [[buffer(2)]],
    device float* out_buf [[buffer(3)]],
    constant MuseVisSdpaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_threadgroup]],
    uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    uint hi = tg_pos.x;
    uint qi = tg_pos.y;
    if (hi >= p.n_heads || qi >= p.num_patches) return;

    uint hd = p.head_dim;
    uint iters = (hd + 31u) >> 5;
    ulong q_off = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(hd);

    const float q_scale_log2 = p.inv_sqrt_hd * M_LOG2E_F;
    float q_reg[8];
    float o_acc[8];
    for (uint r = 0; r < iters; ++r) {
        uint j = r * 32u + lane;
        q_reg[r] = (j < hd) ? (q_buf[q_off + j] * q_scale_log2) : 0.0f;
        o_acc[r] = 0.0f;
    }

    uint qr = qi / p.gw;
    uint qc = qi % p.gw;
    uint r_start = (p.is_window != 0u) ? ((qr / p.win_patches) * p.win_patches) : 0u;
    uint r_end   = (p.is_window != 0u) ? min(r_start + p.win_patches, p.gh) : p.gh;
    uint c_start = (p.is_window != 0u) ? ((qc / p.win_patches) * p.win_patches) : 0u;
    uint c_end   = (p.is_window != 0u) ? min(c_start + p.win_patches, p.gw) : p.gw;

    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    for (uint kr = r_start; kr < r_end; ++kr) {
        for (uint kc = c_start; kc < c_end; ++kc) {
            uint ki = kr * p.gw + kc;
            ulong k_off = (ulong(ki) * ulong(p.n_heads) + ulong(hi)) * ulong(hd);
            float dot = 0.0f;
            for (uint r = 0; r < iters; ++r) {
                uint j = r * 32u + lane;
                if (j < hd) dot += q_reg[r] * k_buf[k_off + j];
            }
            float score = simd_sum(dot);
            float alpha;
            float beta;
            if (l_cur == 0.0f) {
                alpha = 0.0f;
                beta = 1.0f;
                m_cur = score;
            } else {
                float diff = score - m_cur;
                float e = exp2(-fabs(diff));
                bool gt = (diff > 0.0f);
                alpha = gt ? e : 1.0f;
                beta = gt ? 1.0f : e;
                m_cur = gt ? score : m_cur;
            }
            l_cur = fma(l_cur, alpha, beta);
            for (uint r = 0; r < iters; ++r) {
                uint j = r * 32u + lane;
                if (j < hd) o_acc[r] = fma(beta, v_buf[k_off + j], o_acc[r] * alpha);
            }
        }
    }

    float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    for (uint r = 0; r < iters; ++r) {
        uint j = r * 32u + lane;
        if (j < hd) out_buf[q_off + j] = o_acc[r] * inv_l;
    }
}

#if MUSE_HAS_MPP_NAX
union MuseVisSgSp16x32 {
    float s_nax[16][32];       // 2,048 B
    struct {
        half  p_nax[16][32];   // 1,024 B
        float rs[16];          //    64 B
        float inv_l[16];       //    64 B
    } pr;                      // 1,152 B
};                             // 2,048 B per SG

struct MuseVisSdpaNaxHd96Shared {
    half q_tile[64][96];       // 12,288 B
    half k_tile[32][96];       //  6,144 B
    half v_tile[32][96];       //  6,144 B
    MuseVisSgSp16x32 sp[4];    //  8,192 B (100% disjoint per SG)
};                             // Total = 32,768 B (exact 32 KiB)

// Metal 4 NAX Tiled Vision FlashAttention (head_dim == 96, 64 Q-rows x 32 KV-tokens, 4 SGs):
// Per-SG 16x32x96 & 16x96x32 NAX matmul2d with overlapped K+V loads, 2 barriers/tile, and
// 1-cycle exp2 online softmax. Supports BOTH 32x32 window attention AND full attention!
// Grid = (n_heads, ceil(max_win_n / 64), num_windows), TG = (128, 1, 1)
kernel void muse_vision_sdpa_nax_hd96(
    device const float* q_buf [[buffer(0)]],
    device const float* k_buf [[buffer(1)]],
    device const float* v_buf [[buffer(2)]],
    device float* out_buf [[buffer(3)]],
    constant MuseVisSdpaParams& p [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    if (p.head_dim != 96u || p.num_patches == 0u) return;
    const uint hi = tg_id.x;
    if (hi >= p.n_heads) return;

    uint r_start = 0u;
    uint c_start = 0u;
    uint wh = p.gh;
    uint ww = p.gw;
    if (p.is_window != 0u) {
        const uint num_win_c = (p.gw + p.win_patches - 1u) / p.win_patches;
        const uint wr = tg_id.z / num_win_c;
        const uint wc = tg_id.z - wr * num_win_c;
        r_start = wr * p.win_patches;
        c_start = wc * p.win_patches;
        if (r_start >= p.gh || c_start >= p.gw) return;
        wh = min(p.win_patches, p.gh - r_start);
        ww = min(p.win_patches, p.gw - c_start);
    }
    const uint win_n = wh * ww;
    const uint q_base = tg_id.y * 64u;
    if (q_base >= win_n) return;

    threadgroup MuseVisSdpaNaxHd96Shared sh;
    const uint r_base = simd_id * 16u;
    const bool sg_active = (q_base + r_base < win_n);
    const bool is_win = (p.is_window != 0u);

    // 1. Each SG loads its own 16 Q rows * (inv_sqrt_hd * log2(e)) into sh.q_tile
    const float scale_log2 = p.inv_sqrt_hd * MUSE_LOG2E;
    if (sg_active) {
        for (uint r = 0u; r < 16u; ++r) {
            const uint q_local = q_base + r_base + r;
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.q_tile[r_base + r]);
            if (simd_lane < 24u) {
                if (q_local < win_n) {
                    const uint qi = is_win
                        ? ((r_start + (q_local / ww)) * p.gw + (c_start + (q_local % ww)))
                        : q_local;
                    const ulong q_off = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * 96ul;
                    dst4[simd_lane] = half4(reinterpret_cast<device const float4*>(q_buf + q_off)[simd_lane] * scale_log2);
                } else {
                    dst4[simd_lane] = half4(0.0h);
                }
            }
        }
    }

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 96, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroup> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 96, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroup> op_pv;

    auto tQ_sg = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.q_tile[r_base][0],         dextents<int32_t, 2>(96, 16));
    auto tK    = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.k_tile[0][0],              dextents<int32_t, 2>(96, 32));
    auto tV    = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.v_tile[0][0],              dextents<int32_t, 2>(96, 32));
    auto tS_sg = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.sp[simd_id].s_nax[0][0],   dextents<int32_t, 2>(32, 16));
    auto tP_sg = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(&sh.sp[simd_id].pr.p_nax[0][0],dextents<int32_t, 2>(32, 16));

    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP_sg), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
    }

    float m_i[16];
    float l_i[16];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 16u; ++k) {
        m_i[k] = -INFINITY;
        l_i[k] = 0.0f;
    }

    const uint total_tiles = (win_n + 31u) >> 5;
    for (uint ti = 0u; ti < total_tiles; ++ti) {
        const uint tile_start = ti << 5;
        const uint tile_len = min(32u, win_n - tile_start);
        const bool full_valid = (tile_len == 32u);

        // 2a. Collaboratively load BOTH K[32, 96] and V[32, 96] across all 4 SGs (overlapped DRAM loads!)
        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            threadgroup half4* k_dst4 = reinterpret_cast<threadgroup half4*>(sh.k_tile[tk]);
            threadgroup half4* v_dst4 = reinterpret_cast<threadgroup half4*>(sh.v_tile[tk]);
            if (simd_lane < 24u) {
                if (full_valid || tk < tile_len) {
                    const uint k_local = tile_start + tk;
                    const uint ki = is_win
                        ? ((r_start + (k_local / ww)) * p.gw + (c_start + (k_local % ww)))
                        : k_local;
                    const ulong kv_off = (ulong(ki) * ulong(p.n_heads) + ulong(hi)) * 96ul;
                    k_dst4[simd_lane] = half4(reinterpret_cast<device const float4*>(k_buf + kv_off)[simd_lane]);
                    v_dst4[simd_lane] = half4(reinterpret_cast<device const float4*>(v_buf + kv_off)[simd_lane]);
                } else {
                    k_dst4[simd_lane] = half4(0.0h);
                    v_dst4[simd_lane] = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. Per-SG QK -> online softmax (exp2) -> PV with ZERO extra TG barriers!
        if (sg_active) {
            op_qk.run(tQ_sg, tK, tS_sg);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float s_row[16];
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; ++k) {
                s_row[k] = sh.sp[simd_id].s_nax[k][simd_lane];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (full_valid) {
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 16u; ++k) {
                    const float s = s_row[k];
                    const float tile_max = simd_max(s);
                    const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                    const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
                    const float w = exp2(s - new_max);
                    const float tile_sum = simd_sum(w);
                    sh.sp[simd_id].pr.p_nax[k][simd_lane] = half(w);
                    if (simd_lane == 0u) sh.sp[simd_id].pr.rs[k] = (l_i[k] > 0.0f) ? rs : 1.0f;
                    l_i[k] = l_i[k] * rs + tile_sum;
                    m_i[k] = new_max;
                }
            } else {
                const bool ok = (simd_lane < tile_len);
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 16u; ++k) {
                    const float s = ok ? s_row[k] : -INFINITY;
                    const float tile_max = simd_max(s);
                    const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                    const float rs = (l_i[k] > 0.0f) ? exp2(m_i[k] - new_max) : 0.0f;
                    const float w = ok ? exp2(s - new_max) : 0.0f;
                    const float tile_sum = simd_sum(w);
                    sh.sp[simd_id].pr.p_nax[k][simd_lane] = half(w);
                    if (simd_lane == 0u) sh.sp[simd_id].pr.rs[k] = (l_i[k] > 0.0f) ? rs : 1.0f;
                    l_i[k] = l_i[k] * rs + tile_sum;
                    m_i[k] = new_max;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    cT_o[i] *= sh.sp[simd_id].pr.rs[(uint)idx[1]];
                }
            }
            op_pv.run(tP_sg, tV, cT_o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;

    if (simd_lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 16u; ++k) {
            sh.sp[simd_id].pr.inv_l[k] = (l_i[k] > 0.0f) ? (1.0f / l_i[k]) : 0.0f;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) {
            auto idx = cT_o.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            const uint d = (uint)idx[0];
            const uint q_local = q_base + r_base + r;
            if (q_local < win_n && d < 96u) {
                const uint qi = is_win
                    ? ((r_start + (q_local / ww)) * p.gw + (c_start + (q_local % ww)))
                    : q_local;
                const ulong dst_off = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * 96ul;
                out_buf[dst_off + ulong(d)] = cT_o[i] * sh.sp[simd_id].pr.inv_l[r];
            }
        }
    }
}
#endif

struct MuseVisFusedLnFwhtParams {
    uint rows;
    uint dim;
    uint num_blocks;
    uint seed;
    float eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Fused Vision LayerNorm + signed FWHT-256 + per-row I8-PC quantize (Grid=(rows,1,1), TG=(num_blocks*32,1,1), num_blocks<=32)
// For Muse Vision dv=1536 -> 6 blocks = 6 SGs (192 threads), 100% register-resident (ZERO norm_buf DRAM traffic!).
kernel void muse_vision_ln_fwht_i8_pc(
    device const float* x [[buffer(0)]],
    device const float* ln_w [[buffer(1)]],
    device const float* ln_b [[buffer(2)]],
    device char* out_i8 [[buffer(3)]],
    device float* out_scales [[buffer(4)]],
    constant MuseVisFusedLnFwhtParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]]
) {
    if (row >= p.rows || simd_id >= p.num_blocks) return;
    const ulong row_base = ulong(row) * ulong(p.dim);
    const uint col_base = simd_id * 256u + simd_lane * 8u;

    const float4 x0 = reinterpret_cast<device const float4*>(x + row_base + col_base)[0];
    const float4 x1 = reinterpret_cast<device const float4*>(x + row_base + col_base)[1];
    float local_sum = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);

    threadgroup float smem_mean[32];
    threadgroup float smem_var[32];
    threadgroup float smem_amax[32];
    const float sg_s = simd_sum(local_sum);
    if (simd_lane == 0u) smem_mean[simd_id] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float v = (simd_lane < num_sgs) ? smem_mean[simd_lane] : 0.0f;
        const float tot = simd_sum(v);
        if (simd_lane == 0u) smem_mean[0] = tot / float(p.dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = smem_mean[0];

    const float4 d0 = x0 - mean;
    const float4 d1 = x1 - mean;
    const float sg_v = simd_sum(dot(d0, d0) + dot(d1, d1));
    if (simd_lane == 0u) smem_var[simd_id] = sg_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float v = (simd_lane < num_sgs) ? smem_var[simd_lane] : 0.0f;
        const float tot = simd_sum(v);
        if (simd_lane == 0u) smem_var[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = smem_var[0];

    const float4 w0 = reinterpret_cast<device const float4*>(ln_w + col_base)[0];
    const float4 w1 = reinterpret_cast<device const float4*>(ln_w + col_base)[1];
    const float4 b0 = reinterpret_cast<device const float4*>(ln_b + col_base)[0];
    const float4 b1 = reinterpret_cast<device const float4*>(ln_b + col_base)[1];
    const float4 y0 = fma(d0 * inv_std, w0, b0);
    const float4 y1 = fma(d1 * inv_std, w1, b1);

    float v[8];
    v[0] = y0.x * hadamard_sign_f32(col_base + 0u, p.seed);
    v[1] = y0.y * hadamard_sign_f32(col_base + 1u, p.seed);
    v[2] = y0.z * hadamard_sign_f32(col_base + 2u, p.seed);
    v[3] = y0.w * hadamard_sign_f32(col_base + 3u, p.seed);
    v[4] = y1.x * hadamard_sign_f32(col_base + 4u, p.seed);
    v[5] = y1.y * hadamard_sign_f32(col_base + 5u, p.seed);
    v[6] = y1.z * hadamard_sign_f32(col_base + 6u, p.seed);
    v[7] = y1.w * hadamard_sign_f32(col_base + 7u, p.seed);
    fwht256_simd32(v, simd_lane);

    float amax = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) amax = max(amax, fabs(v[j]));
    const float sg_a = simd_max(amax);
    if (simd_lane == 0u) smem_amax[simd_id] = sg_a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float va = (simd_lane < num_sgs) ? smem_amax[simd_lane] : 0.0f;
        const float row_amax = simd_max(va);
        if (simd_lane == 0u) {
            smem_amax[0] = refract_safe_inv_scale_i8(row_amax);
            out_scales[row] = (row_amax > 0.0f) ? (row_amax / 127.0f) : 1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_s = smem_amax[0];

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        out_i8[row_base + col_base + j] = char(clamp(rint(v[j] * inv_s), -127.0f, 127.0f));
    }
}

// Fused Vision Residual Add (h += proj) + LayerNorm + signed FWHT-256 + I8-PC quantize (3 passes -> 1!)
kernel void muse_vision_add_ln_fwht_i8_pc(
    device float* h [[buffer(0)]],
    device const float* proj [[buffer(1)]],
    device const float* ln_w [[buffer(2)]],
    device const float* ln_b [[buffer(3)]],
    device char* out_i8 [[buffer(4)]],
    device float* out_scales [[buffer(5)]],
    constant MuseVisFusedLnFwhtParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]]
) {
    if (row >= p.rows || simd_id >= p.num_blocks) return;
    const ulong row_base = ulong(row) * ulong(p.dim);
    const uint col_base = simd_id * 256u + simd_lane * 8u;

    device float4* h4 = reinterpret_cast<device float4*>(h + row_base + col_base);
    device const float4* p4 = reinterpret_cast<device const float4*>(proj + row_base + col_base);
    const float4 x0 = h4[0] + p4[0];
    const float4 x1 = h4[1] + p4[1];
    h4[0] = x0;
    h4[1] = x1;

    float local_sum = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
    threadgroup float smem_mean[32];
    threadgroup float smem_var[32];
    threadgroup float smem_amax[32];
    const float sg_s = simd_sum(local_sum);
    if (simd_lane == 0u) smem_mean[simd_id] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float v = (simd_lane < num_sgs) ? smem_mean[simd_lane] : 0.0f;
        const float tot = simd_sum(v);
        if (simd_lane == 0u) smem_mean[0] = tot / float(p.dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = smem_mean[0];

    const float4 d0 = x0 - mean;
    const float4 d1 = x1 - mean;
    const float sg_v = simd_sum(dot(d0, d0) + dot(d1, d1));
    if (simd_lane == 0u) smem_var[simd_id] = sg_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float v = (simd_lane < num_sgs) ? smem_var[simd_lane] : 0.0f;
        const float tot = simd_sum(v);
        if (simd_lane == 0u) smem_var[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = smem_var[0];

    const float4 w0 = reinterpret_cast<device const float4*>(ln_w + col_base)[0];
    const float4 w1 = reinterpret_cast<device const float4*>(ln_w + col_base)[1];
    const float4 b0 = reinterpret_cast<device const float4*>(ln_b + col_base)[0];
    const float4 b1 = reinterpret_cast<device const float4*>(ln_b + col_base)[1];
    const float4 y0 = fma(d0 * inv_std, w0, b0);
    const float4 y1 = fma(d1 * inv_std, w1, b1);

    float v[8];
    v[0] = y0.x * hadamard_sign_f32(col_base + 0u, p.seed);
    v[1] = y0.y * hadamard_sign_f32(col_base + 1u, p.seed);
    v[2] = y0.z * hadamard_sign_f32(col_base + 2u, p.seed);
    v[3] = y0.w * hadamard_sign_f32(col_base + 3u, p.seed);
    v[4] = y1.x * hadamard_sign_f32(col_base + 4u, p.seed);
    v[5] = y1.y * hadamard_sign_f32(col_base + 5u, p.seed);
    v[6] = y1.z * hadamard_sign_f32(col_base + 6u, p.seed);
    v[7] = y1.w * hadamard_sign_f32(col_base + 7u, p.seed);
    fwht256_simd32(v, simd_lane);

    float amax = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) amax = max(amax, fabs(v[j]));
    const float sg_a = simd_max(amax);
    if (simd_lane == 0u) smem_amax[simd_id] = sg_a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        const float va = (simd_lane < num_sgs) ? smem_amax[simd_lane] : 0.0f;
        const float row_amax = simd_max(va);
        if (simd_lane == 0u) {
            smem_amax[0] = refract_safe_inv_scale_i8(row_amax);
            out_scales[row] = (row_amax > 0.0f) ? (row_amax / 127.0f) : 1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_s = smem_amax[0];

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        out_i8[row_base + col_base + j] = char(clamp(rint(v[j] * inv_s), -127.0f, 127.0f));
    }
}

// Fused Vision Exact GELU + signed FWHT-256 + I8-PC quantize (saves 2.9 GB DRAM traffic on 50L dff_v=8960!)
// Grid = (rows, 1, 1), TG = (num_sgs * 32, 1, 1) where num_sgs = ceil(num_blocks / 3) <= 32
kernel void muse_vision_gelu_fwht_i8_pc(
    device const float* in_buf [[buffer(0)]],
    device char* out_i8 [[buffer(1)]],
    device float* out_scales [[buffer(2)]],
    constant MuseSiluFwhtParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]]
) {
    if (row >= p.seq_len) return;
    const ulong row_base = ulong(row) * ulong(p.dim);
    const uint b0 = simd_id * 3u;
    const float k = 0.7071067811865475244f;

    float v0[8], v1[8], v2[8];
    float local_amax = 0.0f;

    if (b0 < p.num_blocks) {
        const uint col_base = b0 * 256u + simd_lane * 8u;
        const float4 a = reinterpret_cast<device const float4*>(in_buf + row_base + col_base)[0];
        const float4 b = reinterpret_cast<device const float4*>(in_buf + row_base + col_base)[1];
        const float4 ga = 0.5f * a * (float4(1.0f) + float4(erf_approx(a.x * k), erf_approx(a.y * k), erf_approx(a.z * k), erf_approx(a.w * k)));
        const float4 gb = 0.5f * b * (float4(1.0f) + float4(erf_approx(b.x * k), erf_approx(b.y * k), erf_approx(b.z * k), erf_approx(b.w * k)));
        v0[0] = ga.x * hadamard_sign_f32(col_base + 0u, p.seed);
        v0[1] = ga.y * hadamard_sign_f32(col_base + 1u, p.seed);
        v0[2] = ga.z * hadamard_sign_f32(col_base + 2u, p.seed);
        v0[3] = ga.w * hadamard_sign_f32(col_base + 3u, p.seed);
        v0[4] = gb.x * hadamard_sign_f32(col_base + 4u, p.seed);
        v0[5] = gb.y * hadamard_sign_f32(col_base + 5u, p.seed);
        v0[6] = gb.z * hadamard_sign_f32(col_base + 6u, p.seed);
        v0[7] = gb.w * hadamard_sign_f32(col_base + 7u, p.seed);
        fwht256_simd32(v0, simd_lane);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) local_amax = max(local_amax, fabs(v0[j]));
    }
    if (b0 + 1u < p.num_blocks) {
        const uint col_base = (b0 + 1u) * 256u + simd_lane * 8u;
        const float4 a = reinterpret_cast<device const float4*>(in_buf + row_base + col_base)[0];
        const float4 b = reinterpret_cast<device const float4*>(in_buf + row_base + col_base)[1];
        const float4 ga = 0.5f * a * (float4(1.0f) + float4(erf_approx(a.x * k), erf_approx(a.y * k), erf_approx(a.z * k), erf_approx(a.w * k)));
        const float4 gb = 0.5f * b * (float4(1.0f) + float4(erf_approx(b.x * k), erf_approx(b.y * k), erf_approx(b.z * k), erf_approx(b.w * k)));
        v1[0] = ga.x * hadamard_sign_f32(col_base + 0u, p.seed);
        v1[1] = ga.y * hadamard_sign_f32(col_base + 1u, p.seed);
        v1[2] = ga.z * hadamard_sign_f32(col_base + 2u, p.seed);
        v1[3] = ga.w * hadamard_sign_f32(col_base + 3u, p.seed);
        v1[4] = gb.x * hadamard_sign_f32(col_base + 4u, p.seed);
        v1[5] = gb.y * hadamard_sign_f32(col_base + 5u, p.seed);
        v1[6] = gb.z * hadamard_sign_f32(col_base + 6u, p.seed);
        v1[7] = gb.w * hadamard_sign_f32(col_base + 7u, p.seed);
        fwht256_simd32(v1, simd_lane);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) local_amax = max(local_amax, fabs(v1[j]));
    }
    if (b0 + 2u < p.num_blocks) {
        const uint col_base = (b0 + 2u) * 256u + simd_lane * 8u;
        const float4 a = reinterpret_cast<device const float4*>(in_buf + row_base + col_base)[0];
        const float4 b = reinterpret_cast<device const float4*>(in_buf + row_base + col_base)[1];
        const float4 ga = 0.5f * a * (float4(1.0f) + float4(erf_approx(a.x * k), erf_approx(a.y * k), erf_approx(a.z * k), erf_approx(a.w * k)));
        const float4 gb = 0.5f * b * (float4(1.0f) + float4(erf_approx(b.x * k), erf_approx(b.y * k), erf_approx(b.z * k), erf_approx(b.w * k)));
        v2[0] = ga.x * hadamard_sign_f32(col_base + 0u, p.seed);
        v2[1] = ga.y * hadamard_sign_f32(col_base + 1u, p.seed);
        v2[2] = ga.z * hadamard_sign_f32(col_base + 2u, p.seed);
        v2[3] = ga.w * hadamard_sign_f32(col_base + 3u, p.seed);
        v2[4] = gb.x * hadamard_sign_f32(col_base + 4u, p.seed);
        v2[5] = gb.y * hadamard_sign_f32(col_base + 5u, p.seed);
        v2[6] = gb.z * hadamard_sign_f32(col_base + 6u, p.seed);
        v2[7] = gb.w * hadamard_sign_f32(col_base + 7u, p.seed);
        fwht256_simd32(v2, simd_lane);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) local_amax = max(local_amax, fabs(v2[j]));
    }

    threadgroup float sg_amax[32];
    const float my_sg = simd_max(local_amax);
    if (simd_lane == 0u) sg_amax[simd_id] = my_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float v = (simd_lane < num_sgs) ? sg_amax[simd_lane] : 0.0f;
        const float row_amax = simd_max(v);
        if (simd_lane == 0u) {
            sg_amax[0] = refract_safe_inv_scale_i8(row_amax);
            out_scales[row] = (row_amax > 0.0f) ? (row_amax / 127.0f) : 1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_s = sg_amax[0];

    if (b0 < p.num_blocks) {
        const uint col_base = b0 * 256u + simd_lane * 8u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) out_i8[row_base + col_base + j] = char(clamp(rint(v0[j] * inv_s), -127.0f, 127.0f));
    }
    if (b0 + 1u < p.num_blocks) {
        const uint col_base = (b0 + 1u) * 256u + simd_lane * 8u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) out_i8[row_base + col_base + j] = char(clamp(rint(v1[j] * inv_s), -127.0f, 127.0f));
    }
    if (b0 + 2u < p.num_blocks) {
        const uint col_base = (b0 + 2u) * 256u + simd_lane * 8u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) out_i8[row_base + col_base + j] = char(clamp(rint(v2[j] * inv_s), -127.0f, 127.0f));
    }
}

kernel void muse_vision_gelu_exact_f32(
    device float* x [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint idx = gid << 2;
    if (idx + 3u < count) {
        device float4* x4 = reinterpret_cast<device float4*>(x + ulong(idx));
        const float4 v = *x4;
        const float k = 0.7071067811865475244f;
        *x4 = 0.5f * v * (float4(1.0f) + float4(
            erf_approx(v.x * k), erf_approx(v.y * k), erf_approx(v.z * k), erf_approx(v.w * k)));
    } else {
        for (uint i = idx; i < count && i < idx + 4u; ++i) {
            float v = x[ulong(i)];
            x[ulong(i)] = 0.5f * v * (1.0f + erf_approx(v * 0.7071067811865475244f));
        }
    }
}

kernel void muse_add_inplace_f32(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint idx = gid << 2;
    if (idx + 3u < count) {
        *reinterpret_cast<device float4*>(dst + ulong(idx)) += *reinterpret_cast<device const float4*>(src + ulong(idx));
    } else {
        for (uint i = idx; i < count && i < idx + 4u; ++i) {
            dst[ulong(i)] += src[ulong(i)];
        }
    }
}

struct MusePixelShuffleParams {
    uint gh_m;
    uint gw_m;
    uint gw;
    uint dv;
    uint merge_size;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void muse_vision_pixel_shuffle_f32(
    device const float* src [[buffer(0)]], // [gh * gw, dv]
    device float* dst [[buffer(1)]],       // [gh_m * gw_m, merge * merge * dv]
    constant MusePixelShuffleParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint out_dim = p.merge_size * p.merge_size * p.dv;
    uint col = gid.x;
    uint tok = gid.y;
    if (tok >= p.gh_m * p.gw_m || col >= out_dim) return;

    uint br = tok / p.gw_m;
    uint bc = tok % p.gw_m;
    uint m2 = p.merge_size * p.merge_size;
    uint d = col / m2;
    uint sub = col % m2;
    uint mr = sub / p.merge_size;
    uint mc = sub % p.merge_size;
    uint pr = br * p.merge_size + mr;
    uint pc = bc * p.merge_size + mc;
    dst[ulong(tok) * ulong(out_dim) + col] = src[ulong(pr * p.gw + pc) * ulong(p.dv) + d];
}

// Scaleless RMSNorm (`perception_emb_norm`): grid = (rows, 1, 1), tg = (256, 1, 1)
kernel void muse_scaleless_rmsnorm_f32(
    device float* x [[buffer(0)]],
    constant MusePostNormParams& p [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.seq_len) return;
    ulong base = ulong(row) * ulong(p.hidden_size);
    float sum_sq = 0.0f;
    for (uint c = tid; c < p.hidden_size; c += tg_size) {
        float v = x[base + c];
        sum_sq += v * v;
    }
    threadgroup float smem[32];
    uint sg_id = tid >> 5;
    uint lane = tid & 31u;
    uint num_sgs = (tg_size + 31u) >> 5;
    float sg_s = simd_sum(sum_sq);
    if (lane == 0u) smem[sg_id] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < num_sgs) ? smem[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0u) smem[0] = rsqrt(tot / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = smem[0];
    for (uint c = tid; c < p.hidden_size; c += tg_size) {
        x[base + c] *= inv_rms;
    }
}

// ============================================================================
// 6. GPU BF16 -> HINT8-PC Converter (Signed 256-pt FWHT + Per-Channel INT8)
// ============================================================================

struct MuseConvertHint8Params {
    uint rows;
    uint cols;
    uint num_blocks;
    uint seed;
};

// Grid = (rows, 1, 1), tg = (32, 1, 1): one SIMD group transforms & quantizes one full row!
// Wait: each row has `num_blocks = cols / 256` blocks (e.g. 26 or 78 blocks), uses a scratch
// float buffer or 2 passes over blocks (pass 1: FWHT & track row amax; pass 2: FWHT & quantize)!
// Doing 2 register-resident passes uses ZERO global scratch memory and runs at full memory bandwidth!
kernel void muse_convert_bf16_to_hint8_pc(
    device const ushort* src_bf16 [[buffer(0)]],
    device char* dst_i8 [[buffer(1)]],
    device float* dst_scales [[buffer(2)]],
    constant MuseConvertHint8Params& p [[buffer(3)]],
    uint lane [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.rows) return;
    ulong row_base = ulong(row) * ulong(p.cols);

    // Pass 1: find row max-abs after signed 256-pt FWHT
    float amax = 0.0f;
    for (uint b = 0; b < p.num_blocks; ++b) {
        uint col_base = b * 256u;
        float v[8];
        for (uint j = 0; j < 8; ++j) {
            uint c = col_base + lane * 8u + j;
            v[j] = bf16_bits_to_f32(src_bf16[row_base + c]) * hadamard_sign_f32(c, p.seed);
        }
        fwht256_simd32(v, lane);
        for (uint j = 0; j < 8; ++j) {
            amax = max(amax, fabs(v[j]));
        }
    }
    amax = simd_max(amax);
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    float inv_scale = refract_safe_inv_scale_i8(amax);
    if (lane == 0u) dst_scales[row] = scale;

    // Pass 2: rotate & quantize directly to i8
    for (uint b = 0; b < p.num_blocks; ++b) {
        uint col_base = b * 256u;
        float v[8];
        for (uint j = 0; j < 8; ++j) {
            uint c = col_base + lane * 8u + j;
            v[j] = bf16_bits_to_f32(src_bf16[row_base + c]) * hadamard_sign_f32(c, p.seed);
        }
        fwht256_simd32(v, lane);
        for (uint j = 0; j < 8; ++j) {
            uint c = col_base + lane * 8u + j;
            dst_i8[row_base + c] = char(clamp(rint(v[j] * inv_scale), -127.0f, 127.0f));
        }
    }
}

// ============================================================================
// 7. GPU Speculative Penalty Application & Split-V Top-K (+ Full-Vocab SumExp)
// ============================================================================

struct MusePenEntry {
    uint token_id;
    uint count_and_prompt; // bits 0..30 = generated count, bit 31 = in_prompt
};

struct MuseDraftPenEntry {
    uint row;
    uint token_id;
    uint count_and_prompt;
    uint _pad;
};

struct MuseApplyPenaltiesParams {
    uint m;
    uint vocab_size;
    uint num_base;
    uint num_draft;
    float rep_penalty;
    float pres_penalty;
    float freq_penalty;
    uint _pad;
};

static inline void muse_apply_penalty_scalar(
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

kernel void muse_apply_penalties_verify_f32(
    device float* logits                        [[buffer(0)]],
    device const MusePenEntry* base_entries     [[buffer(1)]],
    device const MuseDraftPenEntry* draft_ents  [[buffer(2)]],
    constant MuseApplyPenaltiesParams& p        [[buffer(3)]],
    uint gid                                    [[thread_position_in_grid]])
{
    const uint total_base = p.num_base * p.m;
    if (gid < total_base) {
        const uint row = gid / p.num_base;
        const uint bi = gid - row * p.num_base;
        const MusePenEntry e = base_entries[bi];
        if (e.token_id < p.vocab_size) {
            muse_apply_penalty_scalar(
                logits + (ulong)row * (ulong)p.vocab_size + (ulong)e.token_id,
                e.count_and_prompt,
                p.rep_penalty,
                p.pres_penalty,
                p.freq_penalty);
        }
    }
    if (gid < p.num_draft) {
        const MuseDraftPenEntry de = draft_ents[gid];
        if (de.row < p.m && de.token_id < p.vocab_size) {
            muse_apply_penalty_scalar(
                logits + (ulong)de.row * (ulong)p.vocab_size + (ulong)de.token_id,
                de.count_and_prompt,
                p.rep_penalty,
                p.pres_penalty,
                p.freq_penalty);
        }
    }
}

static inline void muse_bitonic_sort_256(
    threadgroup float* v,
    threadgroup uint* id,
    uint tid)
{
    for (uint k = 2u; k <= 256u; k <<= 1) {
        if (k > 64u) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            if (tid < 128u) {
                const uint low_mask = j - 1u;
                const uint i0 = ((tid & ~low_mask) << 1) | (tid & low_mask);
                const uint i1 = i0 | j;
                const bool want_desc = ((i0 & k) == 0u);
                const float v0 = v[i0];
                const float v1 = v[i1];
                const uint id0 = id[i0];
                const uint id1 = id[i1];
                const bool v1_better = (v1 > v0) || (v1 == v0 && id1 < id0);
                if (want_desc ? v1_better : !v1_better) {
                    v[i0] = v1; v[i1] = v0;
                    id[i0] = id1; id[i1] = id0;
                }
            }
            if (j >= 64u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else if (tid < 128u) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void muse_bitonic_sort_512(
    threadgroup float* v,
    threadgroup uint* id,
    uint tid)
{
    for (uint k = 2u; k <= 512u; k <<= 1) {
        if (k > 64u) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            const uint low_mask = j - 1u;
            const uint i0 = ((tid & ~low_mask) << 1) | (tid & low_mask);
            const uint i1 = i0 | j;
            const bool want_desc = ((i0 & k) == 0u);
            const float v0 = v[i0];
            const float v1 = v[i1];
            const uint id0 = id[i0];
            const uint id1 = id[i1];
            const bool v1_better = (v1 > v0) || (v1 == v0 && id1 < id0);
            if (want_desc ? v1_better : !v1_better) {
                v[i0] = v1; v[i1] = v0;
                id[i0] = id1; id[i1] = id0;
            }
            if (j >= 64u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void muse_bitonic_sort_1024(
    threadgroup float* v,
    threadgroup uint* id,
    uint tid)
{
    for (uint k = 2u; k <= 1024u; k <<= 1) {
        if (k > 64u) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            const uint low_mask = j - 1u;
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint pt = tid + pass * 256u;
                const uint i0 = ((pt & ~low_mask) << 1) | (pt & low_mask);
                const uint i1 = i0 | j;
                const bool want_desc = ((i0 & k) == 0u);
                const float v0 = v[i0];
                const float v1 = v[i1];
                const uint id0 = id[i0];
                const uint id1 = id[i1];
                const bool v1_better = (v1 > v0) || (v1 == v0 && id1 < id0);
                if (want_desc ? v1_better : !v1_better) {
                    v[i0] = v1; v[i1] = v0;
                    id[i0] = id1; id[i1] = id0;
                }
            }
            if (j >= 64u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline float muse_logit_post_scalar(float v, float mult, float sc) {
    if (mult > 0.0f) {
        v *= mult;
        if (sc > 0.0f) v = sc * tanh(v / sc);
    }
    return v;
}

static inline float4 muse_logit_post_vec4(float4 v, float mult, float sc) {
    if (mult > 0.0f) {
        v *= mult;
        if (sc > 0.0f) v = sc * tanh(v / sc);
    }
    return v;
}

struct MuseTopKSplitVParams {
    uint m;
    uint vocab_size;
    uint top_k;      // 1..128
    uint num_splits; // 8
};

kernel void muse_topk_splitv_stage1_f32(
    device const float* logits       [[buffer(0)]],
    device uint* part_ids            [[buffer(1)]],
    device float* part_vals          [[buffer(2)]],
    device uint* part_flags          [[buffer(3)]],
    constant MuseTopKSplitVParams& p [[buffer(4)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint split = tg_id.x;
    const uint row = tg_id.y;
    const uint K = p.top_k;
    if (row >= p.m || split >= p.num_splits || K == 0u || K > 128u) return;

    const uint chunk = ((p.vocab_size + p.num_splits - 1u) / p.num_splits + 3u) & ~3u;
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

    float t_max_v = -INFINITY;
    uint t_max_id = 0xffffffffu;
    uint local_nf = 0u;
    const uint n4_beg = v_beg >> 2;
    const uint n4_end = v_end >> 2;
    device const float4* src4 = reinterpret_cast<device const float4*>(src);
    for (uint i = n4_beg + tid; i < n4_end; i += 256u) {
        const float4 lv = src4[i];
        const uint c = i << 2;
        if (!isfinite(lv.x) || !isfinite(lv.y) || !isfinite(lv.z) || !isfinite(lv.w)) {
            local_nf = 1u;
        } else {
            if (lv.x > t_max_v || (lv.x == t_max_v && c < t_max_id)) { t_max_v = lv.x; t_max_id = c; }
            if (lv.y > t_max_v || (lv.y == t_max_v && (c + 1u) < t_max_id)) { t_max_v = lv.y; t_max_id = c + 1u; }
            if (lv.z > t_max_v || (lv.z == t_max_v && (c + 2u) < t_max_id)) { t_max_v = lv.z; t_max_id = c + 2u; }
            if (lv.w > t_max_v || (lv.w == t_max_v && (c + 3u) < t_max_id)) { t_max_v = lv.w; t_max_id = c + 3u; }
        }
    }
    for (uint v = (n4_end << 2) + tid; v < v_end; v += 256u) {
        const float lv = src[v];
        if (!isfinite(lv)) {
            local_nf = 1u;
        } else if (lv > t_max_v || (lv == t_max_v && v < t_max_id)) {
            t_max_v = lv;
            t_max_id = v;
        }
    }

    threadgroup uint tg_nf[8];
    threadgroup atomic_uint cand_cnt;
    threadgroup float cand_v[1024];
    threadgroup uint cand_id[1024];

    const uint sg_nf = simd_max(local_nf);
    if (simd_lane == 0u) tg_nf[simd_id] = sg_nf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint any_nf = tg_nf[0] | tg_nf[1] | tg_nf[2] | tg_nf[3] | tg_nf[4] | tg_nf[5] | tg_nf[6] | tg_nf[7];
    if (any_nf != 0u) {
        if (tid == 0u) part_flags[row * p.num_splits + split] = 1u;
        return;
    }

    cand_v[tid] = t_max_v;
    cand_id[tid] = t_max_id;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    muse_bitonic_sort_256(cand_v, cand_id, tid);

    const uint k_bound = min(K, min(256u, v_end - v_beg));
    const float cutoff_v = cand_v[k_bound - 1u];
    const uint cutoff_id = cand_id[k_bound - 1u];

    if (tid == 0u) atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = n4_beg + tid; i < n4_end; i += 256u) {
        const float4 lv = src4[i];
        const uint c = i << 2;
        if (max(max(lv.x, lv.y), max(lv.z, lv.w)) >= cutoff_v) {
            if (lv.x > cutoff_v || (lv.x == cutoff_v && c <= cutoff_id)) {
                const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                if (idx < 1024u) { cand_v[idx] = lv.x; cand_id[idx] = c; }
            }
            if (lv.y > cutoff_v || (lv.y == cutoff_v && (c + 1u) <= cutoff_id)) {
                const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                if (idx < 1024u) { cand_v[idx] = lv.y; cand_id[idx] = c + 1u; }
            }
            if (lv.z > cutoff_v || (lv.z == cutoff_v && (c + 2u) <= cutoff_id)) {
                const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                if (idx < 1024u) { cand_v[idx] = lv.z; cand_id[idx] = c + 2u; }
            }
            if (lv.w > cutoff_v || (lv.w == cutoff_v && (c + 3u) <= cutoff_id)) {
                const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                if (idx < 1024u) { cand_v[idx] = lv.w; cand_id[idx] = c + 3u; }
            }
        }
    }
    for (uint v = (n4_end << 2) + tid; v < v_end; v += 256u) {
        const float lv = src[v];
        if (lv > cutoff_v || (lv == cutoff_v && v <= cutoff_id)) {
            const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
            if (idx < 1024u) { cand_v[idx] = lv; cand_id[idx] = v; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_cands = atomic_load_explicit(&cand_cnt, memory_order_relaxed);
    if (total_cands > 1024u) {
        if (tid == 0u) part_flags[row * p.num_splits + split] = 2u;
        return;
    }
    if (tid == 0u) part_flags[row * p.num_splits + split] = 0u;

    if (total_cands <= 512u) {
        if (tid >= total_cands) { cand_v[tid] = -INFINITY; cand_id[tid] = 0xffffffffu; }
        if (tid + 256u >= total_cands) { cand_v[tid + 256u] = -INFINITY; cand_id[tid + 256u] = 0xffffffffu; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        muse_bitonic_sort_512(cand_v, cand_id, tid);
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint idx = tid + j * 256u;
            if (idx >= total_cands) { cand_v[idx] = -INFINITY; cand_id[idx] = 0xffffffffu; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        muse_bitonic_sort_1024(cand_v, cand_id, tid);
    }

    if (tid < K) {
        part_ids[out_base + tid] = cand_id[tid];
        part_vals[out_base + tid] = cand_v[tid];
    }
}

kernel void muse_topk_splitv_stage2_f32(
    device const uint* part_ids      [[buffer(0)]],
    device const float* part_vals    [[buffer(1)]],
    device const uint* part_flags    [[buffer(2)]],
    device uint* out_ids             [[buffer(3)]],
    device float* out_vals           [[buffer(4)]],
    device uint* out_flags           [[buffer(5)]],
    constant MuseTopKSplitVParams& p [[buffer(6)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.y;
    const uint K = p.top_k;
    if (row >= p.m || K == 0u || K > 128u) return;

    uint flags = 0u;
    for (uint s = 0u; s < p.num_splits; ++s) {
        flags |= part_flags[row * p.num_splits + s];
    }
    if (tid == 0u) out_flags[row] = flags;
    if (flags != 0u) return;

    const uint total = p.num_splits * K;
    const ulong in_base = (ulong)row * (ulong)total;
    const ulong out_base = (ulong)row * (ulong)K;

    threadgroup float cand_v[1024];
    threadgroup uint cand_id[1024];
    if (total <= 512u) {
        cand_v[tid] = (tid < total) ? part_vals[in_base + tid] : -INFINITY;
        cand_id[tid] = (tid < total) ? part_ids[in_base + tid] : 0xffffffffu;
        cand_v[tid + 256u] = (tid + 256u < total) ? part_vals[in_base + tid + 256u] : -INFINITY;
        cand_id[tid + 256u] = (tid + 256u < total) ? part_ids[in_base + tid + 256u] : 0xffffffffu;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        muse_bitonic_sort_512(cand_v, cand_id, tid);
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint idx = tid + j * 256u;
            cand_v[idx] = (idx < total) ? part_vals[in_base + idx] : -INFINITY;
            cand_id[idx] = (idx < total) ? part_ids[in_base + idx] : 0xffffffffu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        muse_bitonic_sort_1024(cand_v, cand_id, tid);
    }

    if (tid < K) {
        out_ids[out_base + tid] = cand_id[tid];
        out_vals[out_base + tid] = cand_v[tid];
    }
}

struct MuseTopKSplitVStatsParams {
    uint m;
    uint vocab_size;
    uint top_k;      // 1..128
    uint num_splits; // 8
    float inv_temp;  // 1.0 / temperature
    float output_mult; // > 0 => fuse softcap * tanh(v * output_mult / softcap) in-register; <= 0 => logits already post-processed
    float softcap;
    uint _pad0;
};

kernel void muse_topk_splitv_stats_stage1_f32(
    device const float* logits            [[buffer(0)]],
    device uint* part_ids                 [[buffer(1)]],
    device float* part_vals               [[buffer(2)]],
    device uint* part_flags               [[buffer(3)]],
    device float* part_max                [[buffer(4)]],
    device float* part_sum_exp            [[buffer(5)]],
    constant MuseTopKSplitVStatsParams& p [[buffer(6)]],
    uint2 tg_id                           [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint simd_lane                        [[thread_index_in_simdgroup]],
    uint simd_id                          [[simdgroup_index_in_threadgroup]])
{
    const uint split = tg_id.x;
    const uint row = tg_id.y;
    const uint K = p.top_k;
    if (row >= p.m || split >= p.num_splits || K == 0u || K > 128u) return;

    const uint chunk = ((p.vocab_size + p.num_splits - 1u) / p.num_splits + 3u) & ~3u;
    const uint v_beg = split * chunk;
    const uint v_end = min(v_beg + chunk, p.vocab_size);
    const ulong out_base = ((ulong)row * (ulong)p.num_splits + (ulong)split) * (ulong)K;

    if (v_beg >= v_end) {
        if (tid == 0u) {
            part_flags[row * p.num_splits + split] = 0u;
            part_max[row * p.num_splits + split] = -INFINITY;
            part_sum_exp[row * p.num_splits + split] = 0.0f;
        }
        for (uint r = tid; r < K; r += 256u) {
            part_ids[out_base + r] = 0xffffffffu;
            part_vals[out_base + r] = -INFINITY;
        }
        return;
    }

    device const float* src = logits + (ulong)row * (ulong)p.vocab_size;

    float t_max_v = -INFINITY;
    uint t_max_id = 0xffffffffu;
    uint local_nf = 0u;
    const uint n4_beg = v_beg >> 2;
    const uint n4_end = v_end >> 2;
    device const float4* src4 = reinterpret_cast<device const float4*>(src);
    for (uint i = n4_beg + tid; i < n4_end; i += 256u) {
        const float4 lv = src4[i];
        const uint c = i << 2;
        if (!isfinite(lv.x) || !isfinite(lv.y) || !isfinite(lv.z) || !isfinite(lv.w)) {
            local_nf = 1u;
        } else {
            if (lv.x > t_max_v || (lv.x == t_max_v && c < t_max_id)) { t_max_v = lv.x; t_max_id = c; }
            if (lv.y > t_max_v || (lv.y == t_max_v && (c + 1u) < t_max_id)) { t_max_v = lv.y; t_max_id = c + 1u; }
            if (lv.z > t_max_v || (lv.z == t_max_v && (c + 2u) < t_max_id)) { t_max_v = lv.z; t_max_id = c + 2u; }
            if (lv.w > t_max_v || (lv.w == t_max_v && (c + 3u) < t_max_id)) { t_max_v = lv.w; t_max_id = c + 3u; }
        }
    }
    for (uint v = (n4_end << 2) + tid; v < v_end; v += 256u) {
        const float lv = src[v];
        if (!isfinite(lv)) {
            local_nf = 1u;
        } else if (lv > t_max_v || (lv == t_max_v && v < t_max_id)) {
            t_max_v = lv;
            t_max_id = v;
        }
    }

    threadgroup uint tg_nf[8];
    threadgroup float red_se[8];
    threadgroup atomic_uint cand_cnt;
    threadgroup float cand_v[1024];
    threadgroup uint cand_id[1024];

    const uint sg_nf = simd_max(local_nf);
    if (simd_lane == 0u) tg_nf[simd_id] = sg_nf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint any_nf = tg_nf[0] | tg_nf[1] | tg_nf[2] | tg_nf[3] | tg_nf[4] | tg_nf[5] | tg_nf[6] | tg_nf[7];
    if (any_nf != 0u) {
        if (tid == 0u) {
            part_flags[row * p.num_splits + split] = 1u;
            part_max[row * p.num_splits + split] = -INFINITY;
            part_sum_exp[row * p.num_splits + split] = 0.0f;
        }
        return;
    }

    cand_v[tid] = t_max_v;
    cand_id[tid] = t_max_id;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    muse_bitonic_sort_256(cand_v, cand_id, tid);

    const uint k_bound = min(K, min(256u, v_end - v_beg));
    const float split_max = muse_logit_post_scalar(cand_v[0], p.output_mult, p.softcap);
    const float cutoff_post = muse_logit_post_scalar(cand_v[k_bound - 1u], p.output_mult, p.softcap);
    const uint cutoff_id = cand_id[k_bound - 1u];

    if (tid == 0u) atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_temp_log2e = p.inv_temp * M_LOG2E_F;
    const bool apply_post = (p.output_mult > 0.0f);
    float local_se = 0.0f;
    for (uint i = n4_beg + tid; i < n4_end; i += 256u) {
        const float4 raw4 = src4[i];
        const float4 lv = apply_post ? muse_logit_post_vec4(raw4, p.output_mult, p.softcap) : raw4;
        const float4 ex = exp2((lv - split_max) * inv_temp_log2e);
        local_se += (ex.x + ex.y) + (ex.z + ex.w);
        if (max(max(lv.x, lv.y), max(lv.z, lv.w)) >= cutoff_post) {
            const uint c = i << 2;
            if (lv.x > cutoff_post || (lv.x == cutoff_post && (apply_post || c <= cutoff_id))) {
                const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                if (idx < 1024u) { cand_v[idx] = lv.x; cand_id[idx] = c; }
            }
            if (lv.y > cutoff_post || (lv.y == cutoff_post && (apply_post || (c + 1u) <= cutoff_id))) {
                const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                if (idx < 1024u) { cand_v[idx] = lv.y; cand_id[idx] = c + 1u; }
            }
            if (lv.z > cutoff_post || (lv.z == cutoff_post && (apply_post || (c + 2u) <= cutoff_id))) {
                const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                if (idx < 1024u) { cand_v[idx] = lv.z; cand_id[idx] = c + 2u; }
            }
            if (lv.w > cutoff_post || (lv.w == cutoff_post && (apply_post || (c + 3u) <= cutoff_id))) {
                const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                if (idx < 1024u) { cand_v[idx] = lv.w; cand_id[idx] = c + 3u; }
            }
        }
    }
    for (uint v = (n4_end << 2) + tid; v < v_end; v += 256u) {
        const float lv = apply_post ? muse_logit_post_scalar(src[v], p.output_mult, p.softcap) : src[v];
        local_se += exp2((lv - split_max) * inv_temp_log2e);
        if (lv > cutoff_post || (lv == cutoff_post && (apply_post || v <= cutoff_id))) {
            const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
            if (idx < 1024u) { cand_v[idx] = lv; cand_id[idx] = v; }
        }
    }
    const float sg_se = simd_sum(local_se);
    if (simd_lane == 0u) red_se[simd_id] = sg_se;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        part_max[row * p.num_splits + split] = split_max;
        part_sum_exp[row * p.num_splits + split] =
            (red_se[0] + red_se[1]) + (red_se[2] + red_se[3]) + (red_se[4] + red_se[5]) + (red_se[6] + red_se[7]);
    }

    const uint total_cands = atomic_load_explicit(&cand_cnt, memory_order_relaxed);
    if (total_cands > 1024u) {
        if (tid == 0u) part_flags[row * p.num_splits + split] = 2u;
        return;
    }
    if (tid == 0u) part_flags[row * p.num_splits + split] = 0u;

    if (total_cands <= 512u) {
        if (tid >= total_cands) { cand_v[tid] = -INFINITY; cand_id[tid] = 0xffffffffu; }
        if (tid + 256u >= total_cands) { cand_v[tid + 256u] = -INFINITY; cand_id[tid + 256u] = 0xffffffffu; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        muse_bitonic_sort_512(cand_v, cand_id, tid);
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint idx = tid + j * 256u;
            if (idx >= total_cands) { cand_v[idx] = -INFINITY; cand_id[idx] = 0xffffffffu; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        muse_bitonic_sort_1024(cand_v, cand_id, tid);
    }

    if (tid < K) {
        part_ids[out_base + tid] = cand_id[tid];
        part_vals[out_base + tid] = cand_v[tid];
    }
}

kernel void muse_topk_splitv_stats_stage2_f32(
    device const uint* part_ids           [[buffer(0)]],
    device const float* part_vals         [[buffer(1)]],
    device const uint* part_flags         [[buffer(2)]],
    device const float* part_max          [[buffer(3)]],
    device const float* part_sum_exp      [[buffer(4)]],
    device uint* out_ids                  [[buffer(5)]],
    device float* out_vals                [[buffer(6)]],
    device uint* out_flags                [[buffer(7)]],
    device float* out_sum_exp             [[buffer(8)]],
    constant MuseTopKSplitVStatsParams& p [[buffer(9)]],
    uint2 tg_id                           [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint simd_lane                        [[thread_index_in_simdgroup]],
    uint simd_id                          [[simdgroup_index_in_threadgroup]])
{
    const uint row = tg_id.y;
    const uint K = p.top_k;
    if (row >= p.m || K == 0u || K > 128u) return;

    uint flags = 0u;
    for (uint s = 0u; s < p.num_splits; ++s) {
        flags |= part_flags[row * p.num_splits + s];
    }
    if (tid == 0u) {
        out_flags[row] = flags;
        if (flags != 0u) out_sum_exp[row] = 0.0f;
    }
    if (flags != 0u) return;

    const uint total = p.num_splits * K;
    const ulong in_base = (ulong)row * (ulong)total;
    const ulong out_base = (ulong)row * (ulong)K;

    threadgroup float cand_v[1024];
    threadgroup uint cand_id[1024];
    if (total <= 512u) {
        cand_v[tid] = (tid < total) ? part_vals[in_base + tid] : -INFINITY;
        cand_id[tid] = (tid < total) ? part_ids[in_base + tid] : 0xffffffffu;
        cand_v[tid + 256u] = (tid + 256u < total) ? part_vals[in_base + tid + 256u] : -INFINITY;
        cand_id[tid + 256u] = (tid + 256u < total) ? part_ids[in_base + tid + 256u] : 0xffffffffu;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        muse_bitonic_sort_512(cand_v, cand_id, tid);
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint idx = tid + j * 256u;
            cand_v[idx] = (idx < total) ? part_vals[in_base + idx] : -INFINITY;
            cand_id[idx] = (idx < total) ? part_ids[in_base + idx] : 0xffffffffu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        muse_bitonic_sort_1024(cand_v, cand_id, tid);
    }

    if (tid < K) {
        out_ids[out_base + tid] = cand_id[tid];
        out_vals[out_base + tid] = cand_v[tid];
    }
    if (tid == 0u) {
        const float gmax = cand_v[0];
        float total_se = 0.0f;
        for (uint s = 0u; s < p.num_splits; ++s) {
            const float sm = part_max[row * p.num_splits + s];
            const float se = part_sum_exp[row * p.num_splits + s];
            if (se > 0.0f) {
                total_se += se * exp2((sm - gmax) * (p.inv_temp * M_LOG2E_F));
            }
        }
        out_sum_exp[row] = total_se;
    }
}

// ============================================================================
// Exact Tile-Skipping GPU Top-K + Sum-Exp Reduction (Stage 2 of Fused Creative LM Head)
// Consumes per-tile `(tile_max, tile_sum_exp)` emitted during `lm_head`, computes exact
// `(global_max, global_sum_exp)` and the exact K-th largest `tile_max` lower bound,
// and reads <2% of `logits` (100% mathematically exact; zero extra full-vocab scans!).
// Grid: (1, M, 1), TG: (256, 1, 1).
// ============================================================================

struct MuseTopKFromTilesStatsParams {
    uint m;
    uint vocab_size;
    uint top_k;       // 1..128
    uint num_tiles_n; // ceil(vocab_size / tile_n)
    uint tile_n;      // 32 or 64
    float inv_temp;
    uint _pad0;
    uint _pad1;
};

kernel void muse_topk_from_tiles_stats_f32(
    device const float* logits               [[buffer(0)]],
    device const float* tile_max             [[buffer(1)]],
    device const float* tile_sum_exp         [[buffer(2)]],
    device uint* out_ids                     [[buffer(3)]],
    device float* out_vals                   [[buffer(4)]],
    device uint* out_flags                   [[buffer(5)]],
    device float* out_sum_exp                [[buffer(6)]],
    constant MuseTopKFromTilesStatsParams& p [[buffer(7)]],
    uint2 tg_id                              [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_index_in_threadgroup]],
    uint simd_lane                           [[thread_index_in_simdgroup]],
    uint simd_id                             [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id.y;
    const uint K = p.top_k;
    if (row >= p.m || K == 0u || K > 128u || p.num_tiles_n == 0u) return;

    const ulong tile_base = (ulong)row * (ulong)p.num_tiles_n;
    device const float* tmax_row = tile_max + tile_base;
    device const float* tse_row = tile_sum_exp + tile_base;
    device const float* src = logits + (ulong)row * (ulong)p.vocab_size;

    float t_best_v = -INFINITY;
    uint local_nf = 0u;
    for (uint t = tid; t < p.num_tiles_n; t += 256u) {
        const float tm = tmax_row[t];
        if (!isfinite(tm)) {
            local_nf = 1u;
        } else if (tm > t_best_v) {
            t_best_v = tm;
        }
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
        return;
    }

    cand_v[tid] = t_best_v;
    cand_id[tid] = tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    muse_bitonic_sort_256(cand_v, cand_id, tid);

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
        if (tse > 0.0f) {
            local_se += tse * exp2((tm - gmax) * inv_temp_log2e);
        }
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
            (red_se[0] + red_se[1]) + (red_se[2] + red_se[3]) + (red_se[4] + red_se[5]) + (red_se[6] + red_se[7]);
    }

    const uint num_surv = atomic_load_explicit(&surv_cnt, memory_order_relaxed);
    if (num_surv > 1024u) {
        if (tid == 0u) out_flags[row] = 2u;
        return;
    }

    float cutoff_lb = lb0;
    uint num_tight = num_surv;
    if (num_surv > K) {
        if (num_surv <= 512u) {
            if (tid >= num_surv) { surv_max[tid] = -INFINITY; surv_idx[tid] = 0xffffffffu; }
            if (tid + 256u >= num_surv) { surv_max[tid + 256u] = -INFINITY; surv_idx[tid + 256u] = 0xffffffffu; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            muse_bitonic_sort_512(surv_max, surv_idx, tid);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const uint idx = tid + j * 256u;
                if (idx >= num_surv) { surv_max[idx] = -INFINITY; surv_idx[idx] = 0xffffffffu; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            muse_bitonic_sort_1024(surv_max, surv_idx, tid);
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
        if (tid == 0u) out_flags[row] = 2u;
        return;
    }

    if (total_cands <= 512u) {
        if (tid >= total_cands) { cand_v[tid] = -INFINITY; cand_id[tid] = 0xffffffffu; }
        if (tid + 256u >= total_cands) { cand_v[tid + 256u] = -INFINITY; cand_id[tid + 256u] = 0xffffffffu; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        muse_bitonic_sort_512(cand_v, cand_id, tid);
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint idx = tid + j * 256u;
            if (idx >= total_cands) { cand_v[idx] = -INFINITY; cand_id[idx] = 0xffffffffu; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        muse_bitonic_sort_1024(cand_v, cand_id, tid);
    }

    if (tid == 0u) out_flags[row] = 0u;
    if (tid < K) {
        const ulong out_base = (ulong)row * (ulong)K;
        out_ids[out_base + tid] = cand_id[tid];
        out_vals[out_base + tid] = cand_v[tid];
    }
}
