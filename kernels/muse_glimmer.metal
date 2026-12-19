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
            const float inv_ks = (ka > 0.0f) ? (127.0f / ka) : 0.0f;
            const float inv_vs = (va > 0.0f) ? (127.0f / va) : 0.0f;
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
                const float w = exp(partial_m[base_ml + sp] - m_max);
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
        if (l_sp > 0.0f) l_sum += l_sp * exp(partial_m[base_ml + sp] - m_max);
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint j = lane; j < hd; j += 32u) {
        float acc = 0.0f;
        for (uint sp = 0; sp < p.num_splits; ++sp) {
            const float l_sp = partial_l[base_ml + sp];
            if (l_sp > 0.0f) {
                const float w = exp(partial_m[base_ml + sp] - m_max);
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
        const float sc = float(i8_scales[tok_idx * 2ul + ulong(simd_lane >> 4)]);
        device const packed_char4* v4 = reinterpret_cast<device const packed_char4*>(i8_ptr + tok_idx * 128ul);
        return half4(float4(char4(v4[simd_lane])) * sc);
    } else {
        const half2 sm = q4_scales[tok_idx * 4ul + ulong(simd_lane >> 3)];
        const ushort pk = reinterpret_cast<device const ushort*>(q4_ptr + tok_idx * 64ul)[simd_lane];
        const float4 qv = float4(
            float(pk & 0xFu),
            float((pk >> 4) & 0xFu),
            float((pk >> 8) & 0xFu),
            float((pk >> 12) & 0xFu));
        return half4(fma(qv, float(sm.x), float(sm.y)));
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
    const uint tiles_per_split = (total_tiles + num_splits - 1u) / num_splits;
    const uint ti_begin = split_id * tiles_per_split;
    const uint ti_end = min(total_tiles, ti_begin + tiles_per_split);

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
#endif

// ============================================================================
// 3c. Vectorized Single-Pass Fused Split-K Reduce + Sigmoid Gate + FWHT-256
//     - F32 variant: Grid = (num_blocks, seq_len, 1), TG = (32, 1, 1) -> spreads 16 TGs across GPU at M=1!
//     - I8-PC variant: Grid = (seq_len, 1, 1), TG = (num_blocks * 32, 1, 1) -> single-pass row amax!
//     - Single-pass SiLU*Up + FWHT-256 + I8-PC quantize (eliminates 2-pass DRAM round-trip for M<=64!)
// ============================================================================

struct MuseSiluFwhtParams {
    uint seq_len;
    uint dim;
    uint num_blocks;
    uint seed;
};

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
        const float4 s0 = (g0 / (float4(1.0f) + exp(-g0))) * u0;
        const float4 s1 = (g1 / (float4(1.0f) + exp(-g1))) * u1;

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
            smem[0] = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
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
            const float w = exp(partial_m[base_ml + sp] - m_max);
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
    const float4 s0 = (a0 * inv_l) / (float4(1.0f) + exp(-g0));
    const float4 s1 = (a1 * inv_l) / (float4(1.0f) + exp(-g1));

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
            const float w = exp(partial_m[base_ml + sp] - m_max);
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
    const float4 s0 = (a0 * inv_l) / (float4(1.0f) + exp(-g0));
    const float4 s1 = (a1 * inv_l) / (float4(1.0f) + exp(-g1));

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

// Register-resident vectorized fused Post-Norm + Residual Add + Next Pre-Norm + FWHT-256 (FP32 rotated).
kernel void muse_post_norm_res_pre_norm_rot_f32(
    device float* residual [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* post_norm_w [[buffer(2)]],
    device const float* pre_norm_w [[buffer(3)]],
    device float* out_rot [[buffer(4)]],
    constant MuseFusedPostPreNormParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.seq_len || sg_id >= p.num_blocks) return;
    const ulong row_base = ulong(row) * ulong(p.hidden_size);
    const uint c0 = sg_id * 256u + lane * 8u;
    const ulong off = row_base + ulong(c0);

    const float4 b0 = *reinterpret_cast<device const float4*>(branch + off);
    const float4 b1 = *reinterpret_cast<device const float4*>(branch + off + 4ul);
    const float4 r0 = *reinterpret_cast<device const float4*>(residual + off);
    const float4 r1 = *reinterpret_cast<device const float4*>(residual + off + 4ul);
    const float4 pw0 = *reinterpret_cast<device const float4*>(post_norm_w + ulong(c0));
    const float4 pw1 = *reinterpret_cast<device const float4*>(post_norm_w + ulong(c0) + 4ul);
    const float4 nw0 = *reinterpret_cast<device const float4*>(pre_norm_w + ulong(c0));
    const float4 nw1 = *reinterpret_cast<device const float4*>(pre_norm_w + ulong(c0) + 4ul);

    threadgroup float smem_post[32];
    threadgroup float smem_pre[32];
    const float sg_sq_b = simd_sum(dot(b0, b0) + dot(b1, b1));
    if (lane == 0u) smem_post[sg_id] = sg_sq_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float v = (lane < p.num_blocks) ? smem_post[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) smem_post[0] = rsqrt(tot / float(p.hidden_size) + p.post_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_post = smem_post[0];

    const float4 h0 = fma(b0 * inv_rms_post, pw0, r0);
    const float4 h1 = fma(b1 * inv_rms_post, pw1, r1);
    *reinterpret_cast<device float4*>(residual + off) = h0;
    *reinterpret_cast<device float4*>(residual + off + 4ul) = h1;

    const float sg_sq_h = simd_sum(dot(h0, h0) + dot(h1, h1));
    if (lane == 0u) smem_pre[sg_id] = sg_sq_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float v = (lane < p.num_blocks) ? smem_pre[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) smem_pre[0] = rsqrt(tot / float(p.hidden_size) + p.pre_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_pre = smem_pre[0];

    const float4 n0 = h0 * (inv_rms_pre * nw0);
    const float4 n1 = h1 * (inv_rms_pre * nw1);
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

// Register-resident vectorized fused Post-Norm + Residual Add + Next Pre-Norm + FWHT-256 + Per-Row I8 Quantize.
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
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= p.seq_len || sg_id >= p.num_blocks) return;
    const ulong row_base = ulong(row) * ulong(p.hidden_size);
    const uint c0 = sg_id * 256u + lane * 8u;
    const ulong off = row_base + ulong(c0);

    const float4 b0 = *reinterpret_cast<device const float4*>(branch + off);
    const float4 b1 = *reinterpret_cast<device const float4*>(branch + off + 4ul);
    const float4 r0 = *reinterpret_cast<device const float4*>(residual + off);
    const float4 r1 = *reinterpret_cast<device const float4*>(residual + off + 4ul);
    const float4 pw0 = *reinterpret_cast<device const float4*>(post_norm_w + ulong(c0));
    const float4 pw1 = *reinterpret_cast<device const float4*>(post_norm_w + ulong(c0) + 4ul);
    const float4 nw0 = *reinterpret_cast<device const float4*>(pre_norm_w + ulong(c0));
    const float4 nw1 = *reinterpret_cast<device const float4*>(pre_norm_w + ulong(c0) + 4ul);

    threadgroup float smem_post[32];
    threadgroup float smem_pre[32];
    threadgroup float smem_amax[32];
    const float sg_sq_b = simd_sum(dot(b0, b0) + dot(b1, b1));
    if (lane == 0u) smem_post[sg_id] = sg_sq_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float v = (lane < p.num_blocks) ? smem_post[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) smem_post[0] = rsqrt(tot / float(p.hidden_size) + p.post_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_post = smem_post[0];

    const float4 h0 = fma(b0 * inv_rms_post, pw0, r0);
    const float4 h1 = fma(b1 * inv_rms_post, pw1, r1);
    *reinterpret_cast<device float4*>(residual + off) = h0;
    *reinterpret_cast<device float4*>(residual + off + 4ul) = h1;

    const float sg_sq_h = simd_sum(dot(h0, h0) + dot(h1, h1));
    if (lane == 0u) smem_pre[sg_id] = sg_sq_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float v = (lane < p.num_blocks) ? smem_pre[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) smem_pre[0] = rsqrt(tot / float(p.hidden_size) + p.pre_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_pre = smem_pre[0];

    const float4 n0 = h0 * (inv_rms_pre * nw0);
    const float4 n1 = h1 * (inv_rms_pre * nw1);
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

    const float4 vf0 = float4(v[0], v[1], v[2], v[3]);
    const float4 vf1 = float4(v[4], v[5], v[6], v[7]);
    const float local_amax = max(
        max(max(fabs(vf0.x), fabs(vf0.y)), max(fabs(vf0.z), fabs(vf0.w))),
        max(max(fabs(vf1.x), fabs(vf1.y)), max(fabs(vf1.z), fabs(vf1.w))));
    const float sg_amax = simd_max(local_amax);
    if (lane == 0u) smem_amax[sg_id] = sg_amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float a = (lane < p.num_blocks) ? smem_amax[lane] : 0.0f;
        const float row_amax = simd_max(a);
        if (lane == 0u) {
            out_scales[row] = row_amax / 127.0f;
            smem_amax[0] = refract_safe_inv_scale_i8(row_amax);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = smem_amax[0];

    *reinterpret_cast<device char4*>(out_i8 + off) =
        char4(clamp(rint(vf0 * inv_sc), float4(-127.0f), float4(127.0f)));
    *reinterpret_cast<device char4*>(out_i8 + off + 4ul) =
        char4(clamp(rint(vf1 * inv_sc), float4(-127.0f), float4(127.0f)));
}

struct MuseArgmaxParams {
    uint rows;
    uint vocab_size;
    uint _pad0;
    uint _pad1;
};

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
    for (uint o = tid; o < p.dv; o += tg_size) {
        float acc = 0.0f;
        ulong w_base = ulong(o) * ulong(p.patch_in);
        for (uint k = 0; k < p.patch_in; ++k) {
            acc += float(patch_w[w_base + k]) * patches[p_in_base + k];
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
    for (uint c = tid; c < p.dim; c += tg_size) sum += x[base + c];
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
    for (uint c = tid; c < p.dim; c += tg_size) {
        float d = x[base + c] - mean;
        var_sum += d * d;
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

    for (uint c = tid; c < p.dim; c += tg_size) {
        y[base + c] = (x[base + c] - mean) * inv_std * w[c] + b[c];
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
        float cw = cos(ang_w);
        float sw = sin(ang_w);
        float qw0 = q_buf[off + i];
        float qw1 = q_buf[off + i + half_hd];
        q_buf[off + i] = qw0 * cw - qw1 * sw;
        q_buf[off + i + half_hd] = qw0 * sw + qw1 * cw;
        float kw0 = k_buf[off + i];
        float kw1 = k_buf[off + i + half_hd];
        k_buf[off + i] = kw0 * cw - kw1 * sw;
        k_buf[off + i + half_hd] = kw0 * sw + kw1 * cw;

        float ang_h = ph * inv_f;
        float ch = cos(ang_h);
        float sh = sin(ang_h);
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

kernel void muse_vision_gelu_exact_f32(
    device float* x [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float v = x[gid];
    x[gid] = 0.5f * v * (1.0f + erf_approx(v * 0.7071067811865475244f));
}

kernel void muse_add_inplace_f32(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] += src[gid];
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
