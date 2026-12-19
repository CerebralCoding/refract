#include <metal_stdlib>
using namespace metal;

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
    for (uint c = tid; c < p.hidden_size; c += tg_size) {
        uint g = c >> 6;
        float s = bf16_bits_to_f32(scales_bf16[g_base + g]);
        float b = bf16_bits_to_f32(biases_bf16[g_base + g]);
        float v = float(w_u8[w_base + c]) * s + b;
        out_h[o_base + c] = v;
        sum_sq += v * v;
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

    for (uint c = tid; c < p.hidden_size; c += tg_size) {
        out_h[o_base + c] *= inv_rms;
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

// ============================================================================
// 2. Fused QK Scaleless RMSNorm + qk_scale_factor + Optional Half-Split RoPE + KV Write
// ============================================================================

struct MuseQkRopeKvParams {
    uint seq_len;
    uint start_pos;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint kv_cap;        // ring size (sliding_window) for SWA, or padded max_seq for global
    uint is_sliding;    // 1 = circular ring (pos % kv_cap), 0 = linear (pos)
    uint kv_is_i8;      // 1 = INT8 Group-64, 0 = F32
    float rms_eps;
    float qk_scale;
    float rope_theta;   // > 0.0 => apply half-split RoPE, <= 0.0 => NoPE
    uint _pad0;
};

kernel void muse_qk_norm_rope_kv_write(
    device float* q_buf [[buffer(0)]],        // [seq_len, n_heads * head_dim]
    device float* k_buf [[buffer(1)]],        // [seq_len, n_kv_heads * head_dim]
    device const float* v_buf [[buffer(2)]],  // [seq_len, n_kv_heads * head_dim]
    device uchar* k_cache [[buffer(3)]],      // [n_kv, kv_cap, head_dim] (f32 or i8)
    device uchar* v_cache [[buffer(4)]],      // [n_kv, kv_cap, head_dim] (f32 or i8)
    device half* k_scales [[buffer(5)]],      // [n_kv, kv_cap, n_groups] (i8 only)
    device half* v_scales [[buffer(6)]],      // [n_kv, kv_cap, n_groups] (i8 only)
    constant MuseQkRopeKvParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]]
) {
    uint head_idx = tg_pos.x;
    uint tok_idx = tg_pos.y;
    if (tok_idx >= p.seq_len) return;
    uint total_heads = p.n_heads + p.n_kv_heads;
    if (head_idx >= total_heads) return;

    uint hd = p.head_dim;
    uint half_hd = hd >> 1;
    uint abs_pos = p.start_pos + tok_idx;
    bool is_q = (head_idx < p.n_heads);

    threadgroup float vec[256];
    threadgroup float smem[8];

    if (is_q) {
        ulong q_off = (ulong(tok_idx) * ulong(p.n_heads) + ulong(head_idx)) * ulong(hd);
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
                float exponent = float(2u * i) / float(hd);
                float freq = 1.0f / pow(p.rope_theta, exponent);
                float angle = float(abs_pos) * freq;
                float c = cos(angle);
                float s = sin(angle);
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

    // KV head: normalize K, apply RoPE if enabled, and write both K and V to cache slot
    uint kvi = head_idx - p.n_heads;
    ulong kv_src_off = (ulong(tok_idx) * ulong(p.n_kv_heads) + ulong(kvi)) * ulong(hd);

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
            float exponent = float(2u * i) / float(hd);
            float freq = 1.0f / pow(p.rope_theta, exponent);
            float angle = float(abs_pos) * freq;
            float c = cos(angle);
            float s = sin(angle);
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

    uint slot = p.is_sliding != 0u ? (abs_pos % p.kv_cap) : abs_pos;
    ulong cache_idx = (ulong(kvi) * ulong(p.kv_cap) + ulong(slot)) * ulong(hd);

    if (p.kv_is_i8 == 0u) {
        device float* kc_f32 = reinterpret_cast<device float*>(k_cache);
        device float* vc_f32 = reinterpret_cast<device float*>(v_cache);
        for (uint j = tid; j < hd; j += 32u) {
            kc_f32[cache_idx + j] = k_out[j];
            vc_f32[cache_idx + j] = v_buf[kv_src_off + j];
        }
    } else {
        // Symmetric INT8 Group-64 quantization
        uint n_groups = (hd + 63u) >> 6;
        device char* kc_i8 = reinterpret_cast<device char*>(k_cache);
        device char* vc_i8 = reinterpret_cast<device char*>(v_cache);
        ulong sc_base = (ulong(kvi) * ulong(p.kv_cap) + ulong(slot)) * ulong(n_groups);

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
            float inv_ks = (k_amax > 0.0f) ? (127.0f / k_amax) : 0.0f;
            float inv_vs = (v_amax > 0.0f) ? (127.0f / v_amax) : 0.0f;
            if (tid == 0u) {
                k_scales[sc_base + g] = half(ks);
                v_scales[sc_base + g] = half(vs);
            }
            for (uint j = g_start + tid; j < g_end; j += 32u) {
                kc_i8[cache_idx + j] = char(clamp(rint(k_out[j] * inv_ks), -127.0f, 127.0f));
                vc_i8[cache_idx + j] = char(clamp(rint(v_buf[kv_src_off + j] * inv_vs), -127.0f, 127.0f));
            }
        }
    }
    (void)smem;
}

// ============================================================================
// 3. Causal GQA SDPA (Circular SWA-2048 & Global Full; F32 & INT8-G64 KV)
// ============================================================================

struct MuseSdpaParams {
    uint seq_len;        // M (query tokens in this chunk)
    uint start_pos;      // absolute position of query token 0
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint kv_cap;         // circular ring capacity (SWA) or padded max_seq (global)
    uint sliding_window; // > 0 if sliding, 0 if full global
    uint kv_is_i8;       // 1 = INT8-G64, 0 = F32
    uint num_splits;     // split-K partitions for decode
    float inv_sqrt_hd;
    uint _pad0;
    uint _pad1;
};

// Decode / small-M Split-K SDPA: grid = (n_heads, num_splits, seq_len), tg = (32, 1, 1)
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

    // Load Q into registers (hd <= 256 => up to 8 floats/lane)
    float q_reg[8];
    float o_acc[8];
    uint iters = (hd + 31u) >> 5;
    ulong q_base = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(hd);
    for (uint r = 0; r < iters; ++r) {
        uint j = r * 32u + lane;
        q_reg[r] = (j < hd) ? q_buf[q_base + j] : 0.0f;
        o_acc[r] = 0.0f;
    }

    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    uint n_groups = (hd + 63u) >> 6;
    ulong kv_head_base = ulong(kvi) * ulong(p.kv_cap);

    if (p.kv_is_i8 == 0u) {
        device const float* kc = reinterpret_cast<device const float*>(k_cache);
        device const float* vc = reinterpret_cast<device const float*>(v_cache);
        for (uint t = k_begin; t < k_end; ++t) {
            uint slot = (p.sliding_window > 0u) ? (t % p.kv_cap) : t;
            ulong row_off = (kv_head_base + ulong(slot)) * ulong(hd);
            float dot = 0.0f;
            for (uint r = 0; r < iters; ++r) {
                uint j = r * 32u + lane;
                if (j < hd) dot += q_reg[r] * kc[row_off + j];
            }
            float score = simd_sum(dot) * p.inv_sqrt_hd;
            float m_new = max(m_cur, score);
            float alpha = (m_cur == -INFINITY) ? 0.0f : exp(m_cur - m_new);
            float beta = exp(score - m_new);
            l_cur = l_cur * alpha + beta;
            m_cur = m_new;
            for (uint r = 0; r < iters; ++r) {
                uint j = r * 32u + lane;
                if (j < hd) o_acc[r] = o_acc[r] * alpha + beta * vc[row_off + j];
            }
        }
    } else {
        device const char* kc = reinterpret_cast<device const char*>(k_cache);
        device const char* vc = reinterpret_cast<device const char*>(v_cache);
        for (uint t = k_begin; t < k_end; ++t) {
            uint slot = (p.sliding_window > 0u) ? (t % p.kv_cap) : t;
            ulong row_off = (kv_head_base + ulong(slot)) * ulong(hd);
            ulong sc_off = (kv_head_base + ulong(slot)) * ulong(n_groups);
            float dot = 0.0f;
            for (uint r = 0; r < iters; ++r) {
                uint j = r * 32u + lane;
                if (j < hd) {
                    float ks = float(k_scales[sc_off + (j >> 6)]);
                    dot += q_reg[r] * (float(kc[row_off + j]) * ks);
                }
            }
            float score = simd_sum(dot) * p.inv_sqrt_hd;
            float m_new = max(m_cur, score);
            float alpha = (m_cur == -INFINITY) ? 0.0f : exp(m_cur - m_new);
            float beta = exp(score - m_new);
            l_cur = l_cur * alpha + beta;
            m_cur = m_new;
            for (uint r = 0; r < iters; ++r) {
                uint j = r * 32u + lane;
                if (j < hd) {
                    float vs = float(v_scales[sc_off + (j >> 6)]);
                    o_acc[r] = o_acc[r] * alpha + beta * (float(vc[row_off + j]) * vs);
                }
            }
        }
    }

    if (lane == 0u) {
        partial_m[ml_idx] = m_cur;
        partial_l[ml_idx] = l_cur;
    }
    for (uint r = 0; r < iters; ++r) {
        uint j = r * 32u + lane;
        if (j < hd) partial_out[po_base + j] = o_acc[r];
    }
}

// Reduce split-K partitions into `attn_out [seq_len, n_heads * head_dim]`:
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

    ulong base_ml = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(p.num_splits);
    float m_max = -INFINITY;
    for (uint sp = 0; sp < p.num_splits; ++sp) {
        m_max = max(m_max, partial_m[base_ml + sp]);
    }
    float l_sum = 0.0f;
    for (uint sp = 0; sp < p.num_splits; ++sp) {
        float l_sp = partial_l[base_ml + sp];
        if (l_sp > 0.0f) {
            l_sum += l_sp * exp(partial_m[base_ml + sp] - m_max);
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    uint hd = p.head_dim;
    ulong dst_base = (ulong(qi) * ulong(p.n_heads) + ulong(hi)) * ulong(hd);
    for (uint j = lane; j < hd; j += 32u) {
        float acc = 0.0f;
        for (uint sp = 0; sp < p.num_splits; ++sp) {
            float l_sp = partial_l[base_ml + sp];
            if (l_sp > 0.0f) {
                float w = exp(partial_m[base_ml + sp] - m_max);
                acc += w * partial_out[(base_ml + sp) * ulong(hd) + j];
            }
        }
        attn_out[dst_base + j] = acc * inv_l;
    }
}

// ============================================================================
// 4. Post-Norm (`post_norm_eps = 1e-8`) + Residual Add & Final Logit Scale+Softcap
// ============================================================================

struct MusePostNormParams {
    uint seq_len;
    uint hidden_size;
    float eps;
    uint _pad0;
};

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
    for (uint c = tid; c < p.hidden_size; c += tg_size) {
        float v = branch[base + c];
        sum_sq += v * v;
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

    for (uint c = tid; c < p.hidden_size; c += tg_size) {
        residual[base + c] += branch[base + c] * inv_rms * norm_w[c];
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
    if (gid >= p.count) return;
    float v = logits[gid] * p.output_multiplier;
    if (p.softcap > 0.0f) {
        v = p.softcap * tanh(v / p.softcap);
    }
    logits[gid] = v;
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

    float q_reg[8];
    float o_acc[8];
    for (uint r = 0; r < iters; ++r) {
        uint j = r * 32u + lane;
        q_reg[r] = (j < hd) ? q_buf[q_off + j] : 0.0f;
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
            float score = simd_sum(dot) * p.inv_sqrt_hd;
            float m_new = max(m_cur, score);
            float alpha = (m_cur == -INFINITY) ? 0.0f : exp(m_cur - m_new);
            float beta = exp(score - m_new);
            l_cur = l_cur * alpha + beta;
            m_cur = m_new;
            for (uint r = 0; r < iters; ++r) {
                uint j = r * 32u + lane;
                if (j < hd) o_acc[r] = o_acc[r] * alpha + beta * v_buf[k_off + j];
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
    float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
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
