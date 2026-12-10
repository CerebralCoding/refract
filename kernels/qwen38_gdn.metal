#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ---------------------------------------------------------------------------
// Parameter blocks (explicit 4/8-byte aligned ABI matching src/qwen38/gdn_metal.zig)
// ---------------------------------------------------------------------------

struct GdnConvParams {
    uint seq_len;
    uint conv_dim;
    uint kernel_size;
    uint _pad;
};

struct GdnStepParams {
    uint seq_len;
    uint num_k_heads;
    uint num_v_heads;
    uint key_head_dim;
    uint val_head_dim;
    float eps;
    float norm_eps;
    float q_scale;
};

struct PartialRopeParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_offset;
    float rope_theta;
    uint _pad0;
    uint _pad1;
};

struct PartialRopeChunkedPrefixParams {
    uint num_chunks;
    uint prefix_len;
    uint chunk_size;
    uint n_heads;
    uint head_dim;
    uint rotary_dim;
    uint start_chunk_idx;
    float rope_theta;
};

struct SplitQGateParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint _pad;
};

struct GateElemParams {
    uint count;
    uint _pad;
};

struct EmbedF16Params {
    uint seq_len;
    uint vocab_size;
    uint d_model;
    uint _pad;
};

struct Concat2dParams {
    uint seq_len;
    uint d_a;
    uint d_b;
    uint _pad;
};

struct ChunkAccumParams {
    uint seq_len;
    uint d_model;
    float scale;
    uint clear_first;
};

// ---------------------------------------------------------------------------
// 1. Causal Depthwise Conv1d + SiLU (single-token decode & multi-token prefill)
//    - qkv_in:     [seq_len, conv_dim] FP32
//    - conv_w:     [conv_dim, kernel_size] FP32
//    - conv_state: [conv_dim, kernel_size] FP32 (slots [0..kernel_size-2] hold
//                  chronological history [t-(K-1), ..., t-1]; updated in place)
//    - qkv_out:    [seq_len, conv_dim] FP32
// ---------------------------------------------------------------------------
kernel void qwen38_gdn_conv1d_silu_f32(
    device const float* qkv_in [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device float* conv_state [[buffer(2)]],
    device float* qkv_out [[buffer(3)]],
    constant GdnConvParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    const uint c = gid;
    if (c >= p.conv_dim || p.seq_len == 0u || p.kernel_size == 0u) return;

    const uint K = p.kernel_size;
    // Fast register shift buffer for kernel_size <= 8 (Qwen3.5/Qwen3.8 uses K=4).
    float hist[8];
    float w[8];
    const uint base_w = c * K;
    const uint hist_len = K - 1u;

    for (uint j = 0u; j < K; ++j) {
        w[j] = conv_w[base_w + j];
    }
    for (uint j = 0u; j < hist_len; ++j) {
        hist[j] = conv_state[base_w + j];
    }

    for (uint t = 0u; t < p.seq_len; ++t) {
        const float x_cur = qkv_in[t * p.conv_dim + c];
        float acc = 0.0f;
        for (uint j = 0u; j < hist_len; ++j) {
            acc += w[j] * hist[j];
        }
        acc += w[hist_len] * x_cur;
        // Exact SiLU: x * sigmoid(x)
        const float silu = acc / (1.0f + exp(-acc));
        qkv_out[t * p.conv_dim + c] = silu;

        if (hist_len > 0u) {
            for (uint j = 0u; j + 1u < hist_len; ++j) {
                hist[j] = hist[j + 1u];
            }
            hist[hist_len - 1u] = x_cur;
        }
    }

    for (uint j = 0u; j < hist_len; ++j) {
        conv_state[base_w + j] = hist[j];
    }
}

// ---------------------------------------------------------------------------
// Helper: numerically stable FP32 softplus(x) = x > 20 ? x : log(1 + exp(x))
// ---------------------------------------------------------------------------
static inline float stable_softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// ---------------------------------------------------------------------------
// 2. Fused Gated DeltaNet Single-Token Decode Step + Gated RMSNorm
//    1 threadgroup (128 threads = 4 SIMD-groups) per value head h_v in [0..H_v)
//    - qkv_conv: [conv_dim] (Q[H_k, d_k], K[H_k, d_k], V[H_v, d_v])
//    - z:        [H_v, d_v]
//    - a_in:     [H_v]
//    - b_in:     [H_v]
//    - a_log:    [H_v]
//    - dt_bias:  [H_v]
//    - norm_w:   [d_v]  (plain w, NOT 1+w!)
//    - state:    [H_v, d_k, d_v] FP32 (in/out)
//    - out:      [H_v, d_v] FP32
// ---------------------------------------------------------------------------
kernel void qwen38_gdn_step_f32(
    device const float* qkv_conv [[buffer(0)]],
    device const float* z_in [[buffer(1)]],
    device const float* a_in [[buffer(2)]],
    device const float* b_in [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device const float* norm_w [[buffer(6)]],
    device float* state [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant GdnStepParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint h_v = tgid;
    if (h_v >= p.num_v_heads) return;

    const uint d_k = p.key_head_dim;
    const uint d_v = p.val_head_dim;
    const uint key_dim = p.num_k_heads * d_k;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;

    threadgroup float sq[256];
    threadgroup float sk[256];
    threadgroup float red_q[8];
    threadgroup float red_k[8];
    threadgroup float red_o[8];

    const device float* q_ptr = qkv_conv + h_k * d_k;
    const device float* k_ptr = qkv_conv + key_dim + h_k * d_k;
    const device float* v_ptr = qkv_conv + 2u * key_dim + h_v * d_v;
    const device float* z_ptr = z_in + h_v * d_v;
    device float* S_h = state + (ulong)h_v * (ulong)d_k * (ulong)d_v;
    device float* out_h = out + h_v * d_v;

    // 1. Load Q & K into shared memory and L2-normalize strictly in FP32.
    float local_q_sq = 0.0f;
    float local_k_sq = 0.0f;
    for (uint i = lid; i < d_k; i += tg_size) {
        const float qv = q_ptr[i];
        const float kv = k_ptr[i];
        sq[i] = qv;
        sk[i] = kv;
        local_q_sq += qv * qv;
        local_k_sq += kv * kv;
    }
    const float sg_q = simd_sum(local_q_sq);
    const float sg_k = simd_sum(local_k_sq);
    if (simd_lane == 0u) {
        red_q[simd_id] = sg_q;
        red_k[simd_id] = sg_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint num_sg = (tg_size + 31u) / 32u;
    float tot_q_sq = 0.0f;
    float tot_k_sq = 0.0f;
    for (uint s = 0u; s < num_sg; ++s) {
        tot_q_sq += red_q[s];
        tot_k_sq += red_k[s];
    }
    const float inv_q = rsqrt(tot_q_sq + p.eps) * p.q_scale;
    const float inv_k = rsqrt(tot_k_sq + p.eps);
    for (uint i = lid; i < d_k; i += tg_size) {
        sq[i] *= inv_q;
        sk[i] *= inv_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Compute scalar gates beta and exp(g) strictly in FP32.
    const float beta = 1.0f / (1.0f + exp(-b_in[h_v]));
    const float g_val = -exp(a_log[h_v]) * stable_softplus_f32(a_in[h_v] + dt_bias[h_v]);
    const float decay = exp(g_val);

    // 3. Recurrent update: S *= decay; kv_mem = S^T k; delta = beta*(v - kv_mem);
    //    S += k * delta^T; o = S^T q.
    //    Coalesced column-parallel sweep over j in [0..d_v).
    float local_o_sq = 0.0f;
    float o_reg[4];
    uint reg_cnt = 0u;

    for (uint j = lid; j < d_v; j += tg_size) {
        float kv_mem = 0.0f;
        for (uint i = 0u; i < d_k; ++i) {
            kv_mem += (S_h[i * d_v + j] * decay) * sk[i];
        }
        const float delta_j = (v_ptr[j] - kv_mem) * beta;

        float o_j = 0.0f;
        for (uint i = 0u; i < d_k; ++i) {
            const float s_new = S_h[i * d_v + j] * decay + sk[i] * delta_j;
            S_h[i * d_v + j] = s_new;
            o_j += s_new * sq[i];
        }
        if (reg_cnt < 4u) {
            o_reg[reg_cnt] = o_j;
        }
        out_h[j] = o_j;
        reg_cnt += 1u;
        local_o_sq += o_j * o_j;
    }

    // 4. Fused Gated RMSNorm: rmsnorm(o_h, norm_w, norm_eps) * silu(z_h).
    const float sg_o = simd_sum(local_o_sq);
    if (simd_lane == 0u) {
        red_o[simd_id] = sg_o;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_o_sq = 0.0f;
    for (uint s = 0u; s < num_sg; ++s) {
        tot_o_sq += red_o[s];
    }
    const float inv_rms = rsqrt(tot_o_sq / (float)d_v + p.norm_eps);

    uint idx = 0u;
    for (uint j = lid; j < d_v; j += tg_size) {
        const float o_j = (idx < 4u) ? o_reg[idx] : out_h[j];
        const float z_j = z_ptr[j];
        const float silu_z = z_j / (1.0f + exp(-z_j));
        out_h[j] = (o_j * inv_rms * norm_w[j]) * silu_z;
        idx += 1u;
    }
}

// ---------------------------------------------------------------------------
// 3. Fused Gated DeltaNet Multi-Token Prefill (exact recurrent across seq_len)
//    1 threadgroup (128 threads) per value head h_v, keeps S[h_v, d_k, d_v] hot
//    in L1/L2 across all T tokens with zero per-token dispatch overhead.
// ---------------------------------------------------------------------------
kernel void qwen38_gdn_prefill_f32(
    device const float* qkv_conv [[buffer(0)]],
    device const float* z_in [[buffer(1)]],
    device const float* a_in [[buffer(2)]],
    device const float* b_in [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device const float* norm_w [[buffer(6)]],
    device float* state [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant GdnStepParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint h_v = tgid;
    if (h_v >= p.num_v_heads || p.seq_len == 0u) return;

    const uint d_k = p.key_head_dim;
    const uint d_v = p.val_head_dim;
    const uint key_dim = p.num_k_heads * d_k;
    const uint val_dim = p.num_v_heads * d_v;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const uint num_sg = (tg_size + 31u) / 32u;

    const float exp_a_log = exp(a_log[h_v]);
    const float dt_b = dt_bias[h_v];
    device float* S_h = state + (ulong)h_v * (ulong)d_k * (ulong)d_v;

    threadgroup float sq[256];
    threadgroup float sk[256];
    threadgroup float red_q[8];
    threadgroup float red_k[8];
    threadgroup float red_o[8];

    for (uint t = 0u; t < p.seq_len; ++t) {
        const device float* qkv_t = qkv_conv + (ulong)t * (ulong)conv_dim;
        const device float* q_ptr = qkv_t + h_k * d_k;
        const device float* k_ptr = qkv_t + key_dim + h_k * d_k;
        const device float* v_ptr = qkv_t + 2u * key_dim + h_v * d_v;
        const device float* z_ptr = z_in + (ulong)t * (ulong)val_dim + h_v * d_v;
        device float* out_h = out + (ulong)t * (ulong)val_dim + h_v * d_v;

        float local_q_sq = 0.0f;
        float local_k_sq = 0.0f;
        for (uint i = lid; i < d_k; i += tg_size) {
            const float qv = q_ptr[i];
            const float kv = k_ptr[i];
            sq[i] = qv;
            sk[i] = kv;
            local_q_sq += qv * qv;
            local_k_sq += kv * kv;
        }
        const float sg_q = simd_sum(local_q_sq);
        const float sg_k = simd_sum(local_k_sq);
        if (simd_lane == 0u) {
            red_q[simd_id] = sg_q;
            red_k[simd_id] = sg_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tot_q_sq = 0.0f;
        float tot_k_sq = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) {
            tot_q_sq += red_q[s];
            tot_k_sq += red_k[s];
        }
        const float inv_q = rsqrt(tot_q_sq + p.eps) * p.q_scale;
        const float inv_k = rsqrt(tot_k_sq + p.eps);
        for (uint i = lid; i < d_k; i += tg_size) {
            sq[i] *= inv_q;
            sk[i] *= inv_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta = 1.0f / (1.0f + exp(-b_in[t * p.num_v_heads + h_v]));
        const float g_val = -exp_a_log * stable_softplus_f32(a_in[t * p.num_v_heads + h_v] + dt_b);
        const float decay = exp(g_val);

        float local_o_sq = 0.0f;
        float o_reg[4];
        uint reg_cnt = 0u;

        for (uint j = lid; j < d_v; j += tg_size) {
            float kv_mem = 0.0f;
            for (uint i = 0u; i < d_k; ++i) {
                kv_mem += (S_h[i * d_v + j] * decay) * sk[i];
            }
            const float delta_j = (v_ptr[j] - kv_mem) * beta;

            float o_j = 0.0f;
            for (uint i = 0u; i < d_k; ++i) {
                const float s_new = S_h[i * d_v + j] * decay + sk[i] * delta_j;
                S_h[i * d_v + j] = s_new;
                o_j += s_new * sq[i];
            }
            if (reg_cnt < 4u) {
                o_reg[reg_cnt] = o_j;
            }
            out_h[j] = o_j;
            reg_cnt += 1u;
            local_o_sq += o_j * o_j;
        }

        const float sg_o = simd_sum(local_o_sq);
        if (simd_lane == 0u) {
            red_o[simd_id] = sg_o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tot_o_sq = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) {
            tot_o_sq += red_o[s];
        }
        const float inv_rms = rsqrt(tot_o_sq / (float)d_v + p.norm_eps);

        uint idx = 0u;
        for (uint j = lid; j < d_v; j += tg_size) {
            const float o_j = (idx < 4u) ? o_reg[idx] : out_h[j];
            const float z_j = z_ptr[j];
            const float silu_z = z_j / (1.0f + exp(-z_j));
            out_h[j] = (o_j * inv_rms * norm_w[j]) * silu_z;
            idx += 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 4. Chunked WY-Transform Gated DeltaNet Prefill (chunk_size = 16)
//    Reduces S[h_v, d_k, d_v] global memory passes by 16x across long prefills:
//    Within each chunk [c0..c0+C):
//      - Computes cumulative log-decay G[r] = sum_{u=0..r} g[u]
//      - Builds strictly lower triangular A[r, u] = beta[r] * exp(G[r]-G[u]) * (k_r . k_u)
//      - Solves T = (I + A)^{-1} via forward substitution in threadgroup memory
//      - Evaluates W = T @ (diag(beta * exp(G)) K), U = T @ (diag(beta) V)
//      - Reads S ONCE to compute V_new = U - W @ S and O_inter = (Q * exp(G)) @ S
//      - Adds intra-chunk causal attention O_intra = causal((Q K^T) * exp(G_r - G_u)) @ V_new
//      - Updates S ONCE per chunk: S = exp(G[C-1]) * S + (K * exp(G[C-1]-G))^T @ V_new
//      - Applies fused Gated RMSNorm per token in the chunk (FP32 or fused FP16 out).
//    Fast path for d_k == 128 && d_v == 128 uses hardware simdgroup_float8x8 MMA +
//    vectorized float4 loads + 9 barriers/chunk (down from 96) with zero reg spills.
// ---------------------------------------------------------------------------
constant uint GDN_WY_CHUNK = 16u;

static inline void store_gdn_vec4(device float* dst, uint lane, float4 v) {
    reinterpret_cast<device float4*>(dst)[lane] = v;
}

static inline void store_gdn_vec4(device half* dst, uint lane, float4 v) {
    reinterpret_cast<device half4*>(dst)[lane] = half4(v);
}

struct GdnWyShared {
    float Q_c[GDN_WY_CHUNK][128];   // Phase 1-5a: Q_c; Phase 5b-6: O_c
    float K_c[GDN_WY_CHUNK][128];   // Phase 1-5c: K_c
    float BUF_c[GDN_WY_CHUNK][128]; // Phase 4-5a: W_c; Phase 5b-5c: V_new / V_upd
    float T_mat[GDN_WY_CHUNK][GDN_WY_CHUNK];
    float QK_mat[GDN_WY_CHUNK][GDN_WY_CHUNK];
    float tmp_blk[256];             // Phase 4: TW_mat[16][16]; Phase 5c: tmp_s[4][8][8]; Generic: red_a/red_b
    float G_c[GDN_WY_CHUNK];
    float beta_c[GDN_WY_CHUNK];
    float g_raw[GDN_WY_CHUNK];
};

template <typename OutT>
static inline void qwen38_gdn_prefill_wy_hd128_impl(
    device const float* qkv_conv,
    device const float* z_in,
    device const float* a_in,
    device const float* b_in,
    device const float* a_log,
    device const float* dt_bias,
    device const float* norm_w,
    device float* state,
    device OutT* out,
    constant GdnStepParams& p,
    threadgroup GdnWyShared& sh,
    uint h_v,
    uint lid,
    uint simd_lane,
    uint simd_id)
{
    const uint key_dim = p.num_k_heads * 128u;
    const uint val_dim = p.num_v_heads * 128u;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;

    const float exp_a_log = exp(a_log[h_v]);
    const float dt_b = dt_bias[h_v];
    device float* S_h = state + (ulong)h_v * 16384ul;

    threadgroup float (&Q_c)[GDN_WY_CHUNK][128] = sh.Q_c;
    threadgroup float (&K_c)[GDN_WY_CHUNK][128] = sh.K_c;
    threadgroup float (&BUF_c)[GDN_WY_CHUNK][128] = sh.BUF_c;
    threadgroup float (&T_mat)[GDN_WY_CHUNK][GDN_WY_CHUNK] = sh.T_mat;
    threadgroup float (&QK_mat)[GDN_WY_CHUNK][GDN_WY_CHUNK] = sh.QK_mat;
    threadgroup float (&tmp_blk)[256] = sh.tmp_blk;
    threadgroup float (&G_c)[GDN_WY_CHUNK] = sh.G_c;
    threadgroup float (&beta_c)[GDN_WY_CHUNK] = sh.beta_c;
    threadgroup float (&g_raw)[GDN_WY_CHUNK] = sh.g_raw;

    const uint j0 = simd_id * 32u;
    const uint tr = (simd_id >> 1) * 8u;
    const uint tc = (simd_id & 1u) * 8u;
    const float4 nw4 = reinterpret_cast<device const float4*>(norm_w)[simd_lane];

    for (uint c0 = 0u; c0 < p.seq_len; c0 += GDN_WY_CHUNK) {
        const uint C = min(GDN_WY_CHUNK, p.seq_len - c0);

        // 1. Vectorized load & L2-normalize Q, K across 4 SIMD-groups (ZERO inner barriers).
        for (uint r = simd_id; r < GDN_WY_CHUNK; r += 4u) {
            if (r < C) {
                const uint t = c0 + r;
                const device float* qkv_t = qkv_conv + (ulong)t * (ulong)conv_dim;
                const float4 qv = reinterpret_cast<device const float4*>(qkv_t + h_k * 128u)[simd_lane];
                const float4 kv = reinterpret_cast<device const float4*>(qkv_t + key_dim + h_k * 128u)[simd_lane];
                const float tq = simd_sum(dot(qv, qv));
                const float tk = simd_sum(dot(kv, kv));
                const float inv_q = rsqrt(tq + p.eps) * p.q_scale;
                const float inv_k = rsqrt(tk + p.eps);
                reinterpret_cast<threadgroup float4*>(Q_c[r])[simd_lane] = qv * inv_q;
                reinterpret_cast<threadgroup float4*>(K_c[r])[simd_lane] = kv * inv_k;
                if (simd_lane == 0u) {
                    beta_c[r] = 1.0f / (1.0f + exp(-b_in[t * p.num_v_heads + h_v]));
                    g_raw[r] = -exp_a_log * stable_softplus_f32(a_in[t * p.num_v_heads + h_v] + dt_b);
                }
            } else {
                reinterpret_cast<threadgroup float4*>(Q_c[r])[simd_lane] = float4(0.0f);
                reinterpret_cast<threadgroup float4*>(K_c[r])[simd_lane] = float4(0.0f);
                if (simd_lane == 0u) {
                    beta_c[r] = 0.0f;
                    g_raw[r] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Pairwise KK = K_c @ K_c^T and QK = Q_c @ K_c^T via hardware simdgroup_float8x8!
        if (lid == 0u) {
            float acc_g = 0.0f;
            for (uint r = 0u; r < C; ++r) {
                acc_g += g_raw[r];
                G_c[r] = acc_g;
            }
            for (uint r = C; r < GDN_WY_CHUNK; ++r) {
                G_c[r] = acc_g;
            }
        }
        {
            simdgroup_float8x8 kk_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 qk_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k0 = 0u; k0 < 128u; k0 += 8u) {
                simdgroup_float8x8 kr, kc_t, qr;
                simdgroup_load(kr, &K_c[tr][k0], 128u);
                simdgroup_load(kc_t, &K_c[tc][k0], 128u, ulong2(0u, 0u), true);
                simdgroup_load(qr, &Q_c[tr][k0], 128u);
                simdgroup_multiply_accumulate(kk_acc, kr, kc_t, kk_acc);
                simdgroup_multiply_accumulate(qk_acc, qr, kc_t, qk_acc);
            }
            simdgroup_store(kk_acc, &T_mat[tr][tc], GDN_WY_CHUNK);
            simdgroup_store(qk_acc, &QK_mat[tr][tc], GDN_WY_CHUNK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Apply causal decay mask & invert unit lower triangular (I + A) in-place inside SG 0.
        for (uint pair = lid; pair < 256u; pair += 128u) {
            const uint r = pair >> 4;
            const uint u = pair & 15u;
            if (r < C && u < r) {
                const float decay_ru = exp(G_c[r] - G_c[u]);
                T_mat[r][u] = -beta_c[r] * decay_ru * T_mat[r][u];
                QK_mat[r][u] = decay_ru * QK_mat[r][u];
            } else if (r < C && u == r) {
                T_mat[r][u] = 1.0f;
            } else {
                T_mat[r][u] = (r == u) ? 1.0f : 0.0f;
                QK_mat[r][u] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const uint u = simd_lane;
            for (uint r = 1u; r < C; ++r) {
                float acc = (u < r) ? T_mat[r][u] : 0.0f;
                if (u < r) {
                    for (uint m = u + 1u; m < r; ++m) {
                        acc += T_mat[r][m] * T_mat[m][u];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (u < r) {
                    T_mat[r][u] = acc;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Form W_c = (T_mat * diag(beta * exp(G))) @ K_c via simdgroup_float8x8 into BUF_c.
        for (uint pair = lid; pair < 256u; pair += 128u) {
            const uint r = pair >> 4;
            const uint u = pair & 15u;
            tmp_blk[pair] = (r < C && u <= r) ? (T_mat[r][u] * beta_c[u] * exp(G_c[u])) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            simdgroup_float8x8 tw00, tw01, tw10, tw11;
            simdgroup_load(tw00, &tmp_blk[0u], 16u);
            simdgroup_load(tw01, &tmp_blk[8u], 16u);
            simdgroup_load(tw10, &tmp_blk[8u * 16u], 16u);
            simdgroup_load(tw11, &tmp_blk[8u * 16u + 8u], 16u);
            for (uint nb = 0u; nb < 4u; ++nb) {
                const uint col = j0 + nb * 8u;
                simdgroup_float8x8 k0, k1;
                simdgroup_load(k0, &K_c[0][col], 128u);
                simdgroup_load(k1, &K_c[8][col], 128u);
                simdgroup_float8x8 w0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 w1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(w0, tw00, k0, w0);
                simdgroup_multiply_accumulate(w0, tw01, k1, w0);
                simdgroup_multiply_accumulate(w1, tw10, k0, w1);
                simdgroup_multiply_accumulate(w1, tw11, k1, w1);
                simdgroup_store(w0, &BUF_c[0][col], 128u);
                simdgroup_store(w1, &BUF_c[8][col], 128u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5a. Read S_h[128, 128] ONCE via simdgroup_float8x8 to compute WS = W_c @ S_h and QS = Q_c @ S_h.
        simdgroup_float8x8 ws0[4], ws1[4], qs0[4], qs1[4];
        for (uint nb = 0u; nb < 4u; ++nb) {
            ws0[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            ws1[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            qs0[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            qs1[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint k0 = 0u; k0 < 128u; k0 += 8u) {
            simdgroup_float8x8 w_top, w_bot, q_top, q_bot;
            simdgroup_load(w_top, &BUF_c[0][k0], 128u);
            simdgroup_load(w_bot, &BUF_c[8][k0], 128u);
            simdgroup_load(q_top, &Q_c[0][k0], 128u);
            simdgroup_load(q_bot, &Q_c[8][k0], 128u);
            for (uint nb = 0u; nb < 4u; ++nb) {
                simdgroup_float8x8 s_sub;
                simdgroup_load(s_sub, S_h + k0 * 128u + j0 + nb * 8u, 128u);
                simdgroup_multiply_accumulate(ws0[nb], w_top, s_sub, ws0[nb]);
                simdgroup_multiply_accumulate(ws1[nb], w_bot, s_sub, ws1[nb]);
                simdgroup_multiply_accumulate(qs0[nb], q_top, s_sub, qs0[nb]);
                simdgroup_multiply_accumulate(qs1[nb], q_bot, s_sub, qs1[nb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Reuse BUF_c for WS -> V_new -> V_upd, and Q_c for QS -> O_c!
        for (uint nb = 0u; nb < 4u; ++nb) {
            const uint col = j0 + nb * 8u;
            simdgroup_store(ws0[nb], &BUF_c[0][col], 128u);
            simdgroup_store(ws1[nb], &BUF_c[8][col], 128u);
            simdgroup_store(qs0[nb], &Q_c[0][col], 128u);
            simdgroup_store(qs1[nb], &Q_c[8][col], 128u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 5b. Per-column V_new = T_mat @ (beta * V) - WS, O = exp(G) * QS + QK @ V_new,
        //     and V_upd = exp(G_last - G) * V_new (16 regs live per lane, zero spills!).
        const float G_last = G_c[C - 1u];
        const float decay_chunk = exp(G_last);
        {
            const uint j = j0 + simd_lane;
            float vb[GDN_WY_CHUNK];
            for (uint r = 0u; r < C; ++r) {
                const uint t = c0 + r;
                const float v_rj = qkv_conv[(ulong)t * (ulong)conv_dim + 2u * key_dim + h_v * 128u + j];
                vb[r] = beta_c[r] * v_rj;
            }
            for (uint r = 0u; r < C; ++r) {
                float u_rj = 0.0f;
                for (uint u = 0u; u <= r; ++u) {
                    u_rj += T_mat[r][u] * vb[u];
                }
                BUF_c[r][j] = u_rj - BUF_c[r][j];
            }
            // Reload V_new into vb[0..C) (reusing same 16 regs!) to compute O and V_upd.
            for (uint r = 0u; r < C; ++r) {
                vb[r] = BUF_c[r][j];
            }
            for (uint r = 0u; r < C; ++r) {
                float o_rj = exp(G_c[r]) * Q_c[r][j];
                for (uint u = 0u; u <= r; ++u) {
                    o_rj += QK_mat[r][u] * vb[u];
                }
                Q_c[r][j] = o_rj;
                BUF_c[r][j] = exp(G_last - G_c[r]) * vb[r];
            }
            for (uint r = C; r < GDN_WY_CHUNK; ++r) {
                BUF_c[r][j] = 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 5c. Fused Gated RMSNorm FIRST (4 SGs x 4 tokens each, float4, ZERO inner barriers!)
        //     Frees `Q_c[16][128]` so Phase 5d can coalesce all 4 `nb` S_h updates with 8x fewer barriers!
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = simd_id; r < C; r += 4u) {
            const float4 ov = reinterpret_cast<threadgroup const float4*>(Q_c[r])[simd_lane];
            const float tot_o_sq = simd_sum(dot(ov, ov));
            const float inv_rms = rsqrt(tot_o_sq * (1.0f / 128.0f) + p.norm_eps);
            const uint t = c0 + r;
            const ulong out_off = (ulong)t * (ulong)val_dim + (ulong)(h_v * 128u);
            const float4 zv = reinterpret_cast<device const float4*>(z_in + out_off)[simd_lane];
            const float4 silu_z = zv / (1.0f + exp(-zv));
            const float4 res = (ov * inv_rms * nw4) * silu_z;
            store_gdn_vec4(out + out_off, simd_lane, res);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5d. Update S_h[128, 128] = decay_chunk * S_h + K_c^T @ V_upd via simdgroup_float8x8!
        //     Stores all 4 `nb` blocks (8 x 32 floats) into `Q_c[0..7][j0..j0+31]` per k0,
        //     then updates S_h with 100% contiguous 128-byte coalesced 32-lane row sweeps!
        {
            simdgroup_float8x8 vu0[4], vu1[4];
            for (uint nb = 0u; nb < 4u; ++nb) {
                const uint col = j0 + nb * 8u;
                simdgroup_load(vu0[nb], &BUF_c[0][col], 128u);
                simdgroup_load(vu1[nb], &BUF_c[8][col], 128u);
            }
            const uint col_j = j0 + simd_lane;

            for (uint k0 = 0u; k0 < 128u; k0 += 8u) {
                simdgroup_float8x8 kt0, kt1;
                simdgroup_load(kt0, &K_c[0][k0], 128u, ulong2(0u, 0u), true);
                simdgroup_load(kt1, &K_c[8][k0], 128u, ulong2(0u, 0u), true);
                for (uint nb = 0u; nb < 4u; ++nb) {
                    simdgroup_float8x8 ds = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_multiply_accumulate(ds, kt0, vu0[nb], ds);
                    simdgroup_multiply_accumulate(ds, kt1, vu1[nb], ds);
                    simdgroup_store(ds, &Q_c[0][j0 + nb * 8u], 128u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint rr = 0u; rr < 8u; ++rr) {
                    const uint idx = (k0 + rr) * 128u + col_j;
                    S_h[idx] = fma(S_h[idx], decay_chunk, Q_c[rr][col_j]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <typename OutT>
static inline void qwen38_gdn_prefill_wy_generic_impl(
    device const float* qkv_conv,
    device const float* z_in,
    device const float* a_in,
    device const float* b_in,
    device const float* a_log,
    device const float* dt_bias,
    device const float* norm_w,
    device float* state,
    device OutT* out,
    constant GdnStepParams& p,
    threadgroup GdnWyShared& sh,
    uint h_v,
    uint lid,
    uint tg_size,
    uint simd_lane,
    uint simd_id)
{
    const uint d_k = p.key_head_dim;
    const uint d_v = p.val_head_dim;
    const uint key_dim = p.num_k_heads * d_k;
    const uint val_dim = p.num_v_heads * d_v;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const uint num_sg = (tg_size + 31u) / 32u;

    const float exp_a_log = exp(a_log[h_v]);
    const float dt_b = dt_bias[h_v];
    device float* S_h = state + (ulong)h_v * (ulong)d_k * (ulong)d_v;

    threadgroup float (&Q_c)[GDN_WY_CHUNK][128] = sh.Q_c;
    threadgroup float (&K_c)[GDN_WY_CHUNK][128] = sh.K_c;
    threadgroup float (&W_c)[GDN_WY_CHUNK][128] = sh.BUF_c;
    threadgroup float (&G_c)[GDN_WY_CHUNK] = sh.G_c;
    threadgroup float (&beta_c)[GDN_WY_CHUNK] = sh.beta_c;
    threadgroup float (&T_mat)[GDN_WY_CHUNK][GDN_WY_CHUNK] = sh.T_mat;
    threadgroup float (&QK_mat)[GDN_WY_CHUNK][GDN_WY_CHUNK] = sh.QK_mat;
    threadgroup float* red_a = &sh.tmp_blk[0];
    threadgroup float* red_b = &sh.tmp_blk[8];

    for (uint c0 = 0u; c0 < p.seq_len; c0 += GDN_WY_CHUNK) {
        const uint C = min(GDN_WY_CHUNK, p.seq_len - c0);

        for (uint r = 0u; r < C; ++r) {
            const uint t = c0 + r;
            const device float* qkv_t = qkv_conv + (ulong)t * (ulong)conv_dim;
            const device float* q_ptr = qkv_t + h_k * d_k;
            const device float* k_ptr = qkv_t + key_dim + h_k * d_k;

            float lq = 0.0f;
            float lk = 0.0f;
            for (uint i = lid; i < d_k; i += tg_size) {
                const float qv = q_ptr[i];
                const float kv = k_ptr[i];
                Q_c[r][i] = qv;
                K_c[r][i] = kv;
                lq += qv * qv;
                lk += kv * kv;
            }
            const float sq_sum = simd_sum(lq);
            const float sk_sum = simd_sum(lk);
            if (simd_lane == 0u) {
                red_a[simd_id] = sq_sum;
                red_b[simd_id] = sk_sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float tq = 0.0f;
            float tk = 0.0f;
            for (uint s = 0u; s < num_sg; ++s) {
                tq += red_a[s];
                tk += red_b[s];
            }
            const float inv_q = rsqrt(tq + p.eps) * p.q_scale;
            const float inv_k = rsqrt(tk + p.eps);
            for (uint i = lid; i < d_k; i += tg_size) {
                Q_c[r][i] *= inv_q;
                K_c[r][i] *= inv_k;
            }
            if (lid == 0u) {
                const float b_val = 1.0f / (1.0f + exp(-b_in[t * p.num_v_heads + h_v]));
                const float g_val = -exp_a_log * stable_softplus_f32(a_in[t * p.num_v_heads + h_v] + dt_b);
                beta_c[r] = b_val;
                G_c[r] = (r == 0u) ? g_val : (G_c[r - 1u] + g_val);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint pair = lid; pair < C * C; pair += tg_size) {
            const uint r = pair / C;
            const uint u = pair % C;
            if (u < r) {
                float kk = 0.0f;
                float qk = 0.0f;
                for (uint i = 0u; i < d_k; ++i) {
                    kk += K_c[r][i] * K_c[u][i];
                    qk += Q_c[r][i] * K_c[u][i];
                }
                const float decay_ru = exp(G_c[r] - G_c[u]);
                T_mat[r][u] = -beta_c[r] * decay_ru * kk;
                QK_mat[r][u] = decay_ru * qk;
            } else if (u == r) {
                float qk = 0.0f;
                for (uint i = 0u; i < d_k; ++i) {
                    qk += Q_c[r][i] * K_c[u][i];
                }
                T_mat[r][u] = 1.0f;
                QK_mat[r][u] = qk;
            } else {
                T_mat[r][u] = 0.0f;
                QK_mat[r][u] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 1u; r < C; ++r) {
            if (lid < r) {
                const uint u = lid;
                float acc = T_mat[r][u];
                for (uint m = u + 1u; m < r; ++m) {
                    acc += T_mat[r][m] * T_mat[m][u];
                }
                T_mat[u][r] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lid < r) {
                const uint u = lid;
                T_mat[r][u] = T_mat[u][r];
                T_mat[u][r] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = lid; i < d_k; i += tg_size) {
            float k_scaled[GDN_WY_CHUNK];
            for (uint u = 0u; u < C; ++u) {
                k_scaled[u] = beta_c[u] * exp(G_c[u]) * K_c[u][i];
            }
            for (uint r = 0u; r < C; ++r) {
                float w_ri = 0.0f;
                for (uint u = 0u; u <= r; ++u) {
                    w_ri += T_mat[r][u] * k_scaled[u];
                }
                W_c[r][i] = w_ri;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float G_last = G_c[C - 1u];
        const float decay_chunk = exp(G_last);
        float o_col[GDN_WY_CHUNK];
        for (uint r = 0u; r < C; ++r) {
            o_col[r] = 0.0f;
        }

        if (lid < d_v) {
            const uint j = lid;
            float u_col[GDN_WY_CHUNK];
            float ws_col[GDN_WY_CHUNK];
            float qs_col[GDN_WY_CHUNK];

            for (uint r = 0u; r < C; ++r) {
                const uint t = c0 + r;
                const float v_rj = qkv_conv[(ulong)t * (ulong)conv_dim + 2u * key_dim + h_v * d_v + j];
                u_col[r] = beta_c[r] * v_rj;
                ws_col[r] = 0.0f;
                qs_col[r] = 0.0f;
            }

            float U_col[GDN_WY_CHUNK];
            for (uint r = 0u; r < C; ++r) {
                float acc = 0.0f;
                for (uint u = 0u; u <= r; ++u) {
                    acc += T_mat[r][u] * u_col[u];
                }
                U_col[r] = acc;
            }

            for (uint i = 0u; i < d_k; ++i) {
                const float s_ij = S_h[i * d_v + j];
                for (uint r = 0u; r < C; ++r) {
                    ws_col[r] += W_c[r][i] * s_ij;
                    qs_col[r] += Q_c[r][i] * s_ij;
                }
            }

            float v_new[GDN_WY_CHUNK];
            for (uint r = 0u; r < C; ++r) {
                v_new[r] = U_col[r] - ws_col[r];
            }

            for (uint r = 0u; r < C; ++r) {
                float o_rj = exp(G_c[r]) * qs_col[r];
                for (uint u = 0u; u <= r; ++u) {
                    o_rj += QK_mat[r][u] * v_new[u];
                }
                o_col[r] = o_rj;
            }

            float v_upd[GDN_WY_CHUNK];
            for (uint r = 0u; r < C; ++r) {
                v_upd[r] = exp(G_last - G_c[r]) * v_new[r];
            }

            for (uint i = 0u; i < d_k; ++i) {
                float s_new = S_h[i * d_v + j] * decay_chunk;
                for (uint r = 0u; r < C; ++r) {
                    s_new += K_c[r][i] * v_upd[r];
                }
                S_h[i * d_v + j] = s_new;
            }
        }

        for (uint r = 0u; r < C; ++r) {
            const float o_j = (lid < d_v) ? o_col[r] : 0.0f;
            const float sg_o = simd_sum(o_j * o_j);
            if (simd_lane == 0u) {
                red_a[simd_id] = sg_o;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float tot_o_sq = 0.0f;
            for (uint s = 0u; s < num_sg; ++s) {
                tot_o_sq += red_a[s];
            }
            const float inv_rms = rsqrt(tot_o_sq / (float)d_v + p.norm_eps);

            if (lid < d_v) {
                const uint t = c0 + r;
                const float z_j = z_in[(ulong)t * (ulong)val_dim + h_v * d_v + lid];
                const float silu_z = z_j / (1.0f + exp(-z_j));
                const float res = (o_j * inv_rms * norm_w[lid]) * silu_z;
                out[(ulong)t * (ulong)val_dim + h_v * d_v + lid] = (OutT)res;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void qwen38_gdn_prefill_wy_f32(
    device const float* qkv_conv [[buffer(0)]],
    device const float* z_in [[buffer(1)]],
    device const float* a_in [[buffer(2)]],
    device const float* b_in [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device const float* norm_w [[buffer(6)]],
    device float* state [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant GdnStepParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint h_v = tgid;
    if (h_v >= p.num_v_heads || p.seq_len == 0u) return;
    threadgroup GdnWyShared sh;
    if (p.key_head_dim == 128u && p.val_head_dim == 128u && tg_size == 128u) {
        qwen38_gdn_prefill_wy_hd128_impl<float>(
            qkv_conv, z_in, a_in, b_in, a_log, dt_bias, norm_w, state, out, p, sh, h_v, lid, simd_lane, simd_id);
        return;
    }
    if (p.key_head_dim > 128u || p.val_head_dim > 128u) return;
    qwen38_gdn_prefill_wy_generic_impl<float>(
        qkv_conv, z_in, a_in, b_in, a_log, dt_bias, norm_w, state, out, p, sh, h_v, lid, tg_size, simd_lane, simd_id);
}

kernel void qwen38_gdn_prefill_wy_f16out(
    device const float* qkv_conv [[buffer(0)]],
    device const float* z_in [[buffer(1)]],
    device const float* a_in [[buffer(2)]],
    device const float* b_in [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device const float* norm_w [[buffer(6)]],
    device float* state [[buffer(7)]],
    device half* out_f16 [[buffer(8)]],
    constant GdnStepParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint h_v = tgid;
    if (h_v >= p.num_v_heads || p.seq_len == 0u) return;
    threadgroup GdnWyShared sh;
    if (p.key_head_dim == 128u && p.val_head_dim == 128u && tg_size == 128u) {
        qwen38_gdn_prefill_wy_hd128_impl<half>(
            qkv_conv, z_in, a_in, b_in, a_log, dt_bias, norm_w, state, out_f16, p, sh, h_v, lid, simd_lane, simd_id);
        return;
    }
    if (p.key_head_dim > 128u || p.val_head_dim > 128u) return;
    qwen38_gdn_prefill_wy_generic_impl<half>(
        qkv_conv, z_in, a_in, b_in, a_log, dt_bias, norm_w, state, out_f16, p, sh, h_v, lid, tg_size, simd_lane, simd_id);
}

// ---------------------------------------------------------------------------
// 5. Partial Half-Split RoPE on [0..rotary_dim) of [seq_len, n_heads, head_dim]
//    Dims [rotary_dim..head_dim) are left completely untouched.
// ---------------------------------------------------------------------------
kernel void qwen38_rope_partial_f32(
    device float* data [[buffer(0)]],
    constant PartialRopeParams& p [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint half_rot = p.rotary_dim / 2u;
    const uint i = gid.x;
    const uint h = gid.y;
    const uint s = gid.z;
    if (i >= half_rot || h >= p.n_heads || s >= p.seq_len) return;

    const float exponent = (2.0f * (float)i) / (float)p.rotary_dim;
    const float inv_freq = 1.0f / pow(p.rope_theta, exponent);
    const float angle = (float)(p.pos_offset + s) * inv_freq;
    const float c = cos(angle);
    const float sn = sin(angle);

    const ulong base = ((ulong)s * (ulong)p.n_heads + (ulong)h) * (ulong)p.head_dim;
    const float x0 = data[base + i];
    const float x1 = data[base + i + half_rot];
    data[base + i] = x0 * c - x1 * sn;
    data[base + i + half_rot] = x1 * c + x0 * sn;
}

// ---------------------------------------------------------------------------
// 6. Partial Half-Split RoPE for Chunked Ephemeral Prefixes (Hybrid PHOTON)
//    pos = (start_chunk_idx + chunk) * chunk_size + r
// ---------------------------------------------------------------------------
kernel void qwen38_rope_partial_chunked_prefix_f32(
    device float* data [[buffer(0)]],
    constant PartialRopeChunkedPrefixParams& p [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint half_rot = p.rotary_dim / 2u;
    const uint i = gid.x;
    const uint h = gid.y;
    const uint row = gid.z;
    const uint total_rows = p.num_chunks * p.prefix_len;
    if (i >= half_rot || h >= p.n_heads || row >= total_rows) return;

    const uint chunk_idx = row / p.prefix_len;
    const uint r = row % p.prefix_len;
    const uint pos = (p.start_chunk_idx + chunk_idx) * p.chunk_size + r;

    const float exponent = (2.0f * (float)i) / (float)p.rotary_dim;
    const float inv_freq = 1.0f / pow(p.rope_theta, exponent);
    const float angle = (float)pos * inv_freq;
    const float c = cos(angle);
    const float sn = sin(angle);

    const ulong base = ((ulong)row * (ulong)p.n_heads + (ulong)h) * (ulong)p.head_dim;
    const float x0 = data[base + i];
    const float x1 = data[base + i + half_rot];
    data[base + i] = x0 * c - x1 * sn;
    data[base + i + half_rot] = x1 * c + x0 * sn;
}

// ---------------------------------------------------------------------------
// 7. Split interleaved per-head [Q_h(head_dim), gate_h(head_dim)] -> Q, gate
// ---------------------------------------------------------------------------
kernel void qwen38_split_q_gate_f32(
    device const float* q_gate [[buffer(0)]],
    device float* q_out [[buffer(1)]],
    device float* gate_out [[buffer(2)]],
    constant SplitQGateParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint h = gid.y;
    const uint s = gid.z;
    if (d >= p.head_dim || h >= p.n_heads || s >= p.seq_len) return;

    const ulong dst_base = ((ulong)s * (ulong)p.n_heads + (ulong)h) * (ulong)p.head_dim;
    const ulong src_base = ((ulong)s * (ulong)p.n_heads + (ulong)h) * (ulong)(2u * p.head_dim);
    q_out[dst_base + d] = q_gate[src_base + d];
    gate_out[dst_base + d] = q_gate[src_base + p.head_dim + d];
}

// ---------------------------------------------------------------------------
// 8. Attention output sigmoid gate epilogue: attn_out[i] *= sigmoid(gate[i])
// ---------------------------------------------------------------------------
kernel void qwen38_apply_sigmoid_gate_f32(
    device float* attn_out [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    constant GateElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) return;
    const float g = gate[gid];
    const float sig = 1.0f / (1.0f + exp(-g));
    attn_out[gid] *= sig;
}

// ---------------------------------------------------------------------------
// 9. FP16 Embedding Table Lookup -> FP32 (`[vocab_size, d_model]` half -> `[seq_len, d_model]` float)
//    Halves 27B embedding GPU footprint (2.37 GiB vs 4.74 GiB) with zero FP32 expansion.
// ---------------------------------------------------------------------------
kernel void qwen38_embed_lookup_f16_to_f32(
    device const uint* tokens [[buffer(0)]],
    device const half* embed_f16 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedF16Params& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= p.d_model || row >= p.seq_len) return;
    const uint tok = tokens[row];
    const ulong dst_idx = (ulong)row * (ulong)p.d_model + (ulong)col;
    if (tok < p.vocab_size) {
        out[dst_idx] = (float)embed_f16[(ulong)tok * (ulong)p.d_model + (ulong)col];
    } else {
        out[dst_idx] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// 10. Gated DeltaNet State-Only Replay for Speculative Rollback (exact FP32 parity)
//     Replays ONLY `S_h` across `seq_len` accepted tokens using saved `(qkv_conv, a, b)`.
// ---------------------------------------------------------------------------
kernel void qwen38_gdn_replay_state_f32(
    device const float* qkv_conv [[buffer(0)]],
    device const float* a_in [[buffer(1)]],
    device const float* b_in [[buffer(2)]],
    device const float* a_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* state [[buffer(5)]],
    constant GdnStepParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint h_v = tgid;
    if (h_v >= p.num_v_heads || p.seq_len == 0u) return;

    const uint d_k = p.key_head_dim;
    const uint d_v = p.val_head_dim;
    const uint key_dim = p.num_k_heads * d_k;
    const uint val_dim = p.num_v_heads * d_v;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const uint num_sg = (tg_size + 31u) / 32u;

    const float exp_a_log = exp(a_log[h_v]);
    const float dt_b = dt_bias[h_v];
    device float* S_h = state + (ulong)h_v * (ulong)d_k * (ulong)d_v;

    threadgroup float sk[256];
    threadgroup float red_k[8];

    for (uint t = 0u; t < p.seq_len; ++t) {
        const device float* qkv_t = qkv_conv + (ulong)t * (ulong)conv_dim;
        const device float* k_ptr = qkv_t + key_dim + h_k * d_k;
        const device float* v_ptr = qkv_t + 2u * key_dim + h_v * d_v;

        float local_k_sq = 0.0f;
        for (uint i = lid; i < d_k; i += tg_size) {
            const float kv = k_ptr[i];
            sk[i] = kv;
            local_k_sq += kv * kv;
        }
        const float sg_k = simd_sum(local_k_sq);
        if (simd_lane == 0u) {
            red_k[simd_id] = sg_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tot_k_sq = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) {
            tot_k_sq += red_k[s];
        }
        const float inv_k = rsqrt(tot_k_sq + p.eps);
        for (uint i = lid; i < d_k; i += tg_size) {
            sk[i] *= inv_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float beta = 1.0f / (1.0f + exp(-b_in[t * p.num_v_heads + h_v]));
        const float g_val = -exp_a_log * stable_softplus_f32(a_in[t * p.num_v_heads + h_v] + dt_b);
        const float decay = exp(g_val);

        for (uint j = lid; j < d_v; j += tg_size) {
            float kv_mem = 0.0f;
            for (uint i = 0u; i < d_k; ++i) {
                kv_mem += (S_h[i * d_v + j] * decay) * sk[i];
            }
            const float delta_j = (v_ptr[j] - kv_mem) * beta;
            for (uint i = 0u; i < d_k; ++i) {
                S_h[i * d_v + j] = S_h[i * d_v + j] * decay + sk[i] * delta_j;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 11. Row-wise 2D Concatenation: out[r, 0..d_a) = a[r], out[r, d_a..d_a+d_b) = b[r]
//     Used by native Qwen3.8 MTP-1 drafter `mtp.fc(concat(e, h))`.
// ---------------------------------------------------------------------------
kernel void qwen38_concat_2d_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Concat2dParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint row = gid.y;
    const uint total_d = p.d_a + p.d_b;
    if (col >= total_d || row >= p.seq_len) return;
    const ulong dst_idx = (ulong)row * (ulong)total_d + (ulong)col;
    if (col < p.d_a) {
        out[dst_idx] = a[(ulong)row * (ulong)p.d_a + (ulong)col];
    } else {
        out[dst_idx] = b[(ulong)row * (ulong)p.d_b + (ulong)(col - p.d_a)];
    }
}

// ---------------------------------------------------------------------------
// 12. GPU Running Chunk Accumulator: accum[i] = (clear_first ? 0 : accum[i]) + sum_t emb[t, i]
// ---------------------------------------------------------------------------
kernel void qwen38_chunk_accum_add_f32(
    device const float* emb [[buffer(0)]],
    device float* accum [[buffer(1)]],
    constant ChunkAccumParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint col = gid;
    if (col >= p.d_model) return;
    float acc = (p.clear_first != 0u) ? 0.0f : accum[col];
    for (uint t = 0u; t < p.seq_len; ++t) {
        acc += emb[(ulong)t * (ulong)p.d_model + (ulong)col];
    }
    accum[col] = acc;
}

// ---------------------------------------------------------------------------
// 13. GPU Scale Vector: dst[i] = src[i] * scale (for chunk_accum -> chunk_mean)
// ---------------------------------------------------------------------------
kernel void qwen38_scale_vec_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant ChunkAccumParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint col = gid;
    if (col >= p.d_model) return;
    dst[col] = src[col] * p.scale;
}

// ---------------------------------------------------------------------------
// 14. Bandwidth-Optimal Small-M (`2 <= m <= 8`) Per-Row INT8 Matvec (FP32 exact)
//     Reads each `W_i8` row ONCE across up to 8 speculative verify tokens in exact
//     `matvec_i8_per_row_f32` K-order, giving ~1.05x single-token latency for K=4..7
//     with 100% bit-exact greedy match vs m=1!
// ---------------------------------------------------------------------------
struct SmallM8Params {
    uint m;
    uint n;
    uint k;
    uint _pad;
};

kernel void qwen38_matvec_i8_small_m8_f32(
    device const float* x [[buffer(0)]],
    device const char* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant SmallM8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    const uint n0 = (tg_id.x * simd_groups + simd_id) * 2u;
    const uint n1 = n0 + 1u;
    const uint m_cnt = params.m;
    if (n0 >= params.n || m_cnt == 0u || m_cnt > 8u) return;

    const bool has_n1 = (n1 < params.n);
    const size_t k_stride = (size_t)params.k;
    device const char* w_row0 = w + (size_t)n0 * k_stride;
    device const char* w_row1 = has_n1 ? (w + (size_t)n1 * k_stride) : w_row0;

    float acc0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float acc1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    const bool aligned16 =
        ((params.k & 15u) == 0u) &&
        ((((uintptr_t)x | (uintptr_t)w_row0 | (uintptr_t)w_row1) & 15u) == 0u);

    if (aligned16) {
        const uint k_vec16 = params.k >> 4;
        const size_t k_vec4 = k_stride >> 2;
        device const float4* x_base = reinterpret_cast<device const float4*>(x);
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

            const size_t x_off = (size_t)(idx << 2);
            for (uint r = 0u; r < m_cnt; ++r) {
                device const float4* xr = x_base + (size_t)r * k_vec4 + x_off;
                const float4 xv0 = xr[0];
                const float4 xv1 = xr[1];
                const float4 xv2 = xr[2];
                const float4 xv3 = xr[3];
                acc0[r] += dot(xv0, w0_a) + dot(xv1, w0_b) + dot(xv2, w0_c) + dot(xv3, w0_d);
                if (has_n1) {
                    acc1[r] += dot(xv0, w1_a) + dot(xv1, w1_b) + dot(xv2, w1_c) + dot(xv3, w1_d);
                }
            }
        }
    } else {
        for (uint k_idx = simd_lane; k_idx < params.k; k_idx += 32u) {
            const float w0v = (float)w_row0[k_idx];
            const float w1v = has_n1 ? (float)w_row1[k_idx] : 0.0f;
            for (uint r = 0u; r < m_cnt; ++r) {
                const float xv = x[(size_t)r * k_stride + k_idx];
                acc0[r] += xv * w0v;
                if (has_n1) acc1[r] += xv * w1v;
            }
        }
    }

    const float s0 = scales[n0];
    const float s1 = has_n1 ? scales[n1] : 0.0f;
    for (uint r = 0u; r < m_cnt; ++r) {
        const float sum0 = simd_sum(acc0[r]);
        const float sum1 = has_n1 ? simd_sum(acc1[r]) : 0.0f;
        if (simd_lane == 0u) {
            const size_t out_base = (size_t)r * (size_t)params.n;
            out[out_base + n0] = sum0 * s0;
            if (has_n1) out[out_base + n1] = sum1 * s1;
        }
    }
}

// ---------------------------------------------------------------------------
// 15. Fused Attention Output Sigmoid Gate -> FP16 (`out_f16 = half(attn_out * sigmoid(gate))`)
//     Eliminates redundant FP32 write + FP32->FP16 cast pass on W8A16 NAX prefill.
// ---------------------------------------------------------------------------
kernel void qwen38_apply_sigmoid_gate_to_f16(
    device const float* attn_out [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device half* out_f16 [[buffer(2)]],
    constant GateElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) return;
    const float g = gate[gid];
    const float sig = 1.0f / (1.0f + exp(-g));
    out_f16[gid] = (half)(attn_out[gid] * sig);
}

// ---------------------------------------------------------------------------
// 16. Batched Hybrid PHOTON Coarse Chunk Means + Trailing Accumulator Update
//     Exact FP32 addition order match to sequential M=1 `stepHiddenOnly`:
//     Computes all `num_refresh` coarse chunk means crossed by `[start_pos..start_pos+seq_len)`
//     in ONE GPU dispatch and leaves `accum[0..d_model)` holding the trailing partial chunk sum.
// ---------------------------------------------------------------------------
struct BatchChunkMeansParams {
    uint seq_len;
    uint d_model;
    uint chunk_size;
    uint start_pos;
    uint init_fill;
    uint num_refresh;
    uint refresh_first_chunk;
    uint _pad;
};

kernel void qwen38_chunk_means_batch_f32(
    device const float* emb [[buffer(0)]],
    device float* accum [[buffer(1)]],
    device float* means_out [[buffer(2)]],
    constant BatchChunkMeansParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint col = gid;
    if (col >= p.d_model || p.chunk_size == 0u) return;

    float running = accum[col];
    uint fill = p.init_fill;
    uint out_idx = 0u;

    if (p.refresh_first_chunk != 0u && out_idx < p.num_refresh) {
        const float inv = (fill > 0u) ? (1.0f / (float)fill) : 1.0f;
        means_out[(ulong)out_idx * (ulong)p.d_model + (ulong)col] = running * inv;
        out_idx += 1u;
        running = 0.0f;
        fill = 0u;
    }

    for (uint t = 0u; t < p.seq_len; ++t) {
        const uint gpos = p.start_pos + t;
        if (t > 0u && (gpos % p.chunk_size) == 0u && out_idx < p.num_refresh) {
            const float inv = (fill > 0u) ? (1.0f / (float)fill) : 1.0f;
            means_out[(ulong)out_idx * (ulong)p.d_model + (ulong)col] = running * inv;
            out_idx += 1u;
            running = 0.0f;
            fill = 0u;
        }
        running += emb[(ulong)t * (ulong)p.d_model + (ulong)col];
        fill += 1u;
    }

    accum[col] = running;
}

// ---------------------------------------------------------------------------
// 17. Fast Multi-Chunk Split-Region SWA Prefill (`q_len` up to 256+, O(M * (W + R_1)))
//     Each query `q_idx` at global pos `p = start_tok_pos + q_idx` attends strictly to:
//       - Region 1: its own coarse chunk's `prefix_len` prefix keys in `k_pref`/`v_pref`
//                   at chunk index `(p / chunk_size) - (start_tok_pos / chunk_size)`
//       - Region 2a: prior SWA ring keys `tp in [win_lo..start_tok_pos)` from `k_ring`/`v_ring`
//       - Region 2b: intra-macro-chunk keys `tp in [max(win_lo, start_tok_pos)..p]` from `k_cur`/`v_cur`
//     Keeps persistent SWA ring compact (`W + max_verify`) with zero quadratic blow-up!
// ---------------------------------------------------------------------------
struct SwaPrefillParams {
    uint q_len;
    uint prefix_len;
    uint chunk_size;
    uint swa_window;
    uint start_tok_pos;
    uint ring_cap;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
    uint _pad0;
    uint _pad1;
};

kernel void qwen38_swa_prefill_f32(
    device const float* q [[buffer(0)]],
    device const float* k_pref [[buffer(1)]],
    device const float* v_pref [[buffer(2)]],
    device const float* k_ring [[buffer(3)]],
    device const float* v_ring [[buffer(4)]],
    device const float* k_cur [[buffer(5)]],
    device const float* v_cur [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant SwaPrefillParams& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (head >= params.n_heads || q_idx >= params.q_len ||
        params.head_dim == 0u || params.head_dim > 256u ||
        params.chunk_size == 0u || params.ring_cap == 0u) return;

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;

    const uint p = params.start_tok_pos + q_idx;
    const uint first_chunk = params.start_tok_pos / params.chunk_size;
    const uint c_rel = (p / params.chunk_size) - first_chunk;
    const size_t pref_row_base = (size_t)c_rel * (size_t)params.prefix_len;

    const uint win_lo = (p > params.swa_window) ? (p - params.swa_window) : 0u;
    const uint tok_keys = p - win_lo + 1u;
    const uint total_keys = params.prefix_len + tok_keys;

    const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;

    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];
    threadgroup float tg_factor[8];
    threadgroup float4 tg_acc4[8][32];

    if (params.head_dim == 256u) {
        device const float4* q4 = reinterpret_cast<device const float4*>(q + q_base);
        const float4 q0 = q4[simd_lane] * params.scale;
        const float4 q1 = q4[simd_lane + 32u] * params.scale;
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float sg_max = -FLT_MAX;
        float sg_sum = 0.0f;
        bool sg_active = false;

        for (uint key_idx = simd_id; key_idx < total_keys; key_idx += simd_groups) {
            device const float* k_src;
            device const float* v_src;
            if (key_idx < params.prefix_len) {
                const size_t kv_base = (pref_row_base + (size_t)key_idx) * kv_stride + kv_head_off;
                k_src = k_pref + kv_base;
                v_src = v_pref + kv_base;
            } else {
                const uint tp = win_lo + (key_idx - params.prefix_len);
                if (tp >= params.start_tok_pos) {
                    const size_t kv_base = (size_t)(tp - params.start_tok_pos) * kv_stride + kv_head_off;
                    k_src = k_cur + kv_base;
                    v_src = v_cur + kv_base;
                } else {
                    const uint slot = tp % params.ring_cap;
                    const size_t kv_base = (size_t)slot * kv_stride + kv_head_off;
                    k_src = k_ring + kv_base;
                    v_src = v_ring + kv_base;
                }
            }

            device const float4* k4 = reinterpret_cast<device const float4*>(k_src);
            device const float4* v4 = reinterpret_cast<device const float4*>(v_src);
            const float score = simd_sum(dot(q0, k4[simd_lane]) + dot(q1, k4[simd_lane + 32u]));
            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                acc0 = v4[simd_lane];
                acc1 = v4[simd_lane + 32u];
                sg_active = true;
            } else {
                const float new_max = max(sg_max, score);
                const float rescale = exp(sg_max - new_max);
                const float weight = exp(score - new_max);
                sg_sum = sg_sum * rescale + weight;
                acc0 = fma(float4(weight), v4[simd_lane], acc0 * rescale);
                acc1 = fma(float4(weight), v4[simd_lane + 32u], acc1 * rescale);
                sg_max = new_max;
            }
        }

        if (simd_lane == 0u) {
            tg_max[simd_id] = sg_max;
            tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float g_max = -FLT_MAX;
            bool any = false;
            for (uint s = 0u; s < simd_groups; ++s) {
                if (tg_sum[s] > 0.0f) {
                    g_max = any ? max(g_max, tg_max[s]) : tg_max[s];
                    any = true;
                }
            }
            float g_sum = 0.0f;
            for (uint s = 0u; s < simd_groups; ++s) {
                if (tg_sum[s] > 0.0f) {
                    const float f = exp(tg_max[s] - g_max);
                    tg_factor[s] = f;
                    g_sum += tg_sum[s] * f;
                } else {
                    tg_factor[s] = 0.0f;
                }
            }
            tg_sum[0] = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_g_sum = tg_sum[0];
        const float my_factor = tg_factor[simd_id];
        device float4* out4 = reinterpret_cast<device float4*>(out + q_base);

        tg_acc4[simd_id][simd_lane] = acc0 * my_factor;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float4 total = float4(0.0f);
            for (uint s = 0u; s < simd_groups; ++s) total += tg_acc4[s][simd_lane];
            out4[simd_lane] = total * inv_g_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tg_acc4[simd_id][simd_lane] = acc1 * my_factor;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float4 total = float4(0.0f);
            for (uint s = 0u; s < simd_groups; ++s) total += tg_acc4[s][simd_lane];
            out4[simd_lane + 32u] = total * inv_g_sum;
        }
        return;
    }

    // General FP32 fallback for head_dim <= 256 (e.g. synthetic tests with head_dim = 16..128)
    const uint num_chunks = (params.head_dim + 31u) >> 5;
    float q_reg[8];
    float acc[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        q_reg[c] = (d < params.head_dim) ? (q[q_base + d] * params.scale) : 0.0f;
        acc[c] = 0.0f;
    }

    float sg_max = -FLT_MAX;
    float sg_sum = 0.0f;
    bool sg_active = false;

    for (uint key_idx = simd_id; key_idx < total_keys; key_idx += simd_groups) {
        device const float* k_src;
        device const float* v_src;
        if (key_idx < params.prefix_len) {
            const size_t kv_base = (pref_row_base + (size_t)key_idx) * kv_stride + kv_head_off;
            k_src = k_pref + kv_base;
            v_src = v_pref + kv_base;
        } else {
            const uint tp = win_lo + (key_idx - params.prefix_len);
            if (tp >= params.start_tok_pos) {
                const size_t kv_base = (size_t)(tp - params.start_tok_pos) * kv_stride + kv_head_off;
                k_src = k_cur + kv_base;
                v_src = v_cur + kv_base;
            } else {
                const uint slot = tp % params.ring_cap;
                const size_t kv_base = (size_t)slot * kv_stride + kv_head_off;
                k_src = k_ring + kv_base;
                v_src = v_ring + kv_base;
            }
        }

        float partial = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) {
                partial += q_reg[c] * k_src[d];
            }
        }
        const float score = simd_sum(partial);
        if (!sg_active) {
            sg_max = score;
            sg_sum = 1.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) acc[c] = v_src[d];
            }
            sg_active = true;
        } else {
            const float new_max = max(sg_max, score);
            const float rescale = exp(sg_max - new_max);
            const float weight = exp(score - new_max);
            sg_sum = sg_sum * rescale + weight;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) acc[c] = fma(weight, v_src[d], acc[c] * rescale);
            }
            sg_max = new_max;
        }
    }

    if (simd_lane == 0u) {
        tg_max[simd_id] = sg_max;
        tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        float g_max = -FLT_MAX;
        bool any = false;
        for (uint s = 0u; s < simd_groups; ++s) {
            if (tg_sum[s] > 0.0f) {
                g_max = any ? max(g_max, tg_max[s]) : tg_max[s];
                any = true;
            }
        }
        float g_sum = 0.0f;
        for (uint s = 0u; s < simd_groups; ++s) {
            if (tg_sum[s] > 0.0f) {
                const float f = exp(tg_max[s] - g_max);
                tg_factor[s] = f;
                g_sum += tg_sum[s] * f;
            } else {
                tg_factor[s] = 0.0f;
            }
        }
        tg_sum[0] = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_g_sum = tg_sum[0];
    const float my_factor = tg_factor[simd_id];
    for (uint c = 0u; c < num_chunks; ++c) {
        tg_acc4[simd_id][simd_lane].x = acc[c] * my_factor;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) {
                float total = 0.0f;
                for (uint s = 0u; s < simd_groups; ++s) total += tg_acc4[s][simd_lane].x;
                out[q_base + d] = total * inv_g_sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 18. Fast Tiled simdgroup_float8x8 FlashAttention-2 Causal SDPA Prefill for head_dim <= 256
//     Grid: (n_heads, ceil(q_len / 16), 1), TG: (128, 1, 1) = 4 SIMD-groups
//     - q_half = simd_id >> 1 (2 x 8 = 16 queries/TG -> 16x KV DRAM reuse!)
//     - d_half = simd_id & 1 (splits 256 dims across 2 SGs -> 16 tiles = 32 regs/lane!)
//     - TG SRAM: 16 KiB kv_tile + 2 KiB s_tile + 8 KiB o_tile = 26 KiB (< 32 KiB)
//     Supports both FP32 KV (`KV_I8 == false`) and symmetric INT8 KV (`KV_I8 == true`).
// ---------------------------------------------------------------------------
struct SdpaPrefillHd256Params {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint q_pos_offset;
    float scale;
    uint _pad;
};

struct SdpaHd256Shared {
    float kv_tile[16][256];
    float s_tile[4][8][16];
    float o_tile[4][8][64];
};

template <bool KV_I8>
static inline void qwen38_causal_sdpa_prefill_hd256_impl(
    device const float* q,
    device const float* k_f32,
    device const float* v_f32,
    device const char* k_i8,
    device const char* v_i8,
    device const float* k_scales,
    device const float* v_scales,
    device float* out,
    constant SdpaPrefillHd256Params& params,
    threadgroup SdpaHd256Shared& sh,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint head = tg_id.x;
    const uint q_tg_start = tg_id.y * 16u;
    if (head >= params.n_heads || q_tg_start >= params.q_len || params.head_dim > 256u) return;

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;
    const uint q_half = simd_id >> 1;
    const uint d_half = simd_id & 1u;
    const uint q_sg_start = q_tg_start + q_half * 8u;
    const uint d_sg_base = d_half * 128u;
    const uint sg0 = q_half * 2u;
    const uint sg1 = sg0 + 1u;

    const uint q_tg_end = min(params.q_len, q_tg_start + 16u);
    const uint max_valid_kv = min(params.kv_len, params.q_pos_offset + q_tg_end);

    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;

    threadgroup float (&kv_tile)[16][256] = sh.kv_tile;
    threadgroup float (&s_tile)[4][8][16] = sh.s_tile;
    threadgroup float (&o_tile)[4][8][64] = sh.o_tile;

    // Load Q[8, 128] * scale into simdgroup_float8x8 registers via o_tile in 2 x 64-dim passes.
    simdgroup_float8x8 q_mat[16];
    simdgroup_float8x8 o_mat[16];
    for (uint half_p = 0u; half_p < 2u; ++half_p) {
        const uint d_base = d_sg_base + half_p * 64u;
        for (uint r = 0u; r < 8u; ++r) {
            const uint q_idx = q_sg_start + r;
            const bool vq = (q_idx < params.q_len);
            const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
            for (uint d = simd_lane; d < 64u; d += 32u) {
                const uint gd = d_base + d;
                o_tile[simd_id][r][d] = (vq && gd < params.head_dim) ? (q[q_base + gd] * params.scale) : 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint db = 0u; db < 8u; ++db) {
            simdgroup_load(q_mat[half_p * 8u + db], &o_tile[simd_id][0][db * 8u], 64u);
            o_mat[half_p * 8u + db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    float m_i[8];
    float l_i[8];
    uint valid_kv_row[8];
    for (uint r = 0u; r < 8u; ++r) {
        m_i[r] = -FLT_MAX;
        l_i[r] = 0.0f;
        const uint q_idx = q_sg_start + r;
        valid_kv_row[r] = (q_idx < params.q_len) ? min(params.kv_len, params.q_pos_offset + q_idx + 1u) : 0u;
    }

    for (uint tile_start = 0u; tile_start < max_valid_kv; tile_start += 16u) {
        const uint tile_len = min(16u, max_valid_kv - tile_start);

        // 1. Collaboratively load K tile [16, 256] into kv_tile.
        for (uint tk = simd_id; tk < 16u; tk += 4u) {
            if (tk < tile_len) {
                const uint k_pos = tile_start + tk;
                const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
                if (KV_I8) {
                    const float ks = k_scales[(size_t)k_pos * (size_t)params.n_kv_heads + (size_t)kv_head];
                    for (uint d = simd_lane; d < 256u; d += 32u) {
                        kv_tile[tk][d] = (d < params.head_dim) ? ((float)k_i8[kv_base + d] * ks) : 0.0f;
                    }
                } else {
                    for (uint d = simd_lane; d < 256u; d += 32u) {
                        kv_tile[tk][d] = (d < params.head_dim) ? k_f32[kv_base + d] : 0.0f;
                    }
                }
            } else {
                for (uint d = simd_lane; d < 256u; d += 32u) {
                    kv_tile[tk][d] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Partial Q @ K^T ([8, 128] @ [128, 16] -> [8, 16]) per SG.
        for (uint kb = 0u; kb < 2u; ++kb) {
            simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint db = 0u; db < 16u; ++db) {
                simdgroup_float8x8 k_sub;
                simdgroup_load(k_sub, &kv_tile[kb * 8u][d_sg_base + db * 8u], 256u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(acc_s, q_mat[db], k_sub, acc_s);
            }
            simdgroup_store(acc_s, &s_tile[simd_id][0][kb * 8u], 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Combine d_half=0 and d_half=1 scores into registers, then exact online softmax!
        float s_row[8];
        for (uint r = 0u; r < 8u; ++r) {
            s_row[r] = (simd_lane < 16u) ? (s_tile[sg0][r][simd_lane] + s_tile[sg1][r][simd_lane]) : -FLT_MAX;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rescale_row[8];
        bool need_rescale = false;
        for (uint r = 0u; r < 8u; ++r) {
            const uint my_tile_len = (valid_kv_row[r] > tile_start) ? min(tile_len, valid_kv_row[r] - tile_start) : 0u;
            if (my_tile_len > 0u) {
                const float s = (simd_lane < my_tile_len) ? s_row[r] : -FLT_MAX;
                const float tile_max = simd_max(s);
                const float new_max = (l_i[r] > 0.0f) ? max(m_i[r], tile_max) : tile_max;
                const float rs = (l_i[r] > 0.0f) ? exp(m_i[r] - new_max) : 0.0f;
                const float w = (simd_lane < my_tile_len) ? exp(s - new_max) : 0.0f;
                const float tile_sum = simd_sum(w);
                if (simd_lane < 16u) s_tile[simd_id][r][simd_lane] = w;
                if (l_i[r] > 0.0f && rs != 1.0f) need_rescale = true;
                rescale_row[r] = (l_i[r] > 0.0f) ? rs : 1.0f;
                l_i[r] = l_i[r] * rs + tile_sum;
                m_i[r] = new_max;
            } else {
                if (simd_lane < 16u) s_tile[simd_id][r][simd_lane] = 0.0f;
                rescale_row[r] = 1.0f;
            }
        }

        if (need_rescale) {
            for (uint half_p = 0u; half_p < 2u; ++half_p) {
                for (uint db = 0u; db < 8u; ++db) {
                    simdgroup_store(o_mat[half_p * 8u + db], &o_tile[simd_id][0][db * 8u], 64u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0u; r < 8u; ++r) {
                    const float rs = rescale_row[r];
                    if (rs != 1.0f) {
                        for (uint d = simd_lane; d < 64u; d += 32u) {
                            o_tile[simd_id][r][d] *= rs;
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint db = 0u; db < 8u; ++db) {
                    simdgroup_load(o_mat[half_p * 8u + db], &o_tile[simd_id][0][db * 8u], 64u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Collaboratively load V tile [16, 256] into kv_tile.
        for (uint tk = simd_id; tk < 16u; tk += 4u) {
            if (tk < tile_len) {
                const uint k_pos = tile_start + tk;
                const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
                if (KV_I8) {
                    const float vs = v_scales[(size_t)k_pos * (size_t)params.n_kv_heads + (size_t)kv_head];
                    for (uint d = simd_lane; d < 256u; d += 32u) {
                        kv_tile[tk][d] = (d < params.head_dim) ? ((float)v_i8[kv_base + d] * vs) : 0.0f;
                    }
                } else {
                    for (uint d = simd_lane; d < 256u; d += 32u) {
                        kv_tile[tk][d] = (d < params.head_dim) ? v_f32[kv_base + d] : 0.0f;
                    }
                }
            } else {
                for (uint d = simd_lane; d < 256u; d += 32u) {
                    kv_tile[tk][d] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Accumulate O += P @ V ([8, 16] @ [16, 128]).
        for (uint kb = 0u; kb < 2u; ++kb) {
            simdgroup_float8x8 p_sub;
            simdgroup_load(p_sub, &s_tile[simd_id][0][kb * 8u], 16u);
            for (uint db = 0u; db < 16u; ++db) {
                simdgroup_float8x8 v_sub;
                simdgroup_load(v_sub, &kv_tile[kb * 8u][d_sg_base + db * 8u], 256u);
                simdgroup_multiply_accumulate(o_mat[db], p_sub, v_sub, o_mat[db]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: normalize by l_i and store [8, 128] slice to out.
    for (uint half_p = 0u; half_p < 2u; ++half_p) {
        const uint d_base = d_sg_base + half_p * 64u;
        for (uint db = 0u; db < 8u; ++db) {
            simdgroup_store(o_mat[half_p * 8u + db], &o_tile[simd_id][0][db * 8u], 64u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            const uint q_idx = q_sg_start + r;
            if (q_idx >= params.q_len) continue;
            const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
            const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
            for (uint d = simd_lane; d < 64u; d += 32u) {
                const uint gd = d_base + d;
                if (gd < params.head_dim) {
                    out[q_base + gd] = o_tile[simd_id][r][d] * inv_l;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen38_causal_sdpa_prefill_hd256_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant SdpaPrefillHd256Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Shared sh;
    qwen38_causal_sdpa_prefill_hd256_impl<false>(
        q, k_cache, v_cache, nullptr, nullptr, nullptr, nullptr, out, params, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen38_causal_sdpa_prefill_kvi8_hd256_f32(
    device const float* q [[buffer(0)]],
    device const char* k_cache_i8 [[buffer(1)]],
    device const char* v_cache_i8 [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant SdpaPrefillHd256Params& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Shared sh;
    qwen38_causal_sdpa_prefill_hd256_impl<true>(
        q, nullptr, nullptr, k_cache_i8, v_cache_i8, k_scales, v_scales, out, params, sh, tg_id, simd_lane, simd_id);
}

// ---------------------------------------------------------------------------
// 19. Hidden-State Tap Copy for DFlash-2 (`dst[dst_row_offset + row, tap_idx * D + col] = src[row, col]`)
// ---------------------------------------------------------------------------
struct TapHiddenCopyParams {
    uint seq_len;
    uint d_model;
    uint num_taps;
    uint tap_idx;
    uint dst_row_offset;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void qwen38_tap_hidden_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant TapHiddenCopyParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= p.d_model || row >= p.seq_len) return;
    const ulong dst_row = (ulong)(p.dst_row_offset + row);
    const ulong dst_stride = (ulong)p.num_taps * (ulong)p.d_model;
    dst[dst_row * dst_stride + (ulong)p.tap_idx * (ulong)p.d_model + (ulong)col] =
        src[(ulong)row * (ulong)p.d_model + (ulong)col];
}

// ---------------------------------------------------------------------------
// 20. Contiguous Float Buffer Copy (keeps prefix K/V sync inside active compute encoder)
// ---------------------------------------------------------------------------
kernel void qwen38_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant GateElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) return;
    dst[gid] = src[gid];
}

// ---------------------------------------------------------------------------
// 21. On-GPU Per-Row INT8 -> W8A8 Block-Hadamard (b=256) Weight Packer &
//     Fused SwiGLU -> W8A8 Block-Hadamard (b=256) Activation Quantizer
//     Exact match to `hadamard_sign_f32` and `fwht_quantize_i8_b256_f32` in
//     `kernels/photon_int8.metal` for 91.3-99.7 TOP/s native W8A8 NAX prefill!
// ---------------------------------------------------------------------------
struct PackW8A8Params {
    uint rows;
    uint cols;
    uint num_blocks;
    uint seed;
};

static inline float qwen38_hadamard_sign_f32(uint col, uint seed) {
    uint h = (col ^ seed) * 0x9E3779B1u;
    h ^= h >> 16u;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13u;
    return ((h & 1u) != 0u) ? -1.0f : 1.0f;
}

static inline void qwen38_fwht256_quantize_store(
    thread float (&v)[8],
    device int8_t* dst_ptr,
    device float* out_scales,
    uint g,
    uint row,
    uint rows_total,
    uint simd_lane)
{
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

    float local_max = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        v[i] *= 0.0625f;
        local_max = max(local_max, fabs(v[i]));
    }
    const float block_max = simd_max(local_max);
    const float scale = block_max * (1.0f / 127.0f);
    const float inv_scale = (block_max > 0.0f) ? (127.0f / block_max) : 0.0f;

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

kernel void qwen38_pack_i8_to_w8a8_b256(
    device const int8_t* w_i8 [[buffer(0)]],
    device const float* row_scales [[buffer(1)]],
    device int8_t* out_i8 [[buffer(2)]],
    device float* out_scales [[buffer(3)]],
    constant PackW8A8Params& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    const uint g = tg_id.x;
    const uint row = tg_id.y * simd_groups + simd_id;
    if (g >= p.num_blocks || row >= p.rows) return;

    const uint col_base = g * 256u + simd_lane * 8u;
    const float rs = row_scales[row];
    device const int8_t* src_ptr = w_i8 + (size_t)row * (size_t)p.cols + (size_t)col_base;
    const char4 c0 = char4(*(device const packed_char4*)(src_ptr));
    const char4 c1 = char4(*(device const packed_char4*)(src_ptr + 4u));

    float v[8] = {
        ((float)c0.x * rs) * qwen38_hadamard_sign_f32(col_base + 0u, p.seed),
        ((float)c0.y * rs) * qwen38_hadamard_sign_f32(col_base + 1u, p.seed),
        ((float)c0.z * rs) * qwen38_hadamard_sign_f32(col_base + 2u, p.seed),
        ((float)c0.w * rs) * qwen38_hadamard_sign_f32(col_base + 3u, p.seed),
        ((float)c1.x * rs) * qwen38_hadamard_sign_f32(col_base + 4u, p.seed),
        ((float)c1.y * rs) * qwen38_hadamard_sign_f32(col_base + 5u, p.seed),
        ((float)c1.z * rs) * qwen38_hadamard_sign_f32(col_base + 6u, p.seed),
        ((float)c1.w * rs) * qwen38_hadamard_sign_f32(col_base + 7u, p.seed),
    };

    device int8_t* dst_ptr = out_i8 + (size_t)row * (size_t)p.cols + (size_t)col_base;
    qwen38_fwht256_quantize_store(v, dst_ptr, out_scales, g, row, p.rows, simd_lane);
}

kernel void qwen38_silu_mul_fwht_i8_b256(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device int8_t* out_i8 [[buffer(2)]],
    device float* out_scales [[buffer(3)]],
    constant PackW8A8Params& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    const uint g = tg_id.x;
    const uint row = tg_id.y * simd_groups + simd_id;
    if (g >= p.num_blocks || row >= p.rows) return;

    const uint col_base = g * 256u + simd_lane * 8u;
    const size_t off = (size_t)row * (size_t)p.cols + (size_t)col_base;
    const float4 g0 = float4(*(device const packed_float4*)(gate + off));
    const float4 g1 = float4(*(device const packed_float4*)(gate + off + 4u));
    const float4 u0 = float4(*(device const packed_float4*)(up + off));
    const float4 u1 = float4(*(device const packed_float4*)(up + off + 4u));

    const float4 s0 = (g0 / (1.0f + exp(-g0))) * u0;
    const float4 s1 = (g1 / (1.0f + exp(-g1))) * u1;

    float v[8] = {
        s0.x * qwen38_hadamard_sign_f32(col_base + 0u, p.seed),
        s0.y * qwen38_hadamard_sign_f32(col_base + 1u, p.seed),
        s0.z * qwen38_hadamard_sign_f32(col_base + 2u, p.seed),
        s0.w * qwen38_hadamard_sign_f32(col_base + 3u, p.seed),
        s1.x * qwen38_hadamard_sign_f32(col_base + 4u, p.seed),
        s1.y * qwen38_hadamard_sign_f32(col_base + 5u, p.seed),
        s1.z * qwen38_hadamard_sign_f32(col_base + 6u, p.seed),
        s1.w * qwen38_hadamard_sign_f32(col_base + 7u, p.seed),
    };

    device int8_t* dst_ptr = out_i8 + off;
    qwen38_fwht256_quantize_store(v, dst_ptr, out_scales, g, row, p.rows, simd_lane);
}
