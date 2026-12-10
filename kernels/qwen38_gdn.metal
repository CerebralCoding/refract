#include <metal_stdlib>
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
//      - Applies fused Gated RMSNorm per token in the chunk.
// ---------------------------------------------------------------------------
constant uint GDN_WY_CHUNK = 16u;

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

    const uint d_k = p.key_head_dim;
    const uint d_v = p.val_head_dim;
    if (d_k > 128u || d_v > 128u) return;

    const uint key_dim = p.num_k_heads * d_k;
    const uint val_dim = p.num_v_heads * d_v;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const uint num_sg = (tg_size + 31u) / 32u;

    const float exp_a_log = exp(a_log[h_v]);
    const float dt_b = dt_bias[h_v];
    device float* S_h = state + (ulong)h_v * (ulong)d_k * (ulong)d_v;

    threadgroup float Q_c[GDN_WY_CHUNK][128];
    threadgroup float K_c[GDN_WY_CHUNK][128];
    threadgroup float W_c[GDN_WY_CHUNK][128];
    threadgroup float G_c[GDN_WY_CHUNK];
    threadgroup float beta_c[GDN_WY_CHUNK];
    threadgroup float T_mat[GDN_WY_CHUNK][GDN_WY_CHUNK];
    threadgroup float QK_mat[GDN_WY_CHUNK][GDN_WY_CHUNK];
    threadgroup float red_a[8];
    threadgroup float red_b[8];

    for (uint c0 = 0u; c0 < p.seq_len; c0 += GDN_WY_CHUNK) {
        const uint C = min(GDN_WY_CHUNK, p.seq_len - c0);

        // 1. Load & L2-normalize Q, K for all C tokens in chunk + compute G_c, beta_c.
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

        // 2. Compute pairwise dot products (K_r . K_u) and (Q_r . K_u) in parallel across C*C pairs.
        //    For C <= 16, C*C <= 256 pairs.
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

        // 3. Invert unit lower triangular (I + A) in-place:
        //    Initially T_mat[r][u] = -A[r][u] for u < r, 1 for u == r.
        //    For r = 1..C-1: T[r][u] = -A[r][u] + sum_{m=u+1..r-1} (-A[r][m]) * T[m][u]
        //    Note: for u = r-1..0, each thread handles a column u < r!
        for (uint r = 1u; r < C; ++r) {
            if (lid < r) {
                const uint u = lid;
                float acc = T_mat[r][u];
                for (uint m = u + 1u; m < r; ++m) {
                    acc += T_mat[r][m] * T_mat[m][u];
                }
                // Store result temporarily in upper triangle T_mat[u][r] (unused) before barrier.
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

        // 4. Form W_c[r][i] = sum_{u<=r} T_mat[r][u] * (beta_c[u] * exp(G_c[u]) * K_c[u][i]).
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

        // 5. Column-parallel state sweep per j in [0..d_v):
        //    Read S_h[:, j] ONCE to compute both (W_c @ S) and (Q_c @ S),
        //    compute V_new = U - W_c @ S, O = O_inter + QK_mat @ V_new,
        //    and update S_h[:, j] ONCE for the entire chunk of C tokens!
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

            // Compute U_c = T_mat @ (beta * V) in registers (16 floats).
            float U_col[GDN_WY_CHUNK];
            for (uint r = 0u; r < C; ++r) {
                float acc = 0.0f;
                for (uint u = 0u; u <= r; ++u) {
                    acc += T_mat[r][u] * u_col[u];
                }
                U_col[r] = acc;
            }

            // Single coalesced read pass over S_h[:, j] for the entire chunk!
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

            // Output O_r = exp(G_r) * (Q_r . S_0) + sum_{u<=r} QK_mat[r][u] * v_new[u].
            for (uint r = 0u; r < C; ++r) {
                float o_rj = exp(G_c[r]) * qs_col[r];
                for (uint u = 0u; u <= r; ++u) {
                    o_rj += QK_mat[r][u] * v_new[u];
                }
                o_col[r] = o_rj;
            }

            // Pre-scale v_new[r] by exp(G_last - G_c[r]) for the single chunk state update!
            float v_upd[GDN_WY_CHUNK];
            for (uint r = 0u; r < C; ++r) {
                v_upd[r] = exp(G_last - G_c[r]) * v_new[r];
            }

            // Single coalesced write pass over S_h[:, j] for the entire chunk!
            for (uint i = 0u; i < d_k; ++i) {
                float s_new = S_h[i * d_v + j] * decay_chunk;
                for (uint r = 0u; r < C; ++r) {
                    s_new += K_c[r][i] * v_upd[r];
                }
                S_h[i * d_v + j] = s_new;
            }
        }

        // 6. Apply Gated RMSNorm for each token r in the chunk.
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
                out[(ulong)t * (ulong)val_dim + h_v * d_v + lid] = (o_j * inv_rms * norm_w[lid]) * silu_z;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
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
