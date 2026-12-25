#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define QWEN38_HAS_MPP_NAX 1
#else
#define QWEN38_HAS_MPP_NAX 0
#endif
using namespace metal;

static inline float refract_safe_inv_scale_i8(float amax) {
    return (amax > 0.0f && isfinite(amax)) ? precise::divide(127.0f, max(amax, 1e-20f)) : 0.0f;
}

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
    uint gate_mode; // 0 = silu (Qwen3.8), 1 = sigmoid (Qwen4)
};

struct PartialRopeParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_offset;
    float rope_theta;
    float yarn_factor;
    uint yarn_orig_max_pos;
    float yarn_beta_fast;
    float yarn_beta_slow;
    float log_theta_hi;
    float log_theta_lo;
};

struct FullQPrepParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_offset;
    uint attn_output_gate;
    float eps;
    float rope_theta;
    float yarn_factor;
    uint yarn_orig_max_pos;
    float yarn_beta_fast;
    float yarn_beta_slow;
    float log_theta_hi;
    float log_theta_lo;
};

struct FullKvPrepParams {
    uint seq_len;
    uint n_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_offset;
    uint rope_pos_offset;
    uint max_seq;
    float eps;
    float rope_theta;
    float yarn_factor;
    uint yarn_orig_max_pos;
    float yarn_beta_fast;
    float yarn_beta_slow;
    float log_theta_hi;
    float log_theta_lo;
    uint _pad;
};

struct PartialMropeParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_add;
    float rope_theta;
    float yarn_factor;
    uint yarn_orig_max_pos;
    float yarn_beta_fast;
    float yarn_beta_slow;
    float log_theta_hi;
    float log_theta_lo;
    uint sec_t;
    uint sec_h;
    uint sec_w;
    uint interleaved;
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
    const uint base_w = c * K;
    const uint hist_len = K - 1u;

    // Fast zero-array scalar-register path for K == 4 (Qwen3.5 / Qwen3.8 / Qwen4).
    if (K == 4u) {
        const float4 wv = *reinterpret_cast<device const float4*>(conv_w + base_w);
        float h0 = conv_state[base_w + 0u];
        float h1 = conv_state[base_w + 1u];
        float h2 = conv_state[base_w + 2u];
        for (uint t = 0u; t < p.seq_len; ++t) {
            const float x_cur = qkv_in[(ulong)t * (ulong)p.conv_dim + (ulong)c];
            const float acc = ((wv.x * h0 + wv.y * h1) + wv.z * h2) + wv.w * x_cur;
            qkv_out[(ulong)t * (ulong)p.conv_dim + (ulong)c] = acc / (1.0f + exp(-acc));
            h0 = h1;
            h1 = h2;
            h2 = x_cur;
        }
        conv_state[base_w + 0u] = h0;
        conv_state[base_w + 1u] = h1;
        conv_state[base_w + 2u] = h2;
        return;
    }

    // Generic fallback for other kernel sizes <= 8.
    float hist[8];
    float w[8];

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

// Non-mutating ping-pong variant for speculative verify: reads `conv_state_in` (const) and writes
// updated history into `conv_state_out` so `conv_state_in` stays intact for zero-blit rollback.
kernel void qwen38_gdn_conv1d_silu_out_f32(
    device const float* qkv_in [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device const float* conv_state_in [[buffer(2)]],
    device float* conv_state_out [[buffer(3)]],
    device float* qkv_out [[buffer(4)]],
    constant GdnConvParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    const uint c = gid;
    if (c >= p.conv_dim || p.seq_len == 0u || p.kernel_size == 0u) return;

    const uint K = p.kernel_size;
    const uint base_w = c * K;
    const uint hist_len = K - 1u;

    if (K == 4u) {
        const float4 wv = *reinterpret_cast<device const float4*>(conv_w + base_w);
        float h0 = conv_state_in[base_w + 0u];
        float h1 = conv_state_in[base_w + 1u];
        float h2 = conv_state_in[base_w + 2u];
        for (uint t = 0u; t < p.seq_len; ++t) {
            const float x_cur = qkv_in[(ulong)t * (ulong)p.conv_dim + (ulong)c];
            const float acc = ((wv.x * h0 + wv.y * h1) + wv.z * h2) + wv.w * x_cur;
            qkv_out[(ulong)t * (ulong)p.conv_dim + (ulong)c] = acc / (1.0f + exp(-acc));
            h0 = h1;
            h1 = h2;
            h2 = x_cur;
        }
        conv_state_out[base_w + 0u] = h0;
        conv_state_out[base_w + 1u] = h1;
        conv_state_out[base_w + 2u] = h2;
        return;
    }

    float hist[8];
    float w[8];
    for (uint j = 0u; j < K; ++j) w[j] = conv_w[base_w + j];
    for (uint j = 0u; j < hist_len; ++j) hist[j] = conv_state_in[base_w + j];

    for (uint t = 0u; t < p.seq_len; ++t) {
        const float x_cur = qkv_in[(ulong)t * (ulong)p.conv_dim + (ulong)c];
        float acc = 0.0f;
        for (uint j = 0u; j < hist_len; ++j) acc += w[j] * hist[j];
        acc += w[hist_len] * x_cur;
        qkv_out[(ulong)t * (ulong)p.conv_dim + (ulong)c] = acc / (1.0f + exp(-acc));
        if (hist_len > 0u) {
            for (uint j = 0u; j + 1u < hist_len; ++j) hist[j] = hist[j + 1u];
            hist[hist_len - 1u] = x_cur;
        }
    }
    for (uint j = 0u; j < hist_len; ++j) conv_state_out[base_w + j] = hist[j];
}

// ---------------------------------------------------------------------------
// Helper: numerically stable FP32 softplus(x) = x > 20 ? x : log(1 + exp(x))
// ---------------------------------------------------------------------------
static inline float stable_softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -3.0f) {
        // For x < -3.0f, u = exp(x) < 0.05f; avoid cancellation/log rounding in log(1.0f + u).
        const float u = exp(x);
        return u * fma(u, fma(u, fma(u, fma(u, 0.2f, -0.25f), 1.0f / 3.0f), -0.5f), 1.0f);
    }
    return log(1.0f + exp(x));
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
        const float gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z_j))) : (z_j / (1.0f + exp(-z_j)));
        out_h[j] = (o_j * inv_rms * norm_w[j]) * gate_z;
        idx += 1u;
    }
}

// ---------------------------------------------------------------------------
// 2b. Fast Zero-Array 128-Thread GDN Decode Step for d_k == d_v == 128
//     1 thread per column (col = lid), 0 thread-local arrays (0 stack spills!),
//     4x unrolled S_h loops (64 KB S_h fits in M5 L1/L2 across the 2 passes!).
// ---------------------------------------------------------------------------
// 512-thread (16 SG) single-read register-resident M=1 GDN step for d_k == d_v == 128.
// Reads S_h ONCE into `float s_reg[32]` (halving state reads: 288 vs 432 MiB/tok across 48L)
// and saturates all 40 M5 Max cores with 19.2 SGs/core!
kernel void qwen38_gdn_step_hd128_f32(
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
    uint h_v [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (h_v >= p.num_v_heads) return;

    const uint key_dim = p.num_k_heads * 128u;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;

    const device float* q_ptr = qkv_conv + h_k * 128u;
    const device float* k_ptr = qkv_conv + key_dim + h_k * 128u;
    const device float* v_ptr = qkv_conv + 2u * key_dim + h_v * 128u;
    const device float* z_ptr = z_in + h_v * 128u;
    device float* S_h = state + (ulong)h_v * 16384ul;
    device float* out_h = out + h_v * 128u;

    threadgroup float sq[128];
    threadgroup float sk[128];
    threadgroup float tg_red[4][128];
    threadgroup float sg_q[4];
    threadgroup float sg_k[4];
    threadgroup float sg_o[4];

    // 1. Load & L2-normalize Q and K across SGs 0..3 (first 128 threads)
    if (lid < 128u) {
        const float qv = q_ptr[lid];
        const float kv = k_ptr[lid];
        const float rq = simd_sum(qv * qv);
        const float rk = simd_sum(kv * kv);
        if (simd_lane == 0u) {
            sg_q[simd_id] = rq;
            sg_k[simd_id] = rk;
        }
        sq[lid] = qv;
        sk[lid] = kv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 128u) {
        const float inv_q = rsqrt((sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3]) + p.eps) * p.q_scale;
        const float inv_k = rsqrt((sg_k[0] + sg_k[1] + sg_k[2] + sg_k[3]) + p.eps);
        sq[lid] *= inv_q;
        sk[lid] *= inv_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta = 1.0f / (1.0f + exp(-b_in[h_v]));
    const float g_val = -exp(a_log[h_v]) * stable_softplus_f32(a_in[h_v] + dt_bias[h_v]);
    const float decay = exp(g_val);

    // 2. Single-pass register-resident S_h[128, 128] across 512 threads:
    //    4 segments x 128 columns -> 32 floats/thread, 100% coalesced 128-thread row sweeps!
    const uint col = lid & 127u;
    const uint seg = lid >> 7; // 0..3
    const uint r0 = seg * 32u;
    device float* s_col = S_h + col;

    float s_reg[32];
    float kv_part = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 32u; ++k) {
        const float sv = s_col[(r0 + k) * 128u] * decay;
        s_reg[k] = sv;
        kv_part = fma(sv, sk[r0 + k], kv_part);
    }
    tg_red[seg][col] = kv_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float kv_mem = (tg_red[0][col] + tg_red[1][col]) + (tg_red[2][col] + tg_red[3][col]);
    const float delta_j = (v_ptr[col] - kv_mem) * beta;

    float o_part = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 32u; ++k) {
        const float s_new = fma(sk[r0 + k], delta_j, s_reg[k]);
        s_col[(r0 + k) * 128u] = s_new;
        o_part = fma(s_new, sq[r0 + k], o_part);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_red[seg][col] = o_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Fused Gated RMSNorm on first 128 threads (SGs 0..3)
    if (lid < 128u) {
        const float o_j = (tg_red[0][col] + tg_red[1][col]) + (tg_red[2][col] + tg_red[3][col]);
        const float ro = simd_sum(o_j * o_j);
        if (simd_lane == 0u) sg_o[simd_id] = ro;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = rsqrt((sg_o[0] + sg_o[1] + sg_o[2] + sg_o[3]) / 128.0f + p.norm_eps);
        const float z_j = z_ptr[col];
        const float gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z_j))) : (z_j / (1.0f + exp(-z_j)));
        out_h[col] = (o_j * inv_rms * norm_w[col]) * gate_z;
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 2b2. Single-Read Register-Resident Verify/Ping-Pong GDN Kernel (`M = 1..16`, d_k=d_v=128)
//      512 threads/head (16 SGs): reads `state_in` ONCE into `float s_reg[32]`, runs all
//      `seq_len` steps in registers (zero DRAM S_h re-reads, zero WY padding/solve overhead),
//      writes `state_out` ONCE, and fuses parallel Gated RMSNorm across all M tokens!
//      Safe both for ping-pong (`state_in != state_out`) and in-place (`state_in == state_out`).
// ---------------------------------------------------------------------------
kernel void qwen38_gdn_verify_pingpong_hd128_f32(
    device const float* qkv_conv [[buffer(0)]],
    device const float* z_in [[buffer(1)]],
    device const float* a_in [[buffer(2)]],
    device const float* b_in [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device const float* norm_w [[buffer(6)]],
    device const float* state_in [[buffer(7)]],
    device float* state_out [[buffer(8)]],
    device float* out [[buffer(9)]],
    constant GdnStepParams& p [[buffer(10)]],
    uint h_v [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (h_v >= p.num_v_heads || p.seq_len == 0u || p.seq_len > 16u) return;

    const uint key_dim = p.num_k_heads * 128u;
    const uint val_dim = p.num_v_heads * 128u;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const float exp_a_log = exp(a_log[h_v]);
    const float dt_b = dt_bias[h_v];

    device const float* S_in_h = state_in + (ulong)h_v * 16384ul;
    device float* S_out_h = state_out + (ulong)h_v * 16384ul;

    threadgroup float Q_c[16][128];
    threadgroup float K_c[16][128];
    threadgroup float tg_kv[4][128];
    threadgroup float tg_o[4][128];
    threadgroup float beta_c[16];
    threadgroup float decay_c[16];

    // 1. All 16 SGs load & L2-normalize all M token rows in parallel (1 SG per token!)
    if (simd_id < p.seq_len) {
        const device float* qkv_t = qkv_conv + (ulong)simd_id * (ulong)conv_dim;
        const float4 qv = reinterpret_cast<device const float4*>(qkv_t + h_k * 128u)[simd_lane];
        const float4 kv = reinterpret_cast<device const float4*>(qkv_t + key_dim + h_k * 128u)[simd_lane];
        const float tq = simd_sum(dot(qv, qv));
        const float tk = simd_sum(dot(kv, kv));
        const float inv_q = rsqrt(tq + p.eps) * p.q_scale;
        const float inv_k = rsqrt(tk + p.eps);
        reinterpret_cast<threadgroup float4*>(Q_c[simd_id])[simd_lane] = qv * inv_q;
        reinterpret_cast<threadgroup float4*>(K_c[simd_id])[simd_lane] = kv * inv_k;
        if (simd_lane == 0u) {
            const uint ab_idx = simd_id * p.num_v_heads + h_v;
            beta_c[simd_id] = 1.0f / (1.0f + exp(-b_in[ab_idx]));
            const float g_val = -exp_a_log * stable_softplus_f32(a_in[ab_idx] + dt_b);
            decay_c[simd_id] = exp(g_val);
        }
    }

    // 2. Overlap Q/K normalization with single coalesced DRAM read of S_in_h into registers!
    const uint col = lid & 127u;
    const uint seg = lid >> 7; // 0..3
    const uint r0 = seg * 32u;
    device const float* s_in_col = S_in_h + col;
    float s_reg[32];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 32u; ++k) {
        s_reg[k] = s_in_col[(r0 + k) * 128u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Register-resident sequential recurrence across all M tokens (ZERO DRAM S_h re-reads!)
    for (uint t = 0u; t < p.seq_len; ++t) {
        const float decay = decay_c[t];
        const float beta = beta_c[t];
        const float v_tj = qkv_conv[(ulong)t * (ulong)conv_dim + 2u * key_dim + h_v * 128u + col];

        float kv_part = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 32u; ++k) {
            const float sv = s_reg[k] * decay;
            s_reg[k] = sv;
            kv_part = fma(sv, K_c[t][r0 + k], kv_part);
        }
        tg_kv[seg][col] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kv_mem = (tg_kv[0][col] + tg_kv[1][col]) + (tg_kv[2][col] + tg_kv[3][col]);
        const float delta_j = (v_tj - kv_mem) * beta;

        float o_part = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 32u; ++k) {
            const float s_new = fma(K_c[t][r0 + k], delta_j, s_reg[k]);
            s_reg[k] = s_new;
            o_part = fma(s_new, Q_c[t][r0 + k], o_part);
        }
        tg_o[seg][col] = o_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (seg == 0u) {
            Q_c[t][col] = (tg_o[0][col] + tg_o[1][col]) + (tg_o[2][col] + tg_o[3][col]);
        }
    }

    // 4. Write updated S_out_h ONCE (100% coalesced) + parallel Gated RMSNorm (1 SG per token!)
    device float* s_out_col = S_out_h + col;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 32u; ++k) {
        s_out_col[(r0 + k) * 128u] = s_reg[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id < p.seq_len) {
        const float4 ov = reinterpret_cast<threadgroup const float4*>(Q_c[simd_id])[simd_lane];
        const float tot_o_sq = simd_sum(dot(ov, ov));
        const float inv_rms = rsqrt(tot_o_sq * (1.0f / 128.0f) + p.norm_eps);
        const float4 nw4 = reinterpret_cast<device const float4*>(norm_w)[simd_lane];
        const ulong out_off = (ulong)simd_id * (ulong)val_dim + (ulong)(h_v * 128u);
        const float4 zv = reinterpret_cast<device const float4*>(z_in + out_off)[simd_lane];
        const float4 gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp2(-zv * M_LOG2E_F))) : (zv / (1.0f + exp2(-zv * M_LOG2E_F)));
        reinterpret_cast<device float4*>(out + out_off)[simd_lane] = (ov * inv_rms * nw4) * gate_z;
    }
}

// ---------------------------------------------------------------------------
// 2c. Fast Zero-Array 128-Thread GDN Small-M (seq_len = 2..8) for d_k == d_v == 128
//     Used during MTP speculative verification (M = 2..4): zero local arrays,
//     4x unrolled S_h updates with S_h hot in M5 L1/L2 across all M tokens!
// ---------------------------------------------------------------------------
kernel void qwen38_gdn_smallm_hd128_f32(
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
    uint h_v [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (h_v >= p.num_v_heads) return;

    const uint key_dim = p.num_k_heads * 128u;
    const uint val_dim = p.num_v_heads * 128u;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const float a_exp = exp(a_log[h_v]);
    const float dt_b = dt_bias[h_v];
    const float nw_col = norm_w[lid];

    device float* S_h = state + (ulong)h_v * 16384ul;
    device float* s_col = S_h + lid;

    threadgroup float sq[128];
    threadgroup float sk[128];
    threadgroup float sg_q[4];
    threadgroup float sg_k[4];
    threadgroup float sg_o[4];

    for (uint t = 0u; t < p.seq_len; ++t) {
        const device float* qkv_t = qkv_conv + (ulong)t * (ulong)conv_dim;
        const device float* q_ptr = qkv_t + h_k * 128u;
        const device float* k_ptr = qkv_t + key_dim + h_k * 128u;
        const device float* v_ptr = qkv_t + 2u * key_dim + h_v * 128u;
        const device float* z_ptr = z_in + (ulong)t * (ulong)val_dim + h_v * 128u;
        device float* out_h = out + (ulong)t * (ulong)val_dim + h_v * 128u;

        const float qv = q_ptr[lid];
        const float kv = k_ptr[lid];
        const float rq = simd_sum(qv * qv);
        const float rk = simd_sum(kv * kv);
        if (simd_lane == 0u) {
            sg_q[simd_id] = rq;
            sg_k[simd_id] = rk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_q = rsqrt((sg_q[0] + sg_q[1] + sg_q[2] + sg_q[3]) + p.eps) * p.q_scale;
        const float inv_k = rsqrt((sg_k[0] + sg_k[1] + sg_k[2] + sg_k[3]) + p.eps);
        sq[lid] = qv * inv_q;
        sk[lid] = kv * inv_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong ab_idx = (ulong)t * (ulong)p.num_v_heads + (ulong)h_v;
        const float beta = 1.0f / (1.0f + exp(-b_in[ab_idx]));
        const float decay = exp(-a_exp * stable_softplus_f32(a_in[ab_idx] + dt_b));

        float kv_mem = 0.0f;
        for (uint i = 0u; i < 128u; i += 4u) {
            kv_mem += (s_col[(i + 0u) * 128u] * decay) * sk[i + 0u];
            kv_mem += (s_col[(i + 1u) * 128u] * decay) * sk[i + 1u];
            kv_mem += (s_col[(i + 2u) * 128u] * decay) * sk[i + 2u];
            kv_mem += (s_col[(i + 3u) * 128u] * decay) * sk[i + 3u];
        }
        const float delta_j = (v_ptr[lid] - kv_mem) * beta;

        float o_j = 0.0f;
        for (uint i = 0u; i < 128u; i += 4u) {
            const float s0 = s_col[(i + 0u) * 128u] * decay + sk[i + 0u] * delta_j;
            const float s1 = s_col[(i + 1u) * 128u] * decay + sk[i + 1u] * delta_j;
            const float s2 = s_col[(i + 2u) * 128u] * decay + sk[i + 2u] * delta_j;
            const float s3 = s_col[(i + 3u) * 128u] * decay + sk[i + 3u] * delta_j;
            s_col[(i + 0u) * 128u] = s0;
            s_col[(i + 1u) * 128u] = s1;
            s_col[(i + 2u) * 128u] = s2;
            s_col[(i + 3u) * 128u] = s3;
            o_j += s0 * sq[i + 0u];
            o_j += s1 * sq[i + 1u];
            o_j += s2 * sq[i + 2u];
            o_j += s3 * sq[i + 3u];
        }

        const float ro = simd_sum(o_j * o_j);
        if (simd_lane == 0u) sg_o[simd_id] = ro;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = rsqrt((sg_o[0] + sg_o[1] + sg_o[2] + sg_o[3]) / 128.0f + p.norm_eps);
        const float z_j = z_ptr[lid];
        const float gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z_j))) : (z_j / (1.0f + exp(-z_j)));
        out_h[lid] = (o_j * inv_rms * nw_col) * gate_z;
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
            const float gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z_j))) : (z_j / (1.0f + exp(-z_j)));
            out_h[j] = (o_j * inv_rms * norm_w[j]) * gate_z;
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
    device const float* state_in,
    device float* state_out,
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
    device const float* S_in_h = state_in + (ulong)h_v * 16384ul;
    device float* S_out_h = state_out + (ulong)h_v * 16384ul;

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
            float t_col[16];
            t_col[0] = (u == 0u) ? 1.0f : 0.0f;
            for (uint r = 1u; r < C; ++r) {
                const float m_ru = (u < r) ? T_mat[r][u] : 0.0f;
                float acc = m_ru;
                for (uint m = 1u; m < r; ++m) {
                    const float m_rm = simd_shuffle(m_ru, m);
                    if (u < m) acc = fma(m_rm, t_col[m], acc);
                }
                t_col[r] = (u < r) ? acc : ((u == r) ? 1.0f : 0.0f);
                if (u < r) T_mat[r][u] = acc;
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
        device const float* S_r = (c0 == 0u) ? S_in_h : S_out_h;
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
                simdgroup_load(s_sub, S_r + k0 * 128u + j0 + nb * 8u, 128u);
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
            const float4 gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp2(-zv * M_LOG2E_F))) : (zv / (1.0f + exp2(-zv * M_LOG2E_F)));
            const float4 res = (ov * inv_rms * nw4) * gate_z;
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
                    S_out_h[idx] = fma(S_r[idx], decay_chunk, Q_c[rr][col_j]);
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
    device const float* state_in,
    device float* state_out,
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
    device const float* S_in_h = state_in + (ulong)h_v * (ulong)d_k * (ulong)d_v;
    device float* S_out_h = state_out + (ulong)h_v * (ulong)d_k * (ulong)d_v;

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

            device const float* S_r = (c0 == 0u) ? S_in_h : S_out_h;
            for (uint i = 0u; i < d_k; ++i) {
                const float s_ij = S_r[i * d_v + j];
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
                float s_new = S_r[i * d_v + j] * decay_chunk;
                for (uint r = 0u; r < C; ++r) {
                    s_new += K_c[r][i] * v_upd[r];
                }
                S_out_h[i * d_v + j] = s_new;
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
                const float gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp(-z_j))) : (z_j / (1.0f + exp(-z_j)));
                const float res = (o_j * inv_rms * norm_w[lid]) * gate_z;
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
            qkv_conv, z_in, a_in, b_in, a_log, dt_bias, norm_w, state, state, out, p, sh, h_v, lid, simd_lane, simd_id);
        return;
    }
    if (p.key_head_dim > 128u || p.val_head_dim > 128u) return;
    qwen38_gdn_prefill_wy_generic_impl<float>(
        qkv_conv, z_in, a_in, b_in, a_log, dt_bias, norm_w, state, state, out, p, sh, h_v, lid, tg_size, simd_lane, simd_id);
}

kernel void qwen38_gdn_prefill_wy_pingpong_f32(
    device const float* qkv_conv [[buffer(0)]],
    device const float* z_in [[buffer(1)]],
    device const float* a_in [[buffer(2)]],
    device const float* b_in [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device const float* norm_w [[buffer(6)]],
    device const float* state_in [[buffer(7)]],
    device float* state_out [[buffer(8)]],
    device float* out [[buffer(9)]],
    constant GdnStepParams& p [[buffer(10)]],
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
            qkv_conv, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_in, state_out, out, p, sh, h_v, lid, simd_lane, simd_id);
        return;
    }
    if (p.key_head_dim > 128u || p.val_head_dim > 128u) return;
    qwen38_gdn_prefill_wy_generic_impl<float>(
        qkv_conv, z_in, a_in, b_in, a_log, dt_bias, norm_w, state_in, state_out, out, p, sh, h_v, lid, tg_size, simd_lane, simd_id);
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
            qkv_conv, z_in, a_in, b_in, a_log, dt_bias, norm_w, state, state, out_f16, p, sh, h_v, lid, simd_lane, simd_id);
        return;
    }
    if (p.key_head_dim > 128u || p.val_head_dim > 128u) return;
    qwen38_gdn_prefill_wy_generic_impl<half>(
        qkv_conv, z_in, a_in, b_in, a_log, dt_bias, norm_w, state, state, out_f16, p, sh, h_v, lid, tg_size, simd_lane, simd_id);
}

// ---------------------------------------------------------------------------
// 5. Partial Half-Split RoPE on [0..rotary_dim) of [seq_len, n_heads, head_dim]
//    Dims [rotary_dim..head_dim) are left completely untouched.
//    Supports optional 1M YaRN scaling (factor > 1.0) via 48-bit double-float
//    range reduction for < 1e-6 parity against FP64 CPU up to 1M positions!
//    When yarn_factor <= 1.0, fast-path is 100% bit-identical to native 256K RoPE.
// ---------------------------------------------------------------------------
static inline float2 df_two_sum(float a, float b) {
    const float s = a + b;
    const float v = s - a;
    const float e = (a - (s - v)) + (b - v);
    return float2(s, e);
}

static inline float2 df_quick_two_sum(float a, float b) {
    const float s = a + b;
    const float e = b - (s - a);
    return float2(s, e);
}

static inline float2 df_add(float2 a, float2 b) {
    float2 s = df_two_sum(a.x, b.x);
    s.y += a.y + b.y;
    return df_quick_two_sum(s.x, s.y);
}

static inline float2 df_mul(float2 a, float2 b) {
    const float p = a.x * b.x;
    const float e = fma(a.x, b.x, -p) + fma(a.x, b.y, a.y * b.x);
    return df_quick_two_sum(p, e);
}

static inline float2 df_div(float2 a, float2 b) {
    const float q1 = a.x / b.x;
    const float2 r = df_add(a, -df_mul(b, float2(q1, 0.0f)));
    const float q2 = r.x / b.x;
    return df_quick_two_sum(q1, q2);
}

static inline float2 df_exp(float2 x) {
    const float2 ln2_df = float2(0.6931471824645996f, -1.904654299957768e-9f);
    const float k = rint(x.x * 1.4426950408889634f);
    const float2 r = df_add(x, -df_mul(float2(k, 0.0f), ln2_df));
    // Degree-10 Horner Taylor polynomial for exp(r), |r| <= 0.3466 -> < 1e-12 rel err.
    float2 acc = float2(1.0f, 0.0f);
    for (int n = 10; n >= 1; --n) {
        acc = df_add(float2(1.0f, 0.0f), df_div(df_mul(acc, r), float2((float)n, 0.0f)));
    }
    const float scale_pow2 = ldexp(1.0f, (int)k);
    return float2(acc.x * scale_pow2, acc.y * scale_pow2);
}

static inline float2 qwen38_partial_rope_cs(
    uint i,
    uint pos,
    uint rotary_dim,
    float rope_theta,
    float yarn_factor,
    uint yarn_orig_max_pos,
    float yarn_beta_fast,
    float yarn_beta_slow,
    float log_theta_hi,
    float log_theta_lo)
{
    if (yarn_factor <= 1.0f) {
        const float exponent = (2.0f * (float)i) / (float)rotary_dim;
        const float inv_freq = 1.0f / pow(rope_theta, exponent);
        const float angle = (float)pos * inv_freq;
        return float2(cos(angle), sin(angle));
    }

    const float rdim_f = (float)rotary_dim;
    const float two_pi_f = 6.2831853071795865f;
    const float orig_max = (float)yarn_orig_max_pos;
    const float raw_low = (rdim_f * log(orig_max / (yarn_beta_fast * two_pi_f))) / (2.0f * log_theta_hi);
    const float raw_high = (rdim_f * log(orig_max / (yarn_beta_slow * two_pi_f))) / (2.0f * log_theta_hi);
    const float low = max(floor(raw_low), 0.0f);
    float high = min(ceil(raw_high), rdim_f - 1.0f);
    if (high <= low) high = low + 0.001f;

    const float2 exp_arg = -df_mul(
        df_div(float2((float)(2u * i), 0.0f), float2(rdim_f, 0.0f)),
        float2(log_theta_hi, log_theta_lo));
    const float2 inv_freq_extrap = df_exp(exp_arg);
    const float2 inv_freq_interp = df_div(inv_freq_extrap, float2(yarn_factor, 0.0f));

    float2 ramp_df = df_div(float2((float)i - low, 0.0f), float2(high - low, 0.0f));
    if (ramp_df.x <= 0.0f) {
        ramp_df = float2(0.0f, 0.0f);
    } else if (ramp_df.x >= 1.0f) {
        ramp_df = float2(1.0f, 0.0f);
    }
    const float2 extrap_df = df_add(float2(1.0f, 0.0f), -ramp_df);
    const float2 inv_freq = df_add(df_mul(inv_freq_interp, ramp_df), df_mul(inv_freq_extrap, extrap_df));

    const float2 pos_df = float2((float)pos, 0.0f);
    const float2 angle = df_mul(pos_df, inv_freq);
    const float2 two_pi_df = float2(6.2831854820251465f, -1.7484555314695172e-7f);
    const float q_turns = rint(angle.x * 0.15915494309189535f);
    const float2 rem = df_add(angle, -df_mul(float2(q_turns, 0.0f), two_pi_df));

    const float mscale = 0.1f * log(yarn_factor) + 1.0f;
    return float2(cos(rem.x) * mscale, sin(rem.x) * mscale);
}

// Fused Full-Attn Q prep: optional split(q_gate -> q, gate) + RMSNorm(q) + Partial RoPE (with YaRN)
// Grid = (n_heads, seq_len, 1), TG = (32, 1, 1), head_dim <= 256.
kernel void qwen38_full_q_prep_f32(
    device const float* q_src [[buffer(0)]],
    device const float* q_norm_w [[buffer(1)]],
    device float* q_out [[buffer(2)]],
    device float* gate_out [[buffer(3)]],
    constant FullQPrepParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint h = tg_id.x;
    const uint s = tg_id.y;
    if (h >= p.n_heads || s >= p.seq_len || p.head_dim == 0u || p.head_dim > 256u) return;

    const uint num_chunks = (p.head_dim + 31u) >> 5;
    const ulong dst_base = ((ulong)s * (ulong)p.n_heads + (ulong)h) * (ulong)p.head_dim;
    const ulong src_base = (p.attn_output_gate != 0u) ? (dst_base * 2ul) : dst_base;

    float qv[8];
    float local_sq = 0.0f;
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        if (d < p.head_dim) {
            const float x = q_src[src_base + d];
            qv[c] = x;
            local_sq = fma(x, x, local_sq);
            if (p.attn_output_gate != 0u) {
                gate_out[dst_base + d] = q_src[src_base + p.head_dim + d];
            }
        } else {
            qv[c] = 0.0f;
        }
    }

    const float total_sq = simd_sum(local_sq);
    const float inv_rms = 1.0f / sqrt(total_sq / (float)p.head_dim + p.eps);

    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        if (d < p.head_dim) {
            qv[c] = qv[c] * inv_rms * q_norm_w[d];
        }
    }

    const uint pos = p.pos_offset + s;
    const uint half_rot = p.rotary_dim >> 1;
    if (p.rotary_dim == 64u && p.head_dim >= 64u) {
        const float2 cs = qwen38_partial_rope_cs(
            simd_lane, pos, 64u, p.rope_theta, p.yarn_factor, p.yarn_orig_max_pos,
            p.yarn_beta_fast, p.yarn_beta_slow, p.log_theta_hi, p.log_theta_lo);
        const float x0 = qv[0];
        const float x1 = qv[1];
        qv[0] = x0 * cs.x - x1 * cs.y;
        qv[1] = x1 * cs.x + x0 * cs.y;
    } else if (half_rot > 0u) {
        threadgroup float tg_rot[256];
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < p.rotary_dim) tg_rot[d] = qv[c];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = simd_lane; i < half_rot; i += 32u) {
            const float2 cs = qwen38_partial_rope_cs(
                i, pos, p.rotary_dim, p.rope_theta, p.yarn_factor, p.yarn_orig_max_pos,
                p.yarn_beta_fast, p.yarn_beta_slow, p.log_theta_hi, p.log_theta_lo);
            const float x0 = tg_rot[i];
            const float x1 = tg_rot[i + half_rot];
            tg_rot[i] = x0 * cs.x - x1 * cs.y;
            tg_rot[i + half_rot] = x1 * cs.x + x0 * cs.y;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < p.rotary_dim) qv[c] = tg_rot[d];
        }
    }

    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        if (d < p.head_dim) {
            q_out[dst_base + d] = qv[c];
        }
    }
}

struct FullQPrepGqaF16Params {
    uint seq_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_offset;
    uint attn_output_gate;
    uint padded_rows_per_kv;
    float eps;
    float scale;
    float rope_theta;
    float yarn_factor;
    uint yarn_orig_max_pos;
    float yarn_beta_fast;
    float yarn_beta_slow;
    float log_theta_hi;
    float log_theta_lo;
    uint _pad;
};

// Fused Full-Attn Q prep writing BOTH FP32 `gate_out` (if attn_output_gate) AND GQA-packed
// pre-scaled FP16 `q_f16_out` in layout `[n_kv_heads, padded_rows_per_kv, head_dim]`
// where row `(s * gqa + h % gqa)` holds head `h` of token `s`, zero-padded up to `padded_rows_per_kv`.
// Grid = (n_heads, seq_len, 1), TG = (32, 1, 1), head_dim <= 256.
kernel void qwen38_full_q_prep_gqa_f16(
    device const float* q_src [[buffer(0)]],
    device const float* q_norm_w [[buffer(1)]],
    device half* q_f16_out [[buffer(2)]],
    device float* gate_out [[buffer(3)]],
    constant FullQPrepGqaF16Params& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint h = tg_id.x;
    const uint s = tg_id.y;
    if (h >= p.n_heads || s >= p.seq_len || p.head_dim == 0u || p.head_dim > 256u || p.n_kv_heads == 0u) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint kvh = h / gqa;
    const uint gh = h - kvh * gqa;
    const uint num_chunks = (p.head_dim + 31u) >> 5;
    const ulong dst_base = ((ulong)s * (ulong)p.n_heads + (ulong)h) * (ulong)p.head_dim;
    const ulong src_base = (p.attn_output_gate != 0u) ? (dst_base * 2ul) : dst_base;

    float qv[8];
    float local_sq = 0.0f;
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        if (d < p.head_dim) {
            const float x = q_src[src_base + d];
            qv[c] = x;
            local_sq = fma(x, x, local_sq);
            if (p.attn_output_gate != 0u) {
                gate_out[dst_base + d] = q_src[src_base + p.head_dim + d];
            }
        } else {
            qv[c] = 0.0f;
        }
    }

    const float total_sq = simd_sum(local_sq);
    const float inv_rms = 1.0f / sqrt(total_sq / (float)p.head_dim + p.eps);

    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        if (d < p.head_dim) {
            qv[c] = qv[c] * inv_rms * q_norm_w[d];
        }
    }

    const uint pos = p.pos_offset + s;
    const uint half_rot = p.rotary_dim >> 1;
    if (p.rotary_dim == 64u && p.head_dim >= 64u) {
        const float2 cs = qwen38_partial_rope_cs(
            simd_lane, pos, 64u, p.rope_theta, p.yarn_factor, p.yarn_orig_max_pos,
            p.yarn_beta_fast, p.yarn_beta_slow, p.log_theta_hi, p.log_theta_lo);
        const float x0 = qv[0];
        const float x1 = qv[1];
        qv[0] = x0 * cs.x - x1 * cs.y;
        qv[1] = x1 * cs.x + x0 * cs.y;
    } else if (half_rot > 0u) {
        threadgroup float tg_rot[256];
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < p.rotary_dim) tg_rot[d] = qv[c];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = simd_lane; i < half_rot; i += 32u) {
            const float2 cs = qwen38_partial_rope_cs(
                i, pos, p.rotary_dim, p.rope_theta, p.yarn_factor, p.yarn_orig_max_pos,
                p.yarn_beta_fast, p.yarn_beta_slow, p.log_theta_hi, p.log_theta_lo);
            const float x0 = tg_rot[i];
            const float x1 = tg_rot[i + half_rot];
            tg_rot[i] = x0 * cs.x - x1 * cs.y;
            tg_rot[i + half_rot] = x1 * cs.x + x0 * cs.y;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < p.rotary_dim) qv[c] = tg_rot[d];
        }
    }

    const uint packed_row = s * gqa + gh;
    const ulong f16_base = ((ulong)kvh * (ulong)p.padded_rows_per_kv + (ulong)packed_row) * (ulong)p.head_dim;
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        if (d < p.head_dim) {
            q_f16_out[f16_base + d] = half(qv[c] * p.scale);
        }
    }

    // Last token's head 0 of each kv_head zeroes the tiny padding tail [seq_len * gqa .. padded_rows_per_kv)
    if (s + 1u == p.seq_len && gh == 0u) {
        const uint active_rows = p.seq_len * gqa;
        for (uint pr = active_rows; pr < p.padded_rows_per_kv; ++pr) {
            const ulong pad_base = ((ulong)kvh * (ulong)p.padded_rows_per_kv + (ulong)pr) * (ulong)p.head_dim;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < p.head_dim) {
                    q_f16_out[pad_base + d] = half(0.0h);
                }
            }
        }
    }
}

// Fused Full-Attn KV prep for INT8 exact KV bank: RMSNorm(k) + Partial RoPE(k) + INT8 quantize K & V
// Grid = (n_kv_heads, seq_len, 1), TG = (32, 1, 1), head_dim <= 256.
kernel void qwen38_full_kv_prep_i8(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_norm_w [[buffer(2)]],
    device char* k_fine [[buffer(3)]],
    device char* v_fine [[buffer(4)]],
    device float* k_scales [[buffer(5)]],
    device float* v_scales [[buffer(6)]],
    constant FullKvPrepParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint h = tg_id.x;
    const uint s = tg_id.y;
    if (h >= p.n_kv_heads || s >= p.seq_len || p.head_dim == 0u || p.head_dim > 256u) return;
    const uint pos = p.pos_offset + s;
    if (pos >= p.max_seq) return;

    const uint num_chunks = (p.head_dim + 31u) >> 5;
    const ulong src_base = ((ulong)s * (ulong)p.n_kv_heads + (ulong)h) * (ulong)p.head_dim;
    const ulong dst_tok = (ulong)h * (ulong)p.max_seq + (ulong)pos;
    const ulong dst_base = dst_tok * (ulong)p.head_dim;

    float kv[8];
    float vv[8];
    float local_sq = 0.0f;
    float v_max = 0.0f;
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        if (d < p.head_dim) {
            const float xk = k_in[src_base + d];
            const float xv = v_in[src_base + d];
            kv[c] = xk;
            vv[c] = xv;
            local_sq = fma(xk, xk, local_sq);
            v_max = max(v_max, fabs(xv));
        } else {
            kv[c] = 0.0f;
            vv[c] = 0.0f;
        }
    }

    const float total_sq = simd_sum(local_sq);
    const float inv_rms = 1.0f / sqrt(total_sq / (float)p.head_dim + p.eps);

    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        if (d < p.head_dim) {
            kv[c] = kv[c] * inv_rms * k_norm_w[d];
        }
    }

    const uint rope_pos = p.rope_pos_offset + s;
    const uint half_rot = p.rotary_dim >> 1;
    if (p.rotary_dim == 64u && p.head_dim >= 64u) {
        const float2 cs = qwen38_partial_rope_cs(
            simd_lane, rope_pos, 64u, p.rope_theta, p.yarn_factor, p.yarn_orig_max_pos,
            p.yarn_beta_fast, p.yarn_beta_slow, p.log_theta_hi, p.log_theta_lo);
        const float x0 = kv[0];
        const float x1 = kv[1];
        kv[0] = x0 * cs.x - x1 * cs.y;
        kv[1] = x1 * cs.x + x0 * cs.y;
    } else if (half_rot > 0u) {
        threadgroup float tg_rot[256];
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < p.rotary_dim) tg_rot[d] = kv[c];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = simd_lane; i < half_rot; i += 32u) {
            const float2 cs = qwen38_partial_rope_cs(
                i, rope_pos, p.rotary_dim, p.rope_theta, p.yarn_factor, p.yarn_orig_max_pos,
                p.yarn_beta_fast, p.yarn_beta_slow, p.log_theta_hi, p.log_theta_lo);
            const float x0 = tg_rot[i];
            const float x1 = tg_rot[i + half_rot];
            tg_rot[i] = x0 * cs.x - x1 * cs.y;
            tg_rot[i + half_rot] = x1 * cs.x + x0 * cs.y;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < p.rotary_dim) kv[c] = tg_rot[d];
        }
    }

    float k_max = 0.0f;
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        if (d < p.head_dim) {
            k_max = max(k_max, fabs(kv[c]));
        }
    }
    k_max = simd_max(k_max);
    v_max = simd_max(v_max);

    const float ks = (k_max > 0.0f) ? (k_max / 127.0f) : 1.0f;
    const float vs = (v_max > 0.0f) ? (v_max / 127.0f) : 1.0f;
    const float inv_ks = refract_safe_inv_scale_i8(k_max);
    const float inv_vs = refract_safe_inv_scale_i8(v_max);

    if (simd_lane == 0u) {
        k_scales[dst_tok] = ks;
        v_scales[dst_tok] = vs;
    }
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        if (d < p.head_dim) {
            k_fine[dst_base + d] = (char)clamp(rint(kv[c] * inv_ks), -127.0f, 127.0f);
            v_fine[dst_base + d] = (char)clamp(rint(vv[c] * inv_vs), -127.0f, 127.0f);
        }
    }
}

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

    const ulong base = ((ulong)s * (ulong)p.n_heads + (ulong)h) * (ulong)p.head_dim;
    const float x0 = data[base + i];
    const float x1 = data[base + i + half_rot];

    if (p.yarn_factor <= 1.0f) {
        const float exponent = (2.0f * (float)i) / (float)p.rotary_dim;
        const float inv_freq = 1.0f / pow(p.rope_theta, exponent);
        const float angle = (float)(p.pos_offset + s) * inv_freq;
        const float c = cos(angle);
        const float sn = sin(angle);
        data[base + i] = x0 * c - x1 * sn;
        data[base + i + half_rot] = x1 * c + x0 * sn;
        return;
    }

    // YaRN 1M path: 48-bit double-float inv_freq + wavelength ramp + 2*pi range reduction.
    const float rdim_f = (float)p.rotary_dim;
    const float two_pi_f = 6.2831853071795865f;
    const float log_theta = p.log_theta_hi;
    const float orig_max = (float)p.yarn_orig_max_pos;
    const float raw_low = (rdim_f * log(orig_max / (p.yarn_beta_fast * two_pi_f))) / (2.0f * log_theta);
    const float raw_high = (rdim_f * log(orig_max / (p.yarn_beta_slow * two_pi_f))) / (2.0f * log_theta);
    const float low = max(floor(raw_low), 0.0f);
    float high = min(ceil(raw_high), rdim_f - 1.0f);
    if (high <= low) high = low + 0.001f;

    const float2 exp_arg = -df_mul(
        df_div(float2((float)(2u * i), 0.0f), float2(rdim_f, 0.0f)),
        float2(p.log_theta_hi, p.log_theta_lo));
    const float2 inv_freq_extrap = df_exp(exp_arg);
    const float2 inv_freq_interp = df_div(inv_freq_extrap, float2(p.yarn_factor, 0.0f));

    float2 ramp_df = df_div(float2((float)i - low, 0.0f), float2(high - low, 0.0f));
    if (ramp_df.x <= 0.0f) {
        ramp_df = float2(0.0f, 0.0f);
    } else if (ramp_df.x >= 1.0f) {
        ramp_df = float2(1.0f, 0.0f);
    }
    const float2 extrap_df = df_add(float2(1.0f, 0.0f), -ramp_df);
    const float2 inv_freq = df_add(df_mul(inv_freq_interp, ramp_df), df_mul(inv_freq_extrap, extrap_df));

    const float2 pos_df = float2((float)(p.pos_offset + s), 0.0f);
    const float2 angle = df_mul(pos_df, inv_freq);
    const float2 two_pi_df = float2(6.2831854820251465f, -1.7484555314695172e-7f);
    const float q_turns = rint(angle.x * 0.15915494309189535f);
    const float2 rem = df_add(angle, -df_mul(float2(q_turns, 0.0f), two_pi_df));

    const float mscale = 0.1f * log(p.yarn_factor) + 1.0f;
    const float c = cos(rem.x) * mscale;
    const float sn = sin(rem.x) * mscale;
    data[base + i] = x0 * c - x1 * sn;
    data[base + i + half_rot] = x1 * c + x0 * sn;
}

// ---------------------------------------------------------------------------
// 5b. Interleaved / Contiguous 3D M-RoPE on [0..rotary_dim) of [seq_len, n_heads, head_dim]
//     pos_thw: [seq_len * 3] interleaved (T, H, W) positions per token.
//     Bit-identical to qwen38_rope_partial_f32 whenever T == H == W (and pos_add == 0),
//     including 1M YaRN 48-bit double-float range reduction.
// ---------------------------------------------------------------------------
kernel void qwen38_rope_partial_mrope_f32(
    device float* data [[buffer(0)]],
    device const uint* pos_thw [[buffer(1)]],
    constant PartialMropeParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint half_rot = p.rotary_dim / 2u;
    const uint i = gid.x;
    const uint h = gid.y;
    const uint s = gid.z;
    if (i >= half_rot || h >= p.n_heads || s >= p.seq_len) return;

    const ulong pos_base = (ulong)s * 3ul;
    const uint pos_t = pos_thw[pos_base] + p.pos_add;
    const uint pos_h = pos_thw[pos_base + 1ul] + p.pos_add;
    const uint pos_w = pos_thw[pos_base + 2ul] + p.pos_add;

    uint pos_val = pos_t;
    if (p.sec_t + p.sec_h + p.sec_w == half_rot) {
        if (p.interleaved != 0u) {
            const uint rem = i % 3u;
            if (rem == 1u && i < 3u * p.sec_h) {
                pos_val = pos_h;
            } else if (rem == 2u && i < 3u * p.sec_w) {
                pos_val = pos_w;
            }
        } else {
            if (i < p.sec_t) {
                pos_val = pos_t;
            } else if (i < p.sec_t + p.sec_h) {
                pos_val = pos_h;
            } else {
                pos_val = pos_w;
            }
        }
    }

    const ulong base = ((ulong)s * (ulong)p.n_heads + (ulong)h) * (ulong)p.head_dim;
    const float x0 = data[base + i];
    const float x1 = data[base + i + half_rot];

    if (p.yarn_factor <= 1.0f) {
        const float exponent = (2.0f * (float)i) / (float)p.rotary_dim;
        const float inv_freq = 1.0f / pow(p.rope_theta, exponent);
        const float angle = (float)pos_val * inv_freq;
        const float c = cos(angle);
        const float sn = sin(angle);
        data[base + i] = x0 * c - x1 * sn;
        data[base + i + half_rot] = x1 * c + x0 * sn;
        return;
    }

    // YaRN 1M path: 48-bit double-float inv_freq + wavelength ramp + 2*pi range reduction.
    const float rdim_f = (float)p.rotary_dim;
    const float two_pi_f = 6.2831853071795865f;
    const float log_theta = p.log_theta_hi;
    const float orig_max = (float)p.yarn_orig_max_pos;
    const float raw_low = (rdim_f * log(orig_max / (p.yarn_beta_fast * two_pi_f))) / (2.0f * log_theta);
    const float raw_high = (rdim_f * log(orig_max / (p.yarn_beta_slow * two_pi_f))) / (2.0f * log_theta);
    const float low = max(floor(raw_low), 0.0f);
    float high = min(ceil(raw_high), rdim_f - 1.0f);
    if (high <= low) high = low + 0.001f;

    const float2 exp_arg = -df_mul(
        df_div(float2((float)(2u * i), 0.0f), float2(rdim_f, 0.0f)),
        float2(p.log_theta_hi, p.log_theta_lo));
    const float2 inv_freq_extrap = df_exp(exp_arg);
    const float2 inv_freq_interp = df_div(inv_freq_extrap, float2(p.yarn_factor, 0.0f));

    float2 ramp_df = df_div(float2((float)i - low, 0.0f), float2(high - low, 0.0f));
    if (ramp_df.x <= 0.0f) {
        ramp_df = float2(0.0f, 0.0f);
    } else if (ramp_df.x >= 1.0f) {
        ramp_df = float2(1.0f, 0.0f);
    }
    const float2 extrap_df = df_add(float2(1.0f, 0.0f), -ramp_df);
    const float2 inv_freq = df_add(df_mul(inv_freq_interp, ramp_df), df_mul(inv_freq_extrap, extrap_df));

    const float2 pos_df = float2((float)pos_val, 0.0f);
    const float2 angle = df_mul(pos_df, inv_freq);
    const float2 two_pi_df = float2(6.2831854820251465f, -1.7484555314695172e-7f);
    const float q_turns = rint(angle.x * 0.15915494309189535f);
    const float2 rem = df_add(angle, -df_mul(float2(q_turns, 0.0f), two_pi_df));

    const float mscale = 0.1f * log(p.yarn_factor) + 1.0f;
    const float c = cos(rem.x) * mscale;
    const float sn = sin(rem.x) * mscale;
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

// Single-pass WY-16 state-only GDN commit replay for `d_k == d_v == 128`, `seq_len = 1..16`.
// Reads S_h ONCE and writes S_h ONCE (instead of 2*seq_len global sweeps!).
kernel void qwen38_gdn_replay_wy_hd128_f32(
    device const float* qkv_conv [[buffer(0)]],
    device const float* a_in [[buffer(1)]],
    device const float* b_in [[buffer(2)]],
    device const float* a_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* state [[buffer(5)]],
    constant GdnStepParams& p [[buffer(6)]],
    uint h_v [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (h_v >= p.num_v_heads || p.seq_len == 0u || p.key_head_dim != 128u || p.val_head_dim != 128u) return;

    const uint key_dim = p.num_k_heads * 128u;
    const uint val_dim = p.num_v_heads * 128u;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const float exp_a_log = exp(a_log[h_v]);
    const float dt_b = dt_bias[h_v];
    device float* S_h = state + (ulong)h_v * 16384ul;

    threadgroup GdnWyShared sh;
    threadgroup float (&Q_c)[GDN_WY_CHUNK][128] = sh.Q_c;
    threadgroup float (&K_c)[GDN_WY_CHUNK][128] = sh.K_c;
    threadgroup float (&BUF_c)[GDN_WY_CHUNK][128] = sh.BUF_c;
    threadgroup float (&T_mat)[GDN_WY_CHUNK][GDN_WY_CHUNK] = sh.T_mat;
    threadgroup float (&tmp_blk)[256] = sh.tmp_blk;
    threadgroup float (&G_c)[GDN_WY_CHUNK] = sh.G_c;
    threadgroup float (&beta_c)[GDN_WY_CHUNK] = sh.beta_c;
    threadgroup float (&g_raw)[GDN_WY_CHUNK] = sh.g_raw;

    const uint j0 = simd_id * 32u;
    const uint tr = (simd_id >> 1) * 8u;
    const uint tc = (simd_id & 1u) * 8u;

    for (uint c0 = 0u; c0 < p.seq_len; c0 += GDN_WY_CHUNK) {
        const uint C = min(GDN_WY_CHUNK, p.seq_len - c0);

        for (uint r = simd_id; r < GDN_WY_CHUNK; r += 4u) {
            if (r < C) {
                const uint t = c0 + r;
                const device float* qkv_t = qkv_conv + (ulong)t * (ulong)conv_dim;
                const float4 kv = reinterpret_cast<device const float4*>(qkv_t + key_dim + h_k * 128u)[simd_lane];
                const float tk = simd_sum(dot(kv, kv));
                const float inv_k = rsqrt(tk + p.eps);
                reinterpret_cast<threadgroup float4*>(K_c[r])[simd_lane] = kv * inv_k;
                if (simd_lane == 0u) {
                    beta_c[r] = 1.0f / (1.0f + exp(-b_in[t * p.num_v_heads + h_v]));
                    g_raw[r] = -exp_a_log * stable_softplus_f32(a_in[t * p.num_v_heads + h_v] + dt_b);
                }
            } else {
                reinterpret_cast<threadgroup float4*>(K_c[r])[simd_lane] = float4(0.0f);
                if (simd_lane == 0u) {
                    beta_c[r] = 0.0f;
                    g_raw[r] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0u) {
            float acc_g = 0.0f;
            for (uint r = 0u; r < C; ++r) {
                acc_g += g_raw[r];
                G_c[r] = acc_g;
            }
            for (uint r = C; r < GDN_WY_CHUNK; ++r) G_c[r] = acc_g;
        }
        {
            simdgroup_float8x8 kk_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k0 = 0u; k0 < 128u; k0 += 8u) {
                simdgroup_float8x8 kr, kc_t;
                simdgroup_load(kr, &K_c[tr][k0], 128u);
                simdgroup_load(kc_t, &K_c[tc][k0], 128u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(kk_acc, kr, kc_t, kk_acc);
            }
            simdgroup_store(kk_acc, &T_mat[tr][tc], GDN_WY_CHUNK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pair = lid; pair < 256u; pair += 128u) {
            const uint r = pair >> 4;
            const uint u = pair & 15u;
            if (r < C && u < r) {
                T_mat[r][u] = -beta_c[r] * exp(G_c[r] - G_c[u]) * T_mat[r][u];
            } else {
                T_mat[r][u] = (r == u) ? 1.0f : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const uint u = simd_lane;
            float t_col[16];
            t_col[0] = (u == 0u) ? 1.0f : 0.0f;
            for (uint r = 1u; r < C; ++r) {
                const float m_ru = (u < r) ? T_mat[r][u] : 0.0f;
                float acc = m_ru;
                for (uint m = 1u; m < r; ++m) {
                    const float m_rm = simd_shuffle(m_ru, m);
                    if (u < m) acc = fma(m_rm, t_col[m], acc);
                }
                t_col[r] = (u < r) ? acc : ((u == r) ? 1.0f : 0.0f);
                if (u < r) T_mat[r][u] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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

        simdgroup_float8x8 ws0[4], ws1[4];
        for (uint nb = 0u; nb < 4u; ++nb) {
            ws0[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            ws1[nb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint k0 = 0u; k0 < 128u; k0 += 8u) {
            simdgroup_float8x8 w_top, w_bot;
            simdgroup_load(w_top, &BUF_c[0][k0], 128u);
            simdgroup_load(w_bot, &BUF_c[8][k0], 128u);
            for (uint nb = 0u; nb < 4u; ++nb) {
                simdgroup_float8x8 s_sub;
                simdgroup_load(s_sub, S_h + k0 * 128u + j0 + nb * 8u, 128u);
                simdgroup_multiply_accumulate(ws0[nb], w_top, s_sub, ws0[nb]);
                simdgroup_multiply_accumulate(ws1[nb], w_bot, s_sub, ws1[nb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint nb = 0u; nb < 4u; ++nb) {
            const uint col = j0 + nb * 8u;
            simdgroup_store(ws0[nb], &BUF_c[0][col], 128u);
            simdgroup_store(ws1[nb], &BUF_c[8][col], 128u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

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
                for (uint u = 0u; u <= r; ++u) u_rj += T_mat[r][u] * vb[u];
                BUF_c[r][j] = exp(G_last - G_c[r]) * (u_rj - BUF_c[r][j]);
            }
            for (uint r = C; r < GDN_WY_CHUNK; ++r) BUF_c[r][j] = 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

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

// Direct non-WY d_v-split register-resident state-only replay for `accepted_count = 1..8` (d_k=d_v=128).
// Grid = (4, num_v_heads, 1) -> 192 TGs/layer, TG = (128, 1, 1) -> 32 cols/TG x 4 row segments.
// Reads S_h ONCE into `float s_reg[32]`, runs all accepted steps in registers (1 barrier/step,
// zero WY matrix setup/padding), and writes S_h ONCE (288 vs 432 MiB/step)!
kernel void qwen38_gdn_replay_direct_hd128_f32(
    device const float* qkv_conv [[buffer(0)]],
    device const float* a_in [[buffer(1)]],
    device const float* b_in [[buffer(2)]],
    device const float* a_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* state [[buffer(5)]],
    constant GdnStepParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint dv_tile = tg_id.x; // 0..3 (32 cols each)
    const uint h_v = tg_id.y;
    if (dv_tile >= 4u || h_v >= p.num_v_heads || p.seq_len == 0u || p.seq_len > 8u) return;

    const uint key_dim = p.num_k_heads * 128u;
    const uint val_dim = p.num_v_heads * 128u;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const float exp_a_log = exp(a_log[h_v]);
    const float dt_b = dt_bias[h_v];

    device float* S_h = state + (ulong)h_v * 16384ul;

    threadgroup float K_c[8][128];
    threadgroup float tg_kv[2][4][32];
    threadgroup float beta_c[8];
    threadgroup float decay_c[8];

    // 1. Load & L2-normalize K[0..seq_len-1] across the 4 SGs
    for (uint r = simd_id; r < p.seq_len; r += 4u) {
        const device float* qkv_t = qkv_conv + (ulong)r * (ulong)conv_dim;
        const float4 kv = reinterpret_cast<device const float4*>(qkv_t + key_dim + h_k * 128u)[simd_lane];
        const float tk = simd_sum(dot(kv, kv));
        const float inv_k = rsqrt(tk + p.eps);
        reinterpret_cast<threadgroup float4*>(K_c[r])[simd_lane] = kv * inv_k;
        if (simd_lane == 0u) {
            const uint ab_idx = r * p.num_v_heads + h_v;
            beta_c[r] = 1.0f / (1.0f + exp(-b_in[ab_idx]));
            const float g_val = -exp_a_log * stable_softplus_f32(a_in[ab_idx] + dt_b);
            decay_c[r] = exp(g_val);
        }
    }

    // 2. Overlap K normalization with single coalesced DRAM read of [128, 32] slice of S_h!
    const uint c_loc = simd_lane; // 0..31
    const uint col = dv_tile * 32u + c_loc;
    const uint seg = simd_id; // 0..3
    const uint r0 = seg * 32u;
    device float* s_col = S_h + col;

    float s_reg[32];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 32u; ++k) {
        s_reg[k] = s_col[(r0 + k) * 128u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Register-resident recurrence for t = 0..seq_len-1 (1 barrier per step, ping-pong tg_kv!)
    for (uint t = 0u; t < p.seq_len; ++t) {
        const float decay = decay_c[t];
        const float beta = beta_c[t];
        const float v_tj = qkv_conv[(ulong)t * (ulong)conv_dim + 2u * key_dim + h_v * 128u + col];
        const uint slot = t & 1u;

        float kv_part = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 32u; ++k) {
            const float sv = s_reg[k] * decay;
            s_reg[k] = sv;
            kv_part = fma(sv, K_c[t][r0 + k], kv_part);
        }
        tg_kv[slot][seg][c_loc] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kv_mem = (tg_kv[slot][0][c_loc] + tg_kv[slot][1][c_loc]) +
                             (tg_kv[slot][2][c_loc] + tg_kv[slot][3][c_loc]);
        const float delta_j = (v_tj - kv_mem) * beta;

        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 32u; ++k) {
            s_reg[k] = fma(K_c[t][r0 + k], delta_j, s_reg[k]);
        }
    }

    // 4. Write updated S_h ONCE (100% coalesced 128-byte SIMD stores)
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 32u; ++k) {
        s_col[(r0 + k) * 128u] = s_reg[k];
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

    const float4 s0 = (g0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F))) * u0;
    const float4 s1 = (g1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F))) * u1;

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

// ===========================================================================
// 22. PHOTON Exact Coarse-to-Fine Sparse Block Recall (256K-1M Context)
//     - Contiguous per-KV-head Fine KV bank `[H_kv, max_seq, ...]` in F32, I8,
//       or asymmetric Group-32 Q4 (`20 B / 32 floats` = `5.00 GiB` at 256K!).
//     - Exact outward-rounded FP16 `k_min / k_max` block landmarks (`half2`,
//       `B = 64` tokens/block, `256 MiB` at 256K across all 16 full layers).
//     - Guaranteed Quest bounding-box upper bound `U(q, b)` block selector
//       (per-query for decode/verify, exact `max_{q in tile, h in gqa} U(q, b)`
//       for 16-query FlashAttention-2 prefill tiles).
//     - Online-softmax Block-Sparse SDPA for decode/verify (`M <= 16`) and
//       tiled `simdgroup_float8x8` FlashAttention-2 prefill (`M = 256`).
// ===========================================================================

struct Q4Group32 {
    half scale;
    half min_val;
    uchar qs[16];
};

struct KvWriteParams {
    uint seq_len;
    uint n_kv_heads;
    uint head_dim;
    uint pos_offset;
    uint max_seq;
    uint num_groups;
    uint _pad0;
    uint _pad1;
};

struct BlockBoundsParams {
    uint start_block;
    uint num_blocks;
    uint block_size;
    uint n_kv_heads;
    uint head_dim;
    uint max_seq;
    uint max_blocks;
    uint num_groups;
};

struct BlockSparseSelectParams {
    uint q_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint q_pos_offset;
    uint block_size;
    uint local_blocks;
    uint top_k;
    uint max_blocks;
    uint max_selected;
    uint tile_size;
    uint _pad1;
};

struct BlockSparseSdpaParams {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint q_pos_offset;
    uint block_size;
    uint max_seq;
    uint max_selected;
    uint num_groups;
    float scale;
    uint _pad0;
};

static inline half half_round_down(float x) {
    if (x <= -65504.0f) return (half)-65504.0f;
    if (x >= 65504.0f) return (half)65504.0f;
    half h = (half)x;
    if ((float)h > x && isfinite(h)) {
        ushort bits = as_type<ushort>(h);
        bits = (bits == 0u) ? 0x8001u : ((bits & 0x8000u) ? (bits + 1u) : (bits - 1u));
        h = as_type<half>(bits);
    }
    return h;
}

static inline half half_round_up(float x) {
    if (x <= -65504.0f) return (half)-65504.0f;
    if (x >= 65504.0f) return (half)65504.0f;
    half h = (half)x;
    if ((float)h < x && isfinite(h)) {
        ushort bits = as_type<ushort>(h);
        bits = (bits == 0x8000u) ? 0x0001u : ((bits & 0x8000u) ? (bits - 1u) : (bits + 1u));
        h = as_type<half>(bits);
    }
    return h;
}

static inline float dequant_q4_elem(device const Q4Group32* grp_ptr, uint lane_in_grp) {
    const half2 sm = *(device const half2*)(&grp_ptr->scale);
    const uint byte_idx = lane_in_grp & 15u;
    const uint shift = (lane_in_grp >> 4) * 4u;
    const uint q_nib = ((uint)grp_ptr->qs[byte_idx] >> shift) & 0xFu;
    return fma((float)q_nib, (float)sm.x, (float)sm.y);
}

// ---------------------------------------------------------------------------
// 22a. Fine KV Write Kernels (`[seq_len, H_kv, hd]` -> `[H_kv, max_seq, ...]`)
// ---------------------------------------------------------------------------
kernel void qwen38_kv_write_f32(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device float* k_fine [[buffer(2)]],
    device float* v_fine [[buffer(3)]],
    constant KvWriteParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint h = gid.y;
    const uint s = gid.z;
    if (d >= p.head_dim || h >= p.n_kv_heads || s >= p.seq_len) return;
    const uint pos = p.pos_offset + s;
    if (pos >= p.max_seq) return;

    const ulong src_idx = ((ulong)s * (ulong)p.n_kv_heads + (ulong)h) * (ulong)p.head_dim + (ulong)d;
    const ulong dst_idx = ((ulong)h * (ulong)p.max_seq + (ulong)pos) * (ulong)p.head_dim + (ulong)d;
    k_fine[dst_idx] = k_in[src_idx];
    v_fine[dst_idx] = v_in[src_idx];
}

kernel void qwen38_kv_write_i8(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device char* k_fine [[buffer(2)]],
    device char* v_fine [[buffer(3)]],
    device float* k_scales [[buffer(4)]],
    device float* v_scales [[buffer(5)]],
    constant KvWriteParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint h = tg_id.x;
    const uint s = tg_id.y;
    if (h >= p.n_kv_heads || s >= p.seq_len) return;
    const uint pos = p.pos_offset + s;
    if (pos >= p.max_seq) return;

    const ulong src_base = ((ulong)s * (ulong)p.n_kv_heads + (ulong)h) * (ulong)p.head_dim;
    const ulong dst_tok = (ulong)h * (ulong)p.max_seq + (ulong)pos;
    const ulong dst_base = dst_tok * (ulong)p.head_dim;

    float k_max = 0.0f;
    float v_max = 0.0f;
    for (uint d = simd_lane; d < p.head_dim; d += 32u) {
        k_max = max(k_max, fabs(k_in[src_base + d]));
        v_max = max(v_max, fabs(v_in[src_base + d]));
    }
    k_max = simd_max(k_max);
    v_max = simd_max(v_max);

    const float ks = (k_max > 0.0f) ? (k_max / 127.0f) : 1.0f;
    const float vs = (v_max > 0.0f) ? (v_max / 127.0f) : 1.0f;
    const float inv_ks = refract_safe_inv_scale_i8(k_max);
    const float inv_vs = refract_safe_inv_scale_i8(v_max);

    if (simd_lane == 0u) {
        k_scales[dst_tok] = ks;
        v_scales[dst_tok] = vs;
    }
    for (uint d = simd_lane; d < p.head_dim; d += 32u) {
        k_fine[dst_base + d] = (char)clamp(rint(k_in[src_base + d] * inv_ks), -127.0f, 127.0f);
        v_fine[dst_base + d] = (char)clamp(rint(v_in[src_base + d] * inv_vs), -127.0f, 127.0f);
    }
}

kernel void qwen38_kv_write_q4(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device Q4Group32* k_fine [[buffer(2)]],
    device Q4Group32* v_fine [[buffer(3)]],
    constant KvWriteParams& p [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint g = tg_id.x;
    const uint h = tg_id.y;
    const uint s = tg_id.z;
    if (g >= p.num_groups || h >= p.n_kv_heads || s >= p.seq_len) return;
    const uint pos = p.pos_offset + s;
    if (pos >= p.max_seq) return;

    const uint d = g * 32u + simd_lane;
    const bool valid = (d < p.head_dim);
    const ulong src_base = ((ulong)s * (ulong)p.n_kv_heads + (ulong)h) * (ulong)p.head_dim;
    const ulong dst_grp_idx = ((ulong)h * (ulong)p.max_seq + (ulong)pos) * (ulong)p.num_groups + (ulong)g;

    // Quantize K group of 32 floats -> Q4Group32
    {
        const float xv = valid ? k_in[src_base + d] : 0.0f;
        const float gmin = simd_min(valid ? xv : FLT_MAX);
        const float gmax = simd_max(valid ? xv : -FLT_MAX);
        const half min_h = (half)gmin;
        const float min_f = (float)min_h;
        const float span = max(0.0f, gmax - min_f);
        const half scale_h = (half)(span * (1.0f / 15.0f));
        const float scale_f = (float)scale_h;
        const float inv_s = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;
        const uint q_lo = valid ? (uint)clamp(rint((xv - min_f) * inv_s), 0.0f, 15.0f) : 0u;
        const uint q_hi = simd_shuffle_down(q_lo, 16u);
        if (simd_lane == 0u) {
            k_fine[dst_grp_idx].scale = scale_h;
            k_fine[dst_grp_idx].min_val = min_h;
        }
        if (simd_lane < 16u) {
            k_fine[dst_grp_idx].qs[simd_lane] = (uchar)(q_lo | (q_hi << 4));
        }
    }

    // Quantize V group of 32 floats -> Q4Group32
    {
        const float xv = valid ? v_in[src_base + d] : 0.0f;
        const float gmin = simd_min(valid ? xv : FLT_MAX);
        const float gmax = simd_max(valid ? xv : -FLT_MAX);
        const half min_h = (half)gmin;
        const float min_f = (float)min_h;
        const float span = max(0.0f, gmax - min_f);
        const half scale_h = (half)(span * (1.0f / 15.0f));
        const float scale_f = (float)scale_h;
        const float inv_s = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;
        const uint q_lo = valid ? (uint)clamp(rint((xv - min_f) * inv_s), 0.0f, 15.0f) : 0u;
        const uint q_hi = simd_shuffle_down(q_lo, 16u);
        if (simd_lane == 0u) {
            v_fine[dst_grp_idx].scale = scale_h;
            v_fine[dst_grp_idx].min_val = min_h;
        }
        if (simd_lane < 16u) {
            v_fine[dst_grp_idx].qs[simd_lane] = (uchar)(q_lo | (q_hi << 4));
        }
    }
}

// ---------------------------------------------------------------------------
// 22b. Exact Completed-Block K_min / K_max Landmarks (`half2` outward-rounded)
//      Layout: `k_bounds[H_kv, max_blocks, head_dim]`
// ---------------------------------------------------------------------------
kernel void qwen38_update_block_bounds_f32(
    device const float* k_fine [[buffer(0)]],
    device half2* k_bounds [[buffer(1)]],
    constant BlockBoundsParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint b_off = gid.y;
    const uint h = gid.z;
    if (d >= p.head_dim || b_off >= p.num_blocks || h >= p.n_kv_heads) return;
    const uint blk = p.start_block + b_off;
    if (blk >= p.max_blocks) return;

    const uint tok_start = blk * p.block_size;
    const ulong head_base = (ulong)h * (ulong)p.max_seq;
    float kmin = FLT_MAX;
    float kmax = -FLT_MAX;
    for (uint t = 0u; t < p.block_size; ++t) {
        const float v = k_fine[(head_base + (ulong)(tok_start + t)) * (ulong)p.head_dim + (ulong)d];
        kmin = min(kmin, v);
        kmax = max(kmax, v);
    }
    k_bounds[((ulong)h * (ulong)p.max_blocks + (ulong)blk) * (ulong)p.head_dim + (ulong)d] =
        half2(half_round_down(kmin), half_round_up(kmax));
}

kernel void qwen38_update_block_bounds_i8(
    device const char* k_fine [[buffer(0)]],
    device const float* k_scales [[buffer(1)]],
    device half2* k_bounds [[buffer(2)]],
    constant BlockBoundsParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint b_off = gid.y;
    const uint h = gid.z;
    if (d >= p.head_dim || b_off >= p.num_blocks || h >= p.n_kv_heads) return;
    const uint blk = p.start_block + b_off;
    if (blk >= p.max_blocks) return;

    const uint tok_start = blk * p.block_size;
    const ulong head_base = (ulong)h * (ulong)p.max_seq;
    float kmin = FLT_MAX;
    float kmax = -FLT_MAX;
    for (uint t = 0u; t < p.block_size; ++t) {
        const ulong tok = head_base + (ulong)(tok_start + t);
        const float v = (float)k_fine[tok * (ulong)p.head_dim + (ulong)d] * k_scales[tok];
        kmin = min(kmin, v);
        kmax = max(kmax, v);
    }
    k_bounds[((ulong)h * (ulong)p.max_blocks + (ulong)blk) * (ulong)p.head_dim + (ulong)d] =
        half2(half_round_down(kmin), half_round_up(kmax));
}

kernel void qwen38_update_block_bounds_q4(
    device const Q4Group32* k_fine [[buffer(0)]],
    device half2* k_bounds [[buffer(1)]],
    constant BlockBoundsParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint b_off = gid.y;
    const uint h = gid.z;
    if (d >= p.head_dim || b_off >= p.num_blocks || h >= p.n_kv_heads) return;
    const uint blk = p.start_block + b_off;
    if (blk >= p.max_blocks) return;

    const uint g = d >> 5;
    const uint lane_in_grp = d & 31u;
    const uint tok_start = blk * p.block_size;
    const ulong head_base = (ulong)h * (ulong)p.max_seq;
    float kmin = FLT_MAX;
    float kmax = -FLT_MAX;
    for (uint t = 0u; t < p.block_size; ++t) {
        const ulong tok = head_base + (ulong)(tok_start + t);
        const float v = dequant_q4_elem(&k_fine[tok * (ulong)p.num_groups + (ulong)g], lane_in_grp);
        kmin = min(kmin, v);
        kmax = max(kmax, v);
    }
    k_bounds[((ulong)h * (ulong)p.max_blocks + (ulong)blk) * (ulong)p.head_dim + (ulong)d] =
        half2(half_round_down(kmin), half_round_up(kmax));
}

// ---------------------------------------------------------------------------
// 22c. Exact Quest Bounding-Box Block Selectors (2-Stage Split-Block Parallel)
//      Stage 1a: `qwen38_block_sparse_score_{decode,prefill}` saturates full
//                GPU bandwidth across all candidate blocks (128-bit coalesced
//                loads for decode; simdgroup_float8x8 Q@K_mid^T + |Q|@K_rad^T
//                for prefill tiles!).
//      Stage 1b: `qwen38_block_sparse_radix_topk` performs a 3-pass 256-bin
//                radix top-K selection with deterministic smallest-block tie-break,
//                and outputs strictly ascending deduplicated block IDs:
//                  [0 (BOS sink), Top-K older blocks in [1..local_start), local_start..last_blk]
//      When num_candidates <= top_k: Stage 1a is skipped and Stage 1b outputs
//      ALL blocks [0..last_blk] -> 100% Vanilla full attention!
// ---------------------------------------------------------------------------
constant uint MAX_SEL_TOPK = 64u;

kernel void qwen38_block_sparse_score_decode(
    device const float* q [[buffer(0)]],
    device const half2* k_bounds [[buffer(1)]],
    device float* block_scores [[buffer(2)]],
    constant BlockSparseSelectParams& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint kv_head = tg_id.y;
    const uint q_idx = tg_id.z;
    if (kv_head >= p.n_kv_heads || q_idx >= p.q_len || p.block_size == 0u) return;

    const uint q_pos = p.q_pos_offset + q_idx;
    const uint cur_blk = q_pos / p.block_size;
    const uint local_start = (cur_blk > p.local_blocks) ? (cur_blk - p.local_blocks) : 0u;
    const uint num_cand = (local_start > 1u) ? (local_start - 1u) : 0u;
    const uint top_k = min(p.top_k, MAX_SEL_TOPK);
    const uint b_base = 1u + tg_id.x * 16u;
    if (top_k == 0u || num_cand <= top_k || b_base >= local_start) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint h0 = kv_head * gqa;
    const ulong kb_head_base = (ulong)kv_head * (ulong)p.max_blocks;
    const ulong q_slot_head_base = (ulong)q_idx * (ulong)p.n_heads + (ulong)h0;

    threadgroup float q_tg[8][256];
    const uint gqa_cached = min(gqa, 8u);
    for (uint g = simd_id; g < gqa_cached; g += 4u) {
        const ulong q_base = ((ulong)q_idx * (ulong)p.n_heads + (ulong)(h0 + g)) * (ulong)p.head_dim;
        for (uint d = simd_lane; d < p.head_dim; d += 32u) {
            q_tg[g][d] = q[q_base + d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.head_dim == 256u && gqa <= 8u) {
        const uint d0 = simd_lane * 4u;
        const uint d1 = 128u + d0;
        for (uint iter = 0u; iter < 4u; ++iter) {
            const uint b = b_base + iter * 4u + simd_id;
            if (b >= local_start) break;

            device const uint4* kb_u4 = (device const uint4*)(k_bounds + (kb_head_base + (ulong)b) * 256ul);
            const uint4 v0 = kb_u4[simd_lane];
            const uint4 v1 = kb_u4[32u + simd_lane];

            const half2 h00 = as_type<half2>(v0.x);
            const half2 h01 = as_type<half2>(v0.y);
            const half2 h02 = as_type<half2>(v0.z);
            const half2 h03 = as_type<half2>(v0.w);
            const float4 kmin0 = float4((float)h00.x, (float)h01.x, (float)h02.x, (float)h03.x);
            const float4 kmax0 = float4((float)h00.y, (float)h01.y, (float)h02.y, (float)h03.y);

            const half2 h10 = as_type<half2>(v1.x);
            const half2 h11 = as_type<half2>(v1.y);
            const half2 h12 = as_type<half2>(v1.z);
            const half2 h13 = as_type<half2>(v1.w);
            const float4 kmin1 = float4((float)h10.x, (float)h11.x, (float)h12.x, (float)h13.x);
            const float4 kmax1 = float4((float)h10.y, (float)h11.y, (float)h12.y, (float)h13.y);

            for (uint g = 0u; g < gqa; ++g) {
                const float4 q0 = *(threadgroup const float4*)(&q_tg[g][d0]);
                const float4 q1 = *(threadgroup const float4*)(&q_tg[g][d1]);
                const float4 s = max(q0 * kmin0, q0 * kmax0) + max(q1 * kmin1, q1 * kmax1);
                const float partial = (s.x + s.y) + (s.z + s.w);
                const float score = simd_sum(partial);
                if (simd_lane == 0u) {
                    block_scores[(q_slot_head_base + (ulong)g) * (ulong)p.max_blocks + (ulong)b] = score;
                }
            }
        }
    } else {
        const uint num_chunks = (p.head_dim + 31u) >> 5;
        for (uint iter = 0u; iter < 4u; ++iter) {
            const uint b = b_base + iter * 4u + simd_id;
            if (b >= local_start) break;

            device const half2* kb_ptr = k_bounds + (kb_head_base + (ulong)b) * (ulong)p.head_dim;
            float kmin_r[8];
            float kmax_r[8];
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < p.head_dim) {
                    const half2 bm = kb_ptr[d];
                    kmin_r[c] = (float)bm.x;
                    kmax_r[c] = (float)bm.y;
                } else {
                    kmin_r[c] = 0.0f;
                    kmax_r[c] = 0.0f;
                }
            }

            for (uint g = 0u; g < gqa; ++g) {
                float partial = 0.0f;
                if (g < gqa_cached) {
                    for (uint c = 0u; c < num_chunks; ++c) {
                        const uint d = c * 32u + simd_lane;
                        if (d < p.head_dim) {
                            const float qv = q_tg[g][d];
                            partial += max(qv * kmin_r[c], qv * kmax_r[c]);
                        }
                    }
                } else {
                    const ulong q_base = ((ulong)q_idx * (ulong)p.n_heads + (ulong)(h0 + g)) * (ulong)p.head_dim;
                    for (uint c = 0u; c < num_chunks; ++c) {
                        const uint d = c * 32u + simd_lane;
                        if (d < p.head_dim) {
                            const float qv = q[q_base + d];
                            partial += max(qv * kmin_r[c], qv * kmax_r[c]);
                        }
                    }
                }
                const float score = simd_sum(partial);
                if (simd_lane == 0u) {
                    block_scores[(q_slot_head_base + (ulong)g) * (ulong)p.max_blocks + (ulong)b] = score;
                }
            }
        }
    }
}

struct BlockScorePrefillShared {
    float q_tile[32][32]; // 4 KiB — 2 heads x 16 tokens x 32 dims (also reused for 32x32 output epilogue)
    float q_abs[32][32];  // 4 KiB — |Q|
    float k_mid[32][32];  // 4 KiB — 32 blocks x 32 dims FP32 midpoints
    float k_rad[32][32];  // 4 KiB — 32 blocks x 32 dims FP32 radii
};                        // Total = 16 KiB -> full 2-TG/core occupancy!

kernel void qwen38_block_sparse_score_prefill(
    device const float* q [[buffer(0)]],
    device const half2* k_bounds [[buffer(1)]],
    device float* block_scores [[buffer(2)]],
    constant BlockSparseSelectParams& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint kv_head = tg_id.y;
    const uint b_base = 1u + tg_id.x * 32u;
    if (kv_head >= p.n_kv_heads || p.q_len == 0u || p.block_size == 0u || p.head_dim > 256u) return;

    const uint num_q_tiles = (p.q_len + 15u) >> 4;
    const uint qt_begin = tg_id.z * 4u;
    if (qt_begin >= num_q_tiles) return;
    const uint qt_end = min(num_q_tiles, qt_begin + 4u);

    const uint last_tile_first_pos = p.q_pos_offset + (qt_end - 1u) * 16u;
    const uint first_blk_last = last_tile_first_pos / p.block_size;
    const uint local_start_max = (first_blk_last > p.local_blocks) ? (first_blk_last - p.local_blocks) : 0u;
    const uint max_cand = (local_start_max > 1u) ? (local_start_max - 1u) : 0u;
    const uint top_k = min(p.top_k, MAX_SEL_TOPK);
    if (top_k == 0u || max_cand <= top_k || b_base >= local_start_max) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint h0 = kv_head * gqa;
    const ulong kb_head_base = (ulong)kv_head * (ulong)p.max_blocks;

    const uint load_row = lid >> 2;        // 0..31
    const uint load_sub = (lid & 3u) * 8u; // 0, 8, 16, 24
    const uint sg_m = simd_id >> 1;        // 0 or 1 (head within pair)
    const uint sg_n = simd_id & 1u;        // 0 or 1 (block half 0..15 or 16..31)
    const uint m0 = sg_m * 16u;
    const uint n0 = sg_n * 16u;

    threadgroup BlockScorePrefillShared sh;

    for (uint q_tile = qt_begin; q_tile < qt_end; ++q_tile) {
        const uint q_tile_start = q_tile * 16u;
        const uint tile_q_len = min(16u, p.q_len - q_tile_start);
        const uint first_pos = p.q_pos_offset + q_tile_start;
        const uint first_blk = first_pos / p.block_size;
        const uint local_start = (first_blk > p.local_blocks) ? (first_blk - p.local_blocks) : 0u;
        const uint num_cand = (local_start > 1u) ? (local_start - 1u) : 0u;
        if (num_cand <= top_k || b_base >= local_start) continue;

        const uint b_count = min(32u, local_start - b_base);
        const bool valid_kb_row = (load_row < b_count);
        const ulong kb_row_off = (kb_head_base + (ulong)(b_base + load_row)) * (ulong)p.head_dim;

        for (uint g_pair = 0u; g_pair < gqa; g_pair += 2u) {
            const uint q_head_off = load_row >> 4; // 0 or 1
            const uint q_tok_off = load_row & 15u; // 0..15
            const uint load_g = g_pair + q_head_off;
            const bool valid_q_row = (load_g < gqa && q_tok_off < tile_q_len);
            const ulong q_row_off = valid_q_row
                ? (((ulong)(q_tile_start + q_tok_off) * (ulong)p.n_heads + (ulong)(h0 + load_g)) * (ulong)p.head_dim)
                : 0ul;

            simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint d_chunk = 0u; d_chunk < p.head_dim; d_chunk += 32u) {
                const uint gd_base = d_chunk + load_sub;

                // 1. Coalesced 128-bit load of Q[32, 32] + |Q|[32, 32]
                if (p.head_dim == 256u) {
                    if (valid_q_row) {
                        device const float4* q4 = (device const float4*)(q + q_row_off + gd_base);
                        const float4 v0 = q4[0];
                        const float4 v1 = q4[1];
                        *(threadgroup float4*)(&sh.q_tile[load_row][load_sub]) = v0;
                        *(threadgroup float4*)(&sh.q_tile[load_row][load_sub + 4u]) = v1;
                        *(threadgroup float4*)(&sh.q_abs[load_row][load_sub]) = fabs(v0);
                        *(threadgroup float4*)(&sh.q_abs[load_row][load_sub + 4u]) = fabs(v1);
                    } else {
                        *(threadgroup float4*)(&sh.q_tile[load_row][load_sub]) = float4(0.0f);
                        *(threadgroup float4*)(&sh.q_tile[load_row][load_sub + 4u]) = float4(0.0f);
                        *(threadgroup float4*)(&sh.q_abs[load_row][load_sub]) = float4(0.0f);
                        *(threadgroup float4*)(&sh.q_abs[load_row][load_sub + 4u]) = float4(0.0f);
                    }

                    // 2. Coalesced 128-bit load of k_bounds[32, 32] -> k_mid & k_rad
                    if (valid_kb_row) {
                        device const uint4* kb4 = (device const uint4*)(k_bounds + kb_row_off + gd_base);
                        const uint4 u0 = kb4[0];
                        const uint4 u1 = kb4[1];
                        const half2 h00 = as_type<half2>(u0.x);
                        const half2 h01 = as_type<half2>(u0.y);
                        const half2 h02 = as_type<half2>(u0.z);
                        const half2 h03 = as_type<half2>(u0.w);
                        const float4 mn0 = float4((float)h00.x, (float)h01.x, (float)h02.x, (float)h03.x);
                        const float4 mx0 = float4((float)h00.y, (float)h01.y, (float)h02.y, (float)h03.y);
                        *(threadgroup float4*)(&sh.k_mid[load_row][load_sub]) = 0.5f * (mn0 + mx0);
                        *(threadgroup float4*)(&sh.k_rad[load_row][load_sub]) = 0.5f * (mx0 - mn0);

                        const half2 h10 = as_type<half2>(u1.x);
                        const half2 h11 = as_type<half2>(u1.y);
                        const half2 h12 = as_type<half2>(u1.z);
                        const half2 h13 = as_type<half2>(u1.w);
                        const float4 mn1 = float4((float)h10.x, (float)h11.x, (float)h12.x, (float)h13.x);
                        const float4 mx1 = float4((float)h10.y, (float)h11.y, (float)h12.y, (float)h13.y);
                        *(threadgroup float4*)(&sh.k_mid[load_row][load_sub + 4u]) = 0.5f * (mn1 + mx1);
                        *(threadgroup float4*)(&sh.k_rad[load_row][load_sub + 4u]) = 0.5f * (mx1 - mn1);
                    } else {
                        *(threadgroup float4*)(&sh.k_mid[load_row][load_sub]) = float4(0.0f);
                        *(threadgroup float4*)(&sh.k_mid[load_row][load_sub + 4u]) = float4(0.0f);
                        *(threadgroup float4*)(&sh.k_rad[load_row][load_sub]) = float4(0.0f);
                        *(threadgroup float4*)(&sh.k_rad[load_row][load_sub + 4u]) = float4(0.0f);
                    }
                } else {
                    for (uint i = 0u; i < 8u; ++i) {
                        const uint gd = gd_base + i;
                        const bool vd = (gd < p.head_dim);
                        const float qv = (valid_q_row && vd) ? q[q_row_off + gd] : 0.0f;
                        sh.q_tile[load_row][load_sub + i] = qv;
                        sh.q_abs[load_row][load_sub + i] = fabs(qv);
                        if (valid_kb_row && vd) {
                            const half2 bm = k_bounds[kb_row_off + gd];
                            const float kmin = (float)bm.x;
                            const float kmax = (float)bm.y;
                            sh.k_mid[load_row][load_sub + i] = 0.5f * (kmin + kmax);
                            sh.k_rad[load_row][load_sub + i] = 0.5f * (kmax - kmin);
                        } else {
                            sh.k_mid[load_row][load_sub + i] = 0.0f;
                            sh.k_rad[load_row][load_sub + i] = 0.0f;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 3. 2x2 simdgroup_float8x8 MMA: 32 FMAs per SG with ZERO barriers!
                for (uint db = 0u; db < 4u; ++db) {
                    const uint k_off = db * 8u;
                    simdgroup_float8x8 q0, q1, km0, km1;
                    simdgroup_load(q0, &sh.q_tile[m0][k_off], 32u);
                    simdgroup_load(q1, &sh.q_tile[m0 + 8u][k_off], 32u);
                    simdgroup_load(km0, &sh.k_mid[n0][k_off], 32u, ulong2(0u, 0u), true);
                    simdgroup_load(km1, &sh.k_mid[n0 + 8u][k_off], 32u, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(acc00, q0, km0, acc00);
                    simdgroup_multiply_accumulate(acc01, q0, km1, acc01);
                    simdgroup_multiply_accumulate(acc10, q1, km0, acc10);
                    simdgroup_multiply_accumulate(acc11, q1, km1, acc11);

                    simdgroup_float8x8 aq0, aq1, kr0, kr1;
                    simdgroup_load(aq0, &sh.q_abs[m0][k_off], 32u);
                    simdgroup_load(aq1, &sh.q_abs[m0 + 8u][k_off], 32u);
                    simdgroup_load(kr0, &sh.k_rad[n0][k_off], 32u, ulong2(0u, 0u), true);
                    simdgroup_load(kr1, &sh.k_rad[n0 + 8u][k_off], 32u, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(acc00, aq0, kr0, acc00);
                    simdgroup_multiply_accumulate(acc01, aq0, kr1, acc01);
                    simdgroup_multiply_accumulate(acc10, aq1, kr0, acc10);
                    simdgroup_multiply_accumulate(acc11, aq1, kr1, acc11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // 4. Epilogue: each SG reduces its own 16 rows x 16 blocks for head (g_pair + sg_m)
            simdgroup_store(acc00, &sh.q_tile[m0][n0], 32u);
            simdgroup_store(acc01, &sh.q_tile[m0][n0 + 8u], 32u);
            simdgroup_store(acc10, &sh.q_tile[m0 + 8u][n0], 32u);
            simdgroup_store(acc11, &sh.q_tile[m0 + 8u][n0 + 8u], 32u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint out_g = g_pair + sg_m;
            if (out_g < gqa && simd_lane < 16u) {
                const uint bk = n0 + simd_lane;
                if (bk < b_count) {
                    float best = -FLT_MAX;
                    for (uint r = 0u; r < tile_q_len; ++r) {
                        best = max(best, sh.q_tile[m0 + r][bk]);
                    }
                    const uint head = h0 + out_g;
                    const ulong slot_idx = (ulong)q_tile * (ulong)p.n_heads + (ulong)head;
                    block_scores[slot_idx * (ulong)p.max_blocks + (ulong)(b_base + bk)] = best;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---------------------------------------------------------------------------
// 22d. Block-Sparse SDPA Decode / Speculative Verify (`M <= 16`, F32 / I8 / Q4)
//      Grid: (n_heads, q_len, 1), TG: (256, 1, 1) = 8 SIMD-groups
//      KV_FMT: 0 = F32, 1 = I8, 2 = Q4
// ---------------------------------------------------------------------------
struct BlockSparseDecodeShared {
    float tg_max[8];
    float tg_sum[8];
    float tg_factor[8];
    float tg_acc[8][32];
};

template <int KV_FMT>
static inline void qwen38_block_sparse_sdpa_decode_impl(
    device const float* q,
    device const float* k_f32,
    device const float* v_f32,
    device const char* k_i8,
    device const char* v_i8,
    device const float* k_scales,
    device const float* v_scales,
    device const Q4Group32* k_q4,
    device const Q4Group32* v_q4,
    device const uint* selected_blocks,
    device const uint* num_selected,
    device float* out,
    constant BlockSparseSdpaParams& p,
    threadgroup BlockSparseDecodeShared& sh,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id,
    uint simd_groups)
{
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (head >= p.n_heads || q_idx >= p.q_len || p.head_dim == 0u || p.head_dim > 256u) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint kv_head = head / gqa;
    const uint q_pos = p.q_pos_offset + q_idx;
    const uint valid_kv = min(p.kv_len, q_pos + 1u);
    const uint slot_idx = q_idx * p.n_heads + head;
    const uint n_sel = num_selected[slot_idx];
    device const uint* sel_ptr = selected_blocks + (ulong)slot_idx * (ulong)p.max_selected;

    const ulong q_base = ((ulong)q_idx * (ulong)p.n_heads + (ulong)head) * (ulong)p.head_dim;
    const ulong head_tok_base = (ulong)kv_head * (ulong)p.max_seq;
    const uint num_chunks = (p.head_dim + 31u) >> 5;

    float q_reg[8];
    float acc[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        q_reg[c] = (d < p.head_dim) ? (q[q_base + d] * p.scale) : 0.0f;
        acc[c] = 0.0f;
    }

    float sg_max = -FLT_MAX;
    float sg_sum = 0.0f;
    bool sg_active = false;

    for (uint sb = 0u; sb < n_sel; ++sb) {
        const uint blk = sel_ptr[sb];
        const uint blk_start = blk * p.block_size;
        if (blk_start >= valid_kv) continue;
        const uint blk_end = min(blk_start + p.block_size, valid_kv);

        for (uint tp = blk_start + simd_id; tp < blk_end; tp += simd_groups) {
            const ulong tok_idx = head_tok_base + (ulong)tp;
            float partial = 0.0f;
            float v_val[8];

            if (KV_FMT == 0) {
                const ulong kv_base = tok_idx * (ulong)p.head_dim;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < p.head_dim) {
                        partial += q_reg[c] * k_f32[kv_base + d];
                        v_val[c] = v_f32[kv_base + d];
                    } else {
                        v_val[c] = 0.0f;
                    }
                }
            } else if (KV_FMT == 1) {
                const ulong kv_base = tok_idx * (ulong)p.head_dim;
                const float ks = k_scales[tok_idx];
                const float vs = v_scales[tok_idx];
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < p.head_dim) {
                        partial += q_reg[c] * ((float)k_i8[kv_base + d] * ks);
                        v_val[c] = (float)v_i8[kv_base + d] * vs;
                    } else {
                        v_val[c] = 0.0f;
                    }
                }
            } else {
                const ulong grp_base = tok_idx * (ulong)p.num_groups;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < p.head_dim) {
                        const float kv = dequant_q4_elem(&k_q4[grp_base + c], simd_lane);
                        partial += q_reg[c] * kv;
                        v_val[c] = dequant_q4_elem(&v_q4[grp_base + c], simd_lane);
                    } else {
                        v_val[c] = 0.0f;
                    }
                }
            }

            const float score = simd_sum(partial);
            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) acc[c] = v_val[c];
                sg_active = true;
            } else {
                const float new_max = max(sg_max, score);
                const float rescale = exp(sg_max - new_max);
                const float weight = exp(score - new_max);
                sg_sum = sg_sum * rescale + weight;
                for (uint c = 0u; c < num_chunks; ++c) {
                    acc[c] = fma(weight, v_val[c], acc[c] * rescale);
                }
                sg_max = new_max;
            }
        }
    }

    threadgroup float (&tg_max)[8] = sh.tg_max;
    threadgroup float (&tg_sum)[8] = sh.tg_sum;
    threadgroup float (&tg_factor)[8] = sh.tg_factor;
    threadgroup float (&tg_acc)[8][32] = sh.tg_acc;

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
        tg_acc[simd_id][simd_lane] = acc[c] * my_factor;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const uint d = c * 32u + simd_lane;
            if (d < p.head_dim) {
                float total = 0.0f;
                for (uint s = 0u; s < simd_groups; ++s) total += tg_acc[s][simd_lane];
                out[q_base + d] = total * inv_g_sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen38_block_sparse_sdpa_decode_f32(
    device const float* q [[buffer(0)]],
    device const float* k_fine [[buffer(1)]],
    device const float* v_fine [[buffer(2)]],
    device const uint* selected_blocks [[buffer(3)]],
    device const uint* num_selected [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant BlockSparseSdpaParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    threadgroup BlockSparseDecodeShared sh;
    qwen38_block_sparse_sdpa_decode_impl<0>(
        q, k_fine, v_fine, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        selected_blocks, num_selected, out, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen38_block_sparse_sdpa_decode_i8(
    device const float* q [[buffer(0)]],
    device const char* k_fine [[buffer(1)]],
    device const char* v_fine [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device const uint* selected_blocks [[buffer(5)]],
    device const uint* num_selected [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant BlockSparseSdpaParams& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    threadgroup BlockSparseDecodeShared sh;
    qwen38_block_sparse_sdpa_decode_impl<1>(
        q, nullptr, nullptr, k_fine, v_fine, k_scales, v_scales, nullptr, nullptr,
        selected_blocks, num_selected, out, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen38_block_sparse_sdpa_decode_q4(
    device const float* q [[buffer(0)]],
    device const Q4Group32* k_fine [[buffer(1)]],
    device const Q4Group32* v_fine [[buffer(2)]],
    device const uint* selected_blocks [[buffer(3)]],
    device const uint* num_selected [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant BlockSparseSdpaParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    threadgroup BlockSparseDecodeShared sh;
    qwen38_block_sparse_sdpa_decode_impl<2>(
        q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, k_fine, v_fine,
        selected_blocks, num_selected, out, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

// ---------------------------------------------------------------------------
// 22e. Tiled simdgroup_float8x8 Block-Sparse FlashAttention-2 Prefill (M >= 8)
//      Reuses SdpaHd256Shared (26 KiB TG SRAM) iterating ONLY over selected
//      block_size-token blocks (e.g. B=32 -> 2 x 16-token sub-tiles) -> O(N) flat prefill!
//      KV_FMT: 0 = F32, 1 = I8, 2 = Q4
// ---------------------------------------------------------------------------
template <int KV_FMT>
static inline void qwen38_block_sparse_sdpa_prefill_impl(
    device const float* q,
    device const float* k_f32,
    device const float* v_f32,
    device const char* k_i8,
    device const char* v_i8,
    device const float* k_scales,
    device const float* v_scales,
    device const Q4Group32* k_q4,
    device const Q4Group32* v_q4,
    device const uint* selected_blocks,
    device const uint* num_selected,
    device float* out,
    constant BlockSparseSdpaParams& params,
    threadgroup SdpaHd256Shared& sh,
    uint2 tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint head = tg_id.x;
    const uint q_tile = tg_id.y;
    const uint q_tg_start = q_tile * 16u;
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
    const ulong head_tok_base = (ulong)kv_head * (ulong)params.max_seq;

    const uint slot_idx = q_tile * params.n_heads + head;
    const uint n_sel = num_selected[slot_idx];
    device const uint* sel_ptr = selected_blocks + (ulong)slot_idx * (ulong)params.max_selected;

    threadgroup float (&kv_tile)[16][256] = sh.kv_tile;
    threadgroup float (&s_tile)[4][8][16] = sh.s_tile;
    threadgroup float (&o_tile)[4][8][64] = sh.o_tile;

    // Load Q[8, 128] * scale into simdgroup_float8x8 registers
    simdgroup_float8x8 q_mat[16];
    simdgroup_float8x8 o_mat[16];
    for (uint half_p = 0u; half_p < 2u; ++half_p) {
        const uint d_base = d_sg_base + half_p * 64u;
        for (uint r = 0u; r < 8u; ++r) {
            const uint q_idx = q_sg_start + r;
            const bool vq = (q_idx < params.q_len);
            const ulong q_base = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * (ulong)params.head_dim;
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

    for (uint sb = 0u; sb < n_sel; ++sb) {
        const uint blk = sel_ptr[sb];
        const uint blk_start = blk * params.block_size;
        if (blk_start >= max_valid_kv) continue;
        const uint blk_end = min(blk_start + params.block_size, max_valid_kv);

        for (uint tile_start = blk_start; tile_start < blk_end; tile_start += 16u) {
            const uint tile_len = min(16u, blk_end - tile_start);

            // 1. Collaboratively load K tile [16, 256] into kv_tile
            for (uint tk = simd_id; tk < 16u; tk += 4u) {
                if (tk < tile_len) {
                    const ulong tok_idx = head_tok_base + (ulong)(tile_start + tk);
                    if (KV_FMT == 0) {
                        const ulong kv_base = tok_idx * (ulong)params.head_dim;
                        for (uint d = simd_lane; d < 256u; d += 32u) {
                            kv_tile[tk][d] = (d < params.head_dim) ? k_f32[kv_base + d] : 0.0f;
                        }
                    } else if (KV_FMT == 1) {
                        const ulong kv_base = tok_idx * (ulong)params.head_dim;
                        const float ks = k_scales[tok_idx];
                        for (uint d = simd_lane; d < 256u; d += 32u) {
                            kv_tile[tk][d] = (d < params.head_dim) ? ((float)k_i8[kv_base + d] * ks) : 0.0f;
                        }
                    } else {
                        const ulong grp_base = tok_idx * (ulong)params.num_groups;
                        for (uint g = 0u; g < params.num_groups; ++g) {
                            const uint d = g * 32u + simd_lane;
                            if (d < params.head_dim) {
                                kv_tile[tk][d] = dequant_q4_elem(&k_q4[grp_base + g], simd_lane);
                            } else if (d < 256u) {
                                kv_tile[tk][d] = 0.0f;
                            }
                        }
                        for (uint d = params.num_groups * 32u + simd_lane; d < 256u; d += 32u) {
                            kv_tile[tk][d] = 0.0f;
                        }
                    }
                } else {
                    for (uint d = simd_lane; d < 256u; d += 32u) kv_tile[tk][d] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Partial Q @ K^T ([8, 128] @ [128, 16] -> [8, 16]) per SG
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

            // 3. Combine d_half=0/1 scores & exact causal online softmax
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
                    const float rs = (l_i[r] > 0.0f) ? exp2((m_i[r] - new_max) * M_LOG2E_F) : 0.0f;
                    const float w = (simd_lane < my_tile_len) ? exp2((s - new_max) * M_LOG2E_F) : 0.0f;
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

            // 4. Collaboratively load V tile [16, 256] into kv_tile
            for (uint tk = simd_id; tk < 16u; tk += 4u) {
                if (tk < tile_len) {
                    const ulong tok_idx = head_tok_base + (ulong)(tile_start + tk);
                    if (KV_FMT == 0) {
                        const ulong kv_base = tok_idx * (ulong)params.head_dim;
                        for (uint d = simd_lane; d < 256u; d += 32u) {
                            kv_tile[tk][d] = (d < params.head_dim) ? v_f32[kv_base + d] : 0.0f;
                        }
                    } else if (KV_FMT == 1) {
                        const ulong kv_base = tok_idx * (ulong)params.head_dim;
                        const float vs = v_scales[tok_idx];
                        for (uint d = simd_lane; d < 256u; d += 32u) {
                            kv_tile[tk][d] = (d < params.head_dim) ? ((float)v_i8[kv_base + d] * vs) : 0.0f;
                        }
                    } else {
                        const ulong grp_base = tok_idx * (ulong)params.num_groups;
                        for (uint g = 0u; g < params.num_groups; ++g) {
                            const uint d = g * 32u + simd_lane;
                            if (d < params.head_dim) {
                                kv_tile[tk][d] = dequant_q4_elem(&v_q4[grp_base + g], simd_lane);
                            } else if (d < 256u) {
                                kv_tile[tk][d] = 0.0f;
                            }
                        }
                        for (uint d = params.num_groups * 32u + simd_lane; d < 256u; d += 32u) {
                            kv_tile[tk][d] = 0.0f;
                        }
                    }
                } else {
                    for (uint d = simd_lane; d < 256u; d += 32u) kv_tile[tk][d] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 5. Accumulate O += P @ V ([8, 16] @ [16, 128])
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
    }

    // Epilogue: normalize by l_i and store [8, 128] slice to out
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
            const ulong q_base = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * (ulong)params.head_dim;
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

kernel void qwen38_block_sparse_sdpa_prefill_f32(
    device const float* q [[buffer(0)]],
    device const float* k_fine [[buffer(1)]],
    device const float* v_fine [[buffer(2)]],
    device const uint* selected_blocks [[buffer(3)]],
    device const uint* num_selected [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant BlockSparseSdpaParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Shared sh;
    qwen38_block_sparse_sdpa_prefill_impl<0>(
        q, k_fine, v_fine, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        selected_blocks, num_selected, out, params, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen38_block_sparse_sdpa_prefill_i8(
    device const float* q [[buffer(0)]],
    device const char* k_fine [[buffer(1)]],
    device const char* v_fine [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device const uint* selected_blocks [[buffer(5)]],
    device const uint* num_selected [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant BlockSparseSdpaParams& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Shared sh;
    qwen38_block_sparse_sdpa_prefill_impl<1>(
        q, nullptr, nullptr, k_fine, v_fine, k_scales, v_scales, nullptr, nullptr,
        selected_blocks, num_selected, out, params, sh, tg_id, simd_lane, simd_id);
}

kernel void qwen38_block_sparse_sdpa_prefill_q4(
    device const float* q [[buffer(0)]],
    device const Q4Group32* k_fine [[buffer(1)]],
    device const Q4Group32* v_fine [[buffer(2)]],
    device const uint* selected_blocks [[buffer(3)]],
    device const uint* num_selected [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant BlockSparseSdpaParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Shared sh;
    qwen38_block_sparse_sdpa_prefill_impl<2>(
        q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, k_fine, v_fine,
        selected_blocks, num_selected, out, params, sh, tg_id, simd_lane, simd_id);
}

// ===========================================================================
// 23. Track K2: GDN WY-64 Prefill (FP16->FP32 MMA, FP32 state/T/G),
//     3-Pass 11+11+10-bit Order-Preserving IEEE-754 Radix Top-K,
//     Fast Half-Tile (B=32) Block-Sparse SDPA Prefill, and Split-KV Decode
// ===========================================================================

// ---------------------------------------------------------------------------
// 23a. Chunked WY-64 Gated DeltaNet Prefill (d_k == 128, d_v == 128, C = 64)
//      4x fewer global S_h[128, 128] reads/writes vs WY-16.
//      Uses mixed-precision simdgroup_half8x8 -> simdgroup_float8x8 MMA for
//      all big matmuls while keeping G_c, beta, (I+A)^{-1} solve, RMSNorm,
//      and recurrent state S_h strictly in FP32. TG SRAM = 30,464 B (< 32 KiB).
// ---------------------------------------------------------------------------
constant uint GDN_WY64_CHUNK = 64u;

struct GdnWy64Shared {
    union {
        float T_f32[64][64];        // 16,384 B
        half  mat_h[64][128];       // 16,384 B
    } bankA;
    half bankB[64][64];             //  8,192 B
    union {
        float f32_16x64[16][64];    //  4,096 B
        float f32_32x32[32][32];    //  4,096 B
        float f32_8x128[8][128];    //  4,096 B
        half  h_16x128[16][128];    //  4,096 B
        half  h_qk_pair[2][64][16]; //  4,096 B
    } bankC;
    float G_c[64];                  //    256 B
    float beta_c[64];               //    256 B
    float g_raw[64];                //    256 B
    float inv_q[64];                //    256 B
    float inv_k[64];                //    256 B
    float exp_G[64];                //    256 B
    float exp_Glast_m_G[64];        //    256 B
};

template <typename OutT>
static inline void qwen38_gdn_prefill_wy64_hd128_impl(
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
    threadgroup GdnWy64Shared& sh,
    uint h_v,
    uint lid,
    uint simd_lane,
    uint simd_id)
{
    if (h_v >= p.num_v_heads || p.seq_len == 0u || p.key_head_dim != 128u || p.val_head_dim != 128u) return;

    const uint key_dim = p.num_k_heads * 128u;
    const uint val_dim = p.num_v_heads * 128u;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;

    const float exp_a_log = exp(a_log[h_v]);
    const float dt_b = dt_bias[h_v];
    device float* S_h = state + (ulong)h_v * 16384ul;

    const float4 nw4 = reinterpret_cast<device const float4*>(norm_w)[simd_lane];

#if QWEN38_HAS_MPP_NAX
    // Apple M5+ NAX path: every big 64x64 / 64x128 / 128x64 matmul executes directly on
    // hardware mpp::tensor_ops::matmul2d (execution_simdgroups<8>, 256 threads) with at most
    // ONE cooperative_tensor live at a time (32 floats/thread -> ZERO register spills!),
    // strictly FP32 state S_h, G_c, beta, and (I+A)^{-1} solve, and 30.5 KiB TG SRAM!
    const uint lane_r0 = simd_lane >> 4;
    const uint lane_c16 = simd_lane & 15u;

    constexpr auto desc_64x64x128_nt = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_64x64x128_nt, execution_simdgroups<8>> op_kk;

    constexpr auto desc_64x128_acc = mpp::tensor_ops::matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_64x128_acc, execution_simdgroups<8>> op_64x128x16_acc;
    mpp::tensor_ops::matmul2d<desc_64x128_acc, execution_simdgroups<8>> op_64x128x64_acc;

    constexpr auto desc_64x64x16_acc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 16, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_64x64x16_acc, execution_simdgroups<8>> op_qk_acc;

    constexpr auto desc_64x128x64_tn = mpp::tensor_ops::matmul2d_descriptor(
        64, 128, 64, true, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_64x128x64_tn, execution_simdgroups<8>> op_kt_v;

    auto tA_64x128 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.bankA.mat_h[0][0], dextents<int32_t, 2>(128, 64));
    auto tT_64x64 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.bankA.T_f32[0][0], dextents<int32_t, 2>(64, 64));
    auto tB_64x64 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.bankB[0][0], dextents<int32_t, 2>(64, 64));
    auto tC_16x128 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.bankC.h_16x128[0][0], dextents<int32_t, 2>(128, 16));
    auto tQ_64x16 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.bankC.h_qk_pair[0][0][0], dextents<int32_t, 2>(16, 64));
    auto tK_64x16 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.bankC.h_qk_pair[1][0][0], dextents<int32_t, 2>(16, 64));

    for (uint c0 = 0u; c0 < p.seq_len; c0 += GDN_WY64_CHUNK) {
        const uint C = min(GDN_WY64_CHUNK, p.seq_len - c0);

        // 1. Load & L2-normalize Q, K norms + gates; stage normalized K_h[64][128] into bankA.
        for (uint r = simd_id; r < GDN_WY64_CHUNK; r += 8u) {
            if (r < C) {
                const uint t = c0 + r;
                const device float* qkv_t = qkv_conv + (ulong)t * (ulong)conv_dim;
                const float4 qv = reinterpret_cast<device const float4*>(qkv_t + h_k * 128u)[simd_lane];
                const float4 kv = reinterpret_cast<device const float4*>(qkv_t + key_dim + h_k * 128u)[simd_lane];
                const float tq = simd_sum(dot(qv, qv));
                const float tk = simd_sum(dot(kv, kv));
                const float iq = rsqrt(tq + p.eps) * p.q_scale;
                const float ik = rsqrt(tk + p.eps);
                reinterpret_cast<threadgroup half4*>(sh.bankA.mat_h[r])[simd_lane] = half4(kv * ik);
                if (simd_lane == 0u) {
                    sh.inv_q[r] = iq;
                    sh.inv_k[r] = ik;
                    sh.beta_c[r] = 1.0f / (1.0f + exp2(-b_in[t * p.num_v_heads + h_v] * M_LOG2E_F));
                    sh.g_raw[r] = -exp_a_log * stable_softplus_f32(a_in[t * p.num_v_heads + h_v] + dt_b);
                }
            } else {
                reinterpret_cast<threadgroup half4*>(sh.bankA.mat_h[r])[simd_lane] = half4(0.0h);
                if (simd_lane == 0u) {
                    sh.inv_q[r] = 0.0f;
                    sh.inv_k[r] = 0.0f;
                    sh.beta_c[r] = 0.0f;
                    sh.g_raw[r] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Prefix-sum G_c in FP32 + ONE NAX call for KK = K_h @ K_h^T (64x128 @ 128x64).
        if (lid == 0u) {
            float acc_g = 0.0f;
            for (uint r = 0u; r < C; ++r) {
                acc_g += sh.g_raw[r];
                sh.G_c[r] = acc_g;
                sh.exp_G[r] = exp2(acc_g * M_LOG2E_F);
            }
            const float G_last = acc_g;
            for (uint r = 0u; r < C; ++r) {
                sh.exp_Glast_m_G[r] = exp2((G_last - sh.G_c[r]) * M_LOG2E_F);
            }
            for (uint r = C; r < GDN_WY64_CHUNK; ++r) {
                sh.G_c[r] = G_last;
                sh.exp_G[r] = 0.0f;
                sh.exp_Glast_m_G[r] = 0.0f;
            }
        }
        {
            auto cT_kk = op_kk.template get_destination_cooperative_tensor<decltype(tA_64x128), decltype(tA_64x128), float>();
            op_kk.run(tA_64x128, tA_64x128, cT_kk);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_kk.get_capacity(); ++i) {
                if (cT_kk.is_valid_element(i)) {
                    auto idx = cT_kk.get_multidimensional_index(i);
                    const uint r = (uint)idx[1];
                    const uint u = (uint)idx[0];
                    if (r < C && u < r) {
                        cT_kk[i] = -sh.beta_c[r] * exp2((sh.G_c[r] - sh.G_c[u]) * M_LOG2E_F) * cT_kk[i];
                    } else {
                        cT_kk[i] = (r == u) ? 1.0f : 0.0f;
                    }
                }
            }
            cT_kk.store(tT_64x64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Strictly FP32 unit lower-triangular inverse T = (I + A)^{-1} (4x16 -> 2x32 -> 64x64).
        if (simd_id < 4u) {
            const uint b0 = simd_id * 16u;
            const uint b_len = (C > b0) ? min(16u, C - b0) : 0u;
            const uint u = simd_lane;
            for (uint r = 1u; r < b_len; ++r) {
                float acc = (u < r) ? sh.bankA.T_f32[b0 + r][b0 + u] : 0.0f;
                if (u < r) {
                    for (uint m = u + 1u; m < r; ++m) {
                        acc = fma(sh.bankA.T_f32[b0 + r][b0 + m], sh.bankA.T_f32[b0 + m][b0 + u], acc);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (u < r) sh.bankA.T_f32[b0 + r][b0 + u] = acc;
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint pair_id = simd_id >> 2;
            const uint p_off = pair_id * 32u;
            const uint sub = simd_id & 3u;
            const uint tr = (sub >> 1) * 8u;
            const uint tc = (sub & 1u) * 8u;
            simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, &sh.bankA.T_f32[p_off + 16u + tr][p_off + 16u + k0], 64u);
                simdgroup_load(b, &sh.bankA.T_f32[p_off + 16u + k0][p_off + tc], 64u);
                simdgroup_multiply_accumulate(tmp, a, b, tmp);
            }
            simdgroup_store(tmp, &sh.bankC.f32_16x64[tr][pair_id * 16u + tc], 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint pair_id = simd_id >> 2;
            const uint p_off = pair_id * 32u;
            const uint sub = simd_id & 3u;
            const uint tr = (sub >> 1) * 8u;
            const uint tc = (sub & 1u) * 8u;
            simdgroup_float8x8 res = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, &sh.bankC.f32_16x64[tr][pair_id * 16u + k0], 64u);
                simdgroup_load(b, &sh.bankA.T_f32[p_off + k0][p_off + tc], 64u);
                simdgroup_multiply_accumulate(res, a, b, res);
            }
            simdgroup_store(res, &sh.bankA.T_f32[p_off + 16u + tr][p_off + tc], 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint tr = (simd_id >> 1) * 8u;
            const uint tc = (simd_id & 1u) * 16u;
            simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k0 = 0u; k0 < 32u; k0 += 8u) {
                simdgroup_float8x8 a, b0, b1;
                simdgroup_load(a, &sh.bankA.T_f32[32u + tr][32u + k0], 64u);
                simdgroup_load(b0, &sh.bankA.T_f32[32u + k0][tc], 64u);
                simdgroup_load(b1, &sh.bankA.T_f32[32u + k0][tc + 8u], 64u);
                simdgroup_multiply_accumulate(acc0, a, b0, acc0);
                simdgroup_multiply_accumulate(acc1, a, b1, acc1);
            }
            simdgroup_store(acc0, &sh.bankC.f32_32x32[tr][tc], 32u);
            simdgroup_store(acc1, &sh.bankC.f32_32x32[tr][tc + 8u], 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint tr = (simd_id >> 1) * 8u;
            const uint tc = (simd_id & 1u) * 16u;
            simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k0 = 0u; k0 < 32u; k0 += 8u) {
                simdgroup_float8x8 a, b0, b1;
                simdgroup_load(a, &sh.bankC.f32_32x32[tr][k0], 32u);
                simdgroup_load(b0, &sh.bankA.T_f32[k0][tc], 64u);
                simdgroup_load(b1, &sh.bankA.T_f32[k0][tc + 8u], 64u);
                simdgroup_multiply_accumulate(acc0, a, b0, acc0);
                simdgroup_multiply_accumulate(acc1, a, b1, acc1);
            }
            simdgroup_store(acc0, &sh.bankA.T_f32[32u + tr][tc], 64u);
            simdgroup_store(acc1, &sh.bankA.T_f32[32u + tr][tc + 8u], 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4a. Compute U = (T * diag(beta)) @ V via NAX into cT_vnew (32 floats/thread, ONLY 1 live CT!).
        for (uint pair = lid; pair < 4096u; pair += 256u) {
            const uint r = pair >> 6;
            const uint u = pair & 63u;
            sh.bankB[r][u] = (r < C && u <= r) ? half(sh.bankA.T_f32[r][u] * sh.beta_c[u]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            auto sB0 = tB_64x64.template slice<16, 64>(0, 0);
            auto cT_vnew = op_64x128x16_acc.template get_destination_cooperative_tensor<decltype(sB0), decltype(tC_16x128), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_vnew.get_capacity(); ++i) {
                if (cT_vnew.is_valid_element(i)) cT_vnew[i] = 0.0f;
            }
            for (uint u0 = 0u; u0 < 64u; u0 += 16u) {
                for (uint rr = simd_id; rr < 16u; rr += 8u) {
                    const uint u = u0 + rr;
                    if (u < C) {
                        const device float* v_ptr = qkv_conv + (ulong)(c0 + u) * (ulong)conv_dim + 2u * key_dim + h_v * 128u;
                        reinterpret_cast<threadgroup half4*>(sh.bankC.h_16x128[rr])[simd_lane] =
                            half4(reinterpret_cast<device const float4*>(v_ptr)[simd_lane]);
                    } else {
                        reinterpret_cast<threadgroup half4*>(sh.bankC.h_16x128[rr])[simd_lane] = half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto sB = tB_64x64.template slice<16, 64>((int)u0, 0);
                op_64x128x16_acc.run(sB, tC_16x128, cT_vnew);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // 4b. Compute -W_h = -(T * diag(beta * exp(G))) @ K into bankA.mat_h[64][128] via NAX!
            for (uint pair = lid; pair < 4096u; pair += 256u) {
                const uint r = pair >> 6;
                const uint u = pair & 63u;
                sh.bankB[r][u] = (r < C && u <= r)
                    ? half(-sh.bankA.T_f32[r][u] * sh.beta_c[u] * sh.exp_G[u])
                    : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                auto cT_w = op_64x128x16_acc.template get_destination_cooperative_tensor<decltype(sB0), decltype(tC_16x128), float>();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT_w.get_capacity(); ++i) {
                    if (cT_w.is_valid_element(i)) cT_w[i] = 0.0f;
                }
                for (uint u0 = 0u; u0 < 64u; u0 += 16u) {
                    for (uint rr = simd_id; rr < 16u; rr += 8u) {
                        const uint u = u0 + rr;
                        if (u < C) {
                            const device float* k_ptr = qkv_conv + (ulong)(c0 + u) * (ulong)conv_dim + key_dim + h_k * 128u;
                            const float ik = sh.inv_k[u];
                            reinterpret_cast<threadgroup half4*>(sh.bankC.h_16x128[rr])[simd_lane] =
                                half4(reinterpret_cast<device const float4*>(k_ptr)[simd_lane] * ik);
                        } else {
                            reinterpret_cast<threadgroup half4*>(sh.bankC.h_16x128[rr])[simd_lane] = half4(0.0h);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    auto sB = tB_64x64.template slice<16, 64>((int)u0, 0);
                    op_64x128x16_acc.run(sB, tC_16x128, cT_w);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT_w.get_capacity(); ++i) {
                    if (cT_w.is_valid_element(i)) {
                        auto idx = cT_w.get_multidimensional_index(i);
                        sh.bankA.mat_h[(uint)idx[1]][(uint)idx[0]] = half(cT_w[i]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 5a-1. Half-x-half NAX: cT_vnew += (-W_h) @ S_h (8 x 16-row tiles -> full M5 NAX speed!)
            for (uint k0 = 0u; k0 < 128u; k0 += 16u) {
                for (uint rr = simd_id; rr < 16u; rr += 8u) {
                    const float4 sv = reinterpret_cast<device const float4*>(S_h + (k0 + rr) * 128u)[simd_lane];
                    reinterpret_cast<threadgroup half4*>(sh.bankC.h_16x128[rr])[simd_lane] = half4(sv);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto sW = tA_64x128.template slice<16, 64>((int)k0, 0);
                op_64x128x16_acc.run(sW, tC_16x128, cT_vnew);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_vnew.get_capacity(); ++i) {
                if (cT_vnew.is_valid_element(i)) {
                    auto idx = cT_vnew.get_multidimensional_index(i);
                    const uint r = (uint)idx[1];
                    sh.bankA.mat_h[r][(uint)idx[0]] = (r < C) ? half(cT_vnew[i]) : half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5a-2. Compute O_inter = exp(G) * (Q_h @ S_h) via half-x-half NAX (ONLY 1 live CT!)
        {
            auto sB0 = tB_64x64.template slice<16, 64>(0, 0);
            auto cT_o = op_64x128x16_acc.template get_destination_cooperative_tensor<decltype(sB0), decltype(tC_16x128), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
            }
            for (uint k_half = 0u; k_half < 2u; ++k_half) {
                const uint k_base = k_half * 64u;
                for (uint r = simd_id * 2u + lane_r0; r < 64u; r += 16u) {
                    if (r < C) {
                        const device float* q_ptr = qkv_conv + (ulong)(c0 + r) * (ulong)conv_dim + h_k * 128u + k_base;
                        reinterpret_cast<threadgroup half4*>(sh.bankB[r])[lane_c16] =
                            half4(reinterpret_cast<device const float4*>(q_ptr)[lane_c16] * sh.inv_q[r]);
                    } else {
                        reinterpret_cast<threadgroup half4*>(sh.bankB[r])[lane_c16] = half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint k0 = 0u; k0 < 64u; k0 += 16u) {
                    for (uint rr = simd_id; rr < 16u; rr += 8u) {
                        const float4 sv = reinterpret_cast<device const float4*>(S_h + (k_base + k0 + rr) * 128u)[simd_lane];
                        reinterpret_cast<threadgroup half4*>(sh.bankC.h_16x128[rr])[simd_lane] = half4(sv);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    auto sQ = tB_64x64.template slice<16, 64>((int)k0, 0);
                    op_64x128x16_acc.run(sQ, tC_16x128, cT_o);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    cT_o[i] *= sh.exp_G[(uint)idx[1]];
                }
            }

            // 5b-1. Compute causal decayed QK_h[64][64] into bankB via NAX (ZERO band loop!)
            {
                auto cT_qk = op_qk_acc.template get_destination_cooperative_tensor<decltype(tQ_64x16), decltype(tK_64x16), float>();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT_qk.get_capacity(); ++i) {
                    if (cT_qk.is_valid_element(i)) cT_qk[i] = 0.0f;
                }
                const uint lr = lid >> 2;
                const uint lc = lid & 3u;
                for (uint d0 = 0u; d0 < 128u; d0 += 16u) {
                    if (lr < C) {
                        const device float* qkv_t = qkv_conv + (ulong)(c0 + lr) * (ulong)conv_dim;
                        const float4 qv = reinterpret_cast<device const float4*>(qkv_t + h_k * 128u + d0)[lc];
                        const float4 kv = reinterpret_cast<device const float4*>(qkv_t + key_dim + h_k * 128u + d0)[lc];
                        reinterpret_cast<threadgroup half4*>(sh.bankC.h_qk_pair[0][lr])[lc] = half4(qv * sh.inv_q[lr]);
                        reinterpret_cast<threadgroup half4*>(sh.bankC.h_qk_pair[1][lr])[lc] = half4(kv * sh.inv_k[lr]);
                    } else {
                        reinterpret_cast<threadgroup half4*>(sh.bankC.h_qk_pair[0][lr])[lc] = half4(0.0h);
                        reinterpret_cast<threadgroup half4*>(sh.bankC.h_qk_pair[1][lr])[lc] = half4(0.0h);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    op_qk_acc.run(tQ_64x16, tK_64x16, cT_qk);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT_qk.get_capacity(); ++i) {
                    if (cT_qk.is_valid_element(i)) {
                        auto idx = cT_qk.get_multidimensional_index(i);
                        const uint r = (uint)idx[1];
                        const uint u = (uint)idx[0];
                        sh.bankB[r][u] = (r < C && u <= r)
                            ? half(cT_qk[i] * exp2((sh.G_c[r] - sh.G_c[u]) * M_LOG2E_F))
                            : half(0.0h);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 5b-2. ONE NAX call: cT_o += QK_h @ V_new_h!
            op_64x128x64_acc.run(tB_64x64, tA_64x128, cT_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 5c. Fused Gated RMSNorm -> write out (8 rows at a time via bankC.f32_8x128).
            for (uint rb = 0u; rb < 8u; ++rb) {
                const uint r_lo = rb * 8u;
                const uint r_hi = r_lo + 8u;
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                    if (cT_o.is_valid_element(i)) {
                        auto idx = cT_o.get_multidimensional_index(i);
                        const uint r = (uint)idx[1];
                        if (r >= r_lo && r < r_hi) {
                            sh.bankC.f32_8x128[r - r_lo][(uint)idx[0]] = cT_o[i];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint r = r_lo + simd_id;
                if (r < C) {
                    const float4 ov = reinterpret_cast<threadgroup const float4*>(sh.bankC.f32_8x128[simd_id])[simd_lane];
                    const float tot_o_sq = simd_sum(dot(ov, ov));
                    const float inv_rms = rsqrt(tot_o_sq * (1.0f / 128.0f) + p.norm_eps);
                    const ulong out_off = (ulong)(c0 + r) * (ulong)val_dim + (ulong)(h_v * 128u);
                    const float4 zv = reinterpret_cast<device const float4*>(z_in + out_off)[simd_lane];
                    const float4 gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp2(-zv * M_LOG2E_F))) : (zv / (1.0f + exp2(-zv * M_LOG2E_F)));
                    const float4 res = (ov * inv_rms * nw4) * gate_z;
                    store_gdn_vec4(out + out_off, simd_lane, res);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // 5d. Update S_h[128, 128] = decay_chunk * S_h + K_h^T @ V_upd_h via TWO NAX 64x128x64 calls!
        for (uint idx = lid; idx < 2048u; idx += 256u) {
            const uint r = idx >> 5;
            const uint c4 = idx & 31u;
            const float sc = (r < C) ? sh.exp_Glast_m_G[r] : 0.0f;
            const half4 vh = reinterpret_cast<threadgroup half4*>(sh.bankA.mat_h[r])[c4];
            reinterpret_cast<threadgroup half4*>(sh.bankA.mat_h[r])[c4] = half4(float4(vh) * sc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float decay_chunk = sh.exp_G[C - 1u];
        for (uint k_half = 0u; k_half < 2u; ++k_half) {
            const uint k_base = k_half * 64u;
            for (uint r = simd_id * 2u + lane_r0; r < 64u; r += 16u) {
                if (r < C) {
                    const device float* k_ptr = qkv_conv + (ulong)(c0 + r) * (ulong)conv_dim + key_dim + h_k * 128u + k_base;
                    reinterpret_cast<threadgroup half4*>(sh.bankB[r])[lane_c16] =
                        half4(reinterpret_cast<device const float4*>(k_ptr)[lane_c16] * sh.inv_k[r]);
                } else {
                    reinterpret_cast<threadgroup half4*>(sh.bankB[r])[lane_c16] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto cT_ds = op_kt_v.template get_destination_cooperative_tensor<decltype(tB_64x64), decltype(tA_64x128), float>();
            op_kt_v.run(tB_64x64, tA_64x128, cT_ds);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_ds.get_capacity(); ++i) {
                if (cT_ds.is_valid_element(i)) {
                    auto idx = cT_ds.get_multidimensional_index(i);
                    const uint sidx = (k_base + (uint)idx[1]) * 128u + (uint)idx[0];
                    S_h[sidx] = fma(S_h[sidx], decay_chunk, cT_ds[i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#else
    const uint j0 = simd_id * 16u;
    const uint sg_r = (simd_id >> 1) * 16u;
    const uint sg_c = (simd_id & 1u) * 32u;
    const uint lane_r0 = simd_lane >> 4;
    const uint lane_c16 = simd_lane & 15u;

    for (uint c0 = 0u; c0 < p.seq_len; c0 += GDN_WY64_CHUNK) {
        const uint C = min(GDN_WY64_CHUNK, p.seq_len - c0);

        // 1. Load & L2-normalize Q, K norms + gates; stage normalized K_h[64][128] into bankA.
        for (uint r = simd_id; r < GDN_WY64_CHUNK; r += 8u) {
            if (r < C) {
                const uint t = c0 + r;
                const device float* qkv_t = qkv_conv + (ulong)t * (ulong)conv_dim;
                const float4 qv = reinterpret_cast<device const float4*>(qkv_t + h_k * 128u)[simd_lane];
                const float4 kv = reinterpret_cast<device const float4*>(qkv_t + key_dim + h_k * 128u)[simd_lane];
                const float tq = simd_sum(dot(qv, qv));
                const float tk = simd_sum(dot(kv, kv));
                const float iq = rsqrt(tq + p.eps) * p.q_scale;
                const float ik = rsqrt(tk + p.eps);
                reinterpret_cast<threadgroup half4*>(sh.bankA.mat_h[r])[simd_lane] = half4(kv * ik);
                if (simd_lane == 0u) {
                    sh.inv_q[r] = iq;
                    sh.inv_k[r] = ik;
                    sh.beta_c[r] = 1.0f / (1.0f + exp(-b_in[t * p.num_v_heads + h_v]));
                    sh.g_raw[r] = -exp_a_log * stable_softplus_f32(a_in[t * p.num_v_heads + h_v] + dt_b);
                }
            } else {
                reinterpret_cast<threadgroup half4*>(sh.bankA.mat_h[r])[simd_lane] = half4(0.0h);
                if (simd_lane == 0u) {
                    sh.inv_q[r] = 0.0f;
                    sh.inv_k[r] = 0.0f;
                    sh.beta_c[r] = 0.0f;
                    sh.g_raw[r] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Prefix-sum G_c in FP32 while all 8 SGs compute KK = K_h @ K_h^T (64x128 @ 128x64).
        if (lid == 0u) {
            float acc_g = 0.0f;
            for (uint r = 0u; r < C; ++r) {
                acc_g += sh.g_raw[r];
                sh.G_c[r] = acc_g;
                sh.exp_G[r] = exp(acc_g);
            }
            const float G_last = acc_g;
            for (uint r = 0u; r < C; ++r) {
                sh.exp_Glast_m_G[r] = exp(G_last - sh.G_c[r]);
            }
            for (uint r = C; r < GDN_WY64_CHUNK; ++r) {
                sh.G_c[r] = G_last;
                sh.exp_G[r] = 0.0f;
                sh.exp_Glast_m_G[r] = 0.0f;
            }
        }

        simdgroup_float8x8 kk[2][4];
        for (uint rb = 0u; rb < 2u; ++rb) {
            for (uint cb = 0u; cb < 4u; ++cb) {
                kk[rb][cb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        for (uint d0 = 0u; d0 < 128u; d0 += 8u) {
            simdgroup_half8x8 kr0, kr1;
            simdgroup_load(kr0, &sh.bankA.mat_h[sg_r][d0], 128u);
            simdgroup_load(kr1, &sh.bankA.mat_h[sg_r + 8u][d0], 128u);
            for (uint cb = 0u; cb < 4u; ++cb) {
                simdgroup_half8x8 kc_t;
                simdgroup_load(kc_t, &sh.bankA.mat_h[sg_c + cb * 8u][d0], 128u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(kk[0][cb], kr0, kc_t, kk[0][cb]);
                simdgroup_multiply_accumulate(kk[1][cb], kr1, kc_t, kk[1][cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rb = 0u; rb < 2u; ++rb) {
            for (uint cb = 0u; cb < 4u; ++cb) {
                simdgroup_store(kk[rb][cb], &sh.bankA.T_f32[sg_r + rb * 8u][sg_c + cb * 8u], 64u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3a. Strictly FP32 causal decay mask -> M = -A in strictly lower triangle, 1 on diagonal.
        for (uint pair = lid; pair < 4096u; pair += 256u) {
            const uint r = pair >> 6;
            const uint u = pair & 63u;
            if (r < C && u < r) {
                sh.bankA.T_f32[r][u] = -sh.beta_c[r] * exp(sh.G_c[r] - sh.G_c[u]) * sh.bankA.T_f32[r][u];
            } else {
                sh.bankA.T_f32[r][u] = (r == u) ? 1.0f : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3b-i. Invert four 16x16 diagonal blocks in parallel strictly in FP32 (SGs 0..3).
        if (simd_id < 4u) {
            const uint b0 = simd_id * 16u;
            const uint b_len = (C > b0) ? min(16u, C - b0) : 0u;
            const uint u = simd_lane;
            for (uint r = 1u; r < b_len; ++r) {
                float acc = (u < r) ? sh.bankA.T_f32[b0 + r][b0 + u] : 0.0f;
                if (u < r) {
                    for (uint m = u + 1u; m < r; ++m) {
                        acc = fma(sh.bankA.T_f32[b0 + r][b0 + m], sh.bankA.T_f32[b0 + m][b0 + u], acc);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (u < r) {
                    sh.bankA.T_f32[b0 + r][b0 + u] = acc;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3b-ii. Merge 16x16 -> 32x32 strictly in FP32: T_10 = T_11 @ M_10 @ T_00 and T_32 = T_33 @ M_32 @ T_22.
        {
            const uint pair_id = simd_id >> 2;
            const uint p_off = pair_id * 32u;
            const uint sub = simd_id & 3u;
            const uint tr = (sub >> 1) * 8u;
            const uint tc = (sub & 1u) * 8u;
            simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, &sh.bankA.T_f32[p_off + 16u + tr][p_off + 16u + k0], 64u);
                simdgroup_load(b, &sh.bankA.T_f32[p_off + 16u + k0][p_off + tc], 64u);
                simdgroup_multiply_accumulate(tmp, a, b, tmp);
            }
            simdgroup_store(tmp, &sh.bankC.f32_16x64[tr][pair_id * 16u + tc], 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint pair_id = simd_id >> 2;
            const uint p_off = pair_id * 32u;
            const uint sub = simd_id & 3u;
            const uint tr = (sub >> 1) * 8u;
            const uint tc = (sub & 1u) * 8u;
            simdgroup_float8x8 res = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, &sh.bankC.f32_16x64[tr][pair_id * 16u + k0], 64u);
                simdgroup_load(b, &sh.bankA.T_f32[p_off + k0][p_off + tc], 64u);
                simdgroup_multiply_accumulate(res, a, b, res);
            }
            simdgroup_store(res, &sh.bankA.T_f32[p_off + 16u + tr][p_off + tc], 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3b-iii. Merge 32x32 -> 64x64 strictly in FP32: T_bl = T_br @ M_bl @ T_tl.
        {
            const uint tr = (simd_id >> 1) * 8u;
            const uint tc = (simd_id & 1u) * 16u;
            simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k0 = 0u; k0 < 32u; k0 += 8u) {
                simdgroup_float8x8 a, b0, b1;
                simdgroup_load(a, &sh.bankA.T_f32[32u + tr][32u + k0], 64u);
                simdgroup_load(b0, &sh.bankA.T_f32[32u + k0][tc], 64u);
                simdgroup_load(b1, &sh.bankA.T_f32[32u + k0][tc + 8u], 64u);
                simdgroup_multiply_accumulate(acc0, a, b0, acc0);
                simdgroup_multiply_accumulate(acc1, a, b1, acc1);
            }
            simdgroup_store(acc0, &sh.bankC.f32_32x32[tr][tc], 32u);
            simdgroup_store(acc1, &sh.bankC.f32_32x32[tr][tc + 8u], 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint tr = (simd_id >> 1) * 8u;
            const uint tc = (simd_id & 1u) * 16u;
            simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k0 = 0u; k0 < 32u; k0 += 8u) {
                simdgroup_float8x8 a, b0, b1;
                simdgroup_load(a, &sh.bankC.f32_32x32[tr][k0], 32u);
                simdgroup_load(b0, &sh.bankA.T_f32[k0][tc], 64u);
                simdgroup_load(b1, &sh.bankA.T_f32[k0][tc + 8u], 64u);
                simdgroup_multiply_accumulate(acc0, a, b0, acc0);
                simdgroup_multiply_accumulate(acc1, a, b1, acc1);
            }
            simdgroup_store(acc0, &sh.bankA.T_f32[32u + tr][tc], 64u);
            simdgroup_store(acc1, &sh.bankA.T_f32[32u + tr][tc + 8u], 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4a. Compute U = (T * diag(beta)) @ V into per-SG FP32 registers u_acc[8][2] (64x16 per SG).
        for (uint pair = lid; pair < 4096u; pair += 256u) {
            const uint r = pair >> 6;
            const uint u = pair & 63u;
            sh.bankB[r][u] = (r < C && u <= r) ? half(sh.bankA.T_f32[r][u] * sh.beta_c[u]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 u_acc[8][2];
        for (uint rb = 0u; rb < 8u; ++rb) {
            u_acc[rb][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            u_acc[rb][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint u0 = 0u; u0 < 64u; u0 += 16u) {
            for (uint rr = simd_id; rr < 16u; rr += 8u) {
                const uint u = u0 + rr;
                if (u < C) {
                    const device float* v_ptr = qkv_conv + (ulong)(c0 + u) * (ulong)conv_dim + 2u * key_dim + h_v * 128u;
                    reinterpret_cast<threadgroup half4*>(sh.bankC.h_16x128[rr])[simd_lane] =
                        half4(reinterpret_cast<device const float4*>(v_ptr)[simd_lane]);
                } else {
                    reinterpret_cast<threadgroup half4*>(sh.bankC.h_16x128[rr])[simd_lane] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 16u; kk += 8u) {
                simdgroup_half8x8 v0, v1;
                simdgroup_load(v0, &sh.bankC.h_16x128[kk][j0], 128u);
                simdgroup_load(v1, &sh.bankC.h_16x128[kk][j0 + 8u], 128u);
                for (uint rb = (u0 + kk) >> 3; rb < 8u; ++rb) {
                    simdgroup_half8x8 tu;
                    simdgroup_load(tu, &sh.bankB[rb * 8u][u0 + kk], 64u);
                    simdgroup_multiply_accumulate(u_acc[rb][0], tu, v0, u_acc[rb][0]);
                    simdgroup_multiply_accumulate(u_acc[rb][1], tu, v1, u_acc[rb][1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 4b. Compute -W_h = -(T * diag(beta * exp(G))) @ K into bankA.mat_h[64][128].
        for (uint pair = lid; pair < 4096u; pair += 256u) {
            const uint r = pair >> 6;
            const uint u = pair & 63u;
            sh.bankB[r][u] = (r < C && u <= r)
                ? half(-sh.bankA.T_f32[r][u] * sh.beta_c[u] * sh.exp_G[u])
                : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            simdgroup_float8x8 w_acc[8][2];
            for (uint rb = 0u; rb < 8u; ++rb) {
                w_acc[rb][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                w_acc[rb][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            for (uint u0 = 0u; u0 < 64u; u0 += 16u) {
                for (uint rr = simd_id; rr < 16u; rr += 8u) {
                    const uint u = u0 + rr;
                    if (u < C) {
                        const device float* k_ptr = qkv_conv + (ulong)(c0 + u) * (ulong)conv_dim + key_dim + h_k * 128u;
                        const float ik = sh.inv_k[u];
                        reinterpret_cast<threadgroup half4*>(sh.bankC.h_16x128[rr])[simd_lane] =
                            half4(reinterpret_cast<device const float4*>(k_ptr)[simd_lane] * ik);
                    } else {
                        reinterpret_cast<threadgroup half4*>(sh.bankC.h_16x128[rr])[simd_lane] = half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint kk = 0u; kk < 16u; kk += 8u) {
                    simdgroup_half8x8 k0, k1;
                    simdgroup_load(k0, &sh.bankC.h_16x128[kk][j0], 128u);
                    simdgroup_load(k1, &sh.bankC.h_16x128[kk][j0 + 8u], 128u);
                    for (uint rb = (u0 + kk) >> 3; rb < 8u; ++rb) {
                        simdgroup_half8x8 tw;
                        simdgroup_load(tw, &sh.bankB[rb * 8u][u0 + kk], 64u);
                        simdgroup_multiply_accumulate(w_acc[rb][0], tw, k0, w_acc[rb][0]);
                        simdgroup_multiply_accumulate(w_acc[rb][1], tw, k1, w_acc[rb][1]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint rb = 0u; rb < 8u; ++rb) {
                simdgroup_store(w_acc[rb][0], &sh.bankC.f32_8x128[0][j0], 128u);
                simdgroup_store(w_acc[rb][1], &sh.bankC.f32_8x128[0][j0 + 8u], 128u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (uint st = 0u; st < 4u; ++st) {
                    const uint rr = lane_r0 + st * 2u;
                    sh.bankA.mat_h[rb * 8u + rr][j0 + lane_c16] = half(sh.bankC.f32_8x128[rr][j0 + lane_c16]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5a. Read S_h[128, 128] ONCE -> V_new = U + (-W_h) @ S_h (in u_acc) and QS = Q_h @ S_h (in qs_acc).
        simdgroup_float8x8 qs_acc[8][2];
        for (uint rb = 0u; rb < 8u; ++rb) {
            qs_acc[rb][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            qs_acc[rb][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint k_half = 0u; k_half < 2u; ++k_half) {
            const uint k_base = k_half * 64u;
            for (uint r = simd_id * 2u + lane_r0; r < 64u; r += 16u) {
                if (r < C) {
                    const device float* q_ptr = qkv_conv + (ulong)(c0 + r) * (ulong)conv_dim + h_k * 128u + k_base;
                    const float4 qv = reinterpret_cast<device const float4*>(q_ptr)[lane_c16];
                    reinterpret_cast<threadgroup half4*>(sh.bankB[r])[lane_c16] = half4(qv * sh.inv_q[r]);
                } else {
                    reinterpret_cast<threadgroup half4*>(sh.bankB[r])[lane_c16] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k0 = 0u; k0 < 64u; k0 += 16u) {
                for (uint rr = simd_id; rr < 16u; rr += 8u) {
                    const float4 sv = reinterpret_cast<device const float4*>(S_h + (k_base + k0 + rr) * 128u)[simd_lane];
                    reinterpret_cast<threadgroup half4*>(sh.bankC.h_16x128[rr])[simd_lane] = half4(sv);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0u; kk < 16u; kk += 8u) {
                    simdgroup_half8x8 s0, s1;
                    simdgroup_load(s0, &sh.bankC.h_16x128[kk][j0], 128u);
                    simdgroup_load(s1, &sh.bankC.h_16x128[kk][j0 + 8u], 128u);
                    for (uint rb = 0u; rb < 8u; ++rb) {
                        simdgroup_half8x8 nw, qsub;
                        simdgroup_load(nw, &sh.bankA.mat_h[rb * 8u][k_base + k0 + kk], 128u);
                        simdgroup_multiply_accumulate(u_acc[rb][0], nw, s0, u_acc[rb][0]);
                        simdgroup_multiply_accumulate(u_acc[rb][1], nw, s1, u_acc[rb][1]);
                        simdgroup_load(qsub, &sh.bankB[rb * 8u][k0 + kk], 64u);
                        simdgroup_multiply_accumulate(qs_acc[rb][0], qsub, s0, qs_acc[rb][0]);
                        simdgroup_multiply_accumulate(qs_acc[rb][1], qsub, s1, qs_acc[rb][1]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Store V_new (currently in u_acc) as half into bankA.mat_h[64][128].
        for (uint rb = 0u; rb < 8u; ++rb) {
            simdgroup_store(u_acc[rb][0], &sh.bankC.f32_8x128[0][j0], 128u);
            simdgroup_store(u_acc[rb][1], &sh.bankC.f32_8x128[0][j0 + 8u], 128u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint st = 0u; st < 4u; ++st) {
                const uint rr = lane_r0 + st * 2u;
                const uint r = rb * 8u + rr;
                sh.bankA.mat_h[r][j0 + lane_c16] = (r < C) ? half(sh.bankC.f32_8x128[rr][j0 + lane_c16]) : half(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5b-1. Compute causal decayed QK_h[64][64] = causal((Q @ K^T) * exp(G_r - G_u)) into bankB[64][64].
        {
            simdgroup_float8x8 qk_acc[2][4];
            for (uint rb = 0u; rb < 2u; ++rb) {
                for (uint cb = 0u; cb < 4u; ++cb) {
                    qk_acc[rb][cb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
            }
            const uint lr = lid >> 2;
            const uint lc = lid & 3u;
            for (uint d0 = 0u; d0 < 128u; d0 += 16u) {
                if (lr < C) {
                    const device float* qkv_t = qkv_conv + (ulong)(c0 + lr) * (ulong)conv_dim;
                    const float4 qv = reinterpret_cast<device const float4*>(qkv_t + h_k * 128u + d0)[lc];
                    const float4 kv = reinterpret_cast<device const float4*>(qkv_t + key_dim + h_k * 128u + d0)[lc];
                    reinterpret_cast<threadgroup half4*>(sh.bankC.h_qk_pair[0][lr])[lc] = half4(qv * sh.inv_q[lr]);
                    reinterpret_cast<threadgroup half4*>(sh.bankC.h_qk_pair[1][lr])[lc] = half4(kv * sh.inv_k[lr]);
                } else {
                    reinterpret_cast<threadgroup half4*>(sh.bankC.h_qk_pair[0][lr])[lc] = half4(0.0h);
                    reinterpret_cast<threadgroup half4*>(sh.bankC.h_qk_pair[1][lr])[lc] = half4(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint kk = 0u; kk < 16u; kk += 8u) {
                    simdgroup_half8x8 q0, q1;
                    simdgroup_load(q0, &sh.bankC.h_qk_pair[0][sg_r][kk], 16u);
                    simdgroup_load(q1, &sh.bankC.h_qk_pair[0][sg_r + 8u][kk], 16u);
                    for (uint cb = 0u; cb < 4u; ++cb) {
                        simdgroup_half8x8 kt;
                        simdgroup_load(kt, &sh.bankC.h_qk_pair[1][sg_c + cb * 8u][kk], 16u, ulong2(0u, 0u), true);
                        simdgroup_multiply_accumulate(qk_acc[0][cb], q0, kt, qk_acc[0][cb]);
                        simdgroup_multiply_accumulate(qk_acc[1][cb], q1, kt, qk_acc[1][cb]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint band = 0u; band < 4u; ++band) {
                if ((simd_id >> 1) == band) {
                    for (uint rb = 0u; rb < 2u; ++rb) {
                        for (uint cb = 0u; cb < 4u; ++cb) {
                            simdgroup_store(qk_acc[rb][cb], &sh.bankC.f32_16x64[rb * 8u][sg_c + cb * 8u], 64u);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lid; idx < 1024u; idx += 256u) {
                    const uint rr = idx >> 6;
                    const uint u = idx & 63u;
                    const uint r = band * 16u + rr;
                    sh.bankB[r][u] = (r < C && u <= r)
                        ? half(sh.bankC.f32_16x64[rr][u] * exp(sh.G_c[r] - sh.G_c[u]))
                        : half(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // 5b-2. Compute O_intra = QK_h @ V_new_h into u_acc[8][2] (ZERO inner barriers).
        for (uint rb = 0u; rb < 8u; ++rb) {
            u_acc[rb][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            u_acc[rb][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint u0 = 0u; u0 < 64u; u0 += 8u) {
            simdgroup_half8x8 v0, v1;
            simdgroup_load(v0, &sh.bankA.mat_h[u0][j0], 128u);
            simdgroup_load(v1, &sh.bankA.mat_h[u0][j0 + 8u], 128u);
            for (uint rb = u0 >> 3; rb < 8u; ++rb) {
                simdgroup_half8x8 qk;
                simdgroup_load(qk, &sh.bankB[rb * 8u][u0], 64u);
                simdgroup_multiply_accumulate(u_acc[rb][0], qk, v0, u_acc[rb][0]);
                simdgroup_multiply_accumulate(u_acc[rb][1], qk, v1, u_acc[rb][1]);
            }
        }

        // 5c. Combine O = exp(G) * qs_acc + u_acc + Fused Gated RMSNorm -> write out (8 rows/step).
        for (uint rb = 0u; rb < 8u; ++rb) {
            simdgroup_store(qs_acc[rb][0], &sh.bankC.f32_8x128[0][j0], 128u);
            simdgroup_store(qs_acc[rb][1], &sh.bankC.f32_8x128[0][j0 + 8u], 128u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float qv_r[4];
            #pragma clang loop unroll(full)
            for (uint st = 0u; st < 4u; ++st) {
                qv_r[st] = sh.bankC.f32_8x128[lane_r0 + st * 2u][j0 + lane_c16];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(u_acc[rb][0], &sh.bankC.f32_8x128[0][j0], 128u);
            simdgroup_store(u_acc[rb][1], &sh.bankC.f32_8x128[0][j0 + 8u], 128u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint st = 0u; st < 4u; ++st) {
                const uint rr = lane_r0 + st * 2u;
                const uint r = rb * 8u + rr;
                sh.bankC.f32_8x128[rr][j0 + lane_c16] =
                    fma(sh.exp_G[r], qv_r[st], sh.bankC.f32_8x128[rr][j0 + lane_c16]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint r = rb * 8u + simd_id;
            if (r < C) {
                const float4 ov = reinterpret_cast<threadgroup const float4*>(sh.bankC.f32_8x128[simd_id])[simd_lane];
                const float tot_o_sq = simd_sum(dot(ov, ov));
                const float inv_rms = rsqrt(tot_o_sq * (1.0f / 128.0f) + p.norm_eps);
                const ulong out_off = (ulong)(c0 + r) * (ulong)val_dim + (ulong)(h_v * 128u);
                const float4 zv = reinterpret_cast<device const float4*>(z_in + out_off)[simd_lane];
                const float4 gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp2(-zv * M_LOG2E_F))) : (zv / (1.0f + exp2(-zv * M_LOG2E_F)));
                const float4 res = (ov * inv_rms * nw4) * gate_z;
                store_gdn_vec4(out + out_off, simd_lane, res);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 5d. Update S_h[128, 128] = decay_chunk * S_h + K_h^T @ V_upd_h (SINGLE WRITE PASS OVER S_h).
        for (uint idx = lid; idx < 2048u; idx += 256u) {
            const uint r = idx >> 5;
            const uint c4 = idx & 31u;
            const float sc = (r < C) ? sh.exp_Glast_m_G[r] : 0.0f;
            const half4 vh = reinterpret_cast<threadgroup half4*>(sh.bankA.mat_h[r])[c4];
            reinterpret_cast<threadgroup half4*>(sh.bankA.mat_h[r])[c4] = half4(float4(vh) * sc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float decay_chunk = sh.exp_G[C - 1u];
        for (uint k_half = 0u; k_half < 2u; ++k_half) {
            const uint k_base = k_half * 64u;
            for (uint r = simd_id * 2u + lane_r0; r < 64u; r += 16u) {
                if (r < C) {
                    const device float* k_ptr = qkv_conv + (ulong)(c0 + r) * (ulong)conv_dim + key_dim + h_k * 128u + k_base;
                    const float4 kv = reinterpret_cast<device const float4*>(k_ptr)[lane_c16];
                    reinterpret_cast<threadgroup half4*>(sh.bankB[r])[lane_c16] = half4(kv * sh.inv_k[r]);
                } else {
                    reinterpret_cast<threadgroup half4*>(sh.bankB[r])[lane_c16] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kr = 0u; kr < 64u; kr += 8u) {
                simdgroup_float8x8 ds0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 ds1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint u0 = 0u; u0 < 64u; u0 += 8u) {
                    simdgroup_half8x8 kt, v0, v1;
                    simdgroup_load(kt, &sh.bankB[u0][kr], 64u, ulong2(0u, 0u), true);
                    simdgroup_load(v0, &sh.bankA.mat_h[u0][j0], 128u);
                    simdgroup_load(v1, &sh.bankA.mat_h[u0][j0 + 8u], 128u);
                    simdgroup_multiply_accumulate(ds0, kt, v0, ds0);
                    simdgroup_multiply_accumulate(ds1, kt, v1, ds1);
                }
                simdgroup_store(ds0, &sh.bankC.f32_8x128[0][j0], 128u);
                simdgroup_store(ds1, &sh.bankC.f32_8x128[0][j0 + 8u], 128u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (uint st = 0u; st < 4u; ++st) {
                    const uint rr = lane_r0 + st * 2u;
                    const uint idx = (k_base + kr + rr) * 128u + j0 + lane_c16;
                    S_h[idx] = fma(S_h[idx], decay_chunk, sh.bankC.f32_8x128[rr][j0 + lane_c16]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}

kernel void qwen38_gdn_prefill_wy64_hd128_f32(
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
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup GdnWy64Shared sh;
    qwen38_gdn_prefill_wy64_hd128_impl<float>(
        qkv_conv, z_in, a_in, b_in, a_log, dt_bias, norm_w, state, out, p, sh,
        tgid, lid, simd_lane, simd_id);
}

kernel void qwen38_gdn_prefill_wy64_hd128_f16out(
    device const float* qkv_conv [[buffer(0)]],
    device const float* z_in [[buffer(1)]],
    device const float* a_in [[buffer(2)]],
    device const float* b_in [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device const float* norm_w [[buffer(6)]],
    device float* state [[buffer(7)]],
    device half* out [[buffer(8)]],
    constant GdnStepParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup GdnWy64Shared sh;
    qwen38_gdn_prefill_wy64_hd128_impl<half>(
        qkv_conv, z_in, a_in, b_in, a_log, dt_bias, norm_w, state, out, p, sh,
        tgid, lid, simd_lane, simd_id);
}

// ---------------------------------------------------------------------------
// 23a-par. 3-Stage Parallel Chunkwise WY-64 Metal 4 NAX GDN Prefill (d=128)
//   Stage 1: Grid = (num_chunks, num_v_heads, 1) — parallel intra-chunk WY-64
//            (SIMD prefix sum + full-K NAX K@K^T, T_u@V, T_w@K + Q/K norm cache)
//   Stage 2: Grid = (num_v_heads, dv_splits, 1) — 100% register-resident S_h
//            inter-chunk recurrence (ZERO inter-chunk S_h DRAM traffic!)
//            computes BOTH V_new (in-place over U) AND O_inter via direct device NAX
//   Stage 3: Grid = (num_chunks, num_v_heads, 1) — parallel intra-chunk output
//            NAX Q@K^T, QK@V_new + O_inter + fused gated RMSNorm (8.25 KiB TG SRAM)
// ---------------------------------------------------------------------------
struct GdnWy64ParParams {
    uint seq_len;
    uint num_k_heads;
    uint num_v_heads;
    uint tok_offset;
    uint num_chunks;
    uint gate_mode; // 0 = silu (Qwen3.8), 1 = sigmoid (Qwen4)
    uint dv_splits;
    uint _pad0;
    float eps;
    float norm_eps;
    float q_scale;
    float _pad1;
};

struct GdnWy64ChunkMeta {
    float G_c[64];
    float exp_G[64];
    float exp_Glast_m_G[64];
    float decay_chunk;
    uint  chunk_len;
    float _pad[62];
};

struct GdnWy64ParStage1Shared {
    union {
        float T_f32[64][64];        // 16,384 B
        half  mat_h[64][128];       // 16,384 B
    } bankA;
    half bankB[64][64];             //  8,192 B
    union {
        float f32_16x64[16][64];    //  4,096 B
        float f32_32x32[32][32];    //  4,096 B
    } bankC;
    float G_c[64];                  //    256 B
    float beta_c[64];               //    256 B
    float g_raw[64];                //    256 B
    float inv_k[64];                //    256 B
    float exp_G[64];                //    256 B
    float g_half;                   //      4 B
};

kernel void qwen38_gdn_wy64_par_stage1_nax(
    device const float* qkv_conv [[buffer(0)]],
    device const float* a_in [[buffer(1)]],
    device const float* b_in [[buffer(2)]],
    device const float* a_log [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device half* u_vnew_buf [[buffer(5)]],
    device half* neg_w_buf [[buffer(6)]],
    device half* k_norm_buf [[buffer(7)]],
    device half* q_norm_buf [[buffer(8)]],
    device GdnWy64ChunkMeta* meta_buf [[buffer(9)]],
    constant GdnWy64ParParams& p [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
#if QWEN38_HAS_MPP_NAX
    const uint c = tg_id.x;
    const uint h_v = tg_id.y;
    if (c >= p.num_chunks || h_v >= p.num_v_heads) return;

    const uint c0 = p.tok_offset + c * GDN_WY64_CHUNK;
    if (c0 >= p.seq_len) return;
    const uint C = min(GDN_WY64_CHUNK, p.seq_len - c0);

    const uint key_dim = p.num_k_heads * 128u;
    const uint val_dim = p.num_v_heads * 128u;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const bool is_k_writer = (h_v == h_k * gva_ratio);

    const float exp_a_log = exp(a_log[h_v]);
    const float dt_b = dt_bias[h_v];

    const ulong v_slot = (ulong)h_v * (ulong)p.num_chunks + (ulong)c;
    const ulong k_slot = (ulong)h_k * (ulong)p.num_chunks + (ulong)c;
    device half* u_out = u_vnew_buf + v_slot * 8192ul;
    device half* nw_out = neg_w_buf + v_slot * 8192ul;
    device half* kn_out = k_norm_buf + k_slot * 8192ul;
    device half* qn_out = q_norm_buf + k_slot * 8192ul;
    device GdnWy64ChunkMeta* meta_out = meta_buf + v_slot;

    threadgroup GdnWy64ParStage1Shared sh;

    // 1. Load & L2-normalize K (+ Q only on GVA writer head) + gates; stage K_norm in bankA.
    for (uint r = simd_id; r < GDN_WY64_CHUNK; r += 8u) {
        if (r < C) {
            const uint t = c0 + r;
            const device float* qkv_t = qkv_conv + (ulong)t * (ulong)conv_dim;
            const float4 kv = reinterpret_cast<device const float4*>(qkv_t + key_dim + h_k * 128u)[simd_lane];
            const float tk = simd_sum(dot(kv, kv));
            const float ik = rsqrt(tk + p.eps);
            const half4 kh = half4(kv * ik);
            reinterpret_cast<threadgroup half4*>(sh.bankA.mat_h[r])[simd_lane] = kh;
            if (is_k_writer) {
                const float4 qv = reinterpret_cast<device const float4*>(qkv_t + h_k * 128u)[simd_lane];
                const float tq = simd_sum(dot(qv, qv));
                const float iq = rsqrt(tq + p.eps) * p.q_scale;
                reinterpret_cast<device half4*>(kn_out + r * 128u)[simd_lane] = kh;
                reinterpret_cast<device half4*>(qn_out + r * 128u)[simd_lane] = half4(qv * iq);
            }
            if (simd_lane == 0u) {
                sh.inv_k[r] = ik;
                sh.beta_c[r] = 1.0f / (1.0f + exp2(-b_in[(ulong)t * (ulong)p.num_v_heads + h_v] * M_LOG2E_F));
                sh.g_raw[r] = -exp_a_log * stable_softplus_f32(a_in[(ulong)t * (ulong)p.num_v_heads + h_v] + dt_b);
            }
        } else {
            reinterpret_cast<threadgroup half4*>(sh.bankA.mat_h[r])[simd_lane] = half4(0.0h);
            if (is_k_writer) {
                reinterpret_cast<device half4*>(kn_out + r * 128u)[simd_lane] = half4(0.0h);
                reinterpret_cast<device half4*>(qn_out + r * 128u)[simd_lane] = half4(0.0h);
            }
            if (simd_lane == 0u) {
                sh.inv_k[r] = 0.0f;
                sh.beta_c[r] = 0.0f;
                sh.g_raw[r] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Parallel SIMD prefix sum for G_c[0..63] overlapped with NAX KK = K_norm @ K_norm^T (64x64x128) in TG SRAM!
    if (simd_id == 0u) {
        const float g = (simd_lane < C) ? sh.g_raw[simd_lane] : 0.0f;
        const float p0 = simd_prefix_inclusive_sum(g);
        sh.G_c[simd_lane] = p0;
        if (simd_lane == 31u) sh.g_half = p0;
    } else if (simd_id == 1u) {
        const uint r = 32u + simd_lane;
        const float g = (r < C) ? sh.g_raw[r] : 0.0f;
        sh.g_raw[r] = simd_prefix_inclusive_sum(g);
    }

    constexpr auto desc_64x64x128_nt = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_64x64x128_nt, execution_simdgroups<8>> op_kk;

    auto tA_64x128 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.bankA.mat_h[0][0], dextents<int32_t, 2>(128, 64));
    auto tT_64x64 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.bankA.T_f32[0][0], dextents<int32_t, 2>(64, 64));
    auto tB_64x64 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.bankB[0][0], dextents<int32_t, 2>(64, 64));

    {
        auto cT_kk = op_kk.template get_destination_cooperative_tensor<decltype(tA_64x128), decltype(tA_64x128), float>();
        op_kk.run(tA_64x128, tA_64x128, cT_kk);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float g_half = sh.g_half;
        const float G_last = (C > 32u) ? (sh.g_raw[C - 1u] + g_half) : sh.G_c[C - 1u];
        if (lid < 64u) {
            const float gc = (lid < C) ? ((lid >= 32u) ? (sh.g_raw[lid] + g_half) : sh.G_c[lid]) : G_last;
            const float eg = (lid < C) ? exp2(gc * M_LOG2E_F) : 0.0f;
            const float eglm = (lid < C) ? exp2((G_last - gc) * M_LOG2E_F) : 0.0f;
            sh.G_c[lid] = gc;
            sh.exp_G[lid] = eg;
            meta_out->G_c[lid] = gc;
            meta_out->exp_G[lid] = eg;
            meta_out->exp_Glast_m_G[lid] = eglm;
            if (lid == 0u) {
                meta_out->decay_chunk = exp2(G_last * M_LOG2E_F);
                meta_out->chunk_len = C;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_kk.get_capacity(); ++i) {
            if (cT_kk.is_valid_element(i)) {
                auto idx = cT_kk.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                const uint u = (uint)idx[0];
                if (r < C && u < r) {
                    cT_kk[i] = -sh.beta_c[r] * exp2((sh.G_c[r] - sh.G_c[u]) * M_LOG2E_F) * cT_kk[i];
                } else {
                    cT_kk[i] = (r == u) ? 1.0f : 0.0f;
                }
            }
        }
        cT_kk.store(tT_64x64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Strictly FP32 unit lower-triangular inverse T = (I + A)^{-1} (4x16 register simd_shuffle -> 2x32 -> 64x64).
    if (simd_id < 4u) {
        const uint b0 = simd_id * 16u;
        const uint b_len = (C > b0) ? min(16u, C - b0) : 0u;
        const uint u = simd_lane;
        float t_col[16];
        t_col[0] = (u == 0u) ? 1.0f : 0.0f;
        for (uint r = 1u; r < b_len; ++r) {
            const float m_ru = (u < r) ? sh.bankA.T_f32[b0 + r][b0 + u] : 0.0f;
            float acc = m_ru;
            for (uint m = 1u; m < r; ++m) {
                const float m_rm = simd_shuffle(m_ru, m);
                if (u < m) acc = fma(m_rm, t_col[m], acc);
            }
            t_col[r] = (u < r) ? acc : ((u == r) ? 1.0f : 0.0f);
            if (u < r) sh.bankA.T_f32[b0 + r][b0 + u] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const uint pair_id = simd_id >> 2;
        const uint p_off = pair_id * 32u;
        const uint sub = simd_id & 3u;
        const uint tr = (sub >> 1) * 8u;
        const uint tc = (sub & 1u) * 8u;
        simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
            simdgroup_float8x8 a, b;
            simdgroup_load(a, &sh.bankA.T_f32[p_off + 16u + tr][p_off + 16u + k0], 64u);
            simdgroup_load(b, &sh.bankA.T_f32[p_off + 16u + k0][p_off + tc], 64u);
            simdgroup_multiply_accumulate(tmp, a, b, tmp);
        }
        simdgroup_store(tmp, &sh.bankC.f32_16x64[tr][pair_id * 16u + tc], 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint pair_id = simd_id >> 2;
        const uint p_off = pair_id * 32u;
        const uint sub = simd_id & 3u;
        const uint tr = (sub >> 1) * 8u;
        const uint tc = (sub & 1u) * 8u;
        simdgroup_float8x8 res = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
            simdgroup_float8x8 a, b;
            simdgroup_load(a, &sh.bankC.f32_16x64[tr][pair_id * 16u + k0], 64u);
            simdgroup_load(b, &sh.bankA.T_f32[p_off + k0][p_off + tc], 64u);
            simdgroup_multiply_accumulate(res, a, b, res);
        }
        simdgroup_store(res, &sh.bankA.T_f32[p_off + 16u + tr][p_off + tc], 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint tr = (simd_id >> 1) * 8u;
        const uint tc = (simd_id & 1u) * 16u;
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < 32u; k0 += 8u) {
            simdgroup_float8x8 a, b0, b1;
            simdgroup_load(a, &sh.bankA.T_f32[32u + tr][32u + k0], 64u);
            simdgroup_load(b0, &sh.bankA.T_f32[32u + k0][tc], 64u);
            simdgroup_load(b1, &sh.bankA.T_f32[32u + k0][tc + 8u], 64u);
            simdgroup_multiply_accumulate(acc0, a, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a, b1, acc1);
        }
        simdgroup_store(acc0, &sh.bankC.f32_32x32[tr][tc], 32u);
        simdgroup_store(acc1, &sh.bankC.f32_32x32[tr][tc + 8u], 32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint tr = (simd_id >> 1) * 8u;
        const uint tc = (simd_id & 1u) * 16u;
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < 32u; k0 += 8u) {
            simdgroup_float8x8 a, b0, b1;
            simdgroup_load(a, &sh.bankC.f32_32x32[tr][k0], 32u);
            simdgroup_load(b0, &sh.bankA.T_f32[k0][tc], 64u);
            simdgroup_load(b1, &sh.bankA.T_f32[k0][tc + 8u], 64u);
            simdgroup_multiply_accumulate(acc0, a, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a, b1, acc1);
        }
        simdgroup_store(acc0, &sh.bankA.T_f32[32u + tr][tc], 64u);
        simdgroup_store(acc1, &sh.bankA.T_f32[32u + tr][tc + 8u], 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4a. ONE full-K NAX call (64x128x64): U = (T * diag(beta)) @ V -> u_vnew_buf[v_slot]
    for (uint pair = lid; pair < 4096u; pair += 256u) {
        const uint r = pair >> 6;
        const uint u = pair & 63u;
        sh.bankB[r][u] = (r < C && u <= r) ? half(sh.bankA.T_f32[r][u] * sh.beta_c[u]) : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = simd_id; r < GDN_WY64_CHUNK; r += 8u) {
        if (r < C) {
            const device float* v_ptr = qkv_conv + (ulong)(c0 + r) * (ulong)conv_dim + 2u * key_dim + h_v * 128u;
            reinterpret_cast<threadgroup half4*>(sh.bankA.mat_h[r])[simd_lane] =
                half4(reinterpret_cast<device const float4*>(v_ptr)[simd_lane]);
        } else {
            reinterpret_cast<threadgroup half4*>(sh.bankA.mat_h[r])[simd_lane] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_64x128x64 = mpp::tensor_ops::matmul2d_descriptor(
        64, 128, 64, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_64x128x64, execution_simdgroups<8>> op_64x128x64;

    {
        auto cT_u = op_64x128x64.template get_destination_cooperative_tensor<decltype(tB_64x64), decltype(tA_64x128), float>();
        op_64x128x64.run(tB_64x64, tA_64x128, cT_u);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_u.get_capacity(); ++i) {
            if (cT_u.is_valid_element(i)) {
                auto idx = cT_u.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                u_out[r * 128u + (uint)idx[0]] = (r < C) ? half(cT_u[i]) : half(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4b. ONE full-K NAX call (64x128x64): -W = -(T * diag(beta * exp(G))) @ K_norm -> neg_w_buf[v_slot]
    for (uint pair = lid; pair < 4096u; pair += 256u) {
        const uint r = pair >> 6;
        const uint u = pair & 63u;
        sh.bankB[r][u] = (r < C && u <= r) ? half(-float(sh.bankB[r][u]) * sh.exp_G[u]) : half(0.0h);
    }
    for (uint r = simd_id; r < GDN_WY64_CHUNK; r += 8u) {
        if (r < C) {
            if (is_k_writer) {
                reinterpret_cast<threadgroup half4*>(sh.bankA.mat_h[r])[simd_lane] =
                    reinterpret_cast<device const half4*>(kn_out + r * 128u)[simd_lane];
            } else {
                const device float* k_ptr = qkv_conv + (ulong)(c0 + r) * (ulong)conv_dim + key_dim + h_k * 128u;
                const float ik = sh.inv_k[r];
                reinterpret_cast<threadgroup half4*>(sh.bankA.mat_h[r])[simd_lane] =
                    half4(reinterpret_cast<device const float4*>(k_ptr)[simd_lane] * ik);
            }
        } else {
            reinterpret_cast<threadgroup half4*>(sh.bankA.mat_h[r])[simd_lane] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        auto cT_w = op_64x128x64.template get_destination_cooperative_tensor<decltype(tB_64x64), decltype(tA_64x128), float>();
        op_64x128x64.run(tB_64x64, tA_64x128, cT_w);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_w.get_capacity(); ++i) {
            if (cT_w.is_valid_element(i)) {
                auto idx = cT_w.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                nw_out[r * 128u + (uint)idx[0]] = (r < C) ? half(cT_w[i]) : half(0.0h);
            }
        }
    }
#endif
}

template <uint DV_TILE, uint NUM_SG>
struct GdnWy64ParStage2Shared {
    half  S_tile[128][DV_TILE]; //  8 KiB (DV=32) or 16 KiB (DV=64)
    half  V_upd[64][DV_TILE];   //  4 KiB (DV=32) or  8 KiB (DV=64)
    float exp_G[64];            //    256 B
    float exp_Glast_m_G[64];    //    256 B
};

template <uint DV_TILE, uint NUM_SG>
static inline void qwen38_gdn_wy64_par_stage2_impl(
    device float* state,
    device half* u_vnew_buf,
    device const half* neg_w_buf,
    device half* o_inter_buf,
    device const half* k_norm_buf,
    device const half* q_norm_buf,
    device const GdnWy64ChunkMeta* meta_buf,
    constant GdnWy64ParParams& p,
    threadgroup GdnWy64ParStage2Shared<DV_TILE, NUM_SG>& sh,
    uint2 tg_id,
    uint lid)
{
#if QWEN38_HAS_MPP_NAX
    const uint h_v = tg_id.x;
    const uint dv_split = tg_id.y;
    const uint dv_base = dv_split * DV_TILE;
    if (h_v >= p.num_v_heads || dv_base >= 128u || p.num_chunks == 0u) return;

    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    device float* S_h = state + (ulong)h_v * 16384ul;

    constexpr auto desc_mat = mpp::tensor_ops::matmul2d_descriptor(
        64, DV_TILE, 128, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_mat, execution_simdgroups<NUM_SG>> op_mat;

    constexpr auto desc_ktv = mpp::tensor_ops::matmul2d_descriptor(
        128, DV_TILE, 64, true, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_ktv, execution_simdgroups<NUM_SG>> op_ktv;

    auto tS = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.S_tile[0][0], dextents<int32_t, 2>(DV_TILE, 128));
    auto tVupd = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.V_upd[0][0], dextents<int32_t, 2>(DV_TILE, 64));
    auto tK0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(k_norm_buf), dextents<int32_t, 2>(128, 64));
    auto tState = tensor<device float, dextents<int32_t, 2>, tensor_inline>(S_h, dextents<int32_t, 2>(128, 128));
    auto sState = tState.template slice<DV_TILE, 128>((int)dv_base, 0);

    // Load initial S_h[128, DV_TILE] ONCE into FP32 cooperative tensor registers (100% resident across all chunks!)
    auto cT_s = op_ktv.template get_destination_cooperative_tensor<decltype(tK0), decltype(tVupd), float>();
    cT_s.load(sState);

    const ulong v_slot_base = (ulong)h_v * (ulong)p.num_chunks;
    const ulong k_slot_base = (ulong)h_k * (ulong)p.num_chunks;

    for (uint c = 0u; c < p.num_chunks; ++c) {
        const ulong v_slot = v_slot_base + (ulong)c;
        const ulong k_slot = k_slot_base + (ulong)c;
        device half* u_ptr = u_vnew_buf + v_slot * 8192ul;
        device const half* nw_ptr = neg_w_buf + v_slot * 8192ul;
        device half* oi_ptr = o_inter_buf + v_slot * 8192ul;
        device const half* kn_ptr = k_norm_buf + k_slot * 8192ul;
        device const half* qn_ptr = q_norm_buf + k_slot * 8192ul;
        device const GdnWy64ChunkMeta* meta = meta_buf + v_slot;
        const float decay_chunk = meta->decay_chunk;
        const uint C = meta->chunk_len;

        // (A) Stage FP32 resident state cT_s -> half sh.S_tile[128][DV_TILE] + chunk decay vectors.
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_s.get_capacity(); ++i) {
            if (cT_s.is_valid_element(i)) {
                auto idx = cT_s.get_multidimensional_index(i);
                sh.S_tile[(uint)idx[1]][(uint)idx[0]] = half(cT_s[i]);
            }
        }
        if (lid < 64u) {
            sh.exp_G[lid] = meta->exp_G[lid];
            sh.exp_Glast_m_G[lid] = meta->exp_Glast_m_G[lid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (B) V_new = U + (-W) @ S_tile -> overwrite U in-place AND stage V_upd = V_new * exp(G_last - G).
        {
            auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device half*>(nw_ptr), dextents<int32_t, 2>(128, 64));
            auto cT_ws = op_mat.template get_destination_cooperative_tensor<decltype(tW), decltype(tS), float>();
            op_mat.run(tW, tS, cT_ws);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_ws.get_capacity(); ++i) {
                if (cT_ws.is_valid_element(i)) {
                    auto idx = cT_ws.get_multidimensional_index(i);
                    const uint r = (uint)idx[1];
                    const uint col = (uint)idx[0];
                    const uint gcol = dv_base + col;
                    if (r < C) {
                        const float vnew = float(u_ptr[r * 128u + gcol]) + cT_ws[i];
                        u_ptr[r * 128u + gcol] = half(vnew);
                        sh.V_upd[r][col] = half(vnew * sh.exp_Glast_m_G[r]);
                    } else {
                        u_ptr[r * 128u + gcol] = half(0.0h);
                        sh.V_upd[r][col] = half(0.0h);
                    }
                }
            }
        }

        // (C) O_inter = exp(G) * (Q_norm @ S_tile) -> o_inter_buf (reuses hot sh.S_tile, ZERO barrier!).
        {
            auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device half*>(qn_ptr), dextents<int32_t, 2>(128, 64));
            auto cT_o = op_mat.template get_destination_cooperative_tensor<decltype(tQ), decltype(tS), float>();
            op_mat.run(tQ, tS, cT_o);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    const uint r = (uint)idx[1];
                    const uint gcol = dv_base + (uint)idx[0];
                    oi_ptr[r * 128u + gcol] = (r < C) ? half(cT_o[i] * sh.exp_G[r]) : half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // (D) Resident state update: cT_s = decay_chunk * cT_s + K_norm^T @ V_upd (ONE NAX call!).
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_s.get_capacity(); ++i) {
            if (cT_s.is_valid_element(i)) {
                cT_s[i] *= decay_chunk;
            }
        }
        {
            auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device half*>(kn_ptr), dextents<int32_t, 2>(128, 64));
            op_ktv.run(tK, tVupd, cT_s);
        }
    }

    // Write final FP32 S_h[128, DV_TILE] ONCE back to global state!
    cT_s.store(sState);
#endif
}

kernel void qwen38_gdn_wy64_par_stage2_dv32_nax(
    device float* state [[buffer(0)]],
    device half* u_vnew_buf [[buffer(1)]],
    device const half* neg_w_buf [[buffer(2)]],
    device half* o_inter_buf [[buffer(3)]],
    device const half* k_norm_buf [[buffer(4)]],
    device const half* q_norm_buf [[buffer(5)]],
    device const GdnWy64ChunkMeta* meta_buf [[buffer(6)]],
    constant GdnWy64ParParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    threadgroup GdnWy64ParStage2Shared<32u, 4u> sh;
    qwen38_gdn_wy64_par_stage2_impl<32u, 4u>(
        state, u_vnew_buf, neg_w_buf, o_inter_buf, k_norm_buf, q_norm_buf, meta_buf, p, sh, tg_id, lid);
}

kernel void qwen38_gdn_wy64_par_stage2_dv16_nax(
    device float* state [[buffer(0)]],
    device half* u_vnew_buf [[buffer(1)]],
    device const half* neg_w_buf [[buffer(2)]],
    device half* o_inter_buf [[buffer(3)]],
    device const half* k_norm_buf [[buffer(4)]],
    device const half* q_norm_buf [[buffer(5)]],
    device const GdnWy64ChunkMeta* meta_buf [[buffer(6)]],
    constant GdnWy64ParParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    threadgroup GdnWy64ParStage2Shared<16u, 4u> sh;
    qwen38_gdn_wy64_par_stage2_impl<16u, 4u>(
        state, u_vnew_buf, neg_w_buf, o_inter_buf, k_norm_buf, q_norm_buf, meta_buf, p, sh, tg_id, lid);
}

kernel void qwen38_gdn_wy64_par_stage2_dv64_nax(
    device float* state [[buffer(0)]],
    device half* u_vnew_buf [[buffer(1)]],
    device const half* neg_w_buf [[buffer(2)]],
    device half* o_inter_buf [[buffer(3)]],
    device const half* k_norm_buf [[buffer(4)]],
    device const half* q_norm_buf [[buffer(5)]],
    device const GdnWy64ChunkMeta* meta_buf [[buffer(6)]],
    constant GdnWy64ParParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    threadgroup GdnWy64ParStage2Shared<64u, 8u> sh;
    qwen38_gdn_wy64_par_stage2_impl<64u, 8u>(
        state, u_vnew_buf, neg_w_buf, o_inter_buf, k_norm_buf, q_norm_buf, meta_buf, p, sh, tg_id, lid);
}

struct GdnWy64ParStage3Shared {
    union {
        half  qk_h[64][64];     //  8,192 B
        float o_f32[16][128];   //  8,192 B
    } u;
    float G_c[64];              //    256 B
};

template <typename OutT>
static inline void qwen38_gdn_wy64_par_stage3_impl(
    device const half* q_norm_buf,
    device const half* k_norm_buf,
    device const half* v_new_buf,
    device const half* o_inter_buf,
    device const GdnWy64ChunkMeta* meta_buf,
    device const float* z_in,
    device const float* norm_w,
    device OutT* out,
    constant GdnWy64ParParams& p,
    threadgroup GdnWy64ParStage3Shared& sh,
    uint2 tg_id,
    uint lid,
    uint simd_lane,
    uint simd_id)
{
#if QWEN38_HAS_MPP_NAX
    const uint c = tg_id.x;
    const uint h_v = tg_id.y;
    if (c >= p.num_chunks || h_v >= p.num_v_heads) return;

    const uint c0 = p.tok_offset + c * GDN_WY64_CHUNK;
    if (c0 >= p.seq_len) return;

    const uint val_dim = p.num_v_heads * 128u;
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;

    const ulong v_slot = (ulong)h_v * (ulong)p.num_chunks + (ulong)c;
    const ulong k_slot = (ulong)h_k * (ulong)p.num_chunks + (ulong)c;
    device const half* qn_ptr = q_norm_buf + k_slot * 8192ul;
    device const half* kn_ptr = k_norm_buf + k_slot * 8192ul;
    device const half* vn_ptr = v_new_buf + v_slot * 8192ul;
    device const half* oi_ptr = o_inter_buf + v_slot * 8192ul;
    device const GdnWy64ChunkMeta* meta = meta_buf + v_slot;
    const uint C = meta->chunk_len;
    const float4 nw4 = reinterpret_cast<device const float4*>(norm_w)[simd_lane];

    if (lid < 64u) {
        sh.G_c[lid] = meta->G_c[lid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. ONE full-K NAX call (64x64x128): causal decayed QK = tril(Q_norm @ K_norm^T * exp(G_r - G_u))
    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<8>> op_qk;

    auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(qn_ptr), dextents<int32_t, 2>(128, 64));
    auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(kn_ptr), dextents<int32_t, 2>(128, 64));
    {
        auto cT_qk = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        op_qk.run(tQ, tK, cT_qk);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_qk.get_capacity(); ++i) {
            if (cT_qk.is_valid_element(i)) {
                auto idx = cT_qk.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                const uint u = (uint)idx[0];
                sh.u.qk_h[r][u] = (r < C && u <= r) ? half(cT_qk[i] * exp2((sh.G_c[r] - sh.G_c[u]) * M_LOG2E_F)) : half(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. ONE full-K NAX call (64x128x64): O_intra = QK_h @ V_new
    constexpr auto desc_o = mpp::tensor_ops::matmul2d_descriptor(
        64, 128, 64, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_o, execution_simdgroups<8>> op_o;

    auto tQK = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.u.qk_h[0][0], dextents<int32_t, 2>(64, 64));
    auto tVnew = tensor<device half, dextents<int32_t, 2>, tensor_inline>(const_cast<device half*>(vn_ptr), dextents<int32_t, 2>(128, 64));
    auto cT_o = op_o.template get_destination_cooperative_tensor<decltype(tQK), decltype(tVnew), float>();
    op_o.run(tQK, tVnew, cT_o);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Add O_inter + Fused Gated RMSNorm -> write out (16 rows per iter = 2 rows/SG, only 4 iters!)
    for (uint rb = 0u; rb < 4u; ++rb) {
        const uint r_lo = rb * 16u;
        const uint r_hi = r_lo + 16u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                if (r >= r_lo && r < r_hi) {
                    sh.u.o_f32[r - r_lo][(uint)idx[0]] = cT_o[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint lr = simd_id + sub * 8u;
            const uint r = r_lo + lr;
            if (r < C) {
                const float4 ov_intra = reinterpret_cast<threadgroup const float4*>(sh.u.o_f32[lr])[simd_lane];
                const float4 ov_inter = float4(reinterpret_cast<device const half4*>(oi_ptr + r * 128u)[simd_lane]);
                const float4 ov = ov_intra + ov_inter;
                const float tot_o_sq = simd_sum(dot(ov, ov));
                const float inv_rms = rsqrt(tot_o_sq * (1.0f / 128.0f) + p.norm_eps);
                const ulong out_off = (ulong)(c0 + r) * (ulong)val_dim + (ulong)(h_v * 128u);
                const float4 zv = reinterpret_cast<device const float4*>(z_in + out_off)[simd_lane];
                const float4 gate_z = (p.gate_mode != 0u) ? (1.0f / (1.0f + exp2(-zv * M_LOG2E_F))) : (zv / (1.0f + exp2(-zv * M_LOG2E_F)));
                const float4 res = (ov * inv_rms * nw4) * gate_z;
                store_gdn_vec4(out + out_off, simd_lane, res);
            }
        }
        if (rb < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}

kernel void qwen38_gdn_wy64_par_stage3_nax_f32(
    device const half* q_norm_buf [[buffer(0)]],
    device const half* k_norm_buf [[buffer(1)]],
    device const half* v_new_buf [[buffer(2)]],
    device const half* o_inter_buf [[buffer(3)]],
    device const GdnWy64ChunkMeta* meta_buf [[buffer(4)]],
    device const float* z_in [[buffer(5)]],
    device const float* norm_w [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant GdnWy64ParParams& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup GdnWy64ParStage3Shared sh;
    qwen38_gdn_wy64_par_stage3_impl<float>(
        q_norm_buf, k_norm_buf, v_new_buf, o_inter_buf, meta_buf, z_in, norm_w, out, p, sh,
        tg_id, lid, simd_lane, simd_id);
}

kernel void qwen38_gdn_wy64_par_stage3_nax_f16out(
    device const half* q_norm_buf [[buffer(0)]],
    device const half* k_norm_buf [[buffer(1)]],
    device const half* v_new_buf [[buffer(2)]],
    device const half* o_inter_buf [[buffer(3)]],
    device const GdnWy64ChunkMeta* meta_buf [[buffer(4)]],
    device const float* z_in [[buffer(5)]],
    device const float* norm_w [[buffer(6)]],
    device half* out [[buffer(7)]],
    constant GdnWy64ParParams& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup GdnWy64ParStage3Shared sh;
    qwen38_gdn_wy64_par_stage3_impl<half>(
        q_norm_buf, k_norm_buf, v_new_buf, o_inter_buf, meta_buf, z_in, norm_w, out, p, sh,
        tg_id, lid, simd_lane, simd_id);
}

// ---------------------------------------------------------------------------
// 23b. 3-Pass 11+11+10-bit Order-Preserving IEEE-754 Radix Top-K
//      O(N) independent of top_k (1..64), 8 KiB TG histogram, 256 threads,
//      exact deterministic smallest-block-index tie-break matching CPU oracle!
// ---------------------------------------------------------------------------
static inline uint float_to_ordered_u32(float f) {
    if (isnan(f)) return 0u;
    uint u = as_type<uint>(f);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

kernel void qwen38_block_sparse_radix_topk(
    device const float* block_scores [[buffer(0)]],
    device uint* selected_blocks [[buffer(1)]],
    device uint* num_selected [[buffer(2)]],
    constant BlockSparseSelectParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint head = tg_id.x;
    const uint slot_y = tg_id.y;
    const uint tile_size = max(1u, p.tile_size);
    const uint q_start = slot_y * tile_size;
    if (head >= p.n_heads || q_start >= p.q_len || p.block_size == 0u) return;

    const uint slot_idx = slot_y * p.n_heads + head;
    device uint* dst_sel = selected_blocks + (ulong)slot_idx * (ulong)p.max_selected;
    device uint* dst_cnt = num_selected + slot_idx;

    const uint tile_q_len = min(tile_size, p.q_len - q_start);
    const uint first_pos = p.q_pos_offset + q_start;
    const uint last_pos = p.q_pos_offset + q_start + tile_q_len - 1u;
    const uint first_blk = first_pos / p.block_size;
    const uint last_blk = last_pos / p.block_size;
    const uint local_start = (first_blk > p.local_blocks) ? (first_blk - p.local_blocks) : 0u;
    const uint num_cand = (local_start > 1u) ? (local_start - 1u) : 0u;
    const uint top_k = min(p.top_k, MAX_SEL_TOPK);

    // Fast path: all blocks fit within budget -> 100% Vanilla full attention!
    if (num_cand <= top_k) {
        const uint total = min(last_blk + 1u, p.max_selected);
        for (uint b = lid; b < total; b += 256u) {
            dst_sel[b] = b;
        }
        if (lid == 0u) {
            *dst_cnt = total;
        }
        return;
    }

    if (top_k == 0u) {
        if (lid == 0u) {
            uint out_n = 0u;
            if (out_n < p.max_selected) dst_sel[out_n++] = 0u;
            for (uint lb = local_start; lb <= last_blk && out_n < p.max_selected; ++lb) {
                if (lb == 0u) continue;
                dst_sel[out_n++] = lb;
            }
            *dst_cnt = out_n;
        }
        return;
    }

    threadgroup atomic_uint hist[2048];
    threadgroup uint sg_sums[8];
    threadgroup uint sh_state[2]; // [0]=prefix, [1]=rem_k
    threadgroup atomic_uint gt_cnt;
    threadgroup atomic_uint eq_cnt;
    threadgroup uint sel_gt[MAX_SEL_TOPK];
    threadgroup uint sel_eq[MAX_SEL_TOPK];

    device const float* scores = block_scores + (ulong)slot_idx * (ulong)p.max_blocks;
    uint prefix = 0u;
    uint rem_k = top_k;
    if (lid == 0u) {
        sh_state[0] = 0u;
        sh_state[1] = top_k;
    }

    // Pass 0: Top 11 bits (bits 31..21, 2048 buckets)
    for (uint i = lid; i < 2048u; i += 256u) {
        atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = 1u + lid; b < local_start; b += 256u) {
        const uint key = float_to_ordered_u32(scores[b]);
        atomic_fetch_add_explicit(&hist[key >> 21u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint local_sum = 0u;
        const uint base_desc = lid * 8u;
        for (uint j = 0u; j < 8u; ++j) {
            local_sum += atomic_load_explicit(&hist[2047u - (base_desc + j)], memory_order_relaxed);
        }
        const uint sg_incl = simd_prefix_inclusive_sum(local_sum);
        if (simd_lane == 31u) sg_sums[simd_id] = sg_incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_off = 0u;
        for (uint s = 0u; s < simd_id; ++s) sg_off += sg_sums[s];
        const uint tg_incl = sg_off + sg_incl;
        const uint tg_excl = tg_incl - local_sum;
        if (tg_excl < rem_k && tg_incl >= rem_k) {
            uint acc = tg_excl;
            for (uint j = 0u; j < 8u; ++j) {
                const uint bin = 2047u - (base_desc + j);
                const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (acc + c >= rem_k) {
                    sh_state[0] = bin << 21u;
                    sh_state[1] = rem_k - acc;
                    break;
                }
                acc += c;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = sh_state[0];
    rem_k = sh_state[1];

    // Pass 1: Middle 11 bits (bits 20..10, 2048 buckets)
    for (uint i = lid; i < 2048u; i += 256u) {
        atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = 1u + lid; b < local_start; b += 256u) {
        const uint key = float_to_ordered_u32(scores[b]);
        if ((key & 0xFFE00000u) == prefix) {
            atomic_fetch_add_explicit(&hist[(key >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint local_sum = 0u;
        const uint base_desc = lid * 8u;
        for (uint j = 0u; j < 8u; ++j) {
            local_sum += atomic_load_explicit(&hist[2047u - (base_desc + j)], memory_order_relaxed);
        }
        const uint sg_incl = simd_prefix_inclusive_sum(local_sum);
        if (simd_lane == 31u) sg_sums[simd_id] = sg_incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_off = 0u;
        for (uint s = 0u; s < simd_id; ++s) sg_off += sg_sums[s];
        const uint tg_incl = sg_off + sg_incl;
        const uint tg_excl = tg_incl - local_sum;
        if (tg_excl < rem_k && tg_incl >= rem_k) {
            uint acc = tg_excl;
            for (uint j = 0u; j < 8u; ++j) {
                const uint bin = 2047u - (base_desc + j);
                const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (acc + c >= rem_k) {
                    sh_state[0] = prefix | (bin << 10u);
                    sh_state[1] = rem_k - acc;
                    break;
                }
                acc += c;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = sh_state[0];
    rem_k = sh_state[1];

    // Pass 2: Bottom 10 bits (bits 9..0, 1024 buckets)
    for (uint i = lid; i < 1024u; i += 256u) {
        atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    }
    if (lid == 0u) {
        atomic_store_explicit(&gt_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&eq_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = 1u + lid; b < local_start; b += 256u) {
        const uint key = float_to_ordered_u32(scores[b]);
        if ((key & 0xFFFFFC00u) == prefix) {
            atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        uint local_sum = 0u;
        const uint base_desc = lid * 4u;
        for (uint j = 0u; j < 4u; ++j) {
            local_sum += atomic_load_explicit(&hist[1023u - (base_desc + j)], memory_order_relaxed);
        }
        const uint sg_incl = simd_prefix_inclusive_sum(local_sum);
        if (simd_lane == 31u) sg_sums[simd_id] = sg_incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_off = 0u;
        for (uint s = 0u; s < simd_id; ++s) sg_off += sg_sums[s];
        const uint tg_incl = sg_off + sg_incl;
        const uint tg_excl = tg_incl - local_sum;
        if (tg_excl < rem_k && tg_incl >= rem_k) {
            uint acc = tg_excl;
            for (uint j = 0u; j < 4u; ++j) {
                const uint bin = 1023u - (base_desc + j);
                const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (acc + c >= rem_k) {
                    sh_state[0] = prefix | bin;
                    sh_state[1] = rem_k - acc;
                    break;
                }
                acc += c;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint threshold_key = sh_state[0];
    const uint need_eq = sh_state[1];

    // Pass 3: Barrier-free coalesced materialization of > threshold and == threshold candidates.
    for (uint b = 1u + lid; b < local_start; b += 256u) {
        const uint key = float_to_ordered_u32(scores[b]);
        if (key > threshold_key) {
            const uint slot = atomic_fetch_add_explicit(&gt_cnt, 1u, memory_order_relaxed);
            if (slot < MAX_SEL_TOPK) sel_gt[slot] = b;
        } else if (key == threshold_key) {
            const uint slot = atomic_fetch_add_explicit(&eq_cnt, 1u, memory_order_relaxed);
            if (slot < MAX_SEL_TOPK) sel_eq[slot] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_gt = min(atomic_load_explicit(&gt_cnt, memory_order_relaxed), top_k);
    const uint total_eq = atomic_load_explicit(&eq_cnt, memory_order_relaxed);

    // Exact deterministic tie-overflow fallback if > 64 blocks tied at threshold_key:
    // collect the smallest `need_eq` block indices in strict ascending order!
    if (total_eq > MAX_SEL_TOPK) {
        uint eq_collected = 0u;
        for (uint base = 1u; base < local_start; base += 256u) {
            const uint b = base + lid;
            const bool is_eq = (b < local_start) && (float_to_ordered_u32(scores[b]) == threshold_key);
            const uint v = is_eq ? 1u : 0u;
            const uint sg_c = simd_sum(v);
            const uint lane_off = simd_prefix_exclusive_sum(v);
            if (simd_lane == 0u) sg_sums[simd_id] = sg_c;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint sg_off = 0u;
            uint chunk_tot = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                if (s < simd_id) sg_off += sg_sums[s];
                chunk_tot += sg_sums[s];
            }
            if (is_eq) {
                const uint pos = eq_collected + sg_off + lane_off;
                if (pos < need_eq) sel_eq[pos] = b;
            }
            eq_collected += chunk_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (eq_collected >= need_eq) break;
        }
    }

    if (lid == 0u) {
        // If total_eq <= MAX_SEL_TOPK, sort sel_eq ascending so smallest block indices win ties!
        const uint eq_avail = min(total_eq, MAX_SEL_TOPK);
        if (total_eq <= MAX_SEL_TOPK) {
            for (uint a = 1u; a < eq_avail; ++a) {
                const uint k_idx = sel_eq[a];
                uint j = a;
                while (j > 0u && sel_eq[j - 1u] > k_idx) {
                    sel_eq[j] = sel_eq[j - 1u];
                    j -= 1u;
                }
                sel_eq[j] = k_idx;
            }
        }

        uint final_idxs[MAX_SEL_TOPK];
        uint count = 0u;
        for (uint i = 0u; i < total_gt && count < top_k; ++i) {
            final_idxs[count++] = sel_gt[i];
        }
        const uint take_eq = min(need_eq, min(eq_avail, top_k - count));
        for (uint i = 0u; i < take_eq; ++i) {
            final_idxs[count++] = sel_eq[i];
        }

        // Insertion sort final selected older blocks strictly ascending.
        for (uint a = 1u; a < count; ++a) {
            const uint k_idx = final_idxs[a];
            uint j = a;
            while (j > 0u && final_idxs[j - 1u] > k_idx) {
                final_idxs[j] = final_idxs[j - 1u];
                j -= 1u;
            }
            final_idxs[j] = k_idx;
        }

        uint out_n = 0u;
        if (out_n < p.max_selected) dst_sel[out_n++] = 0u;
        for (uint a = 0u; a < count && out_n < p.max_selected; ++a) {
            dst_sel[out_n++] = final_idxs[a];
        }
        for (uint lb = local_start; lb <= last_blk && out_n < p.max_selected; ++lb) {
            if (lb == 0u) continue;
            dst_sel[out_n++] = lb;
        }
        *dst_cnt = out_n;
    }
}

// ---------------------------------------------------------------------------
// 23c. Fast Half-Tile Block-Sparse SDPA Prefill (32-key tiles, simdgroup_half8x8)
//      Loads an ENTIRE B=32 block ONCE per loop iteration into 16 KiB half
//      kv_tile[32][256] (2x fewer barriers, 100% 32-lane active softmax,
//      2x MMA throughput with strictly FP32 online softmax & O accumulator!).
//      TG SRAM = 28,672 B (< 32 KiB). KV_FMT: 0 = F32, 1 = I8, 2 = Q4.
// ---------------------------------------------------------------------------
struct SdpaHd256FastShared {
    half kv_tile[32][256];      // 16,384 B
    union {
        float s_f32[4][8][32];  //  4,096 B
        half  p_h[4][8][32];    //  2,048 B
        float s_nax[16][32];    //  2,048 B
        half  p_nax[16][32];    //  1,024 B
    } sp;
    union {
        float o_tile[4][8][64]; //  8,192 B (fallback path)
        half  q_tile[16][256];  //  8,192 B (NAX path: full Q[16, 256] resident!)
    } aux;
    float rs_tg[16];            //     64 B
    float inv_l_tg[16];         //     64 B
};

template <int KV_FMT, bool SPLIT_K, bool DENSE = false>
static inline void qwen38_block_sparse_sdpa_prefill_fast_impl(
    device const float* q,
    device const float* k_f32,
    device const float* v_f32,
    device const char* k_i8,
    device const char* v_i8,
    device const float* k_scales,
    device const float* v_scales,
    device const Q4Group32* k_q4,
    device const Q4Group32* v_q4,
    device const uint* selected_blocks,
    device const uint* num_selected,
    device float* out,
    device float* partial_ml,
    constant BlockSparseSdpaParams& params,
    threadgroup SdpaHd256FastShared& sh,
    uint head,
    uint q_tile,
    uint split_id,
    uint num_splits,
    uint simd_lane,
    uint simd_id)
{
    const uint q_tg_start = q_tile * 16u;
    if (head >= params.n_heads || q_tg_start >= params.q_len || params.head_dim > 256u) return;
    if (SPLIT_K && split_id >= num_splits) return;

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;

    const uint q_tg_end = min(params.q_len, q_tg_start + 16u);
    const uint max_valid_kv = min(params.kv_len, params.q_pos_offset + q_tg_end);
    const ulong head_tok_base = (ulong)kv_head * (ulong)params.max_seq;

    const uint slot_idx = q_tile * params.n_heads + head;
    const uint n_sel = DENSE
        ? ((max_valid_kv + params.block_size - 1u) / params.block_size)
        : num_selected[slot_idx];
    device const uint* sel_ptr = DENSE
        ? nullptr
        : (selected_blocks + (ulong)slot_idx * (ulong)params.max_selected);

#if QWEN38_HAS_MPP_NAX
    // Apple M5+ NAX Block-Sparse FlashAttention-2 Prefill:
    //   - Q[16, 256] resident in aux.q_tile (8 KiB)
    //   - K/V[32, 256] full B=32 block loaded ONCE into kv_tile (16 KiB)
    //   - ONE NAX matmul2d(16, 32, 256) for Q@K^T -> sp.s_nax
    //   - ZERO-barrier in-register rescale of FP32 cT_o (32 floats/thread)
    //   - ONE NAX matmul2d(16, 256, 32, multiply_accumulate) for O += P@V!
    for (uint r = simd_id; r < 16u; r += 4u) {
        const uint q_idx = q_tg_start + r;
        const bool vq = (q_idx < params.q_len);
        const ulong q_base = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * (ulong)params.head_dim;
        if (params.head_dim == 256u) {
            if (vq) {
                device const float4* q4 = reinterpret_cast<device const float4*>(q + q_base);
                threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.aux.q_tile[r]);
                dst4[simd_lane] = half4(q4[simd_lane] * params.scale);
                dst4[32u + simd_lane] = half4(q4[32u + simd_lane] * params.scale);
            } else {
                threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.aux.q_tile[r]);
                dst4[simd_lane] = half4(0.0h);
                dst4[32u + simd_lane] = half4(0.0h);
            }
        } else {
            for (uint d = simd_lane; d < 256u; d += 32u) {
                sh.aux.q_tile[r][d] = (vq && d < params.head_dim) ? half(q[q_base + d] * params.scale) : half(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 256, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<4>> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 256, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.aux.q_tile[0][0], dextents<int32_t, 2>(256, 16));
    auto tKV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0], dextents<int32_t, 2>(256, 32));
    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.sp.s_nax[0][0], dextents<int32_t, 2>(32, 16));
    auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.sp.p_nax[0][0], dextents<int32_t, 2>(32, 16));

    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
    }

    // Each of the 4 SGs owns 4 query rows for strictly FP32 online softmax (r = simd_id + k*4).
    float m_i[4];
    float l_i[4];
    uint valid_kv_row[4];
    for (uint k = 0u; k < 4u; ++k) {
        m_i[k] = -FLT_MAX;
        l_i[k] = 0.0f;
        const uint q_idx = q_tg_start + simd_id + k * 4u;
        valid_kv_row[k] = (q_idx < params.q_len) ? min(params.kv_len, params.q_pos_offset + q_idx + 1u) : 0u;
    }

    const uint sb_start = SPLIT_K ? split_id : 0u;
    const uint sb_step = SPLIT_K ? num_splits : 1u;
    for (uint sb = sb_start; sb < n_sel; sb += sb_step) {
        const uint blk = DENSE ? sb : sel_ptr[sb];
        const uint blk_start = blk * params.block_size;
        if (blk_start >= max_valid_kv) continue;
        const uint blk_end = min(blk_start + params.block_size, max_valid_kv);

        for (uint tile_start = blk_start; tile_start < blk_end; tile_start += 32u) {
            const uint tile_len = min(32u, blk_end - tile_start);

            // 1. Collaboratively load K tile [32, 256] -> half kv_tile[32][256]
            for (uint tk = simd_id; tk < 32u; tk += 4u) {
                if (tk < tile_len) {
                    const ulong tok_idx = head_tok_base + (ulong)(tile_start + tk);
                    if (KV_FMT == 0) {
                        const ulong kv_base = tok_idx * (ulong)params.head_dim;
                        if (params.head_dim == 256u) {
                            device const float4* k4 = reinterpret_cast<device const float4*>(k_f32 + kv_base);
                            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
                            dst4[simd_lane] = half4(k4[simd_lane]);
                            dst4[32u + simd_lane] = half4(k4[32u + simd_lane]);
                        } else {
                            for (uint d = simd_lane; d < 256u; d += 32u) {
                                sh.kv_tile[tk][d] = (d < params.head_dim) ? half(k_f32[kv_base + d]) : half(0.0h);
                            }
                        }
                    } else if (KV_FMT == 1) {
                        const ulong kv_base = tok_idx * (ulong)params.head_dim;
                        const float ks = k_scales[tok_idx];
                        if (params.head_dim == 256u) {
                            device const packed_char4* k4 = reinterpret_cast<device const packed_char4*>(k_i8 + kv_base);
                            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
                            dst4[simd_lane] = half4(float4(char4(k4[simd_lane])) * ks);
                            dst4[32u + simd_lane] = half4(float4(char4(k4[32u + simd_lane])) * ks);
                        } else {
                            for (uint d = simd_lane; d < 256u; d += 32u) {
                                sh.kv_tile[tk][d] = (d < params.head_dim) ? half((float)k_i8[kv_base + d] * ks) : half(0.0h);
                            }
                        }
                    } else {
                        const ulong grp_base = tok_idx * (ulong)params.num_groups;
                        for (uint g = 0u; g < params.num_groups; ++g) {
                            const uint d = g * 32u + simd_lane;
                            if (d < params.head_dim) {
                                sh.kv_tile[tk][d] = half(dequant_q4_elem(&k_q4[grp_base + g], simd_lane));
                            } else if (d < 256u) {
                                sh.kv_tile[tk][d] = half(0.0h);
                            }
                        }
                        for (uint d = params.num_groups * 32u + simd_lane; d < 256u; d += 32u) {
                            sh.kv_tile[tk][d] = half(0.0h);
                        }
                    }
                } else {
                    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
                    dst4[simd_lane] = half4(0.0h);
                    dst4[32u + simd_lane] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. ONE NAX call: S[16, 32] = Q[16, 256] @ K[32, 256]^T
            op_qk.run(tQ, tKV, tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Strictly FP32 causal online softmax across all 32 lanes (4 rows per SG)
            float s_row[4];
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                s_row[k] = sh.sp.s_nax[simd_id + k * 4u][simd_lane];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 0u; k < 4u; ++k) {
                const uint r = simd_id + k * 4u;
                const uint my_tile_len = (valid_kv_row[k] > tile_start) ? min(tile_len, valid_kv_row[k] - tile_start) : 0u;
                if (my_tile_len > 0u) {
                    const float s = (simd_lane < my_tile_len) ? s_row[k] : -FLT_MAX;
                    const float tile_max = simd_max(s);
                    const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                    const float rs = (l_i[k] > 0.0f) ? exp2((m_i[k] - new_max) * M_LOG2E_F) : 0.0f;
                    const float w = (simd_lane < my_tile_len) ? exp2((s - new_max) * M_LOG2E_F) : 0.0f;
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
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // In-register FP32 rescale of cT_o (ZERO TG round-trip, ZERO extra barriers!)
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    cT_o[i] *= sh.rs_tg[(uint)idx[1]];
                }
            }

            // 4. Collaboratively load V tile [32, 256] -> half kv_tile[32][256]
            for (uint tk = simd_id; tk < 32u; tk += 4u) {
                if (tk < tile_len) {
                    const ulong tok_idx = head_tok_base + (ulong)(tile_start + tk);
                    if (KV_FMT == 0) {
                        const ulong kv_base = tok_idx * (ulong)params.head_dim;
                        if (params.head_dim == 256u) {
                            device const float4* v4 = reinterpret_cast<device const float4*>(v_f32 + kv_base);
                            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
                            dst4[simd_lane] = half4(v4[simd_lane]);
                            dst4[32u + simd_lane] = half4(v4[32u + simd_lane]);
                        } else {
                            for (uint d = simd_lane; d < 256u; d += 32u) {
                                sh.kv_tile[tk][d] = (d < params.head_dim) ? half(v_f32[kv_base + d]) : half(0.0h);
                            }
                        }
                    } else if (KV_FMT == 1) {
                        const ulong kv_base = tok_idx * (ulong)params.head_dim;
                        const float vs = v_scales[tok_idx];
                        if (params.head_dim == 256u) {
                            device const packed_char4* v4 = reinterpret_cast<device const packed_char4*>(v_i8 + kv_base);
                            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
                            dst4[simd_lane] = half4(float4(char4(v4[simd_lane])) * vs);
                            dst4[32u + simd_lane] = half4(float4(char4(v4[32u + simd_lane])) * vs);
                        } else {
                            for (uint d = simd_lane; d < 256u; d += 32u) {
                                sh.kv_tile[tk][d] = (d < params.head_dim) ? half((float)v_i8[kv_base + d] * vs) : half(0.0h);
                            }
                        }
                    } else {
                        const ulong grp_base = tok_idx * (ulong)params.num_groups;
                        for (uint g = 0u; g < params.num_groups; ++g) {
                            const uint d = g * 32u + simd_lane;
                            if (d < params.head_dim) {
                                sh.kv_tile[tk][d] = half(dequant_q4_elem(&v_q4[grp_base + g], simd_lane));
                            } else if (d < 256u) {
                                sh.kv_tile[tk][d] = half(0.0h);
                            }
                        }
                        for (uint d = params.num_groups * 32u + simd_lane; d < 256u; d += 32u) {
                            sh.kv_tile[tk][d] = half(0.0h);
                        }
                    }
                } else {
                    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
                    dst4[simd_lane] = half4(0.0h);
                    dst4[32u + simd_lane] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 5. ONE NAX call: O[16, 256] += P[16, 32] @ V[32, 256]!
            op_pv.run(tP, tKV, cT_o);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Epilogue: normalize by inv_l (or emit unnormalized Split-KV partials + m/l for merge)!
    if (SPLIT_K) {
        if (simd_lane == 0u) {
            for (uint k = 0u; k < 4u; ++k) {
                const uint r = simd_id + k * 4u;
                const uint q_idx = q_tg_start + r;
                if (q_idx < params.q_len) {
                    const ulong part_slot = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                    partial_ml[part_slot * 2ul + 0ul] = (l_i[k] > 0.0f) ? m_i[k] : -FLT_MAX;
                    partial_ml[part_slot * 2ul + 1ul] = l_i[k];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                const uint r = (uint)idx[1];
                const uint d = (uint)idx[0];
                const uint q_idx = q_tg_start + r;
                if (q_idx < params.q_len && d < params.head_dim) {
                    const ulong part_slot = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                    out[part_slot * (ulong)params.head_dim + (ulong)d] = cT_o[i];
                }
            }
        }
    } else {
        if (simd_lane == 0u) {
            for (uint k = 0u; k < 4u; ++k) {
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
                const uint q_idx = q_tg_start + r;
                if (q_idx < params.q_len && d < params.head_dim) {
                    const ulong q_base = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * (ulong)params.head_dim;
                    out[q_base + d] = cT_o[i] * sh.inv_l_tg[r];
                }
            }
        }
    }
#else
    const uint q_half = simd_id >> 1;
    const uint d_half = simd_id & 1u;
    const uint q_sg_start = q_tg_start + q_half * 8u;
    const uint d_sg_base = d_half * 128u;
    const uint sg0 = q_half * 2u;
    const uint sg1 = sg0 + 1u;

    // Load Q[8, 128] * scale into simdgroup_half8x8 registers via kv_tile[simd_id*8 .. +7][0..127].
    simdgroup_half8x8 q_mat[16];
    simdgroup_float8x8 o_mat[16];
    {
        const uint q_row_base = simd_id * 8u;
        for (uint r = 0u; r < 8u; ++r) {
            const uint q_idx = q_sg_start + r;
            const bool vq = (q_idx < params.q_len);
            const ulong q_base = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * (ulong)params.head_dim;
            if (params.head_dim == 256u) {
                if (vq) {
                    const float4 qv = reinterpret_cast<device const float4*>(q + q_base + d_sg_base)[simd_lane];
                    reinterpret_cast<threadgroup half4*>(sh.kv_tile[q_row_base + r])[simd_lane] = half4(qv * params.scale);
                } else {
                    reinterpret_cast<threadgroup half4*>(sh.kv_tile[q_row_base + r])[simd_lane] = half4(0.0h);
                }
            } else {
                for (uint d = simd_lane; d < 128u; d += 32u) {
                    const uint gd = d_sg_base + d;
                    sh.kv_tile[q_row_base + r][d] = (vq && gd < params.head_dim) ? half(q[q_base + gd] * params.scale) : half(0.0h);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint db = 0u; db < 16u; ++db) {
            simdgroup_load(q_mat[db], &sh.kv_tile[q_row_base][db * 8u], 256u);
            o_mat[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_i[8];
    float l_i[8];
    uint valid_kv_row[8];
    for (uint r = 0u; r < 8u; ++r) {
        m_i[r] = -FLT_MAX;
        l_i[r] = 0.0f;
        const uint q_idx = q_sg_start + r;
        valid_kv_row[r] = (q_idx < params.q_len) ? min(params.kv_len, params.q_pos_offset + q_idx + 1u) : 0u;
    }

    const uint sb_start = SPLIT_K ? split_id : 0u;
    const uint sb_step = SPLIT_K ? num_splits : 1u;
    for (uint sb = sb_start; sb < n_sel; sb += sb_step) {
        const uint blk = DENSE ? sb : sel_ptr[sb];
        const uint blk_start = blk * params.block_size;
        if (blk_start >= max_valid_kv) continue;
        const uint blk_end = min(blk_start + params.block_size, max_valid_kv);

        for (uint tile_start = blk_start; tile_start < blk_end; tile_start += 32u) {
            const uint tile_len = min(32u, blk_end - tile_start);

            // 1. Collaboratively load K tile [32, 256] -> half kv_tile[32][256]
            for (uint tk = simd_id; tk < 32u; tk += 4u) {
                if (tk < tile_len) {
                    const ulong tok_idx = head_tok_base + (ulong)(tile_start + tk);
                    if (KV_FMT == 0) {
                        const ulong kv_base = tok_idx * (ulong)params.head_dim;
                        if (params.head_dim == 256u) {
                            device const float4* k4 = reinterpret_cast<device const float4*>(k_f32 + kv_base);
                            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
                            dst4[simd_lane] = half4(k4[simd_lane]);
                            dst4[32u + simd_lane] = half4(k4[32u + simd_lane]);
                        } else {
                            for (uint d = simd_lane; d < 256u; d += 32u) {
                                sh.kv_tile[tk][d] = (d < params.head_dim) ? half(k_f32[kv_base + d]) : half(0.0h);
                            }
                        }
                    } else if (KV_FMT == 1) {
                        const ulong kv_base = tok_idx * (ulong)params.head_dim;
                        const float ks = k_scales[tok_idx];
                        if (params.head_dim == 256u) {
                            device const packed_char4* k4 = reinterpret_cast<device const packed_char4*>(k_i8 + kv_base);
                            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
                            dst4[simd_lane] = half4(float4(char4(k4[simd_lane])) * ks);
                            dst4[32u + simd_lane] = half4(float4(char4(k4[32u + simd_lane])) * ks);
                        } else {
                            for (uint d = simd_lane; d < 256u; d += 32u) {
                                sh.kv_tile[tk][d] = (d < params.head_dim) ? half((float)k_i8[kv_base + d] * ks) : half(0.0h);
                            }
                        }
                    } else {
                        const ulong grp_base = tok_idx * (ulong)params.num_groups;
                        for (uint g = 0u; g < params.num_groups; ++g) {
                            const uint d = g * 32u + simd_lane;
                            if (d < params.head_dim) {
                                sh.kv_tile[tk][d] = half(dequant_q4_elem(&k_q4[grp_base + g], simd_lane));
                            } else if (d < 256u) {
                                sh.kv_tile[tk][d] = half(0.0h);
                            }
                        }
                        for (uint d = params.num_groups * 32u + simd_lane; d < 256u; d += 32u) {
                            sh.kv_tile[tk][d] = half(0.0h);
                        }
                    }
                } else {
                    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
                    dst4[simd_lane] = half4(0.0h);
                    dst4[32u + simd_lane] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Partial Q @ K^T ([8, 128] @ [128, 32] -> [8, 32] FP32) via simdgroup_half8x8 -> float!
            for (uint kb = 0u; kb < 4u; ++kb) {
                simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint db = 0u; db < 16u; ++db) {
                    simdgroup_half8x8 k_sub;
                    simdgroup_load(k_sub, &sh.kv_tile[kb * 8u][d_sg_base + db * 8u], 256u, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(acc_s, q_mat[db], k_sub, acc_s);
                }
                simdgroup_store(acc_s, &sh.sp.s_f32[simd_id][0][kb * 8u], 32u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Combine d_half=0/1 scores across ALL 32 lanes & exact FP32 causal online softmax.
            float s_row[8];
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 8u; ++r) {
                s_row[r] = sh.sp.s_f32[sg0][r][simd_lane] + sh.sp.s_f32[sg1][r][simd_lane];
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
                    const float rs = (l_i[r] > 0.0f) ? exp2((m_i[r] - new_max) * M_LOG2E_F) : 0.0f;
                    const float w = (simd_lane < my_tile_len) ? exp2((s - new_max) * M_LOG2E_F) : 0.0f;
                    const float tile_sum = simd_sum(w);
                    sh.sp.p_h[simd_id][r][simd_lane] = half(w);
                    if (l_i[r] > 0.0f && rs != 1.0f) need_rescale = true;
                    rescale_row[r] = (l_i[r] > 0.0f) ? rs : 1.0f;
                    l_i[r] = l_i[r] * rs + tile_sum;
                    m_i[r] = new_max;
                } else {
                    sh.sp.p_h[simd_id][r][simd_lane] = half(0.0h);
                    rescale_row[r] = 1.0f;
                }
            }

            if (need_rescale) {
                for (uint half_p = 0u; half_p < 2u; ++half_p) {
                    for (uint db = 0u; db < 8u; ++db) {
                        simdgroup_store(o_mat[half_p * 8u + db], &sh.aux.o_tile[simd_id][0][db * 8u], 64u);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint r = 0u; r < 8u; ++r) {
                        const float rs = rescale_row[r];
                        if (rs != 1.0f) {
                            sh.aux.o_tile[simd_id][r][simd_lane] *= rs;
                            sh.aux.o_tile[simd_id][r][32u + simd_lane] *= rs;
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint db = 0u; db < 8u; ++db) {
                        simdgroup_load(o_mat[half_p * 8u + db], &sh.aux.o_tile[simd_id][0][db * 8u], 64u);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 4. Collaboratively load V tile [32, 256] -> half kv_tile[32][256]
            for (uint tk = simd_id; tk < 32u; tk += 4u) {
                if (tk < tile_len) {
                    const ulong tok_idx = head_tok_base + (ulong)(tile_start + tk);
                    if (KV_FMT == 0) {
                        const ulong kv_base = tok_idx * (ulong)params.head_dim;
                        if (params.head_dim == 256u) {
                            device const float4* v4 = reinterpret_cast<device const float4*>(v_f32 + kv_base);
                            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
                            dst4[simd_lane] = half4(v4[simd_lane]);
                            dst4[32u + simd_lane] = half4(v4[32u + simd_lane]);
                        } else {
                            for (uint d = simd_lane; d < 256u; d += 32u) {
                                sh.kv_tile[tk][d] = (d < params.head_dim) ? half(v_f32[kv_base + d]) : half(0.0h);
                            }
                        }
                    } else if (KV_FMT == 1) {
                        const ulong kv_base = tok_idx * (ulong)params.head_dim;
                        const float vs = v_scales[tok_idx];
                        if (params.head_dim == 256u) {
                            device const packed_char4* v4 = reinterpret_cast<device const packed_char4*>(v_i8 + kv_base);
                            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
                            dst4[simd_lane] = half4(float4(char4(v4[simd_lane])) * vs);
                            dst4[32u + simd_lane] = half4(float4(char4(v4[32u + simd_lane])) * vs);
                        } else {
                            for (uint d = simd_lane; d < 256u; d += 32u) {
                                sh.kv_tile[tk][d] = (d < params.head_dim) ? half((float)v_i8[kv_base + d] * vs) : half(0.0h);
                            }
                        }
                    } else {
                        const ulong grp_base = tok_idx * (ulong)params.num_groups;
                        for (uint g = 0u; g < params.num_groups; ++g) {
                            const uint d = g * 32u + simd_lane;
                            if (d < params.head_dim) {
                                sh.kv_tile[tk][d] = half(dequant_q4_elem(&v_q4[grp_base + g], simd_lane));
                            } else if (d < 256u) {
                                sh.kv_tile[tk][d] = half(0.0h);
                            }
                        }
                        for (uint d = params.num_groups * 32u + simd_lane; d < 256u; d += 32u) {
                            sh.kv_tile[tk][d] = half(0.0h);
                        }
                    }
                } else {
                    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
                    dst4[simd_lane] = half4(0.0h);
                    dst4[32u + simd_lane] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 5. Accumulate O += P @ V ([8, 32] @ [32, 128]) via simdgroup_half8x8 -> FP32 o_mat!
            for (uint kb = 0u; kb < 4u; ++kb) {
                simdgroup_half8x8 p_sub;
                simdgroup_load(p_sub, &sh.sp.p_h[simd_id][0][kb * 8u], 32u);
                for (uint db = 0u; db < 16u; ++db) {
                    simdgroup_half8x8 v_sub;
                    simdgroup_load(v_sub, &sh.kv_tile[kb * 8u][d_sg_base + db * 8u], 256u);
                    simdgroup_multiply_accumulate(o_mat[db], p_sub, v_sub, o_mat[db]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Epilogue: normalize by l_i strictly in FP32 (or emit unnormalized Split-KV partials).
    for (uint half_p = 0u; half_p < 2u; ++half_p) {
        const uint d_base = d_sg_base + half_p * 64u;
        for (uint db = 0u; db < 8u; ++db) {
            simdgroup_store(o_mat[half_p * 8u + db], &sh.aux.o_tile[simd_id][0][db * 8u], 64u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            const uint q_idx = q_sg_start + r;
            if (q_idx >= params.q_len) continue;
            if (SPLIT_K) {
                const ulong part_slot = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                if (half_p == 0u && d_half == 0u && simd_lane == 0u) {
                    partial_ml[part_slot * 2ul + 0ul] = (l_i[r] > 0.0f) ? m_i[r] : -FLT_MAX;
                    partial_ml[part_slot * 2ul + 1ul] = l_i[r];
                }
                for (uint d = simd_lane; d < 64u; d += 32u) {
                    const uint gd = d_base + d;
                    if (gd < params.head_dim) {
                        out[part_slot * (ulong)params.head_dim + (ulong)gd] = sh.aux.o_tile[simd_id][r][d];
                    }
                }
            } else {
                const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                const ulong q_base = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * (ulong)params.head_dim;
                for (uint d = simd_lane; d < 64u; d += 32u) {
                    const uint gd = d_base + d;
                    if (gd < params.head_dim) {
                        out[q_base + gd] = sh.aux.o_tile[simd_id][r][d] * inv_l;
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}

kernel void qwen38_block_sparse_sdpa_prefill_fast_f32(
    device const float* q [[buffer(0)]],
    device const float* k_fine [[buffer(1)]],
    device const float* v_fine [[buffer(2)]],
    device const uint* selected_blocks [[buffer(3)]],
    device const uint* num_selected [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant BlockSparseSdpaParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256FastShared sh;
    qwen38_block_sparse_sdpa_prefill_fast_impl<0, false>(
        q, k_fine, v_fine, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        selected_blocks, num_selected, out, nullptr, params, sh, tg_id.x, tg_id.y, 0u, 1u, simd_lane, simd_id);
}

kernel void qwen38_block_sparse_sdpa_prefill_fast_i8(
    device const float* q [[buffer(0)]],
    device const char* k_fine [[buffer(1)]],
    device const char* v_fine [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device const uint* selected_blocks [[buffer(5)]],
    device const uint* num_selected [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant BlockSparseSdpaParams& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256FastShared sh;
    qwen38_block_sparse_sdpa_prefill_fast_impl<1, false>(
        q, nullptr, nullptr, k_fine, v_fine, k_scales, v_scales, nullptr, nullptr,
        selected_blocks, num_selected, out, nullptr, params, sh, tg_id.x, tg_id.y, 0u, 1u, simd_lane, simd_id);
}

kernel void qwen38_block_sparse_sdpa_prefill_fast_q4(
    device const float* q [[buffer(0)]],
    device const Q4Group32* k_fine [[buffer(1)]],
    device const Q4Group32* v_fine [[buffer(2)]],
    device const uint* selected_blocks [[buffer(3)]],
    device const uint* num_selected [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant BlockSparseSdpaParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256FastShared sh;
    qwen38_block_sparse_sdpa_prefill_fast_impl<2, false>(
        q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, k_fine, v_fine,
        selected_blocks, num_selected, out, nullptr, params, sh, tg_id.x, tg_id.y, 0u, 1u, simd_lane, simd_id);
}

kernel void qwen38_block_sparse_sdpa_prefill_fast_splitk_i8(
    device const float* q [[buffer(0)]],
    device const char* k_fine [[buffer(1)]],
    device const char* v_fine [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device const uint* selected_blocks [[buffer(5)]],
    device const uint* num_selected [[buffer(6)]],
    device float* partial_out [[buffer(7)]],
    device float* partial_ml [[buffer(8)]],
    constant BlockSparseSdpaParams& params [[buffer(9)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256FastShared sh;
    qwen38_block_sparse_sdpa_prefill_fast_impl<1, true>(
        q, nullptr, nullptr, k_fine, v_fine, k_scales, v_scales, nullptr, nullptr,
        selected_blocks, num_selected, partial_out, partial_ml, params, sh,
        tg_id.x, tg_id.z, tg_id.y, max(1u, params._pad0), simd_lane, simd_id);
}

kernel void qwen38_block_sparse_sdpa_prefill_fast_splitk_q4(
    device const float* q [[buffer(0)]],
    device const Q4Group32* k_fine [[buffer(1)]],
    device const Q4Group32* v_fine [[buffer(2)]],
    device const uint* selected_blocks [[buffer(3)]],
    device const uint* num_selected [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    device float* partial_ml [[buffer(6)]],
    constant BlockSparseSdpaParams& params [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256FastShared sh;
    qwen38_block_sparse_sdpa_prefill_fast_impl<2, true>(
        q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, k_fine, v_fine,
        selected_blocks, num_selected, partial_out, partial_ml, params, sh,
        tg_id.x, tg_id.z, tg_id.y, max(1u, params._pad0), simd_lane, simd_id);
}

// Dense exact FlashAttention-2 prefill & Split-K verify kernels (100% lossless full causal attention).
kernel void qwen38_dense_sdpa_prefill_fast_f32(
    device const float* q [[buffer(0)]],
    device const float* k_fine [[buffer(1)]],
    device const float* v_fine [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant BlockSparseSdpaParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256FastShared sh;
    qwen38_block_sparse_sdpa_prefill_fast_impl<0, false, true>(
        q, k_fine, v_fine, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, out, nullptr, params, sh, tg_id.x, tg_id.y, 0u, 1u, simd_lane, simd_id);
}

kernel void qwen38_dense_sdpa_prefill_fast_i8(
    device const float* q [[buffer(0)]],
    device const char* k_fine [[buffer(1)]],
    device const char* v_fine [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant BlockSparseSdpaParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256FastShared sh;
    qwen38_block_sparse_sdpa_prefill_fast_impl<1, false, true>(
        q, nullptr, nullptr, k_fine, v_fine, k_scales, v_scales, nullptr, nullptr,
        nullptr, nullptr, out, nullptr, params, sh, tg_id.x, tg_id.y, 0u, 1u, simd_lane, simd_id);
}

kernel void qwen38_dense_sdpa_prefill_fast_q4(
    device const float* q [[buffer(0)]],
    device const Q4Group32* k_fine [[buffer(1)]],
    device const Q4Group32* v_fine [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant BlockSparseSdpaParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256FastShared sh;
    qwen38_block_sparse_sdpa_prefill_fast_impl<2, false, true>(
        q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, k_fine, v_fine,
        nullptr, nullptr, out, nullptr, params, sh, tg_id.x, tg_id.y, 0u, 1u, simd_lane, simd_id);
}

// ---------------------------------------------------------------------------
// 23c-gqa. GQA-Grouped 16-Row Metal 4 NAX Dense SDPA Prefill (head_dim == 256)
//   Groups all `gqa` query heads sharing the same KV head into the same TG
//   (Qwen4 gqa=8 -> 8 heads x 2 tokens = 16 rows; gqa=4 -> 4 heads x 4 tokens)
//   with ZERO d-dim split, 128 threads (4 SGs), full 16x32x256 + 16x256x32 NAX,
//   and 4x tighter causal tile masking!
// ---------------------------------------------------------------------------
struct SdpaHd256GqaNaxShared {
    half kv_tile[32][256];      // 16,384 B
    union {
        float s_nax[16][32];    //  2,048 B
        half  p_nax[16][32];    //  1,024 B
    } sp;
    half q_tile[16][256];       //  8,192 B
    float rs_tg[16];            //     64 B
    float inv_l_tg[16];         //     64 B
};                              // Total = 26,752 B (< 32 KiB)

template <int KV_FMT>
static inline void qwen38_dense_sdpa_prefill_gqa_nax_impl(
    device const float* q,
    device const float* k_f32,
    device const float* v_f32,
    device const char* k_i8,
    device const char* v_i8,
    device const float* k_scales,
    device const float* v_scales,
    device float* out,
    constant BlockSparseSdpaParams& params,
    threadgroup SdpaHd256GqaNaxShared& sh,
    uint h_group,
    uint q_tile,
    uint simd_lane,
    uint simd_id)
{
#if QWEN38_HAS_MPP_NAX
    if (params.head_dim != 256u || params.q_len == 0u || params.n_kv_heads == 0u) return;
    const uint gqa = params.n_heads / params.n_kv_heads;
    const uint heads_per_tg = (gqa == 8u || gqa == 4u || gqa == 2u) ? gqa : ((gqa % 2u == 0u) ? 2u : 1u);
    const uint toks_per_tg = 16u / heads_per_tg;
    const uint h_base = h_group * heads_per_tg;
    const uint q_tg_start = q_tile * toks_per_tg;
    if (h_base >= params.n_heads || q_tg_start >= params.q_len) return;

    const uint kv_head = h_base / gqa;
    const uint q_tg_end = min(params.q_len, q_tg_start + toks_per_tg);
    const uint max_valid_kv = min(params.kv_len, params.q_pos_offset + q_tg_end);
    const ulong head_tok_base = (ulong)kv_head * (ulong)params.max_seq;

    // 1. Load Q[16, 256] * scale into sh.q_tile (row r = q_local * heads_per_tg + h_local)
    for (uint r = simd_id; r < 16u; r += 4u) {
        const uint q_local = r / heads_per_tg;
        const uint h_local = r - q_local * heads_per_tg;
        const uint q_idx = q_tg_start + q_local;
        const uint head = h_base + h_local;
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.q_tile[r]);
        if (q_idx < params.q_len && head < params.n_heads) {
            const ulong q_base = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * 256ul;
            device const float4* q4 = reinterpret_cast<device const float4*>(q + q_base);
            dst4[simd_lane] = half4(q4[simd_lane] * params.scale);
            dst4[32u + simd_lane] = half4(q4[32u + simd_lane] * params.scale);
        } else {
            dst4[simd_lane] = half4(0.0h);
            dst4[32u + simd_lane] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 256, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<4>> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 256, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.q_tile[0][0], dextents<int32_t, 2>(256, 16));
    auto tKV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0], dextents<int32_t, 2>(256, 32));
    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.sp.s_nax[0][0], dextents<int32_t, 2>(32, 16));
    auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.sp.p_nax[0][0], dextents<int32_t, 2>(32, 16));

    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
    }

    float m_i[4];
    float l_i[4];
    uint valid_kv_row[4];
    for (uint k = 0u; k < 4u; ++k) {
        m_i[k] = -FLT_MAX;
        l_i[k] = 0.0f;
        const uint r = simd_id + k * 4u;
        const uint q_idx = q_tg_start + (r / heads_per_tg);
        valid_kv_row[k] = (q_idx < params.q_len) ? min(params.kv_len, params.q_pos_offset + q_idx + 1u) : 0u;
    }

    for (uint tile_start = 0u; tile_start < max_valid_kv; tile_start += 32u) {
        const uint tile_len = min(32u, max_valid_kv - tile_start);

        // 1. Collaboratively load K[32, 256] into kv_tile
        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (tk < tile_len) {
                const ulong tok_idx = head_tok_base + (ulong)(tile_start + tk);
                const ulong kv_base = tok_idx * 256ul;
                if (KV_FMT == 0) {
                    device const float4* k4 = reinterpret_cast<device const float4*>(k_f32 + kv_base);
                    dst4[simd_lane] = half4(k4[simd_lane]);
                    dst4[32u + simd_lane] = half4(k4[32u + simd_lane]);
                } else {
                    const float ks = k_scales[tok_idx];
                    device const packed_char4* k4 = reinterpret_cast<device const packed_char4*>(k_i8 + kv_base);
                    dst4[simd_lane] = half4(float4(char4(k4[simd_lane])) * ks);
                    dst4[32u + simd_lane] = half4(float4(char4(k4[32u + simd_lane])) * ks);
                }
            } else {
                dst4[simd_lane] = half4(0.0h);
                dst4[32u + simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. ONE full-K NAX call: S[16, 32] = Q[16, 256] @ K[32, 256]^T
        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Strictly FP32 causal online softmax + OVERLAPPED V[32, 256] load (kills 1 full barrier per tile!)
        float s_row[4];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            s_row[k] = sh.sp.s_nax[simd_id + k * 4u][simd_lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            const uint my_tile_len = (valid_kv_row[k] > tile_start) ? min(tile_len, valid_kv_row[k] - tile_start) : 0u;
            if (my_tile_len > 0u) {
                const float s = (simd_lane < my_tile_len) ? s_row[k] : -FLT_MAX;
                const float tile_max = simd_max(s);
                const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                const float rs = (l_i[k] > 0.0f) ? exp2((m_i[k] - new_max) * M_LOG2E_F) : 0.0f;
                const float w = (simd_lane < my_tile_len) ? exp2((s - new_max) * M_LOG2E_F) : 0.0f;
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

        // Load V[32, 256] BEFORE the softmax barrier (kv_tile already dead after op_qk!)
        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (tk < tile_len) {
                const ulong tok_idx = head_tok_base + (ulong)(tile_start + tk);
                const ulong kv_base = tok_idx * 256ul;
                if (KV_FMT == 0) {
                    device const float4* v4 = reinterpret_cast<device const float4*>(v_f32 + kv_base);
                    dst4[simd_lane] = half4(v4[simd_lane]);
                    dst4[32u + simd_lane] = half4(v4[32u + simd_lane]);
                } else {
                    const float vs = v_scales[tok_idx];
                    device const packed_char4* v4 = reinterpret_cast<device const packed_char4*>(v_i8 + kv_base);
                    dst4[simd_lane] = half4(float4(char4(v4[simd_lane])) * vs);
                    dst4[32u + simd_lane] = half4(float4(char4(v4[32u + simd_lane])) * vs);
                }
            } else {
                dst4[simd_lane] = half4(0.0h);
                dst4[32u + simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // In-register FP32 rescale of cT_o
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                cT_o[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }

        // 4. ONE full-N NAX call: O[16, 256] += P[16, 32] @ V[32, 256]!
        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Epilogue: normalize by inv_l and scatter back to [q_len, n_heads, 256]
    if (simd_lane == 0u) {
        for (uint k = 0u; k < 4u; ++k) {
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
            const uint q_idx = q_tg_start + q_local;
            const uint head = h_base + h_local;
            if (q_idx < params.q_len && head < params.n_heads) {
                const ulong q_base = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * 256ul;
                out[q_base + d] = cT_o[i] * sh.inv_l_tg[r];
            }
        }
    }
#endif
}

kernel void qwen38_dense_sdpa_prefill_gqa_nax_f32(
    device const float* q [[buffer(0)]],
    device const float* k_fine [[buffer(1)]],
    device const float* v_fine [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant BlockSparseSdpaParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256GqaNaxShared sh;
    qwen38_dense_sdpa_prefill_gqa_nax_impl<0>(
        q, k_fine, v_fine, nullptr, nullptr, nullptr, nullptr, out, params, sh,
        tg_id.x, tg_id.y, simd_lane, simd_id);
}

kernel void qwen38_dense_sdpa_prefill_gqa_nax_i8(
    device const float* q [[buffer(0)]],
    device const char* k_fine [[buffer(1)]],
    device const char* v_fine [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant BlockSparseSdpaParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256GqaNaxShared sh;
    qwen38_dense_sdpa_prefill_gqa_nax_impl<1>(
        q, nullptr, nullptr, k_fine, v_fine, k_scales, v_scales, out, params, sh,
        tg_id.x, tg_id.y, simd_lane, simd_id);
}

// ---------------------------------------------------------------------------
// 23c-gqa32. 32-Row 8-SG GQA-Grouped Metal 4 NAX Dense SDPA (head_dim == 256)
//   Packs 32 Q rows per TG (`heads_per_tg * toks_per_tg == 32`, e.g. gqa=6 ->
//   2 heads x 16 tokens for BOTH prefill AND M<=16 Split-K verify!), cutting
//   global K/V cache reads in HALF (2.0x) vs 16-row NAX kernels!
//   TG SRAM = 26,880 B (< 32 KiB), 32 FP32 accs/thread across 8 SGs (0 spills!).
// ---------------------------------------------------------------------------
struct SdpaHd256Gqa32NaxShared {
    half q_tile[32][256];       // 16,384 B
    half kv_tile[16][256];      //  8,192 B
    float s_nax[32][16];        //  2,048 B (separate from p_nax -> kills 1 barrier/tile!)
    half  p_nax[32][16];        //  1,024 B
    float rs_tg[32];            //    128 B
    float inv_l_tg[32];         //    128 B
    uint  rs_sg[8];             //     32 B (zero-barrier skip-rescale flag for interior tiles!)
};                              // Total = 27,936 B (< 32 KiB)

static inline float q38_half16_max(float v) {
    v = max(v, simd_shuffle_xor(v, 8u));
    v = max(v, simd_shuffle_xor(v, 4u));
    v = max(v, simd_shuffle_xor(v, 2u));
    v = max(v, simd_shuffle_xor(v, 1u));
    return v;
}

static inline float q38_half16_sum(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

template <int KV_FMT, bool SPLIT_K>
static inline void qwen38_dense_sdpa_gqa32_nax_impl(
    device const float* q,
    device const float* k_f32,
    device const float* v_f32,
    device const char* k_i8,
    device const char* v_i8,
    device const float* k_scales,
    device const float* v_scales,
    device float* out,
    device float* partial_ml,
    constant BlockSparseSdpaParams& params,
    threadgroup SdpaHd256Gqa32NaxShared& sh,
    uint h_group,
    uint q_tile,
    uint split_id,
    uint num_splits,
    uint simd_lane,
    uint simd_id)
{
#if QWEN38_HAS_MPP_NAX
    if (params.head_dim != 256u || params.q_len == 0u || params.n_kv_heads == 0u) return;
    if (SPLIT_K && split_id >= num_splits) return;
    const uint gqa = params.n_heads / params.n_kv_heads;
    uint heads_per_tg;
    if (SPLIT_K) {
        if (gqa == 6u && params.q_len <= 15u) {
            heads_per_tg = 6u;
        } else if ((gqa == 8u || gqa == 4u) && params.q_len <= 8u) {
            heads_per_tg = gqa;
        } else {
            heads_per_tg = (gqa % 2u == 0u) ? 2u : 1u;
        }
    } else {
        heads_per_tg = (gqa == 8u || gqa == 4u || gqa == 2u) ? gqa : ((gqa % 2u == 0u) ? 2u : 1u);
    }
    const uint toks_per_tg = 32u / heads_per_tg;
    const uint active_rows = heads_per_tg * toks_per_tg;
    const uint h_base = h_group * heads_per_tg;
    const uint q_tg_start = q_tile * toks_per_tg;
    if (h_base >= params.n_heads || q_tg_start >= params.q_len) return;

    const uint kv_head = h_base / gqa;
    const uint q_tg_end = min(params.q_len, q_tg_start + toks_per_tg);
    const uint min_valid_kv = min(params.kv_len, params.q_pos_offset + q_tg_start + 1u);
    const uint max_valid_kv = min(params.kv_len, params.q_pos_offset + q_tg_end);
    const ulong head_tok_base = (ulong)kv_head * (ulong)params.max_seq;

    const uint total_tiles = (max_valid_kv + 15u) >> 4;
    const uint base_t = SPLIT_K ? (total_tiles / num_splits) : total_tiles;
    const uint rem_t = SPLIT_K ? (total_tiles - base_t * num_splits) : 0u;
    const uint ti_begin = SPLIT_K ? (split_id * base_t + min(split_id, rem_t)) : 0u;
    const uint ti_end = SPLIT_K ? (ti_begin + base_t + ((split_id < rem_t) ? 1u : 0u)) : total_tiles;

    if (SPLIT_K && ti_begin >= ti_end) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 8u;
            const uint q_local = r / heads_per_tg;
            const uint h_local = r - q_local * heads_per_tg;
            const uint q_idx = q_tg_start + q_local;
            const uint head = h_base + h_local;
            if (r < active_rows && q_idx < params.q_len && head < params.n_heads) {
                const ulong part_slot = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                if (simd_lane == 0u) {
                    partial_ml[part_slot * 2ul + 0ul] = -FLT_MAX;
                    partial_ml[part_slot * 2ul + 1ul] = 0.0f;
                }
                device float4* dst4 = reinterpret_cast<device float4*>(out + part_slot * 256ul);
                dst4[simd_lane] = float4(0.0f);
                dst4[32u + simd_lane] = float4(0.0f);
            }
        }
        return;
    }

    // 1. Collaboratively load Q[32, 256] * scale into sh.q_tile (8 SGs x 4 rows)
    for (uint r = simd_id; r < 32u; r += 8u) {
        const uint q_local = r / heads_per_tg;
        const uint h_local = r - q_local * heads_per_tg;
        const uint q_idx = q_tg_start + q_local;
        const uint head = h_base + h_local;
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.q_tile[r]);
        if (r < active_rows && q_idx < params.q_len && head < params.n_heads) {
            const ulong q_base = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * 256ul;
            device const float4* q4 = reinterpret_cast<device const float4*>(q + q_base);
            dst4[simd_lane] = half4(q4[simd_lane] * params.scale);
            dst4[32u + simd_lane] = half4(q4[32u + simd_lane] * params.scale);
        } else {
            dst4[simd_lane] = half4(0.0h);
            dst4[32u + simd_lane] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        32, 16, 256, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<8>> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        32, 256, 16, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto tQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.q_tile[0][0], dextents<int32_t, 2>(256, 32));
    auto tKV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0], dextents<int32_t, 2>(256, 16));
    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.s_nax[0][0], dextents<int32_t, 2>(16, 32));
    auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.p_nax[0][0], dextents<int32_t, 2>(16, 32));

    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
    }

    // 2-rows-per-SG 32-lane full-SIMD online softmax state:
    // lanes 0..15 (half_id=0) own rows k=0,2; lanes 16..31 (half_id=1) own rows k=1,3!
    const uint half_id = simd_lane >> 4;
    const uint lane16 = simd_lane & 15u;
    float m_h[2] = { -FLT_MAX, -FLT_MAX };
    float l_h[2] = { 0.0f, 0.0f };
    uint vkv_h[2];
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < 2u; ++p) {
        const uint r = simd_id + (p * 2u + half_id) * 8u;
        const uint q_idx = q_tg_start + (r / heads_per_tg);
        vkv_h[p] = (r < active_rows && q_idx < params.q_len) ? min(params.kv_len, params.q_pos_offset + q_idx + 1u) : 0u;
    }

    const uint ti_full_end = min(ti_end, min_valid_kv >> 4);

    // Fast path: 100% branchless full-16-token causal interior tiles with 2-rows/SG 32-lane SIMD softmax!
    for (uint ti = ti_begin; ti < ti_full_end; ++ti) {
        const uint tile_start = ti << 4;

        // 1. Collaboratively load K[16, 256] (8 SGs x 2 rows, branchless + 2x-rate FP16 i8 dequant!)
        #pragma clang loop unroll(full)
        for (uint tk = simd_id; tk < 16u; tk += 8u) {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            const ulong tok_idx = head_tok_base + (ulong)(tile_start + tk);
            const ulong kv_base = tok_idx * 256ul;
            if (KV_FMT == 0) {
                device const float4* k4 = reinterpret_cast<device const float4*>(k_f32 + kv_base);
                dst4[simd_lane] = half4(k4[simd_lane]);
                dst4[32u + simd_lane] = half4(k4[32u + simd_lane]);
            } else {
                const float ks = k_scales[tok_idx];
                device const packed_char4* k4 = reinterpret_cast<device const packed_char4*>(k_i8 + kv_base);
                dst4[simd_lane] = half4(float4(char4(k4[simd_lane])) * ks);
                dst4[32u + simd_lane] = half4(float4(char4(k4[32u + simd_lane])) * ks);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. ONE full-K NAX call: S[32, 16] = Q[32, 256] @ K[16, 256]^T
        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. 2-rows/SG full-32-lane branchless FP32 online softmax + OVERLAPPED V[16, 256] load!
        bool sg_needs_rs = false;
        #pragma clang loop unroll(full)
        for (uint p = 0u; p < 2u; ++p) {
            const uint r = simd_id + (p * 2u + half_id) * 8u;
            const float s = sh.s_nax[r][lane16];
            const float tile_max = q38_half16_max(s);
            const float new_max = (l_h[p] > 0.0f) ? max(m_h[p], tile_max) : tile_max;
            const float rs = (l_h[p] > 0.0f) ? exp2((m_h[p] - new_max) * M_LOG2E_F) : 0.0f;
            const float w = exp2((s - new_max) * M_LOG2E_F);
            const float tile_sum = q38_half16_sum(w);
            sh.p_nax[r][lane16] = half(w);
            const float rs_out = (l_h[p] > 0.0f) ? rs : 1.0f;
            if (lane16 == 0u) {
                sh.rs_tg[r] = rs_out;
                if (rs_out != 1.0f) sg_needs_rs = true;
            }
            l_h[p] = l_h[p] * rs + tile_sum;
            m_h[p] = new_max;
        }
        const uint any_rs = simd_any(sg_needs_rs) ? 1u : 0u;
        if (simd_lane == 0u) sh.rs_sg[simd_id] = any_rs;

        // Load V[16, 256] BEFORE softmax barrier (kv_tile dead after op_qk!)
        #pragma clang loop unroll(full)
        for (uint tk = simd_id; tk < 16u; tk += 8u) {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            const ulong tok_idx = head_tok_base + (ulong)(tile_start + tk);
            const ulong kv_base = tok_idx * 256ul;
            if (KV_FMT == 0) {
                device const float4* v4 = reinterpret_cast<device const float4*>(v_f32 + kv_base);
                dst4[simd_lane] = half4(v4[simd_lane]);
                dst4[32u + simd_lane] = half4(v4[32u + simd_lane]);
            } else {
                const float vs = v_scales[tok_idx];
                device const packed_char4* v4 = reinterpret_cast<device const packed_char4*>(v_i8 + kv_base);
                dst4[simd_lane] = half4(float4(char4(v4[simd_lane])) * vs);
                dst4[32u + simd_lane] = half4(float4(char4(v4[32u + simd_lane])) * vs);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sh.rs_sg[0] | sh.rs_sg[1] | sh.rs_sg[2] | sh.rs_sg[3] |
             sh.rs_sg[4] | sh.rs_sg[5] | sh.rs_sg[6] | sh.rs_sg[7]) != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
                if (cT_o.is_valid_element(i)) {
                    auto idx = cT_o.get_multidimensional_index(i);
                    cT_o[i] *= sh.rs_tg[(uint)idx[1]];
                }
            }
        }

        // 4. ONE full-N NAX call: O[32, 256] += P[32, 16] @ V[16, 256]
        op_pv.run(tP, tKV, cT_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Masked causal boundary / tail tiles
    for (uint ti = max(ti_begin, ti_full_end); ti < ti_end; ++ti) {
        const uint tile_start = ti << 4;
        const uint tile_len = min(16u, max_valid_kv - tile_start);

        #pragma clang loop unroll(full)
        for (uint tk = simd_id; tk < 16u; tk += 8u) {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (tk < tile_len) {
                const ulong tok_idx = head_tok_base + (ulong)(tile_start + tk);
                const ulong kv_base = tok_idx * 256ul;
                if (KV_FMT == 0) {
                    device const float4* k4 = reinterpret_cast<device const float4*>(k_f32 + kv_base);
                    dst4[simd_lane] = half4(k4[simd_lane]);
                    dst4[32u + simd_lane] = half4(k4[32u + simd_lane]);
                } else {
                    const float ks = k_scales[tok_idx];
                    device const packed_char4* k4 = reinterpret_cast<device const packed_char4*>(k_i8 + kv_base);
                    dst4[simd_lane] = half4(float4(char4(k4[simd_lane])) * ks);
                    dst4[32u + simd_lane] = half4(float4(char4(k4[32u + simd_lane])) * ks);
                }
            } else {
                dst4[simd_lane] = half4(0.0h);
                dst4[32u + simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint p = 0u; p < 2u; ++p) {
            const uint r = simd_id + (p * 2u + half_id) * 8u;
            const uint my_tile_len = (vkv_h[p] > tile_start) ? min(tile_len, vkv_h[p] - tile_start) : 0u;
            if (my_tile_len > 0u) {
                const bool ok = (lane16 < my_tile_len);
                const float s = ok ? sh.s_nax[r][lane16] : -FLT_MAX;
                const float tile_max = q38_half16_max(s);
                const float new_max = (l_h[p] > 0.0f) ? max(m_h[p], tile_max) : tile_max;
                const float rs = (l_h[p] > 0.0f) ? exp2((m_h[p] - new_max) * M_LOG2E_F) : 0.0f;
                const float w = ok ? exp2((s - new_max) * M_LOG2E_F) : 0.0f;
                const float tile_sum = q38_half16_sum(w);
                sh.p_nax[r][lane16] = half(w);
                if (lane16 == 0u) sh.rs_tg[r] = (l_h[p] > 0.0f) ? rs : 1.0f;
                l_h[p] = l_h[p] * rs + tile_sum;
                m_h[p] = new_max;
            } else {
                sh.p_nax[r][lane16] = half(0.0h);
                if (lane16 == 0u) sh.rs_tg[r] = 1.0f;
            }
        }

        #pragma clang loop unroll(full)
        for (uint tk = simd_id; tk < 16u; tk += 8u) {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (tk < tile_len) {
                const ulong tok_idx = head_tok_base + (ulong)(tile_start + tk);
                const ulong kv_base = tok_idx * 256ul;
                if (KV_FMT == 0) {
                    device const float4* v4 = reinterpret_cast<device const float4*>(v_f32 + kv_base);
                    dst4[simd_lane] = half4(v4[simd_lane]);
                    dst4[32u + simd_lane] = half4(v4[32u + simd_lane]);
                } else {
                    const float vs = v_scales[tok_idx];
                    device const packed_char4* v4 = reinterpret_cast<device const packed_char4*>(v_i8 + kv_base);
                    dst4[simd_lane] = half4(float4(char4(v4[simd_lane])) * vs);
                    dst4[32u + simd_lane] = half4(float4(char4(v4[32u + simd_lane])) * vs);
                }
            } else {
                dst4[simd_lane] = half4(0.0h);
                dst4[32u + simd_lane] = half4(0.0h);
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

    // 5. Epilogue
    if (SPLIT_K) {
        if (lane16 == 0u) {
            #pragma clang loop unroll(full)
            for (uint p = 0u; p < 2u; ++p) {
                const uint r = simd_id + (p * 2u + half_id) * 8u;
                const uint q_local = r / heads_per_tg;
                const uint h_local = r - q_local * heads_per_tg;
                const uint q_idx = q_tg_start + q_local;
                const uint head = h_base + h_local;
                if (r < active_rows && q_idx < params.q_len && head < params.n_heads) {
                    const ulong part_slot = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                    partial_ml[part_slot * 2ul + 0ul] = (l_h[p] > 0.0f) ? m_h[p] : -FLT_MAX;
                    partial_ml[part_slot * 2ul + 1ul] = l_h[p];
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
                const uint q_idx = q_tg_start + q_local;
                const uint head = h_base + h_local;
                if (r < active_rows && q_idx < params.q_len && head < params.n_heads) {
                    const ulong part_slot = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                    out[part_slot * 256ul + (ulong)d] = cT_o[i];
                }
            }
        }
    } else {
        if (lane16 == 0u) {
            #pragma clang loop unroll(full)
            for (uint p = 0u; p < 2u; ++p) {
                const uint r = simd_id + (p * 2u + half_id) * 8u;
                sh.inv_l_tg[r] = (l_h[p] > 0.0f) ? (1.0f / l_h[p]) : 0.0f;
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
                const uint q_idx = q_tg_start + q_local;
                const uint head = h_base + h_local;
                if (r < active_rows && q_idx < params.q_len && head < params.n_heads) {
                    const ulong q_base = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * 256ul;
                    out[q_base + (ulong)d] = cT_o[i] * sh.inv_l_tg[r];
                }
            }
        }
    }
#endif
}

kernel void qwen38_dense_sdpa_prefill_gqa32_nax_f32(
    device const float* q [[buffer(0)]],
    device const float* k_fine [[buffer(1)]],
    device const float* v_fine [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant BlockSparseSdpaParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Gqa32NaxShared sh;
    qwen38_dense_sdpa_gqa32_nax_impl<0, false>(
        q, k_fine, v_fine, nullptr, nullptr, nullptr, nullptr, out, nullptr, params, sh,
        tg_id.x, tg_id.y, 0u, 1u, simd_lane, simd_id);
}

kernel void qwen38_dense_sdpa_prefill_gqa32_nax_i8(
    device const float* q [[buffer(0)]],
    device const char* k_fine [[buffer(1)]],
    device const char* v_fine [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant BlockSparseSdpaParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Gqa32NaxShared sh;
    qwen38_dense_sdpa_gqa32_nax_impl<1, false>(
        q, nullptr, nullptr, k_fine, v_fine, k_scales, v_scales, out, nullptr, params, sh,
        tg_id.x, tg_id.y, 0u, 1u, simd_lane, simd_id);
}

kernel void qwen38_dense_sdpa_verify_gqa32_splitk_nax_f32(
    device const float* q [[buffer(0)]],
    device const float* k_fine [[buffer(1)]],
    device const float* v_fine [[buffer(2)]],
    device float* partial_out [[buffer(3)]],
    device float* partial_ml [[buffer(4)]],
    constant BlockSparseSdpaParams& params [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Gqa32NaxShared sh;
    qwen38_dense_sdpa_gqa32_nax_impl<0, true>(
        q, k_fine, v_fine, nullptr, nullptr, nullptr, nullptr, partial_out, partial_ml, params, sh,
        tg_id.x, tg_id.z, tg_id.y, max(1u, params._pad0), simd_lane, simd_id);
}

kernel void qwen38_dense_sdpa_verify_gqa32_splitk_nax_i8(
    device const float* q [[buffer(0)]],
    device const char* k_fine [[buffer(1)]],
    device const char* v_fine [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    device float* partial_ml [[buffer(6)]],
    constant BlockSparseSdpaParams& params [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Gqa32NaxShared sh;
    qwen38_dense_sdpa_gqa32_nax_impl<1, true>(
        q, nullptr, nullptr, k_fine, v_fine, k_scales, v_scales, partial_out, partial_ml, params, sh,
        tg_id.x, tg_id.z, tg_id.y, max(1u, params._pad0), simd_lane, simd_id);
}

kernel void qwen38_dense_sdpa_prefill_fast_splitk_f32(
    device const float* q [[buffer(0)]],
    device const float* k_fine [[buffer(1)]],
    device const float* v_fine [[buffer(2)]],
    device float* partial_out [[buffer(3)]],
    device float* partial_ml [[buffer(4)]],
    constant BlockSparseSdpaParams& params [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256FastShared sh;
    qwen38_block_sparse_sdpa_prefill_fast_impl<0, true, true>(
        q, k_fine, v_fine, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, partial_out, partial_ml, params, sh,
        tg_id.x, tg_id.z, tg_id.y, max(1u, params._pad0), simd_lane, simd_id);
}

kernel void qwen38_dense_sdpa_prefill_fast_splitk_i8(
    device const float* q [[buffer(0)]],
    device const char* k_fine [[buffer(1)]],
    device const char* v_fine [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    device float* partial_ml [[buffer(6)]],
    constant BlockSparseSdpaParams& params [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256FastShared sh;
    qwen38_block_sparse_sdpa_prefill_fast_impl<1, true, true>(
        q, nullptr, nullptr, k_fine, v_fine, k_scales, v_scales, nullptr, nullptr,
        nullptr, nullptr, partial_out, partial_ml, params, sh,
        tg_id.x, tg_id.z, tg_id.y, max(1u, params._pad0), simd_lane, simd_id);
}

kernel void qwen38_dense_sdpa_prefill_fast_splitk_q4(
    device const float* q [[buffer(0)]],
    device const Q4Group32* k_fine [[buffer(1)]],
    device const Q4Group32* v_fine [[buffer(2)]],
    device float* partial_out [[buffer(3)]],
    device float* partial_ml [[buffer(4)]],
    constant BlockSparseSdpaParams& params [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256FastShared sh;
    qwen38_block_sparse_sdpa_prefill_fast_impl<2, true, true>(
        q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, k_fine, v_fine,
        nullptr, nullptr, partial_out, partial_ml, params, sh,
        tg_id.x, tg_id.z, tg_id.y, max(1u, params._pad0), simd_lane, simd_id);
}

// ---------------------------------------------------------------------------
// 23d. Split-KV Block-Sparse SDPA Decode (S=4 splits -> 96 TGs for H=24!)
//      + Online-Softmax Merge Kernel (1 TG/head, zero barriers, exact FP32).
//      Reuses BlockSparseSdpaParams with `_pad0` = `num_splits`.
// ---------------------------------------------------------------------------
template <int KV_FMT, bool DENSE = false>
static inline void qwen38_block_sparse_sdpa_decode_splitk_impl(
    device const float* q,
    device const float* k_f32,
    device const float* v_f32,
    device const char* k_i8,
    device const char* v_i8,
    device const float* k_scales,
    device const float* v_scales,
    device const Q4Group32* k_q4,
    device const Q4Group32* v_q4,
    device const uint* selected_blocks,
    device const uint* num_selected,
    device float* partial_out,
    device float* partial_ml,
    constant BlockSparseSdpaParams& p,
    threadgroup BlockSparseDecodeShared& sh,
    uint3 tg_id,
    uint simd_lane,
    uint simd_id,
    uint simd_groups)
{
    const uint head = tg_id.x;
    const uint split_id = tg_id.y;
    const uint q_idx = tg_id.z;
    const uint num_splits = max(1u, p._pad0);
    if (head >= p.n_heads || split_id >= num_splits || q_idx >= p.q_len || p.head_dim == 0u || p.head_dim > 256u) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint kv_head = head / gqa;
    const uint q_pos = p.q_pos_offset + q_idx;
    const uint valid_kv = min(p.kv_len, q_pos + 1u);
    const uint slot_idx = q_idx * p.n_heads + head;
    const uint n_sel = DENSE
        ? ((valid_kv + p.block_size - 1u) / p.block_size)
        : num_selected[slot_idx];
    device const uint* sel_ptr = DENSE
        ? nullptr
        : (selected_blocks + (ulong)slot_idx * (ulong)p.max_selected);

    const uint blk_per_split = (n_sel + num_splits - 1u) / num_splits;
    const uint sb_begin = split_id * blk_per_split;
    const uint sb_end = min(n_sel, sb_begin + blk_per_split);

    const ulong part_slot = (ulong)slot_idx * (ulong)num_splits + (ulong)split_id;
    const ulong part_out_base = part_slot * (ulong)p.head_dim;

    if (sb_begin >= sb_end) {
        if (simd_id == 0u && simd_lane == 0u) {
            partial_ml[part_slot * 2ul + 0ul] = -FLT_MAX;
            partial_ml[part_slot * 2ul + 1ul] = 0.0f;
        }
        const uint lid = simd_id * 32u + simd_lane;
        if (lid < p.head_dim) {
            partial_out[part_out_base + lid] = 0.0f;
        }
        return;
    }

    const ulong q_base = ((ulong)q_idx * (ulong)p.n_heads + (ulong)head) * (ulong)p.head_dim;
    const ulong head_tok_base = (ulong)kv_head * (ulong)p.max_seq;
    const uint num_chunks = (p.head_dim + 31u) >> 5;

    const float q_scale_log2 = p.scale * M_LOG2E_F;
    float q_reg[8];
    float acc[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        q_reg[c] = (d < p.head_dim) ? (q[q_base + d] * q_scale_log2) : 0.0f;
        acc[c] = 0.0f;
    }

    float sg_max = -FLT_MAX;
    float sg_sum = 0.0f;
    bool sg_active = false;

    for (uint sb = sb_begin; sb < sb_end; ++sb) {
        const uint blk = DENSE ? sb : sel_ptr[sb];
        const uint blk_start = blk * p.block_size;
        if (blk_start >= valid_kv) continue;
        const uint blk_end = min(blk_start + p.block_size, valid_kv);

        for (uint tp = blk_start + simd_id; tp < blk_end; tp += simd_groups) {
            const ulong tok_idx = head_tok_base + (ulong)tp;
            float partial = 0.0f;
            float v_val[8];
            float k_scale = 1.0f;
            float v_scale = 1.0f;

            if (KV_FMT == 0) {
                const ulong kv_base = tok_idx * (ulong)p.head_dim;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < p.head_dim) {
                        partial += q_reg[c] * k_f32[kv_base + d];
                        v_val[c] = v_f32[kv_base + d];
                    } else {
                        v_val[c] = 0.0f;
                    }
                }
            } else if (KV_FMT == 1) {
                const ulong kv_base = tok_idx * (ulong)p.head_dim;
                k_scale = k_scales[tok_idx];
                v_scale = v_scales[tok_idx];
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < p.head_dim) {
                        partial += q_reg[c] * (float)k_i8[kv_base + d];
                        v_val[c] = (float)v_i8[kv_base + d];
                    } else {
                        v_val[c] = 0.0f;
                    }
                }
            } else {
                const ulong grp_base = tok_idx * (ulong)p.num_groups;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < p.head_dim) {
                        const float kv = dequant_q4_elem(&k_q4[grp_base + c], simd_lane);
                        partial += q_reg[c] * kv;
                        v_val[c] = dequant_q4_elem(&v_q4[grp_base + c], simd_lane);
                    } else {
                        v_val[c] = 0.0f;
                    }
                }
            }

            const float score = (KV_FMT == 1) ? (simd_sum(partial) * k_scale) : simd_sum(partial);
            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) {
                    acc[c] = (KV_FMT == 1) ? (v_val[c] * v_scale) : v_val[c];
                }
                sg_active = true;
            } else {
                // Branchless single-exp2 online softmax: preserves ILP across chunks.
                const float diff = score - sg_max;
                const float e = exp2(-fabs(diff));
                const bool gt = (diff > 0.0f);
                const float rescale = gt ? e : 1.0f;
                const float weight = gt ? 1.0f : e;
                const float w_v = (KV_FMT == 1) ? (weight * v_scale) : weight;
                sg_sum = fma(sg_sum, rescale, weight);
                for (uint c = 0u; c < num_chunks; ++c) {
                    acc[c] = fma(w_v, v_val[c], acc[c] * rescale);
                }
                sg_max = gt ? score : sg_max;
            }
        }
    }

    if (simd_lane == 0u) {
        sh.tg_max[simd_id] = sg_max;
        sh.tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        float g_max = -FLT_MAX;
        bool any = false;
        for (uint s = 0u; s < simd_groups; ++s) {
            if (sh.tg_sum[s] > 0.0f) {
                g_max = any ? max(g_max, sh.tg_max[s]) : sh.tg_max[s];
                any = true;
            }
        }
        float g_sum = 0.0f;
        for (uint s = 0u; s < simd_groups; ++s) {
            if (sh.tg_sum[s] > 0.0f) {
                const float f = exp2(sh.tg_max[s] - g_max);
                sh.tg_factor[s] = f;
                g_sum += sh.tg_sum[s] * f;
            } else {
                sh.tg_factor[s] = 0.0f;
            }
        }
        // Convert max log-score back to natural-log units for `qwen38_block_sparse_splitk_merge`.
        partial_ml[part_slot * 2ul + 0ul] = any ? (g_max * M_LN2_F) : -FLT_MAX;
        partial_ml[part_slot * 2ul + 1ul] = g_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float my_factor = sh.tg_factor[simd_id];
    for (uint c = 0u; c < num_chunks; ++c) {
        sh.tg_acc[simd_id][simd_lane] = acc[c] * my_factor;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const uint d = c * 32u + simd_lane;
            if (d < p.head_dim) {
                float total = 0.0f;
                for (uint s = 0u; s < simd_groups; ++s) total += sh.tg_acc[s][simd_lane];
                partial_out[part_out_base + d] = total;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen38_block_sparse_sdpa_decode_splitk_f32(
    device const float* q [[buffer(0)]],
    device const float* k_fine [[buffer(1)]],
    device const float* v_fine [[buffer(2)]],
    device const uint* selected_blocks [[buffer(3)]],
    device const uint* num_selected [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    device float* partial_ml [[buffer(6)]],
    constant BlockSparseSdpaParams& p [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    threadgroup BlockSparseDecodeShared sh;
    qwen38_block_sparse_sdpa_decode_splitk_impl<0>(
        q, k_fine, v_fine, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        selected_blocks, num_selected, partial_out, partial_ml, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen38_block_sparse_sdpa_decode_splitk_i8(
    device const float* q [[buffer(0)]],
    device const char* k_fine [[buffer(1)]],
    device const char* v_fine [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device const uint* selected_blocks [[buffer(5)]],
    device const uint* num_selected [[buffer(6)]],
    device float* partial_out [[buffer(7)]],
    device float* partial_ml [[buffer(8)]],
    constant BlockSparseSdpaParams& p [[buffer(9)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    threadgroup BlockSparseDecodeShared sh;
    qwen38_block_sparse_sdpa_decode_splitk_impl<1>(
        q, nullptr, nullptr, k_fine, v_fine, k_scales, v_scales, nullptr, nullptr,
        selected_blocks, num_selected, partial_out, partial_ml, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen38_block_sparse_sdpa_decode_splitk_q4(
    device const float* q [[buffer(0)]],
    device const Q4Group32* k_fine [[buffer(1)]],
    device const Q4Group32* v_fine [[buffer(2)]],
    device const uint* selected_blocks [[buffer(3)]],
    device const uint* num_selected [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    device float* partial_ml [[buffer(6)]],
    constant BlockSparseSdpaParams& p [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    threadgroup BlockSparseDecodeShared sh;
    qwen38_block_sparse_sdpa_decode_splitk_impl<2>(
        q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, k_fine, v_fine,
        selected_blocks, num_selected, partial_out, partial_ml, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen38_dense_sdpa_decode_splitk_f32(
    device const float* q [[buffer(0)]],
    device const float* k_fine [[buffer(1)]],
    device const float* v_fine [[buffer(2)]],
    device float* partial_out [[buffer(3)]],
    device float* partial_ml [[buffer(4)]],
    constant BlockSparseSdpaParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    threadgroup BlockSparseDecodeShared sh;
    qwen38_block_sparse_sdpa_decode_splitk_impl<0, true>(
        q, k_fine, v_fine, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, partial_out, partial_ml, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

struct DenseDecodeGqaI8Shared {
    float q_tg[8][256];     // 8 KiB — reused as tg_acc[sg][256] in epilogue
    float tg_max[8][8];     // [gh][sg]
    float tg_sum[8][8];     // [gh][sg]
    float tg_factor[8][8];  // [gh][sg]
    float tg_inv_gsum[8];   // [gh]
};

template <uint MAX_GQA>
static inline void qwen38_dense_sdpa_decode_gqa_splitk_i8_impl(
    device const float* q,
    device const char* k_fine,
    device const char* v_fine,
    device const float* k_scales,
    device const float* v_scales,
    device float* out_or_partial,
    device float* partial_ml,
    constant BlockSparseSdpaParams& p,
    threadgroup DenseDecodeGqaI8Shared& sh,
    uint3 tg_id,
    uint simd_lane,
    uint simd_id,
    uint simd_groups,
    uint gqa)
{
    const uint kv_head = tg_id.x;
    const uint split_id = tg_id.y;
    const uint q_idx = tg_id.z;
    const uint num_splits = max(1u, p._pad0);
    if (kv_head >= p.n_kv_heads || split_id >= num_splits || q_idx >= p.q_len || p.head_dim != 256u) return;

    const uint h_base = kv_head * gqa;
    const uint lid = simd_id * 32u + simd_lane;
    const uint q_pos = p.q_pos_offset + q_idx;
    const uint valid_kv = min(p.kv_len, q_pos + 1u);
    const uint toks_per_split = (valid_kv + num_splits - 1u) / num_splits;
    const uint t_begin = split_id * toks_per_split;
    const uint t_end = min(valid_kv, t_begin + toks_per_split);

    if (t_begin >= t_end) {
        if (num_splits > 1u && simd_id == 0u && simd_lane < gqa) {
            const ulong slot_idx = (ulong)q_idx * (ulong)p.n_heads + (ulong)(h_base + simd_lane);
            const ulong part_slot = slot_idx * (ulong)num_splits + (ulong)split_id;
            partial_ml[part_slot * 2ul + 0ul] = -FLT_MAX;
            partial_ml[part_slot * 2ul + 1ul] = 0.0f;
        }
        for (uint gh = 0u; gh < gqa; ++gh) {
            const ulong slot_idx = (ulong)q_idx * (ulong)p.n_heads + (ulong)(h_base + gh);
            const ulong dst_base = (num_splits == 1u)
                ? (slot_idx * 256ul)
                : ((slot_idx * (ulong)num_splits + (ulong)split_id) * 256ul);
            out_or_partial[dst_base + lid] = 0.0f;
        }
        return;
    }

    // 1. Collaboratively load all `gqa` query heads [gqa, 256] * scale into sh.q_tg
    const float q_scale_log2 = p.scale * M_LOG2E_F;
    for (uint gh = 0u; gh < gqa; ++gh) {
        const ulong q_base = ((ulong)q_idx * (ulong)p.n_heads + (ulong)(h_base + gh)) * 256ul;
        sh.q_tg[gh][lid] = q[q_base + lid] * q_scale_log2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 acc_a[MAX_GQA];
    float4 acc_b[MAX_GQA];
    float sg_max[MAX_GQA];
    float sg_sum[MAX_GQA];
    #pragma clang loop unroll(full)
    for (uint gh = 0u; gh < MAX_GQA; ++gh) {
        acc_a[gh] = float4(0.0f);
        acc_b[gh] = float4(0.0f);
        sg_max[gh] = -FLT_MAX;
        sg_sum[gh] = 0.0f;
    }
    const ulong head_tok_base = (ulong)kv_head * (ulong)p.max_seq;
    uint tp = t_begin + simd_id;
    const bool sg_active = (tp < t_end);
    if (sg_active) {
        const ulong tok_idx = head_tok_base + (ulong)tp;
        const ulong kv_base = tok_idx * 256ul;
        const float ks = k_scales[tok_idx];
        const float vs = v_scales[tok_idx];
        device const packed_char4* k4 = reinterpret_cast<device const packed_char4*>(k_fine + kv_base);
        device const packed_char4* v4 = reinterpret_cast<device const packed_char4*>(v_fine + kv_base);
        const float4 ka = float4(char4(k4[simd_lane]));
        const float4 kb = float4(char4(k4[32u + simd_lane]));
        const float4 va = float4(char4(v4[simd_lane]));
        const float4 vb = float4(char4(v4[32u + simd_lane]));
        const float4 va_s = va * vs;
        const float4 vb_s = vb * vs;
        #pragma clang loop unroll(full)
        for (uint gh = 0u; gh < MAX_GQA; ++gh) {
            if (gh < gqa) {
                const float4 qa = *reinterpret_cast<threadgroup const float4*>(&sh.q_tg[gh][simd_lane * 4u]);
                const float4 qb = *reinterpret_cast<threadgroup const float4*>(&sh.q_tg[gh][128u + simd_lane * 4u]);
                sg_max[gh] = simd_sum(dot(qa, ka) + dot(qb, kb)) * ks;
                sg_sum[gh] = 1.0f;
                acc_a[gh] = va_s;
                acc_b[gh] = vb_s;
            }
        }
        tp += simd_groups;
    }

    for (; tp < t_end; tp += simd_groups) {
        const ulong tok_idx = head_tok_base + (ulong)tp;
        const ulong kv_base = tok_idx * 256ul;
        const float ks = k_scales[tok_idx];
        const float vs = v_scales[tok_idx];
        device const packed_char4* k4 = reinterpret_cast<device const packed_char4*>(k_fine + kv_base);
        device const packed_char4* v4 = reinterpret_cast<device const packed_char4*>(v_fine + kv_base);
        const float4 ka = float4(char4(k4[simd_lane]));
        const float4 kb = float4(char4(k4[32u + simd_lane]));
        const float4 va = float4(char4(v4[simd_lane]));
        const float4 vb = float4(char4(v4[32u + simd_lane]));

        #pragma clang loop unroll(full)
        for (uint gh = 0u; gh < MAX_GQA; ++gh) {
            if (gh < gqa) {
                const float4 qa = *reinterpret_cast<threadgroup const float4*>(&sh.q_tg[gh][simd_lane * 4u]);
                const float4 qb = *reinterpret_cast<threadgroup const float4*>(&sh.q_tg[gh][128u + simd_lane * 4u]);
                const float score = simd_sum(dot(qa, ka) + dot(qb, kb)) * ks;
                const float diff = score - sg_max[gh];
                const float e = exp2(-fabs(diff));
                const bool gt = (diff > 0.0f);
                const float rescale = gt ? e : 1.0f;
                const float weight = gt ? 1.0f : e;
                const float w_v = weight * vs;
                sg_sum[gh] = fma(sg_sum[gh], rescale, weight);
                acc_a[gh] = fma(w_v, va, acc_a[gh] * rescale);
                acc_b[gh] = fma(w_v, vb, acc_b[gh] * rescale);
                sg_max[gh] = gt ? score : sg_max[gh];
            }
        }
    }

    if (simd_lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint gh = 0u; gh < MAX_GQA; ++gh) {
            if (gh < gqa) {
                sh.tg_max[gh][simd_id] = sg_max[gh];
                sh.tg_sum[gh][simd_id] = sg_active ? sg_sum[gh] : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane < gqa) {
        const uint gh = simd_lane;
        float g_max = -FLT_MAX;
        bool any = false;
        for (uint s = 0u; s < simd_groups; ++s) {
            if (sh.tg_sum[gh][s] > 0.0f) {
                g_max = any ? max(g_max, sh.tg_max[gh][s]) : sh.tg_max[gh][s];
                any = true;
            }
        }
        float g_sum = 0.0f;
        for (uint s = 0u; s < simd_groups; ++s) {
            if (sh.tg_sum[gh][s] > 0.0f) {
                const float f = exp2(sh.tg_max[gh][s] - g_max);
                sh.tg_factor[gh][s] = f;
                g_sum += sh.tg_sum[gh][s] * f;
            } else {
                sh.tg_factor[gh][s] = 0.0f;
            }
        }
        sh.tg_inv_gsum[gh] = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        if (num_splits > 1u) {
            const ulong slot_idx = (ulong)q_idx * (ulong)p.n_heads + (ulong)(h_base + gh);
            const ulong part_slot = slot_idx * (ulong)num_splits + (ulong)split_id;
            // Convert max log-score back to natural-log units for `qwen38_block_sparse_splitk_merge`.
            partial_ml[part_slot * 2ul + 0ul] = any ? (g_max * M_LN2_F) : -FLT_MAX;
            partial_ml[part_slot * 2ul + 1ul] = g_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reuse sh.q_tg[sg][256] to reduce each query head in parallel across all 256 threads
    for (uint gh = 0u; gh < gqa; ++gh) {
        const float f = sh.tg_factor[gh][simd_id];
        *reinterpret_cast<threadgroup float4*>(&sh.q_tg[simd_id][simd_lane * 4u]) = acc_a[gh] * f;
        *reinterpret_cast<threadgroup float4*>(&sh.q_tg[simd_id][128u + simd_lane * 4u]) = acc_b[gh] * f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float total = 0.0f;
        for (uint s = 0u; s < simd_groups; ++s) {
            total += sh.q_tg[s][lid];
        }
        const ulong slot_idx = (ulong)q_idx * (ulong)p.n_heads + (ulong)(h_base + gh);
        if (num_splits == 1u) {
            out_or_partial[slot_idx * 256ul + lid] = total * sh.tg_inv_gsum[gh];
        } else {
            const ulong part_slot = slot_idx * (ulong)num_splits + (ulong)split_id;
            out_or_partial[part_slot * 256ul + lid] = total;
        }
        if (gh + 1u < gqa) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void qwen38_dense_sdpa_decode_gqa6_splitk_i8(
    device const float* q [[buffer(0)]],
    device const char* k_fine [[buffer(1)]],
    device const char* v_fine [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float* partial_ml [[buffer(6)]],
    constant BlockSparseSdpaParams& p [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    threadgroup DenseDecodeGqaI8Shared sh;
    const uint gqa = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 0u;
    if (gqa == 6u) {
        qwen38_dense_sdpa_decode_gqa_splitk_i8_impl<6u>(
            q, k_fine, v_fine, k_scales, v_scales, out_or_partial, partial_ml, p, sh,
            tg_id, simd_lane, simd_id, simd_groups, 6u);
    } else if (gqa > 0u && gqa <= 8u) {
        qwen38_dense_sdpa_decode_gqa_splitk_i8_impl<8u>(
            q, k_fine, v_fine, k_scales, v_scales, out_or_partial, partial_ml, p, sh,
            tg_id, simd_lane, simd_id, simd_groups, gqa);
    }
}

kernel void qwen38_dense_sdpa_decode_splitk_i8(
    device const float* q [[buffer(0)]],
    device const char* k_fine [[buffer(1)]],
    device const char* v_fine [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    device float* partial_ml [[buffer(6)]],
    constant BlockSparseSdpaParams& p [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    threadgroup BlockSparseDecodeShared sh;
    qwen38_block_sparse_sdpa_decode_splitk_impl<1, true>(
        q, nullptr, nullptr, k_fine, v_fine, k_scales, v_scales, nullptr, nullptr,
        nullptr, nullptr, partial_out, partial_ml, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen38_dense_sdpa_decode_splitk_q4(
    device const float* q [[buffer(0)]],
    device const Q4Group32* k_fine [[buffer(1)]],
    device const Q4Group32* v_fine [[buffer(2)]],
    device float* partial_out [[buffer(3)]],
    device float* partial_ml [[buffer(4)]],
    constant BlockSparseSdpaParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]])
{
    threadgroup BlockSparseDecodeShared sh;
    qwen38_block_sparse_sdpa_decode_splitk_impl<2, true>(
        q, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, k_fine, v_fine,
        nullptr, nullptr, partial_out, partial_ml, p, sh, tg_id, simd_lane, simd_id, simd_groups);
}

kernel void qwen38_block_sparse_splitk_merge(
    device const float* partial_out [[buffer(0)]],
    device const float* partial_ml [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant BlockSparseSdpaParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    const uint d = lid;
    const uint num_splits = max(1u, p._pad0);
    if (head >= p.n_heads || q_idx >= p.q_len || d >= p.head_dim) return;

    const uint slot_idx = q_idx * p.n_heads + head;
    const ulong ml_base = (ulong)slot_idx * (ulong)num_splits * 2ul;

    float g_max = -FLT_MAX;
    bool any = false;
    for (uint s = 0u; s < num_splits; ++s) {
        const float ls = partial_ml[ml_base + (ulong)s * 2ul + 1ul];
        if (ls > 0.0f) {
            const float ms = partial_ml[ml_base + (ulong)s * 2ul + 0ul];
            g_max = any ? max(g_max, ms) : ms;
            any = true;
        }
    }

    float g_sum = 0.0f;
    float acc = 0.0f;
    for (uint s = 0u; s < num_splits; ++s) {
        const float ls = partial_ml[ml_base + (ulong)s * 2ul + 1ul];
        if (ls > 0.0f) {
            const float ms = partial_ml[ml_base + (ulong)s * 2ul + 0ul];
            const float f = exp2((ms - g_max) * M_LOG2E_F);
            g_sum += ls * f;
            const ulong part_idx = ((ulong)slot_idx * (ulong)num_splits + (ulong)s) * (ulong)p.head_dim + (ulong)d;
            acc = fma(partial_out[part_idx], f, acc);
        }
    }

    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    out[(ulong)slot_idx * (ulong)p.head_dim + (ulong)d] = acc * inv_sum;
}

kernel void qwen38_zero_f32(
    device float* dst [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    const uint base = gid * 4u;
    if (base + 3u < count) {
        *(device float4*)(dst + base) = float4(0.0f);
    } else {
        for (uint i = base; i < count; ++i) dst[i] = 0.0f;
    }
}

// ============================================================================
// GPU Verify Penalties + Spill-Free Split-V Top-K (eliminates 15.9 MB CPU readback!)
// ============================================================================

struct Q38PenEntry {
    uint token_id;
    uint count_and_prompt; // bit 31 = in_prompt, bits 0..30 = gen_count
};

struct Q38DraftPenEntry {
    uint row;
    uint token_id;
    uint count_and_prompt;
    uint _pad;
};

struct Q38ApplyPenaltiesParams {
    uint m;
    uint vocab_size;
    uint num_base;
    uint num_draft;
    float rep_penalty;
    float pres_penalty;
    float freq_penalty;
    uint _pad;
};

static inline void q38_apply_penalty_scalar(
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

kernel void qwen38_apply_penalties_verify_f32(
    device float* logits                        [[buffer(0)]],
    device const Q38PenEntry* base_entries      [[buffer(1)]],
    device const Q38DraftPenEntry* draft_ents   [[buffer(2)]],
    constant Q38ApplyPenaltiesParams& p         [[buffer(3)]],
    uint gid                                    [[thread_position_in_grid]])
{
    const uint total_base = p.num_base * p.m;
    if (gid < total_base) {
        const uint row = gid / p.num_base;
        const uint bi = gid - row * p.num_base;
        const Q38PenEntry e = base_entries[bi];
        if (e.token_id < p.vocab_size) {
            q38_apply_penalty_scalar(
                logits + (ulong)row * (ulong)p.vocab_size + (ulong)e.token_id,
                e.count_and_prompt,
                p.rep_penalty,
                p.pres_penalty,
                p.freq_penalty);
        }
    }
    if (gid < p.num_draft) {
        const Q38DraftPenEntry de = draft_ents[gid];
        if (de.row < p.m && de.token_id < p.vocab_size) {
            q38_apply_penalty_scalar(
                logits + (ulong)de.row * (ulong)p.vocab_size + (ulong)de.token_id,
                de.count_and_prompt,
                p.rep_penalty,
                p.pres_penalty,
                p.freq_penalty);
        }
    }
}

struct Q38TopKSplitVParams {
    uint m;
    uint vocab_size;
    uint top_k;      // 1..128
    uint num_splits; // 8
};

static inline void q38_bitonic_sort_256(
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

static inline void q38_bitonic_sort_512(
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

static inline void q38_bitonic_sort_1024(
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

kernel void qwen38_topk_splitv_stage1_f32(
    device const float* logits      [[buffer(0)]],
    device uint* part_ids           [[buffer(1)]], // [m, num_splits, top_k]
    device float* part_vals         [[buffer(2)]], // [m, num_splits, top_k]
    device uint* part_flags         [[buffer(3)]], // [m, num_splits]
    constant Q38TopKSplitVParams& p [[buffer(4)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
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

    const ulong row_base = (ulong)row * (ulong)p.vocab_size;
    device const float* src = logits + row_base;
    const bool vec4_ok = ((row_base & 3ul) == 0ul);

    float t_max_v = -INFINITY;
    uint t_max_id = 0xffffffffu;
    uint local_nf = 0u;
    if (vec4_ok) {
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
    } else {
        for (uint v = v_beg + tid; v < v_end; v += 256u) {
            const float lv = src[v];
            if (!isfinite(lv)) {
                local_nf = 1u;
            } else if (lv > t_max_v || (lv == t_max_v && v < t_max_id)) {
                t_max_v = lv;
                t_max_id = v;
            }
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
    q38_bitonic_sort_256(cand_v, cand_id, tid);

    const uint k_bound = min(K, min(256u, v_end - v_beg));
    const float cutoff_v = cand_v[k_bound - 1u];
    const uint cutoff_id = cand_id[k_bound - 1u];

    if (tid == 0u) atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (vec4_ok) {
        const uint n4_beg = v_beg >> 2;
        const uint n4_end = v_end >> 2;
        device const float4* src4 = reinterpret_cast<device const float4*>(src);
        for (uint i = n4_beg + tid; i < n4_end; i += 256u) {
            const float4 lv = src4[i];
            if (max(max(lv.x, lv.y), max(lv.z, lv.w)) >= cutoff_v) {
                const uint c = i << 2;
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
    } else {
        for (uint v = v_beg + tid; v < v_end; v += 256u) {
            const float lv = src[v];
            if (lv > cutoff_v || (lv == cutoff_v && v <= cutoff_id)) {
                const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                if (idx < 1024u) { cand_v[idx] = lv; cand_id[idx] = v; }
            }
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
        q38_bitonic_sort_512(cand_v, cand_id, tid);
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint idx = tid + j * 256u;
            if (idx >= total_cands) { cand_v[idx] = -INFINITY; cand_id[idx] = 0xffffffffu; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q38_bitonic_sort_1024(cand_v, cand_id, tid);
    }

    if (tid < K) {
        part_ids[out_base + tid] = cand_id[tid];
        part_vals[out_base + tid] = cand_v[tid];
    }
}

kernel void qwen38_topk_splitv_stage2_f32(
    device const uint* part_ids     [[buffer(0)]], // [m, num_splits, top_k]
    device const float* part_vals   [[buffer(1)]], // [m, num_splits, top_k]
    device const uint* part_flags   [[buffer(2)]], // [m, num_splits]
    device uint* out_ids            [[buffer(3)]], // [m, top_k]
    device float* out_vals          [[buffer(4)]], // [m, top_k]
    device uint* out_flags          [[buffer(5)]], // [m]
    constant Q38TopKSplitVParams& p [[buffer(6)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]])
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
        q38_bitonic_sort_512(cand_v, cand_id, tid);
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint idx = tid + j * 256u;
            cand_v[idx] = (idx < total) ? part_vals[in_base + idx] : -INFINITY;
            cand_id[idx] = (idx < total) ? part_ids[in_base + idx] : 0xffffffffu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q38_bitonic_sort_1024(cand_v, cand_id, tid);
    }

    if (tid < K) {
        out_ids[out_base + tid] = cand_id[tid];
        out_vals[out_base + tid] = cand_v[tid];
    }
}

// ============================================================================
// Split-V GPU Top-K + Full-Vocab `sum_exp(inv_temp * (z - max_z))`
// Eliminates full-vocab CPU logit scans for `top_p < 1.0` / `min_p > 0.0`!
// ============================================================================

struct Q38TopKSplitVStatsParams {
    uint m;
    uint vocab_size;
    uint top_k;      // 1..128
    uint num_splits; // 8
    float inv_temp;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void qwen38_topk_splitv_stats_stage1_f32(
    device const float* logits           [[buffer(0)]],
    device uint* part_ids                [[buffer(1)]],
    device float* part_vals              [[buffer(2)]],
    device uint* part_flags              [[buffer(3)]],
    device float* part_max               [[buffer(4)]],
    device float* part_sum_exp           [[buffer(5)]],
    constant Q38TopKSplitVStatsParams& p [[buffer(6)]],
    uint2 tg_id                          [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint simd_lane                       [[thread_index_in_simdgroup]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]])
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

    const ulong row_base = (ulong)row * (ulong)p.vocab_size;
    device const float* src = logits + row_base;
    const bool vec4_ok = ((row_base & 3ul) == 0ul);

    float t_max_v = -INFINITY;
    uint t_max_id = 0xffffffffu;
    uint local_nf = 0u;
    if (vec4_ok) {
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
    } else {
        for (uint v = v_beg + tid; v < v_end; v += 256u) {
            const float lv = src[v];
            if (!isfinite(lv)) {
                local_nf = 1u;
            } else if (lv > t_max_v || (lv == t_max_v && v < t_max_id)) {
                t_max_v = lv;
                t_max_id = v;
            }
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
    q38_bitonic_sort_256(cand_v, cand_id, tid);

    const uint k_bound = min(K, min(256u, v_end - v_beg));
    const float split_max = cand_v[0];
    const float cutoff_v = cand_v[k_bound - 1u];
    const uint cutoff_id = cand_id[k_bound - 1u];

    if (tid == 0u) atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_temp_log2e = p.inv_temp * M_LOG2E_F;
    float local_se = 0.0f;
    if (vec4_ok) {
        const uint n4_beg = v_beg >> 2;
        const uint n4_end = v_end >> 2;
        device const float4* src4 = reinterpret_cast<device const float4*>(src);
        for (uint i = n4_beg + tid; i < n4_end; i += 256u) {
            const float4 lv = src4[i];
            const float4 ex = exp2((lv - split_max) * inv_temp_log2e);
            local_se += (ex.x + ex.y) + (ex.z + ex.w);
            if (max(max(lv.x, lv.y), max(lv.z, lv.w)) >= cutoff_v) {
                const uint c = i << 2;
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
            local_se += exp2((lv - split_max) * inv_temp_log2e);
            if (lv > cutoff_v || (lv == cutoff_v && v <= cutoff_id)) {
                const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                if (idx < 1024u) { cand_v[idx] = lv; cand_id[idx] = v; }
            }
        }
    } else {
        for (uint v = v_beg + tid; v < v_end; v += 256u) {
            const float lv = src[v];
            local_se += exp2((lv - split_max) * inv_temp_log2e);
            if (lv > cutoff_v || (lv == cutoff_v && v <= cutoff_id)) {
                const uint idx = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);
                if (idx < 1024u) { cand_v[idx] = lv; cand_id[idx] = v; }
            }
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
        q38_bitonic_sort_512(cand_v, cand_id, tid);
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint idx = tid + j * 256u;
            if (idx >= total_cands) { cand_v[idx] = -INFINITY; cand_id[idx] = 0xffffffffu; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q38_bitonic_sort_1024(cand_v, cand_id, tid);
    }

    if (tid < K) {
        part_ids[out_base + tid] = cand_id[tid];
        part_vals[out_base + tid] = cand_v[tid];
    }
}

kernel void qwen38_topk_splitv_stats_stage2_f32(
    device const uint* part_ids          [[buffer(0)]],
    device const float* part_vals        [[buffer(1)]],
    device const uint* part_flags        [[buffer(2)]],
    device const float* part_max         [[buffer(3)]],
    device const float* part_sum_exp     [[buffer(4)]],
    device uint* out_ids                 [[buffer(5)]],
    device float* out_vals               [[buffer(6)]],
    device uint* out_flags               [[buffer(7)]],
    device float* out_sum_exp            [[buffer(8)]],
    constant Q38TopKSplitVStatsParams& p [[buffer(9)]],
    uint2 tg_id                          [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint simd_lane                       [[thread_index_in_simdgroup]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]])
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
        q38_bitonic_sort_512(cand_v, cand_id, tid);
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint idx = tid + j * 256u;
            cand_v[idx] = (idx < total) ? part_vals[in_base + idx] : -INFINITY;
            cand_id[idx] = (idx < total) ? part_ids[in_base + idx] : 0xffffffffu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q38_bitonic_sort_1024(cand_v, cand_id, tid);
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
// 2-Bit Affine-G64 Coarse LM Head + Exact Top-32 Per-Row INT8 Rescore
// + Single-CB GPU Greedy/Stochastic MTP-N Sampler (3.2x less DRAM per step!)
// ============================================================================

struct Q38Coarse2LmHeadParams {
    uint vocab_size;
    uint d;          // multiple of 64 (5120 for Qwen3.8-27B)
    uint groups;     // d / 64 (80 for Qwen3.8-27B)
    uint top_k;      // <= 32
};

struct Q38MtpSampleStepParams {
    uint top_k_cand;     // <= 32
    uint top_k_out;      // <= 32
    uint step_idx;       // 0..7
    uint is_stochastic;  // 0 = greedy, 1 = stochastic
    float inv_temp;
    float top_p;
    float min_p;
    float u_rand;
};

static inline float q38_dot_f32x16_u4(float4 x0, float4 x1, float4 x2, float4 x3, uint4 w) {
    const char4 c0 = as_type<char4>(w.x);
    const char4 c1 = as_type<char4>(w.y);
    const char4 c2 = as_type<char4>(w.z);
    const char4 c3 = as_type<char4>(w.w);
    return dot(x0, float4(c0)) + dot(x1, float4(c1)) + dot(x2, float4(c2)) + dot(x3, float4(c3));
}

// One-time GPU quantization of per-row INT8 `lm_head` [V, D] -> 2-bit Affine-G64 (~397 MiB @ 248K x 5120).
// Grid: (V, 1, 1), TG: (128, 1, 1) -> 4 SGs, each SG loops over groups of 64.
kernel void qwen38_i8_to_coarse2_g64(
    device const char* lm_w              [[buffer(0)]],
    device const float* lm_s             [[buffer(1)]],
    device uchar* coarse_w               [[buffer(2)]], // [V, D / 4]
    device half2* coarse_sb              [[buffer(3)]], // [V, D / 64]
    constant Q38Coarse2LmHeadParams& p   [[buffer(4)]],
    uint r                               [[threadgroup_position_in_grid]],
    uint simd_lane                       [[thread_index_in_simdgroup]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]])
{
    if (r >= p.vocab_size) return;
    const float row_sc = lm_s[r];
    device const char* src = lm_w + (ulong)r * (ulong)p.d;
    device uchar* dst_w = coarse_w + (ulong)r * (ulong)(p.d >> 2);
    device half2* dst_sb = coarse_sb + (ulong)r * (ulong)p.groups;

    for (uint g = simd_id; g < p.groups; g += 4u) {
        const uint off = g * 64u + simd_lane * 2u;
        const float e0 = (float)src[off + 0u] * row_sc;
        const float e1 = (float)src[off + 1u] * row_sc;
        const float wmin = simd_min(min(e0, e1));
        const float wmax = simd_max(max(e0, e1));
        const float sc = (wmax - wmin) * (1.0f / 3.0f);
        const float inv_sc = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;

        const uint q0 = (uint)clamp((int)rint((e0 - wmin) * inv_sc), 0, 3);
        const uint q1 = (uint)clamp((int)rint((e1 - wmin) * inv_sc), 0, 3);
        const uint q2 = simd_shuffle_xor(q0, 1u);
        const uint q3 = simd_shuffle_xor(q1, 1u);
        if ((simd_lane & 1u) == 0u) {
            dst_w[g * 16u + (simd_lane >> 1)] = (uchar)(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
        }
        if (simd_lane == 0u) {
            dst_sb[g] = half2((half)sc, (half)wmin);
        }
    }
}

// Fused 2-bit Coarse LM Head GEMV + per-SG Top-4 Candidate Extraction (ZERO logits_buf DRAM write!).
// Caches x[D <= 5120] in 10 KiB FP16 TG SRAM and precomputes per-group x_sum[80] once per TG!
// Grid: (128, 1, 1), TG: (128, 1, 1) -> 512 SGs striped across V, emitting 512 * 4 = 2048 candidates.
kernel void qwen38_coarse2_lm_head_topk_stage1_f32(
    device const float* x_in             [[buffer(0)]],
    device const uchar* coarse_w         [[buffer(1)]],
    device const half2* coarse_sb        [[buffer(2)]],
    device uint* part_ids                [[buffer(3)]], // [2048]
    device float* part_vals              [[buffer(4)]], // [2048]
    constant Q38Coarse2LmHeadParams& p   [[buffer(5)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint simd_lane                       [[thread_index_in_simdgroup]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]])
{
    threadgroup half tg_x[5120];
    threadgroup float tg_xsum[80];
    const uint groups = p.groups;
    const bool use_tg = (p.d <= 5120u && groups <= 80u);
    if (use_tg) {
        for (uint i = tid; i < p.d; i += 128u) {
            tg_x[i] = half(x_in[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = simd_id; g < groups; g += 4u) {
            const uint base = g * 64u + simd_lane * 2u;
            const float s = simd_sum(float(tg_x[base]) + float(tg_x[base + 1u]));
            if (simd_lane == 0u) tg_xsum[g] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint sg_global = tg_id * 4u + simd_id;
    const uint num_sgs = 512u;
    const uint row_bytes = p.d >> 2;

    float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY, bv3 = -INFINITY;
    uint bi0 = 0xffffffffu, bi1 = 0xffffffffu, bi2 = 0xffffffffu, bi3 = 0xffffffffu;

    for (uint r = sg_global; r < p.vocab_size; r += num_sgs) {
        device const uint4* rw = reinterpret_cast<device const uint4*>(coarse_w + (ulong)r * (ulong)row_bytes);
        device const half2* rsb = coarse_sb + (ulong)r * (ulong)groups;
        float acc = 0.0f;
        for (uint g = simd_lane; g < groups; g += 32u) {
            const uint4 w4 = rw[g];
            const half2 sb = rsb[g];
            const float sc = (float)sb.x;
            const float bi = (float)sb.y;
            const uint x_off = g * 64u;
            float dq = 0.0f;
            float xs = use_tg ? tg_xsum[g] : 0.0f;
            const uint words[4] = { w4.x, w4.y, w4.z, w4.w };
            for (uint wi = 0u; wi < 4u; ++wi) {
                uint word = words[wi];
                const uint base_i = x_off + wi * 16u;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) {
                    const float xv = use_tg ? float(tg_x[base_i + j]) : x_in[base_i + j];
                    if (!use_tg) xs += xv;
                    dq = fma((float)(word & 3u), xv, dq);
                    word >>= 2;
                }
            }
            acc += fma(dq, sc, bi * xs);
        }
        const float dot_val = simd_sum(acc);
        if (simd_lane == 0u && dot_val > bv3) {
            if (dot_val > bv0) {
                bv3 = bv2; bi3 = bi2;
                bv2 = bv1; bi2 = bi1;
                bv1 = bv0; bi1 = bi0;
                bv0 = dot_val; bi0 = r;
            } else if (dot_val > bv1) {
                bv3 = bv2; bi3 = bi2;
                bv2 = bv1; bi2 = bi1;
                bv1 = dot_val; bi1 = r;
            } else if (dot_val > bv2) {
                bv3 = bv2; bi3 = bi2;
                bv2 = dot_val; bi2 = r;
            } else {
                bv3 = dot_val; bi3 = r;
            }
        }
    }

    if (simd_lane == 0u) {
        const uint out_off = sg_global * 4u;
        part_ids[out_off + 0u] = bi0; part_vals[out_off + 0u] = bv0;
        part_ids[out_off + 1u] = bi1; part_vals[out_off + 1u] = bv1;
        part_ids[out_off + 2u] = bi2; part_vals[out_off + 2u] = bv2;
        part_ids[out_off + 3u] = bi3; part_vals[out_off + 3u] = bv3;
    }
}

// Fast 1-TG Global Top-K (K <= 32) reduction over 2048 Stage-1 coarse candidates.
// Grid: (1, 1, 1), TG: (256, 1, 1).
kernel void qwen38_coarse2_topk_stage2_f32(
    device const uint* part_ids          [[buffer(0)]],
    device const float* part_vals        [[buffer(1)]],
    device uint* out_cand_ids            [[buffer(2)]],
    constant Q38Coarse2LmHeadParams& p   [[buffer(3)]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint simd_lane                       [[thread_index_in_simdgroup]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]])
{
    const uint K = p.top_k;
    if (K == 0u || K > 128u) return;

    float v[8];
    uint id[8];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        const uint idx = tid + j * 256u;
        v[j] = part_vals[idx];
        id[j] = part_ids[idx];
    }

    threadgroup float red_v[8];
    threadgroup uint red_id[8];
    threadgroup uint win_id_sh;

    for (uint r = 0u; r < K; ++r) {
        float bv = v[0];
        uint bi = id[0];
        #pragma clang loop unroll(full)
        for (uint j = 1u; j < 8u; ++j) {
            if (v[j] > bv || (v[j] == bv && id[j] < bi)) {
                bv = v[j];
                bi = id[j];
            }
        }
        const float sm = simd_max(bv);
        const uint si = simd_min((bv == sm) ? bi : 0xffffffffu);
        if (simd_lane == 0u) {
            red_v[simd_id] = sm;
            red_id[simd_id] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const float lv = (simd_lane < 8u) ? red_v[simd_lane] : -INFINITY;
            const uint li = (simd_lane < 8u) ? red_id[simd_lane] : 0xffffffffu;
            const float gm = simd_max(lv);
            const uint gi = simd_min((lv == gm) ? li : 0xffffffffu);
            if (simd_lane == 0u) {
                win_id_sh = gi;
                out_cand_ids[r] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint w = win_id_sh;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            if (id[j] == w) {
                v[j] = -INFINITY;
                id[j] = 0xffffffffu;
            }
        }
    }
}

// Exact per-row INT8 rescoring of Top-K coarse candidate rows (K <= 32).
// Grid: (K, 1, 1), TG: (128, 1, 1) -> 4 SGs per candidate row.
kernel void qwen38_i8_rescore_candidates_f32(
    device const float* x_in             [[buffer(0)]],
    device const char* lm_w              [[buffer(1)]],
    device const float* lm_s             [[buffer(2)]],
    device const uint* cand_ids          [[buffer(3)]],
    device float* rescored_vals          [[buffer(4)]],
    constant Q38Coarse2LmHeadParams& p   [[buffer(5)]],
    uint k_idx                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint simd_lane                       [[thread_index_in_simdgroup]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]])
{
    if (k_idx >= p.top_k) return;
    const uint vid = cand_ids[k_idx];
    if (vid >= p.vocab_size) {
        if (tid == 0u) rescored_vals[k_idx] = -INFINITY;
        return;
    }

    device const float4* x4 = reinterpret_cast<device const float4*>(x_in);
    device const uint4* w4 = reinterpret_cast<device const uint4*>(lm_w + (ulong)vid * (ulong)p.d);
    const uint n16 = p.d >> 4;

    float acc = 0.0f;
    for (uint i = tid; i < n16; i += 128u) {
        const uint xo = i << 2;
        acc += q38_dot_f32x16_u4(x4[xo + 0u], x4[xo + 1u], x4[xo + 2u], x4[xo + 3u], w4[i]);
    }
    const float sg = simd_sum(acc);
    threadgroup float sg_sum[4];
    if (simd_lane == 0u) sg_sum[simd_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const float tot = (sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3]);
        rescored_vals[k_idx] = tot * lm_s[vid];
    }
}

// 1-SG Rescore Sort + Exact Greedy/Stochastic Sampler + Next-Token Chaining for Single-CB MTP-N!
// Supports K <= 128 (4 elements/lane in 1 SG, zero TG barriers!).
// Grid: (1, 1, 1), TG: (32, 1, 1).
kernel void qwen38_rescore_sort_sample_mtp_f32(
    device const uint* cand_ids          [[buffer(0)]],
    device const float* rescored_vals    [[buffer(1)]],
    device uint* next_tok_buf            [[buffer(2)]],
    device uint* out_tokens              [[buffer(3)]], // [8]
    device float* out_top1_probs         [[buffer(4)]], // [8]
    device uint* out_topk_ids            [[buffer(5)]], // [8 * 128]
    device float* out_topk_probs         [[buffer(6)]], // [8 * 128]
    device uint* out_topk_lens           [[buffer(7)]], // [8]
    constant Q38MtpSampleStepParams& p   [[buffer(8)]],
    uint simd_lane                       [[thread_index_in_simdgroup]])
{
    const uint K = p.top_k_cand;
    if (K == 0u || K > 128u) return;

    float v[4];
    uint id[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint idx = simd_lane + j * 32u;
        v[j] = (idx < K) ? rescored_vals[idx] : -INFINITY;
        id[j] = (idx < K) ? cand_ids[idx] : 0xffffffffu;
    }

    threadgroup uint s_id[128];
    threadgroup float s_val[128];

    for (uint r = 0u; r < K; ++r) {
        float bv = v[0];
        uint bi = id[0];
        #pragma clang loop unroll(full)
        for (uint j = 1u; j < 4u; ++j) {
            if (v[j] > bv || (v[j] == bv && id[j] < bi)) {
                bv = v[j];
                bi = id[j];
            }
        }
        const float gm = simd_max(bv);
        const uint gi = simd_min((bv == gm) ? bi : 0xffffffffu);
        if (simd_lane == 0u) {
            s_id[r] = gi;
            s_val[r] = gm;
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            if (id[j] == gi) {
                v[j] = -INFINITY;
                id[j] = 0xffffffffu;
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_in = min(K, max(1u, p.top_k_out));
    const uint n_soft = (p.is_stochastic == 0u) ? K : n_in;
    const float gmax = s_val[0];
    const float inv_t_log2 = ((p.is_stochastic != 0u) ? p.inv_temp : 1.0f) * M_LOG2E_F;

    threadgroup float tg_w[128];
    float w_lane_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint idx = simd_lane + j * 32u;
        const float wj = (idx < n_soft && isfinite(s_val[idx]))
            ? exp2((s_val[idx] - gmax) * inv_t_log2)
            : 0.0f;
        tg_w[idx] = wj;
        w_lane_sum += wj;
    }
    const float w_sum = simd_sum(w_lane_sum);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_lane == 0u) {
        const uint base_out = p.step_idx * 128u;
        if (p.is_stochastic == 0u || !(w_sum > 0.0f) || !isfinite(w_sum)) {
            const uint tok = (s_id[0] != 0xffffffffu) ? s_id[0] : 0u;
            const float top1_p = (w_sum > 0.0f && isfinite(w_sum)) ? (tg_w[0] / w_sum) : 0.0f;
            next_tok_buf[0] = tok;
            out_tokens[p.step_idx] = tok;
            out_top1_probs[p.step_idx] = top1_p;
            out_topk_ids[base_out] = tok;
            out_topk_probs[base_out] = 1.0f;
            out_topk_lens[p.step_idx] = 1u;
            return;
        }

        uint n_eff = n_in;
        if (p.min_p > 0.0f) {
            const float thresh = tg_w[0] * p.min_p;
            uint keep = 1u;
            while (keep < n_eff && tg_w[keep] >= thresh) ++keep;
            n_eff = keep;
        }
        if (p.top_p > 0.0f && p.top_p < 1.0f) {
            float csum = 0.0f;
            uint keep = 0u;
            while (keep < n_eff) {
                csum += tg_w[keep] / w_sum;
                ++keep;
                if (csum >= p.top_p) break;
            }
            n_eff = max(1u, min(keep, n_eff));
        }

        float eff_sum = 0.0f;
        for (uint i = 0u; i < n_eff; ++i) eff_sum += tg_w[i];
        const float inv_eff = (eff_sum > 0.0f) ? (1.0f / eff_sum) : 0.0f;

        float cdf = 0.0f;
        uint picked = n_eff - 1u;
        bool found = false;
        for (uint i = 0u; i < n_eff; ++i) {
            const float pi = tg_w[i] * inv_eff;
            out_topk_ids[base_out + i] = s_id[i];
            out_topk_probs[base_out + i] = pi;
            cdf += pi;
            if (!found && p.u_rand <= cdf) {
                picked = i;
                found = true;
            }
        }
        const uint tok = (s_id[picked] != 0xffffffffu) ? s_id[picked] : 0u;
        next_tok_buf[0] = tok;
        out_tokens[p.step_idx] = tok;
        out_top1_probs[p.step_idx] = tg_w[0] * inv_eff;
        out_topk_lens[p.step_idx] = n_eff;
    }
}

// ============================================================================
// Wave 1 High-Throughput Kernels:
//   1. 64-Row GQA-Packed Metal 4 NAX Dense SDPA Prefill & Split-K Verify (hd=256)
//   2. Fused W8A8-PC NAX SwiGLU (Layouts 64x64 + Narrow 16x32 SG4)
//   3. Fused Split-K Per-Row INT8 LM Head + Batched Argmax (NAX F16 & Small-M F32)
//   4. On-the-Fly Q4-G64 MTP Compression + Fused Q4-G64 MTP Body Kernels
//   5. Windowed Coarse-2 LM Head + Hardware Indirect Early-Exit MTP Sampler
// ============================================================================

struct SdpaHd256Gqa64NaxShared {
    half  kv_tile[16][256]; //  8,192 B
    float s_nax[32][16];    //  2,048 B
    half  p_nax[64][16];    //  2,048 B
    float rs_tg[64];        //    256 B
    float inv_l_tg[64];     //    256 B
};                          // Total = 12,800 B (< 13 KiB -> 2+ TGs/core residency)

template <int KV_FMT, bool SPLIT_K>
static inline void qwen38_dense_sdpa_gqa64_nax_impl(
    device const half* q_f16,
    device const float* k_f32,
    device const float* v_f32,
    device const char* k_i8,
    device const char* v_i8,
    device const float* k_scales,
    device const float* v_scales,
    device float* out,
    device float* partial_ml,
    constant BlockSparseSdpaParams& params,
    threadgroup SdpaHd256Gqa64NaxShared& sh,
    uint kv_head,
    uint q_tile,
    uint split_id,
    uint num_splits,
    uint simd_lane,
    uint simd_id)
{
#if QWEN38_HAS_MPP_NAX
    if (params.head_dim != 256u || params.q_len == 0u || params.n_kv_heads == 0u) return;
    if (kv_head >= params.n_kv_heads) return;
    if (SPLIT_K && split_id >= num_splits) return;

    const uint gqa = params.n_heads / params.n_kv_heads;
    const uint active_rows = params.q_len * gqa;
    const uint padded_rows = (active_rows + 63u) & ~63u;
    const uint r_start = q_tile * 64u;
    if (r_start >= active_rows) return;

    const bool has_hi = (r_start + 32u < active_rows);
    const uint r_last = min(r_start + 63u, active_rows - 1u);
    const uint q_last = r_last / gqa;
    const uint max_valid_kv = min(params.kv_len, params.q_pos_offset + q_last + 1u);
    const ulong head_tok_base = (ulong)kv_head * (ulong)params.max_seq;
    const ulong q_kv_base = (ulong)kv_head * (ulong)padded_rows * 256ul;

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        32, 16, 256, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<8>> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        32, 256, 16, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto tQ_all = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(q_f16 + q_kv_base), dextents<int32_t, 2>(256, (int32_t)padded_rows));
    auto tQ0 = tQ_all.template slice<256, 32>(0, (int32_t)r_start);
    auto tQ1 = tQ_all.template slice<256, 32>(0, (int32_t)(r_start + 32u));

    auto tKV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0], dextents<int32_t, 2>(256, 16));
    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.s_nax[0][0], dextents<int32_t, 2>(16, 32));
    auto tP0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.p_nax[0][0], dextents<int32_t, 2>(16, 32));
    auto tP1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.p_nax[32][0], dextents<int32_t, 2>(16, 32));

    auto cT_o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP0), decltype(tKV), float>();
    auto cT_o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP1), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o0.get_capacity(); ++i) {
        if (cT_o0.is_valid_element(i)) cT_o0[i] = 0.0f;
    }
    if (has_hi) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o1.get_capacity(); ++i) {
            if (cT_o1.is_valid_element(i)) cT_o1[i] = 0.0f;
        }
    }

    float m0[4], l0[4], m1[4], l1[4];
    uint vkv0[4], vkv1[4];
    for (uint k = 0u; k < 4u; ++k) {
        m0[k] = -FLT_MAX; l0[k] = 0.0f;
        m1[k] = -FLT_MAX; l1[k] = 0.0f;
        const uint r0 = r_start + simd_id + k * 8u;
        const uint r1 = r_start + 32u + simd_id + k * 8u;
        vkv0[k] = (r0 < active_rows) ? min(params.kv_len, params.q_pos_offset + (r0 / gqa) + 1u) : 0u;
        vkv1[k] = (r1 < active_rows) ? min(params.kv_len, params.q_pos_offset + (r1 / gqa) + 1u) : 0u;
    }

    const uint total_tiles = (max_valid_kv + 15u) >> 4;
    const uint t_start = SPLIT_K ? split_id : 0u;
    const uint t_step = SPLIT_K ? num_splits : 1u;

    for (uint ti = t_start; ti < total_tiles; ti += t_step) {
        const uint tile_start = ti << 4;
        const uint tile_len = min(16u, max_valid_kv - tile_start);

        // 1. Load K[16, 256] ONCE into sh.kv_tile for ALL 64 Q rows
        for (uint tk = simd_id; tk < 16u; tk += 8u) {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (tk < tile_len) {
                const ulong tok_idx = head_tok_base + (ulong)(tile_start + tk);
                const ulong kv_base = tok_idx * 256ul;
                if (KV_FMT == 0) {
                    device const float4* k4 = reinterpret_cast<device const float4*>(k_f32 + kv_base);
                    dst4[simd_lane] = half4(k4[simd_lane]);
                    dst4[32u + simd_lane] = half4(k4[32u + simd_lane]);
                } else {
                    const float ks = k_scales[tok_idx];
                    device const packed_char4* k4 = reinterpret_cast<device const packed_char4*>(k_i8 + kv_base);
                    dst4[simd_lane] = half4(float4(char4(k4[simd_lane])) * ks);
                    dst4[32u + simd_lane] = half4(float4(char4(k4[32u + simd_lane])) * ks);
                }
            } else {
                dst4[simd_lane] = half4(0.0h);
                dst4[32u + simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2a. Half 0: S0[32, 16] = Q0[32, 256] @ K[16, 256]^T
        op_qk.run(tQ0, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 8u;
            const uint my_tile_len = (vkv0[k] > tile_start) ? min(tile_len, vkv0[k] - tile_start) : 0u;
            if (my_tile_len > 0u) {
                const float s = (simd_lane < my_tile_len) ? sh.s_nax[r][simd_lane] : -FLT_MAX;
                const float tile_max = simd_max(s);
                const float new_max = (l0[k] > 0.0f) ? max(m0[k], tile_max) : tile_max;
                const float rs = (l0[k] > 0.0f) ? exp2((m0[k] - new_max) * M_LOG2E_F) : 0.0f;
                const float w = (simd_lane < my_tile_len) ? exp2((s - new_max) * M_LOG2E_F) : 0.0f;
                const float tile_sum = simd_sum(w);
                if (simd_lane < 16u) sh.p_nax[r][simd_lane] = half(w);
                if (simd_lane == 0u) sh.rs_tg[r] = (l0[k] > 0.0f) ? rs : 1.0f;
                l0[k] = l0[k] * rs + tile_sum;
                m0[k] = new_max;
            } else {
                if (simd_lane < 16u) sh.p_nax[r][simd_lane] = half(0.0h);
                if (simd_lane == 0u) sh.rs_tg[r] = 1.0f;
            }
        }

        // 2b. Half 1 (if active): S1[32, 16] = Q1[32, 256] @ K[16, 256]^T (reusing hot sh.kv_tile!)
        if (has_hi) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tQ1, tKV, tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 0u; k < 4u; ++k) {
                const uint r = simd_id + k * 8u;
                const uint my_tile_len = (vkv1[k] > tile_start) ? min(tile_len, vkv1[k] - tile_start) : 0u;
                if (my_tile_len > 0u) {
                    const float s = (simd_lane < my_tile_len) ? sh.s_nax[r][simd_lane] : -FLT_MAX;
                    const float tile_max = simd_max(s);
                    const float new_max = (l1[k] > 0.0f) ? max(m1[k], tile_max) : tile_max;
                    const float rs = (l1[k] > 0.0f) ? exp2((m1[k] - new_max) * M_LOG2E_F) : 0.0f;
                    const float w = (simd_lane < my_tile_len) ? exp2((s - new_max) * M_LOG2E_F) : 0.0f;
                    const float tile_sum = simd_sum(w);
                    if (simd_lane < 16u) sh.p_nax[32u + r][simd_lane] = half(w);
                    if (simd_lane == 0u) sh.rs_tg[32u + r] = (l1[k] > 0.0f) ? rs : 1.0f;
                    l1[k] = l1[k] * rs + tile_sum;
                    m1[k] = new_max;
                } else {
                    if (simd_lane < 16u) sh.p_nax[32u + r][simd_lane] = half(0.0h);
                    if (simd_lane == 0u) sh.rs_tg[32u + r] = 1.0f;
                }
            }
        }

        // 3. Load V[16, 256] ONCE into sh.kv_tile (kv_tile dead after last op_qk!)
        for (uint tk = simd_id; tk < 16u; tk += 8u) {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sh.kv_tile[tk]);
            if (tk < tile_len) {
                const ulong tok_idx = head_tok_base + (ulong)(tile_start + tk);
                const ulong kv_base = tok_idx * 256ul;
                if (KV_FMT == 0) {
                    device const float4* v4 = reinterpret_cast<device const float4*>(v_f32 + kv_base);
                    dst4[simd_lane] = half4(v4[simd_lane]);
                    dst4[32u + simd_lane] = half4(v4[32u + simd_lane]);
                } else {
                    const float vs = v_scales[tok_idx];
                    device const packed_char4* v4 = reinterpret_cast<device const packed_char4*>(v_i8 + kv_base);
                    dst4[simd_lane] = half4(float4(char4(v4[simd_lane])) * vs);
                    dst4[32u + simd_lane] = half4(float4(char4(v4[32u + simd_lane])) * vs);
                }
            } else {
                dst4[simd_lane] = half4(0.0h);
                dst4[32u + simd_lane] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale & accumulate O0 += P0 @ V, O1 += P1 @ V (reusing hot sh.kv_tile!)
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o0.get_capacity(); ++i) {
            if (cT_o0.is_valid_element(i)) {
                auto idx = cT_o0.get_multidimensional_index(i);
                cT_o0[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }
        op_pv.run(tP0, tKV, cT_o0);
        if (has_hi) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o1.get_capacity(); ++i) {
                if (cT_o1.is_valid_element(i)) {
                    auto idx = cT_o1.get_multidimensional_index(i);
                    cT_o1[i] *= sh.rs_tg[32u + (uint)idx[1]];
                }
            }
            op_pv.run(tP1, tKV, cT_o1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Epilogue
    const uint h_base = kv_head * gqa;
    if (SPLIT_K) {
        if (simd_lane == 0u) {
            for (uint k = 0u; k < 4u; ++k) {
                const uint r0 = r_start + simd_id + k * 8u;
                if (r0 < active_rows) {
                    const uint q_idx = r0 / gqa;
                    const uint head = h_base + (r0 - q_idx * gqa);
                    const ulong part_slot = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                    partial_ml[part_slot * 2ul + 0ul] = (l0[k] > 0.0f) ? m0[k] : -FLT_MAX;
                    partial_ml[part_slot * 2ul + 1ul] = l0[k];
                }
                if (has_hi) {
                    const uint r1 = r_start + 32u + simd_id + k * 8u;
                    if (r1 < active_rows) {
                        const uint q_idx = r1 / gqa;
                        const uint head = h_base + (r1 - q_idx * gqa);
                        const ulong part_slot = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                        partial_ml[part_slot * 2ul + 0ul] = (l1[k] > 0.0f) ? m1[k] : -FLT_MAX;
                        partial_ml[part_slot * 2ul + 1ul] = l1[k];
                    }
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o0.get_capacity(); ++i) {
            if (cT_o0.is_valid_element(i)) {
                auto idx = cT_o0.get_multidimensional_index(i);
                const uint r0 = r_start + (uint)idx[1];
                if (r0 < active_rows) {
                    const uint q_idx = r0 / gqa;
                    const uint head = h_base + (r0 - q_idx * gqa);
                    const ulong part_slot = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                    out[part_slot * 256ul + (ulong)(uint)idx[0]] = cT_o0[i];
                }
            }
        }
        if (has_hi) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o1.get_capacity(); ++i) {
                if (cT_o1.is_valid_element(i)) {
                    auto idx = cT_o1.get_multidimensional_index(i);
                    const uint r1 = r_start + 32u + (uint)idx[1];
                    if (r1 < active_rows) {
                        const uint q_idx = r1 / gqa;
                        const uint head = h_base + (r1 - q_idx * gqa);
                        const ulong part_slot = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                        out[part_slot * 256ul + (ulong)(uint)idx[0]] = cT_o1[i];
                    }
                }
            }
        }
    } else {
        if (simd_lane == 0u) {
            for (uint k = 0u; k < 4u; ++k) {
                const uint r = simd_id + k * 8u;
                sh.inv_l_tg[r] = (l0[k] > 0.0f) ? (1.0f / l0[k]) : 0.0f;
                sh.inv_l_tg[32u + r] = (l1[k] > 0.0f) ? (1.0f / l1[k]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o0.get_capacity(); ++i) {
            if (cT_o0.is_valid_element(i)) {
                auto idx = cT_o0.get_multidimensional_index(i);
                const uint rl = (uint)idx[1];
                const uint r0 = r_start + rl;
                if (r0 < active_rows) {
                    const uint q_idx = r0 / gqa;
                    const uint head = h_base + (r0 - q_idx * gqa);
                    const ulong q_base = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * 256ul;
                    out[q_base + (ulong)(uint)idx[0]] = cT_o0[i] * sh.inv_l_tg[rl];
                }
            }
        }
        if (has_hi) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT_o1.get_capacity(); ++i) {
                if (cT_o1.is_valid_element(i)) {
                    auto idx = cT_o1.get_multidimensional_index(i);
                    const uint rl = (uint)idx[1];
                    const uint r1 = r_start + 32u + rl;
                    if (r1 < active_rows) {
                        const uint q_idx = r1 / gqa;
                        const uint head = h_base + (r1 - q_idx * gqa);
                        const ulong q_base = ((ulong)q_idx * (ulong)params.n_heads + (ulong)head) * 256ul;
                        out[q_base + (ulong)(uint)idx[0]] = cT_o1[i] * sh.inv_l_tg[32u + rl];
                    }
                }
            }
        }
    }
#endif
}

kernel void qwen38_dense_sdpa_prefill_gqa64_nax_f32(
    device const half* q_f16 [[buffer(0)]],
    device const float* k_fine [[buffer(1)]],
    device const float* v_fine [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant BlockSparseSdpaParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Gqa64NaxShared sh;
    qwen38_dense_sdpa_gqa64_nax_impl<0, false>(
        q_f16, k_fine, v_fine, nullptr, nullptr, nullptr, nullptr, out, nullptr, params, sh,
        tg_id.x, tg_id.y, 0u, 1u, simd_lane, simd_id);
}

kernel void qwen38_dense_sdpa_prefill_gqa64_nax_i8(
    device const half* q_f16 [[buffer(0)]],
    device const char* k_fine [[buffer(1)]],
    device const char* v_fine [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant BlockSparseSdpaParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Gqa64NaxShared sh;
    qwen38_dense_sdpa_gqa64_nax_impl<1, false>(
        q_f16, nullptr, nullptr, k_fine, v_fine, k_scales, v_scales, out, nullptr, params, sh,
        tg_id.x, tg_id.y, 0u, 1u, simd_lane, simd_id);
}

kernel void qwen38_dense_sdpa_verify_gqa64_splitk_nax_f32(
    device const half* q_f16 [[buffer(0)]],
    device const float* k_fine [[buffer(1)]],
    device const float* v_fine [[buffer(2)]],
    device float* partial_out [[buffer(3)]],
    device float* partial_ml [[buffer(4)]],
    constant BlockSparseSdpaParams& params [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Gqa64NaxShared sh;
    qwen38_dense_sdpa_gqa64_nax_impl<0, true>(
        q_f16, k_fine, v_fine, nullptr, nullptr, nullptr, nullptr, partial_out, partial_ml, params, sh,
        tg_id.x, tg_id.z, tg_id.y, max(1u, params._pad0), simd_lane, simd_id);
}

kernel void qwen38_dense_sdpa_verify_gqa64_splitk_nax_i8(
    device const half* q_f16 [[buffer(0)]],
    device const char* k_fine [[buffer(1)]],
    device const char* v_fine [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    device float* partial_ml [[buffer(6)]],
    constant BlockSparseSdpaParams& params [[buffer(7)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Gqa64NaxShared sh;
    qwen38_dense_sdpa_gqa64_nax_impl<1, true>(
        q_f16, nullptr, nullptr, k_fine, v_fine, k_scales, v_scales, partial_out, partial_ml, params, sh,
        tg_id.x, tg_id.z, tg_id.y, max(1u, params._pad0), simd_lane, simd_id);
}

// ---------------------------------------------------------------------------
// 2. Fused W8A8-PC NAX SwiGLU (`out = silu(x @ W_gate^T) * (x @ W_up^T)`)
//    Eliminates 142.6 MiB/layer x 64 = 9.1 GiB of `ffn_up` DRAM traffic per 1024-tok prefill!
// ---------------------------------------------------------------------------

struct Q38W8A8SwiGluParams {
    uint m;
    uint n;
    uint k;
    uint num_blocks;
    uint flags; // bit 1 = x_padded_16
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

static inline uint2 q38_swizzle_tile_8x8(uint2 tg_id, uint tiles_x, uint tiles_y) {
    constexpr uint GROUP_N = 8u;
    const uint group_id = tg_id.x / GROUP_N;
    const uint first_n = group_id * GROUP_N;
    const uint group_w = min(GROUP_N, tiles_x - first_n);
    const uint linear = (tg_id.x - first_n) * tiles_y + tg_id.y;
    const uint ny = linear / group_w;
    const uint nx = first_n + (linear % group_w);
    return uint2(nx, ny);
}

kernel void qwen38_matmul_i8_w8a8_pc_swiglu_layouts_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_gate [[buffer(2)]],
    device const float* s_gate [[buffer(3)]],
    device const int8_t* w_up [[buffer(4)]],
    device const float* s_up [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant Q38W8A8SwiGluParams& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
#if QWEN38_HAS_MPP_NAX
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 64;
    constexpr int SG_M = 32;
    constexpr int SG_N = 32;

    const uint tiles_x = (params.n + 63u) >> 6;
    const uint tiles_y = (params.m + 63u) >> 6;
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) return;
    const uint2 tile = q38_swizzle_tile_8x8(tg_id, tiles_x, tiles_y);

    const int block_m = static_cast<int>(tile.y) * TILE_M + static_cast<int>(simd_id >> 1) * SG_M;
    const int block_n = static_cast<int>(tile.x) * TILE_N + static_cast<int>(simd_id & 1u) * SG_N;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M));
    auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_gate), dextents<int32_t, 2>(K, N));
    auto tBu = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_up), dextents<int32_t, 2>(K, N));

    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const uint lane_gn = static_cast<uint>(block_n) + simd_lane;
    const float xs_lane = (lane_gm < params.m) ? x_scales[lane_gm] : 0.0f;
    const float wsg_lane = (lane_gn < params.n) ? s_gate[lane_gn] : 0.0f;
    const float wsu_lane = (lane_gn < params.n) ? s_up[lane_gn] : 0.0f;

    if (block_m + SG_M <= M && block_n + SG_N <= N) {
        auto sA = tA.template slice<dynamic_extent, SG_M>(0, block_m);
        auto sBg = tBg.template slice<dynamic_extent, SG_N>(0, block_n);
        auto sBu = tBu.template slice<dynamic_extent, SG_N>(0, block_n);
        auto cT_g = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sBg), int32_t>();
        auto cT_u = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sBu), int32_t>();
        op_full.run(sA, sBg, cT_g);
        op_full.run(sA, sBu, cT_u);

        const uint16_t cap = cT_g.get_capacity();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cT_g.is_valid_element(i);
            auto idx = cT_g.get_multidimensional_index(i);
            const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
            const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
            const float xs_v = simd_shuffle(xs_lane, r);
            const float wsg_v = simd_shuffle(wsg_lane, c);
            const float wsu_v = simd_shuffle(wsu_lane, c);
            if (valid) {
                const float g = float(cT_g[i]) * (xs_v * wsg_v);
                const float u = float(cT_u[i]) * (xs_v * wsu_v);
                const float act = (g / (1.0f + exp(-g))) * u;
                const uint gn = static_cast<uint>(block_n + idx[0]);
                const uint gm = static_cast<uint>(block_m + idx[1]);
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = act;
            }
        }
        return;
    }

    auto mA = tA.slice(0, block_m);
    auto mBg = tBg.slice(0, block_n);
    auto mBu = tBu.slice(0, block_n);
    auto cT_g = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mBg), int32_t>();
    auto cT_u = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mBu), int32_t>();
    op_full.run(mA, mBg, cT_g);
    op_full.run(mA, mBu, cT_u);

    const uint16_t cap = cT_g.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        const bool valid = cT_g.is_valid_element(i);
        auto idx = cT_g.get_multidimensional_index(i);
        const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
        const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
        const float xs_v = simd_shuffle(xs_lane, r);
        const float wsg_v = simd_shuffle(wsg_lane, c);
        const float wsu_v = simd_shuffle(wsu_lane, c);
        if (valid) {
            const uint gn = static_cast<uint>(block_n + idx[0]);
            const uint gm = static_cast<uint>(block_m + idx[1]);
            if (gn < params.n && gm < params.m) {
                const float g = float(cT_g[i]) * (xs_v * wsg_v);
                const float u = float(cT_u[i]) * (xs_v * wsu_v);
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = (g / (1.0f + exp(-g))) * u;
            }
        }
    }
#endif
}

kernel void qwen38_matmul_i8_w8a8_pc_swiglu_narrow_sg4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_gate [[buffer(2)]],
    device const float* s_gate [[buffer(3)]],
    device const int8_t* w_up [[buffer(4)]],
    device const float* s_up [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant Q38W8A8SwiGluParams& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
#if QWEN38_HAS_MPP_NAX
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr int BLOCK_K = 256;
    constexpr uint TILE_ELEMS = 16u * 32u;
    constexpr uint NUM_SGS = 4u;

    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(params.m);
    const int N = static_cast<int>(params.n);
    const int K = static_cast<int>(params.k);
    if (block_n >= N || block_m >= M) return;

    const bool x_padded_flag = (params.flags & 2u) != 0u;
    const int M_eff = x_padded_flag ? ((M + 15) & ~15) : M;

    threadgroup int32_t tg_g[NUM_SGS * TILE_ELEMS];
    threadgroup int32_t tg_u[NUM_SGS * TILE_ELEMS];
    threadgroup int32_t* sg_g = tg_g + simd_id * TILE_ELEMS;
    threadgroup int32_t* sg_u = tg_u + simd_id * TILE_ELEMS;

    if (simd_id < params.num_blocks) {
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
            auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_gate), dextents<int32_t, 2>(K, N));
            auto tBu = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_up), dextents<int32_t, 2>(K, N));

            auto sA0 = tA.template slice<BLOCK_K, TILE_M>(static_cast<int>(simd_id * 256u), block_m);
            auto sBg0 = tBg.template slice<BLOCK_K, TILE_N>(static_cast<int>(simd_id * 256u), block_n);
            auto sBu0 = tBu.template slice<BLOCK_K, TILE_N>(static_cast<int>(simd_id * 256u), block_n);
            auto cT_g = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sBg0), int32_t>();
            auto cT_u = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sBu0), int32_t>();
            op_mul.run(sA0, sBg0, cT_g);
            op_mul.run(sA0, sBu0, cT_u);
            for (uint g = simd_id + NUM_SGS; g < params.num_blocks; g += NUM_SGS) {
                const int k0 = static_cast<int>(g * 256u);
                auto sA = tA.template slice<BLOCK_K, TILE_M>(k0, block_m);
                auto sBg = tBg.template slice<BLOCK_K, TILE_N>(k0, block_n);
                auto sBu = tBu.template slice<BLOCK_K, TILE_N>(k0, block_n);
                op_mac.run(sA, sBg, cT_g);
                op_mac.run(sA, sBu, cT_u);
            }
            auto tPG = tensor<threadgroup int32_t, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
                sg_g, extents<int32_t, TILE_N, TILE_M>());
            auto tPU = tensor<threadgroup int32_t, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
                sg_u, extents<int32_t, TILE_N, TILE_M>());
            cT_g.store(tPG);
            cT_u.store(tPU);
        } else {
            const size_t k0_init = (size_t)simd_id * (size_t)BLOCK_K;
            auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
            auto tBg0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_gate + k0_init), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
            auto tBu0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_up + k0_init), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
            auto mA0 = tA0.slice(0, block_m);
            auto mBg0 = tBg0.slice(0, block_n);
            auto mBu0 = tBu0.slice(0, block_n);
            auto cT_g = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mBg0), int32_t>();
            auto cT_u = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mBu0), int32_t>();
            op_mul.run(mA0, mBg0, cT_g);
            op_mul.run(mA0, mBu0, cT_u);
            for (uint g = simd_id + NUM_SGS; g < params.num_blocks; g += NUM_SGS) {
                const size_t k0 = (size_t)g * (size_t)BLOCK_K;
                auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(x_i8 + k0), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
                auto tBgg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_gate + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
                auto tBug = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_up + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
                auto mAg = tAg.slice(0, block_m);
                auto mBgg = tBgg.slice(0, block_n);
                auto mBug = tBug.slice(0, block_n);
                op_mac.run(mAg, mBgg, cT_g);
                op_mac.run(mAg, mBug, cT_u);
            }
            const uint16_t cap = cT_g.get_capacity();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                if (cT_g.is_valid_element(i)) {
                    auto idx = cT_g.get_multidimensional_index(i);
                    const uint r = static_cast<uint>(idx[1]);
                    const uint c = static_cast<uint>(idx[0]);
                    if (r < 16u && c < 32u) {
                        sg_g[r * 32u + c] = cT_g[i];
                        sg_u[r * 32u + c] = cT_u[i];
                    }
                }
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) {
            sg_g[i] = 0;
            sg_u[i] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = tid & 31u;
    const uint row0 = tid >> 5;
    const uint gn = static_cast<uint>(block_n) + col;
    if (gn < params.n) {
        const float wsg = s_gate[gn];
        const float wsu = s_up[gn];
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = row0 + it * 4u;
            const uint gm = static_cast<uint>(block_m) + r;
            if (gm < params.m) {
                const uint off = r * 32u + col;
                const int32_t tg_val = (tg_g[0u * TILE_ELEMS + off] + tg_g[1u * TILE_ELEMS + off]) +
                                       (tg_g[2u * TILE_ELEMS + off] + tg_g[3u * TILE_ELEMS + off]);
                const int32_t tu_val = (tg_u[0u * TILE_ELEMS + off] + tg_u[1u * TILE_ELEMS + off]) +
                                       (tg_u[2u * TILE_ELEMS + off] + tg_u[3u * TILE_ELEMS + off]);
                const float xs = x_scales[gm];
                const float g = float(tg_val) * (xs * wsg);
                const float u = float(tu_val) * (xs * wsu);
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = (g / (1.0f + exp(-g))) * u;
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 3. Fused Split-K Per-Row INT8 LM Head + Batched Argmax (ZERO logits DRAM!)
//    Eliminates 16-64 MiB logits write + barrier + 16-64 MiB read on every greedy verify!
// ---------------------------------------------------------------------------

struct Q38LmHeadArgmaxParams {
    uint m;
    uint vocab_size;
    uint k;
    uint num_blocks;
    uint cols_per_block;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// NAX F16xI8 Stage 1 (`M >= 5`, K multiple of 64): Grid = (num_blocks, ceil(M/16), 1), TG = (256, 1, 1) (8 SGs).
// Each TG scans `cols_per_block` (512, in 16 chunks of 32 cols) and emits 1 partial (max_val, max_idx) per row!
kernel void qwen38_lm_head_argmax_nax_f16_stage1(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* part_vals [[buffer(3)]],
    device uint* part_idxs [[buffer(4)]],
    constant Q38LmHeadArgmaxParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
#if QWEN38_HAS_MPP_NAX
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    constexpr int TILE_K = 64;
    constexpr uint TILE_ELEMS = 16u * 32u;

    const uint blk = tg_id.x;
    const int block_m = static_cast<int>(tg_id.y) * TILE_M;
    const int M = static_cast<int>(p.m);
    const int N = static_cast<int>(p.vocab_size);
    const int K = static_cast<int>(p.k);
    if (blk >= p.num_blocks || block_m >= M || K < TILE_K) return;

    const uint n_begin = blk * p.cols_per_block;
    const uint n_end = min(p.vocab_size, n_begin + p.cols_per_block);

    // Zero-cross-SG-barrier 4-SG dynamic_extent K-loop (128t, 8 KiB SRAM).
    // Each SG independently sweeps strided 32-col vocab tiles with zero TG barriers in the hot loop.
    threadgroup float tg_out[4u * TILE_ELEMS];
    threadgroup float* sg_dst = tg_out + simd_id * TILE_ELEMS;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, TILE_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x_f16), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
    auto tTG = tensor<threadgroup float, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
        sg_dst, extents<int32_t, TILE_N, TILE_M>());

    const uint rows_valid = min(static_cast<uint>(TILE_M), p.m - static_cast<uint>(block_m));
    const bool full_m = (block_m + TILE_M <= M);

    float bv[TILE_M];
    uint bi[TILE_M];
    bool bnan[TILE_M];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < static_cast<uint>(TILE_M); ++r) {
        bv[r] = -INFINITY;
        bi[r] = 0xffffffffu;
        bnan[r] = false;
    }

    for (uint block_n = n_begin + simd_id * 32u; block_n < n_end; block_n += 128u) {
        const bool full_n = (block_n + 32u <= p.vocab_size);
        if (full_m && full_n) {
            auto sA = tA.template slice<dynamic_extent, TILE_M>(0, block_m);
            auto sB = tB.template slice<dynamic_extent, TILE_N>(0, static_cast<int>(block_n));
            auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
            op_full.run(sA, sB, cT);
            cT.store(tTG);
        } else {
            auto mA = tA.slice(0, block_m);
            auto mB = tB.slice(0, static_cast<int>(block_n));
            auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
            op_full.run(mA, mB, cT);
            for (uint i = simd_lane; i < TILE_ELEMS; i += 32u) sg_dst[i] = 0.0f;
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
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn = block_n + simd_lane;
        if (gn < n_end) {
            const float ws = w_scales[gn];
            for (uint r = 0u; r < rows_valid; ++r) {
                const float v = sg_dst[r * 32u + simd_lane] * ws;
                if (!isfinite(v)) {
                    bnan[r] = true;
                } else if (v > bv[r] || (v == bv[r] && gn < bi[r])) {
                    bv[r] = v;
                    bi[r] = gn;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float red_v[4][TILE_M];
    threadgroup uint red_i[4][TILE_M];
    threadgroup uint red_nan[4][TILE_M];
    for (uint r = 0u; r < rows_valid; ++r) {
        const bool any_n = simd_any(bnan[r]);
        const float sm = simd_max(bv[r]);
        const uint si = simd_min((bv[r] == sm) ? bi[r] : 0xffffffffu);
        if (simd_lane == 0u) {
            red_v[simd_id][r] = sm;
            red_i[simd_id][r] = si;
            red_nan[simd_id][r] = any_n ? 1u : 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane < rows_valid) {
        const uint r = simd_lane;
        const bool any_n = (red_nan[0][r] | red_nan[1][r] | red_nan[2][r] | red_nan[3][r]) != 0u;
        float gm = red_v[0][r];
        uint gi = red_i[0][r];
        #pragma clang loop unroll(full)
        for (uint s = 1u; s < 4u; ++s) {
            const float sv = red_v[s][r];
            const uint sid = red_i[s][r];
            if (sv > gm || (sv == gm && sid < gi)) {
                gm = sv;
                gi = sid;
            }
        }
        const ulong out_idx = (ulong)(static_cast<uint>(block_m) + r) * (ulong)p.num_blocks + (ulong)blk;
        part_vals[out_idx] = any_n ? NAN : gm;
        part_idxs[out_idx] = any_n ? 0xffffffffu : gi;
    }
#endif
}

// Small-M (M = 1..4) Fused Per-Row INT8 LM Head + Argmax Stage 1 (ZERO logits DRAM!).
// Compile-time unrolled M=1..4 with hoisted row pointers to eliminate per-iter address math.
// Grid = (num_blocks, 1, 1), TG = (128, 1, 1) -> 4 SGs/TG, each TG covers `cols_per_block` rows.
template <uint FIXED_M>
static inline void qwen38_lm_head_argmax_smallm_impl(
    device const float* x_f32,
    device const int8_t* w_i8,
    device const float* w_scales,
    device float* part_vals,
    device uint* part_idxs,
    constant Q38LmHeadArgmaxParams& p,
    threadgroup float (&tg_v)[4][4],
    threadgroup uint (&tg_i)[4][4],
    threadgroup uint (&tg_nan)[4][4],
    uint blk,
    uint tid,
    uint simd_lane,
    uint simd_id)
{
    const uint n_begin = blk * p.cols_per_block;
    const uint n_end = min(p.vocab_size, n_begin + p.cols_per_block);
    const uint n16 = p.k >> 4;

    device const float4* xm[FIXED_M];
    float bv[FIXED_M];
    uint bi[FIXED_M];
    bool bnan[FIXED_M];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < FIXED_M; ++m) {
        xm[m] = reinterpret_cast<device const float4*>(x_f32 + (ulong)m * (ulong)p.k);
        bv[m] = -INFINITY;
        bi[m] = 0xffffffffu;
        bnan[m] = false;
    }

    for (uint r = n_begin + simd_id; r < n_end; r += 4u) {
        device const uint4* w4 = reinterpret_cast<device const uint4*>(w_i8 + (ulong)r * (ulong)p.k);
        const float ws = w_scales[r];
        float acc[FIXED_M];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < FIXED_M; ++m) acc[m] = 0.0f;

        for (uint i = simd_lane; i < n16; i += 32u) {
            const uint4 wv = w4[i];
            const uint xo = i << 2;
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < FIXED_M; ++m) {
                acc[m] += q38_dot_f32x16_u4(xm[m][xo + 0u], xm[m][xo + 1u], xm[m][xo + 2u], xm[m][xo + 3u], wv);
            }
        }
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < FIXED_M; ++m) {
            const float val = simd_sum(acc[m]) * ws;
            if (simd_lane == 0u) {
                if (!isfinite(val)) {
                    bnan[m] = true;
                } else if (val > bv[m] || (val == bv[m] && r < bi[m])) {
                    bv[m] = val;
                    bi[m] = r;
                }
            }
        }
    }

    if (simd_lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < FIXED_M; ++m) {
            tg_v[m][simd_id] = bv[m];
            tg_i[m][simd_id] = bi[m];
            tg_nan[m][simd_id] = bnan[m] ? 1u : 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < FIXED_M) {
        const uint m = tid;
        bool any_n = (tg_nan[m][0] | tg_nan[m][1] | tg_nan[m][2] | tg_nan[m][3]) != 0u;
        float best_v = tg_v[m][0];
        uint best_i = tg_i[m][0];
        #pragma clang loop unroll(full)
        for (uint s = 1u; s < 4u; ++s) {
            if (tg_v[m][s] > best_v || (tg_v[m][s] == best_v && tg_i[m][s] < best_i)) {
                best_v = tg_v[m][s];
                best_i = tg_i[m][s];
            }
        }
        const ulong out_idx = (ulong)m * (ulong)p.num_blocks + (ulong)blk;
        part_vals[out_idx] = any_n ? NAN : best_v;
        part_idxs[out_idx] = any_n ? 0xffffffffu : best_i;
    }
}

kernel void qwen38_lm_head_argmax_smallm_f32_stage1(
    device const float* x_f32 [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* part_vals [[buffer(3)]],
    device uint* part_idxs [[buffer(4)]],
    constant Q38LmHeadArgmaxParams& p [[buffer(5)]],
    uint blk [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (blk >= p.num_blocks || p.m == 0u || p.m > 4u || (p.k & 15u) != 0u) return;
    threadgroup float tg_v[4][4];
    threadgroup uint tg_i[4][4];
    threadgroup uint tg_nan[4][4];
    if (p.m == 1u) {
        qwen38_lm_head_argmax_smallm_impl<1u>(x_f32, w_i8, w_scales, part_vals, part_idxs, p, tg_v, tg_i, tg_nan, blk, tid, simd_lane, simd_id);
    } else if (p.m == 2u) {
        qwen38_lm_head_argmax_smallm_impl<2u>(x_f32, w_i8, w_scales, part_vals, part_idxs, p, tg_v, tg_i, tg_nan, blk, tid, simd_lane, simd_id);
    } else if (p.m == 3u) {
        qwen38_lm_head_argmax_smallm_impl<3u>(x_f32, w_i8, w_scales, part_vals, part_idxs, p, tg_v, tg_i, tg_nan, blk, tid, simd_lane, simd_id);
    } else {
        qwen38_lm_head_argmax_smallm_impl<4u>(x_f32, w_i8, w_scales, part_vals, part_idxs, p, tg_v, tg_i, tg_nan, blk, tid, simd_lane, simd_id);
    }
}

// Stage 2: 1-TG per row reduction across `num_blocks` partials -> `out_tok[m]`.
// Grid = (M, 1, 1), TG = (256, 1, 1).
kernel void qwen38_lm_head_argmax_stage2(
    device const float* part_vals [[buffer(0)]],
    device const uint* part_idxs [[buffer(1)]],
    device uint* out_tok [[buffer(2)]],
    constant Q38LmHeadArgmaxParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.m) return;
    const ulong base = (ulong)row * (ulong)p.num_blocks;

    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    bool has_nan = false;

    for (uint i = tid; i < p.num_blocks; i += 256u) {
        const float v = part_vals[base + i];
        const uint id = part_idxs[base + i];
        if (!isfinite(v) || id == 0xffffffffu) {
            if (id == 0xffffffffu && isnan(v)) has_nan = true;
            else if (!isfinite(v)) has_nan = true;
        } else if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }

    const bool sg_nan = simd_any(has_nan);
    const float sg_m = simd_max(bv);
    const uint sg_i = simd_min((bv == sg_m) ? bi : 0xffffffffu);

    threadgroup float red_v[8];
    threadgroup uint red_i[8];
    threadgroup uint red_nan[8];
    if (simd_lane == 0u) {
        red_v[simd_id] = sg_m;
        red_i[simd_id] = sg_i;
        red_nan[simd_id] = sg_nan ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lv = (simd_lane < 8u) ? red_v[simd_lane] : -INFINITY;
        const uint li = (simd_lane < 8u) ? red_i[simd_lane] : 0xffffffffu;
        const bool ln = (simd_lane < 8u) ? (red_nan[simd_lane] != 0u) : false;
        const bool any_n = simd_any(ln);
        const float gm = simd_max(lv);
        const uint gi = simd_min((lv == gm) ? li : 0xffffffffu);
        if (simd_lane == 0u) {
            out_tok[row] = any_n ? 0xffffffffu : gi;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. On-the-Fly Q4-G64 MTP Compression + Fused Q4-G64 MTP Body Kernels
//    Compresses 425 MiB per-row INT8 MTP body -> 239 MiB Q4-G64 (1.78x less DRAM!)
//    and cuts MTP step dispatches from 23 -> 9!
// ---------------------------------------------------------------------------

struct Q38Q4G64Params {
    uint rows;
    uint cols;    // multiple of 64
    uint groups;  // cols / 64
    uint add_res; // 0 = overwrite, 1 = out = residual + y
};

struct Q38Q4G64QkvParams {
    uint n_q;
    uint n_kv;
    uint k;      // multiple of 64
    uint groups; // k / 64
};

struct Q38MtpPrepCombineParams {
    uint seq_len;
    uint vocab_size;
    uint d_model;
    float eps;
};

// One-time GPU conversion: per-row INT8 [rows, cols] -> affine Q4-G64 (contiguous 8-elem nibble layout + half2(scale, min)).
// Packs each 8-element block as byte[p] = q[p] | (q[p+4] << 4) so `uchar4` mask/shift unpacks {q0..q3} & {q4..q7} directly!
// Grid = (rows, 1, 1), TG = (128, 1, 1).
kernel void qwen38_i8_to_q4_g64(
    device const char* src_w [[buffer(0)]],
    device const float* src_s [[buffer(1)]],
    device uchar* dst_w [[buffer(2)]],    // [rows, cols / 2]
    device half2* dst_sb [[buffer(3)]],   // [rows, cols / 64]
    constant Q38Q4G64Params& p [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (r >= p.rows) return;
    const float row_sc = src_s[r];
    device const char* src = src_w + (ulong)r * (ulong)p.cols;
    device uchar* dw = dst_w + (ulong)r * (ulong)(p.cols >> 1);
    device half2* dsb = dst_sb + (ulong)r * (ulong)p.groups;
    const uint chunk = simd_lane >> 2;
    const uint pos = simd_lane & 3u;

    for (uint g = simd_id; g < p.groups; g += 4u) {
        const uint off0 = g * 64u + chunk * 8u + pos;
        const float e0 = (float)src[off0] * row_sc;
        const float e1 = (float)src[off0 + 4u] * row_sc;
        const float wmin = simd_min(min(e0, e1));
        const float wmax = simd_max(max(e0, e1));
        const float sc = (wmax - wmin) * (1.0f / 15.0f);
        const float inv_sc = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;

        const uint q0 = (uint)clamp((int)rint((e0 - wmin) * inv_sc), 0, 15);
        const uint q1 = (uint)clamp((int)rint((e1 - wmin) * inv_sc), 0, 15);
        dw[g * 32u + simd_lane] = (uchar)(q0 | (q1 << 4));
        if (simd_lane == 0u) {
            dsb[g] = half2((half)sc, (half)wmin);
        }
    }
}

// Fused MTP prefix prep: embed(tok) + rmsnorm(emb, pre_fc_emb) + rmsnorm(hid, pre_fc_hid) + concat -> [seq_len, 2*D].
// Grid = (seq_len, 1, 1), TG = (256, 1, 1). Works for both M=1 decode and M>1 prefill!
template <typename EmbT>
static inline void qwen38_mtp_prep_combine_impl(
    device const uint* tok_ids,
    device const EmbT* embed_w,
    device const float* prev_hid,
    device const float* norm_emb_w,
    device const float* norm_hid_w,
    device float* concat_out,
    constant Q38MtpPrepCombineParams& p,
    threadgroup float* tg_e,
    threadgroup float* tg_h,
    uint row,
    uint tid,
    uint simd_lane,
    uint simd_id)
{
    if (row >= p.seq_len) return;
    const uint tok = tok_ids[row];
    const ulong emb_base = (ulong)(tok < p.vocab_size ? tok : 0u) * (ulong)p.d_model;
    const ulong hid_base = (ulong)row * (ulong)p.d_model;
    const ulong out_base = (ulong)row * (ulong)(2u * p.d_model);

    float sq_e = 0.0f;
    float sq_h = 0.0f;
    for (uint i = tid; i < p.d_model; i += 256u) {
        const float ev = float(embed_w[emb_base + i]);
        const float hv = prev_hid[hid_base + i];
        sq_e = fma(ev, ev, sq_e);
        sq_h = fma(hv, hv, sq_h);
    }
    const float se = simd_sum(sq_e);
    const float sh_v = simd_sum(sq_h);

    if (simd_lane == 0u) {
        tg_e[simd_id] = se;
        tg_h[simd_id] = sh_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_e = 0.0f;
    float tot_h = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        tot_e += tg_e[s];
        tot_h += tg_h[s];
    }
    const float inv_e = 1.0f / sqrt(tot_e / (float)p.d_model + p.eps);
    const float inv_h = 1.0f / sqrt(tot_h / (float)p.d_model + p.eps);

    for (uint i = tid; i < p.d_model; i += 256u) {
        const float ev = float(embed_w[emb_base + i]) * inv_e * norm_emb_w[i];
        const float hv = prev_hid[hid_base + i] * inv_h * norm_hid_w[i];
        concat_out[out_base + i] = ev;
        concat_out[out_base + p.d_model + i] = hv;
    }
}

kernel void qwen38_mtp_prep_combine_f16emb_f32(
    device const uint* tok_ids [[buffer(0)]],
    device const half* embed_w [[buffer(1)]],
    device const float* prev_hid [[buffer(2)]],
    device const float* norm_emb_w [[buffer(3)]],
    device const float* norm_hid_w [[buffer(4)]],
    device float* concat_out [[buffer(5)]],
    constant Q38MtpPrepCombineParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_e[8];
    threadgroup float tg_h[8];
    qwen38_mtp_prep_combine_impl<half>(tok_ids, embed_w, prev_hid, norm_emb_w, norm_hid_w, concat_out, p, tg_e, tg_h, row, tid, simd_lane, simd_id);
}

kernel void qwen38_mtp_prep_combine_f32emb_f32(
    device const uint* tok_ids [[buffer(0)]],
    device const float* embed_w [[buffer(1)]],
    device const float* prev_hid [[buffer(2)]],
    device const float* norm_emb_w [[buffer(3)]],
    device const float* norm_hid_w [[buffer(4)]],
    device float* concat_out [[buffer(5)]],
    constant Q38MtpPrepCombineParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_e[8];
    threadgroup float tg_h[8];
    qwen38_mtp_prep_combine_impl<float>(tok_ids, embed_w, prev_hid, norm_emb_w, norm_hid_w, concat_out, p, tg_e, tg_h, row, tid, simd_lane, simd_id);
}

static inline float q38_q4_sum_f32x16(float4 x0, float4 x1, float4 x2, float4 x3) {
    const float4 s = (x0 + x1) + (x2 + x3);
    return (s.x + s.y) + (s.z + s.w);
}

static inline float q38_q4_dot_f32x16_u2(float4 x0, float4 x1, float4 x2, float4 x3, uint2 w2) {
    const uchar4 b0 = as_type<uchar4>(w2.x);
    const uchar4 b1 = as_type<uchar4>(w2.y);
    return (dot(x0, float4(b0 & uchar4(0x0Fu))) + dot(x1, float4(b0 >> uchar4(4u))))
         + (dot(x2, float4(b1 & uchar4(0x0Fu))) + dot(x3, float4(b1 >> uchar4(4u))));
}

static inline void q38_q4_unpack_f32x16_u2(
    uint2 w2,
    half2 sb,
    thread float4& d0,
    thread float4& d1,
    thread float4& d2,
    thread float4& d3)
{
    const float4 sc = float4((float)sb.x);
    const float4 bi = float4((float)sb.y);
    const uchar4 b0 = as_type<uchar4>(w2.x);
    const uchar4 b1 = as_type<uchar4>(w2.y);
    d0 = fma(float4(b0 & uchar4(0x0Fu)), sc, bi);
    d1 = fma(float4(b0 >> uchar4(4u)),   sc, bi);
    d2 = fma(float4(b1 & uchar4(0x0Fu)), sc, bi);
    d3 = fma(float4(b1 >> uchar4(4u)),   sc, bi);
}

static inline float2 q38_q4_g64_two_row_dot(
    device const float* x,
    device const uchar* rw0,
    device const half2* rsb0,
    device const uchar* rw1,
    device const half2* rsb1,
    bool has_r1,
    uint cols,
    uint simd_lane)
{
    float a0 = 0.0f;
    float a1 = 0.0f;
    device const float4* xm = reinterpret_cast<device const float4*>(x);
    if ((cols & 1023u) == 0u) {
        const uint n_u4 = cols >> 5;
        device const uint4* w0 = reinterpret_cast<device const uint4*>(rw0);
        device const uint4* w1 = reinterpret_cast<device const uint4*>(rw1);
        for (uint u = simd_lane; u < n_u4; u += 32u) {
            const uint g = u >> 1;
            const uint4 wv0 = w0[u];
            const uint4 wv1 = has_r1 ? w1[u] : wv0;
            const half2 s0 = rsb0[g];
            const half2 s1 = has_r1 ? rsb1[g] : s0;
            const uint x_off = u << 3;
            const float4 xv0 = xm[x_off + 0u], xv1 = xm[x_off + 1u], xv2 = xm[x_off + 2u], xv3 = xm[x_off + 3u];
            const float xs_lo = q38_q4_sum_f32x16(xv0, xv1, xv2, xv3);
            const float d0_lo = q38_q4_dot_f32x16_u2(xv0, xv1, xv2, xv3, wv0.xy);
            const float d1_lo = has_r1 ? q38_q4_dot_f32x16_u2(xv0, xv1, xv2, xv3, wv1.xy) : 0.0f;
            const float4 xv4 = xm[x_off + 4u], xv5 = xm[x_off + 5u], xv6 = xm[x_off + 6u], xv7 = xm[x_off + 7u];
            const float xs_hi = q38_q4_sum_f32x16(xv4, xv5, xv6, xv7);
            const float d0_hi = q38_q4_dot_f32x16_u2(xv4, xv5, xv6, xv7, wv0.zw);
            const float d1_hi = has_r1 ? q38_q4_dot_f32x16_u2(xv4, xv5, xv6, xv7, wv1.zw) : 0.0f;
            const float xs = xs_lo + xs_hi;
            a0 += fma(d0_lo + d0_hi, (float)s0.x, (float)s0.y * xs);
            if (has_r1) a1 += fma(d1_lo + d1_hi, (float)s1.x, (float)s1.y * xs);
        }
    } else {
        const uint n_u2 = cols >> 4;
        device const uint2* w0 = reinterpret_cast<device const uint2*>(rw0);
        device const uint2* w1 = reinterpret_cast<device const uint2*>(rw1);
        for (uint u = simd_lane; u < n_u2; u += 32u) {
            const uint g = u >> 2;
            const uint2 wv0 = w0[u];
            const uint2 wv1 = has_r1 ? w1[u] : wv0;
            const half2 s0 = rsb0[g];
            const half2 s1 = has_r1 ? rsb1[g] : s0;
            const uint x_off = u << 2;
            const float4 xv0 = xm[x_off + 0u], xv1 = xm[x_off + 1u], xv2 = xm[x_off + 2u], xv3 = xm[x_off + 3u];
            const float xs = q38_q4_sum_f32x16(xv0, xv1, xv2, xv3);
            a0 += fma(q38_q4_dot_f32x16_u2(xv0, xv1, xv2, xv3, wv0), (float)s0.x, (float)s0.y * xs);
            if (has_r1) a1 += fma(q38_q4_dot_f32x16_u2(xv0, xv1, xv2, xv3, wv1), (float)s1.x, (float)s1.y * xs);
        }
    }
    return float2(simd_sum(a0), has_r1 ? simd_sum(a1) : 0.0f);
}

// Vectorized 2-Row/SG uint4 Q4-G64 M=1 GEMV (+ optional residual add). Grid = (ceil(rows/8), 1, 1), TG = (128, 1, 1).
kernel void qwen38_gemv_q4_g64_f32(
    device const float* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const half2* sb [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Q38Q4G64Params& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.rows) return;
    const bool has_r1 = (r0 + 1u < p.rows);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;
    const ulong row_w_stride = (ulong)(p.cols >> 1);
    const ulong row_sb_stride = (ulong)p.groups;
    const float2 y = q38_q4_g64_two_row_dot(
        x,
        w + (ulong)r0 * row_w_stride, sb + (ulong)r0 * row_sb_stride,
        w + (ulong)r1 * row_w_stride, sb + (ulong)r1 * row_sb_stride,
        has_r1, p.cols, simd_lane);
    if (simd_lane == 0u) {
        out[r0] = (p.add_res != 0u) ? (residual[r0] + y.x) : y.x;
        if (has_r1) out[r1] = (p.add_res != 0u) ? (residual[r1] + y.y) : y.y;
    }
}

// Vectorized 2-Row/SG uint4 Fused Q+K+V Q4-G64 M=1 GEMV (reads `x` ONCE across 2 rows x all 3 projections!).
// Grid = (ceil((n_q + 2*n_kv)/8), 1, 1), TG = (128, 1, 1).
kernel void qwen38_gemv_q4_g64_qkv_f32(
    device const float* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const half2* sbq [[buffer(2)]],
    device const uchar* wk [[buffer(3)]],
    device const half2* sbk [[buffer(4)]],
    device const uchar* wv [[buffer(5)]],
    device const half2* sbv [[buffer(6)]],
    device float* out_q [[buffer(7)]],
    device float* out_k [[buffer(8)]],
    device float* out_v [[buffer(9)]],
    constant Q38Q4G64QkvParams& p [[buffer(10)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    const uint n_qk = p.n_q + p.n_kv;
    const uint total = n_qk + p.n_kv;
    if (r0 >= total) return;
    const bool has_r1 = (r0 + 1u < total);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const ulong row_w_stride = (ulong)(p.k >> 1);
    const ulong row_sb_stride = (ulong)p.groups;

    device const uchar* rw0;
    device const half2* rsb0;
    device float* dst0;
    uint dst_idx0;
    if (r0 < p.n_q) {
        rw0 = wq + (ulong)r0 * row_w_stride;
        rsb0 = sbq + (ulong)r0 * row_sb_stride;
        dst0 = out_q; dst_idx0 = r0;
    } else if (r0 < n_qk) {
        const uint lr = r0 - p.n_q;
        rw0 = wk + (ulong)lr * row_w_stride;
        rsb0 = sbk + (ulong)lr * row_sb_stride;
        dst0 = out_k; dst_idx0 = lr;
    } else {
        const uint lr = r0 - n_qk;
        rw0 = wv + (ulong)lr * row_w_stride;
        rsb0 = sbv + (ulong)lr * row_sb_stride;
        dst0 = out_v; dst_idx0 = lr;
    }

    device const uchar* rw1 = rw0;
    device const half2* rsb1 = rsb0;
    device float* dst1 = dst0;
    uint dst_idx1 = dst_idx0;
    if (has_r1) {
        if (r1 < p.n_q) {
            rw1 = wq + (ulong)r1 * row_w_stride;
            rsb1 = sbq + (ulong)r1 * row_sb_stride;
            dst1 = out_q; dst_idx1 = r1;
        } else if (r1 < n_qk) {
            const uint lr = r1 - p.n_q;
            rw1 = wk + (ulong)lr * row_w_stride;
            rsb1 = sbk + (ulong)lr * row_sb_stride;
            dst1 = out_k; dst_idx1 = lr;
        } else {
            const uint lr = r1 - n_qk;
            rw1 = wv + (ulong)lr * row_w_stride;
            rsb1 = sbv + (ulong)lr * row_sb_stride;
            dst1 = out_v; dst_idx1 = lr;
        }
    }

    const float2 y = q38_q4_g64_two_row_dot(x, rw0, rsb0, rw1, rsb1, has_r1, p.k, simd_lane);
    if (simd_lane == 0u) {
        dst0[dst_idx0] = y.x;
        if (has_r1) dst1[dst_idx1] = y.y;
    }
}

// Vectorized 2-Row/SG uint4 Fused SwiGLU Q4-G64 M=1 GEMV: out[r] = silu(dot(x, W_gate[r])) * dot(x, W_up[r]).
// Grid = (ceil(rows/8), 1, 1), TG = (128, 1, 1).
kernel void qwen38_gemv_q4_g64_swiglu_f32(
    device const float* x [[buffer(0)]],
    device const uchar* wg [[buffer(1)]],
    device const half2* sbg [[buffer(2)]],
    device const uchar* wu [[buffer(3)]],
    device const half2* sbu [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Q38Q4G64Params& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.rows) return;
    const bool has_r1 = (r0 + 1u < p.rows);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;

    const ulong w_stride = (ulong)(p.cols >> 1);
    const ulong sb_stride = (ulong)p.groups;
    device const half2* rsbg0 = sbg + (ulong)r0 * sb_stride;
    device const half2* rsbu0 = sbu + (ulong)r0 * sb_stride;
    device const half2* rsbg1 = sbg + (ulong)r1 * sb_stride;
    device const half2* rsbu1 = sbu + (ulong)r1 * sb_stride;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    device const float4* xm = reinterpret_cast<device const float4*>(x);
    if ((p.cols & 1023u) == 0u) {
        const uint n_u4 = p.cols >> 5;
        device const uint4* wg0 = reinterpret_cast<device const uint4*>(wg + (ulong)r0 * w_stride);
        device const uint4* wu0 = reinterpret_cast<device const uint4*>(wu + (ulong)r0 * w_stride);
        device const uint4* wg1 = reinterpret_cast<device const uint4*>(wg + (ulong)r1 * w_stride);
        device const uint4* wu1 = reinterpret_cast<device const uint4*>(wu + (ulong)r1 * w_stride);
        for (uint u = simd_lane; u < n_u4; u += 32u) {
            const uint g = u >> 1;
            const uint4 wvg0 = wg0[u], wvu0 = wu0[u];
            const uint4 wvg1 = has_r1 ? wg1[u] : wvg0;
            const uint4 wvu1 = has_r1 ? wu1[u] : wvu0;
            const half2 sg0 = rsbg0[g], su0 = rsbu0[g];
            const half2 sg1 = has_r1 ? rsbg1[g] : sg0;
            const half2 su1 = has_r1 ? rsbu1[g] : su0;
            const uint x_off = u << 3;
            const float4 xv0 = xm[x_off + 0u], xv1 = xm[x_off + 1u], xv2 = xm[x_off + 2u], xv3 = xm[x_off + 3u];
            const float xs_lo = q38_q4_sum_f32x16(xv0, xv1, xv2, xv3);
            const float dg0_lo = q38_q4_dot_f32x16_u2(xv0, xv1, xv2, xv3, wvg0.xy);
            const float du0_lo = q38_q4_dot_f32x16_u2(xv0, xv1, xv2, xv3, wvu0.xy);
            const float dg1_lo = has_r1 ? q38_q4_dot_f32x16_u2(xv0, xv1, xv2, xv3, wvg1.xy) : 0.0f;
            const float du1_lo = has_r1 ? q38_q4_dot_f32x16_u2(xv0, xv1, xv2, xv3, wvu1.xy) : 0.0f;
            const float4 xv4 = xm[x_off + 4u], xv5 = xm[x_off + 5u], xv6 = xm[x_off + 6u], xv7 = xm[x_off + 7u];
            const float xs_hi = q38_q4_sum_f32x16(xv4, xv5, xv6, xv7);
            const float dg0_hi = q38_q4_dot_f32x16_u2(xv4, xv5, xv6, xv7, wvg0.zw);
            const float du0_hi = q38_q4_dot_f32x16_u2(xv4, xv5, xv6, xv7, wvu0.zw);
            const float dg1_hi = has_r1 ? q38_q4_dot_f32x16_u2(xv4, xv5, xv6, xv7, wvg1.zw) : 0.0f;
            const float du1_hi = has_r1 ? q38_q4_dot_f32x16_u2(xv4, xv5, xv6, xv7, wvu1.zw) : 0.0f;
            const float xs = xs_lo + xs_hi;
            ag0 += fma(dg0_lo + dg0_hi, (float)sg0.x, (float)sg0.y * xs);
            au0 += fma(du0_lo + du0_hi, (float)su0.x, (float)su0.y * xs);
            if (has_r1) {
                ag1 += fma(dg1_lo + dg1_hi, (float)sg1.x, (float)sg1.y * xs);
                au1 += fma(du1_lo + du1_hi, (float)su1.x, (float)su1.y * xs);
            }
        }
    } else {
        const uint n_u2 = p.cols >> 4;
        device const uint2* wg0 = reinterpret_cast<device const uint2*>(wg + (ulong)r0 * w_stride);
        device const uint2* wu0 = reinterpret_cast<device const uint2*>(wu + (ulong)r0 * w_stride);
        device const uint2* wg1 = reinterpret_cast<device const uint2*>(wg + (ulong)r1 * w_stride);
        device const uint2* wu1 = reinterpret_cast<device const uint2*>(wu + (ulong)r1 * w_stride);
        for (uint u = simd_lane; u < n_u2; u += 32u) {
            const uint g = u >> 2;
            const uint2 wvg0 = wg0[u], wvu0 = wu0[u];
            const uint2 wvg1 = has_r1 ? wg1[u] : wvg0;
            const uint2 wvu1 = has_r1 ? wu1[u] : wvu0;
            const half2 sg0 = rsbg0[g], su0 = rsbu0[g];
            const half2 sg1 = has_r1 ? rsbg1[g] : sg0;
            const half2 su1 = has_r1 ? rsbu1[g] : su0;
            const uint x_off = u << 2;
            const float4 xv0 = xm[x_off + 0u], xv1 = xm[x_off + 1u], xv2 = xm[x_off + 2u], xv3 = xm[x_off + 3u];
            const float xs = q38_q4_sum_f32x16(xv0, xv1, xv2, xv3);
            ag0 += fma(q38_q4_dot_f32x16_u2(xv0, xv1, xv2, xv3, wvg0), (float)sg0.x, (float)sg0.y * xs);
            au0 += fma(q38_q4_dot_f32x16_u2(xv0, xv1, xv2, xv3, wvu0), (float)su0.x, (float)su0.y * xs);
            if (has_r1) {
                ag1 += fma(q38_q4_dot_f32x16_u2(xv0, xv1, xv2, xv3, wvg1), (float)sg1.x, (float)sg1.y * xs);
                au1 += fma(q38_q4_dot_f32x16_u2(xv0, xv1, xv2, xv3, wvu1), (float)su1.x, (float)su1.y * xs);
            }
        }
    }
    const float gv0 = simd_sum(ag0);
    const float uv0 = simd_sum(au0);
    const float gv1 = has_r1 ? simd_sum(ag1) : 0.0f;
    const float uv1 = has_r1 ? simd_sum(au1) : 0.0f;
    if (simd_lane == 0u) {
        out[r0] = (gv0 / (1.0f + exp(-gv0))) * uv0;
        if (has_r1) out[r1] = (gv1 / (1.0f + exp(-gv1))) * uv1;
    }
}

// ---------------------------------------------------------------------------
// 5. Windowed 2-Bit Coarse LM Head + Hardware Indirect Early-Exit MTP Sampler
// ---------------------------------------------------------------------------

struct Q38Coarse2WindowParams {
    uint vocab_size;
    uint d;          // multiple of 64 (5120)
    uint groups;     // d / 64 (80)
    uint top_k;      // <= 32
    uint prefix_len; // 0 = full vocab_size; otherwise [0..prefix_len)
    uint tail_start; // [tail_start..vocab_size) when prefix_len > 0 && tail_start < vocab_size
    uint _pad0;
    uint _pad1;
};

struct Q38MtpSampleGatedParams {
    uint top_k_cand;     // <= 32
    uint top_k_out;      // <= 32
    uint step_idx;       // 0..7
    uint is_stochastic;  // 0 = greedy, 1 = stochastic
    float inv_temp;
    float top_p;
    float min_p;
    float u_rand;
    uint max_k;          // total steps in chain (<= 8)
    uint slots_per_step; // indirect arg slots per gated step
    float min_top1_prob; // early-exit threshold for step top1 prob
    float min_cum_prob;  // early-exit threshold for cumulative chain prob
};

// Windowed 2-bit Coarse LM Head GEMV + per-SG Top-4 Candidate Extraction.
// Scans only `[0..prefix_len) U [tail_start..vocab_size)` (4-7x less DRAM on English/code!).
// Grid: (128, 1, 1), TG: (128, 1, 1).
kernel void qwen38_coarse2_lm_head_topk_windowed_stage1_f32(
    device const float* x_in [[buffer(0)]],
    device const uchar* coarse_w [[buffer(1)]],
    device const half2* coarse_sb [[buffer(2)]],
    device uint* part_ids [[buffer(3)]],
    device float* part_vals [[buffer(4)]],
    constant Q38Coarse2WindowParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half tg_x[5120];
    threadgroup float tg_xsum[80];
    const uint groups = p.groups;
    const bool use_tg = (p.d <= 5120u && groups <= 80u);
    if (use_tg) {
        for (uint i = tid; i < p.d; i += 128u) {
            tg_x[i] = half(x_in[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = simd_id; g < groups; g += 4u) {
            const uint base = g * 64u + simd_lane * 2u;
            const float s = simd_sum(float(tg_x[base]) + float(tg_x[base + 1u]));
            if (simd_lane == 0u) tg_xsum[g] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint sg_global = tg_id * 4u + simd_id;
    const uint num_sgs = 512u;
    const uint row_bytes = p.d >> 2;

    const bool windowed = (p.prefix_len > 0u && p.prefix_len < p.vocab_size);
    const uint pref_len = windowed ? p.prefix_len : p.vocab_size;
    const uint tail_start = (windowed && p.tail_start >= pref_len && p.tail_start < p.vocab_size) ? p.tail_start : p.vocab_size;
    const uint tail_len = p.vocab_size - tail_start;
    const uint eff_total = pref_len + tail_len;

    float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY, bv3 = -INFINITY;
    uint bi0 = 0xffffffffu, bi1 = 0xffffffffu, bi2 = 0xffffffffu, bi3 = 0xffffffffu;

    for (uint idx = sg_global; idx < eff_total; idx += num_sgs) {
        const uint r = (idx < pref_len) ? idx : (tail_start + (idx - pref_len));
        device const uint4* rw = reinterpret_cast<device const uint4*>(coarse_w + (ulong)r * (ulong)row_bytes);
        device const half2* rsb = coarse_sb + (ulong)r * (ulong)groups;
        float acc = 0.0f;
        for (uint g = simd_lane; g < groups; g += 32u) {
            const uint4 w4 = rw[g];
            const half2 sb = rsb[g];
            const float sc = (float)sb.x;
            const float bi = (float)sb.y;
            const uint x_off = g * 64u;
            float dq = 0.0f;
            float xs = use_tg ? tg_xsum[g] : 0.0f;
            const uint words[4] = { w4.x, w4.y, w4.z, w4.w };
            for (uint wi = 0u; wi < 4u; ++wi) {
                uint word = words[wi];
                const uint base_i = x_off + wi * 16u;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) {
                    const float xv = use_tg ? float(tg_x[base_i + j]) : x_in[base_i + j];
                    if (!use_tg) xs += xv;
                    dq = fma((float)(word & 3u), xv, dq);
                    word >>= 2;
                }
            }
            acc += fma(dq, sc, bi * xs);
        }
        const float dot_val = simd_sum(acc);
        if (simd_lane == 0u && dot_val > bv3) {
            if (dot_val > bv0) {
                bv3 = bv2; bi3 = bi2;
                bv2 = bv1; bi2 = bi1;
                bv1 = bv0; bi1 = bi0;
                bv0 = dot_val; bi0 = r;
            } else if (dot_val > bv1) {
                bv3 = bv2; bi3 = bi2;
                bv2 = bv1; bi2 = bi1;
                bv1 = dot_val; bi1 = r;
            } else if (dot_val > bv2) {
                bv3 = bv2; bi3 = bi2;
                bv2 = dot_val; bi2 = r;
            } else {
                bv3 = dot_val; bi3 = r;
            }
        }
    }

    if (simd_lane == 0u) {
        const uint out_off = sg_global * 4u;
        part_ids[out_off + 0u] = bi0; part_vals[out_off + 0u] = bv0;
        part_ids[out_off + 1u] = bi1; part_vals[out_off + 1u] = bv1;
        part_ids[out_off + 2u] = bi2; part_vals[out_off + 2u] = bv2;
        part_ids[out_off + 3u] = bi3; part_vals[out_off + 3u] = bv3;
    }
}

// 1-SG Rescore Sort + Sampler + Hardware Indirect Early-Exit Gate for Single-CB MTP-N!
// Supports K <= 128 (4 elements/lane in 1 SG, zero TG barriers!).
// Grid = (1, 1, 1), TG = (32, 1, 1).
// ctrl_buf layout: [0] = stop_flag, [1] = executed_steps, [2] = bitcast<uint>(cum_prob).
kernel void qwen38_rescore_sort_sample_mtp_gated_f32(
    device const uint* cand_ids          [[buffer(0)]],
    device const float* rescored_vals    [[buffer(1)]],
    device uint* next_tok_buf            [[buffer(2)]],
    device uint* out_tokens              [[buffer(3)]], // [8]
    device float* out_top1_probs         [[buffer(4)]], // [8]
    device uint* out_topk_ids            [[buffer(5)]], // [8 * 128]
    device float* out_topk_probs         [[buffer(6)]], // [8 * 128]
    device uint* out_topk_lens           [[buffer(7)]], // [8]
    device uint* ctrl_buf                [[buffer(8)]], // [8] u32
    device uint* indirect_args           [[buffer(9)]], // [(max_k - 1) * slots_per_step * 4] u32
    constant Q38MtpSampleGatedParams& p  [[buffer(10)]],
    uint simd_lane                       [[thread_index_in_simdgroup]])
{
    const uint K = p.top_k_cand;
    if (K == 0u || K > 128u || ctrl_buf[0] != 0u) return;

    float v[4];
    uint id[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint idx = simd_lane + j * 32u;
        v[j] = (idx < K) ? rescored_vals[idx] : -INFINITY;
        id[j] = (idx < K) ? cand_ids[idx] : 0xffffffffu;
    }

    threadgroup uint s_id[128];
    threadgroup float s_val[128];

    for (uint r = 0u; r < K; ++r) {
        float bv = v[0];
        uint bi = id[0];
        #pragma clang loop unroll(full)
        for (uint j = 1u; j < 4u; ++j) {
            if (v[j] > bv || (v[j] == bv && id[j] < bi)) {
                bv = v[j];
                bi = id[j];
            }
        }
        const float gm = simd_max(bv);
        const uint gi = simd_min((bv == gm) ? bi : 0xffffffffu);
        if (simd_lane == 0u) {
            s_id[r] = gi;
            s_val[r] = gm;
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            if (id[j] == gi) {
                v[j] = -INFINITY;
                id[j] = 0xffffffffu;
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_in = min(K, max(1u, p.top_k_out));
    const uint n_soft = (p.is_stochastic == 0u) ? K : n_in;
    const float gmax = s_val[0];
    const float inv_t_log2 = ((p.is_stochastic != 0u) ? p.inv_temp : 1.0f) * M_LOG2E_F;

    threadgroup float tg_w[128];
    float w_lane_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint idx = simd_lane + j * 32u;
        const float wj = (idx < n_soft && isfinite(s_val[idx]))
            ? exp2((s_val[idx] - gmax) * inv_t_log2)
            : 0.0f;
        tg_w[idx] = wj;
        w_lane_sum += wj;
    }
    const float w_sum = simd_sum(w_lane_sum);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint stop_u = 0u;
    if (simd_lane == 0u) {
        const uint base_out = p.step_idx * 128u;
        float top1_p = 0.0f;
        uint tok = 0u;

        if (p.is_stochastic == 0u || !(w_sum > 0.0f) || !isfinite(w_sum)) {
            tok = (s_id[0] != 0xffffffffu) ? s_id[0] : 0u;
            top1_p = (w_sum > 0.0f && isfinite(w_sum)) ? (tg_w[0] / w_sum) : 0.0f;
            next_tok_buf[0] = tok;
            out_tokens[p.step_idx] = tok;
            out_top1_probs[p.step_idx] = top1_p;
            out_topk_ids[base_out] = tok;
            out_topk_probs[base_out] = 1.0f;
            out_topk_lens[p.step_idx] = 1u;
        } else {
            uint n_eff = n_in;
            if (p.min_p > 0.0f) {
                const float thresh = tg_w[0] * p.min_p;
                uint keep = 1u;
                while (keep < n_eff && tg_w[keep] >= thresh) ++keep;
                n_eff = keep;
            }
            if (p.top_p > 0.0f && p.top_p < 1.0f) {
                float csum = 0.0f;
                uint keep = 0u;
                while (keep < n_eff) {
                    csum += tg_w[keep] / w_sum;
                    ++keep;
                    if (csum >= p.top_p) break;
                }
                n_eff = max(1u, min(keep, n_eff));
            }
            float eff_sum = 0.0f;
            for (uint i = 0u; i < n_eff; ++i) eff_sum += tg_w[i];
            const float inv_eff = (eff_sum > 0.0f) ? (1.0f / eff_sum) : 0.0f;

            float cdf = 0.0f;
            uint picked = n_eff - 1u;
            bool found = false;
            for (uint i = 0u; i < n_eff; ++i) {
                const float pi = tg_w[i] * inv_eff;
                out_topk_ids[base_out + i] = s_id[i];
                out_topk_probs[base_out + i] = pi;
                cdf += pi;
                if (!found && p.u_rand <= cdf) {
                    picked = i;
                    found = true;
                }
            }
            tok = (s_id[picked] != 0xffffffffu) ? s_id[picked] : 0u;
            top1_p = tg_w[0] * inv_eff;
            next_tok_buf[0] = tok;
            out_tokens[p.step_idx] = tok;
            out_top1_probs[p.step_idx] = top1_p;
            out_topk_lens[p.step_idx] = n_eff;
        }

        const float prev_cum = as_type<float>(ctrl_buf[2]);
        const float next_cum = prev_cum * top1_p;
        ctrl_buf[2] = as_type<uint>(next_cum);
        ctrl_buf[1] = p.step_idx + 1u;

        bool stop = false;
        if (p.step_idx + 1u < p.max_k) {
            if (p.min_top1_prob > 0.0f && top1_p < p.min_top1_prob) stop = true;
            if (p.min_cum_prob > 0.0f && next_cum < p.min_cum_prob) stop = true;
        }
        if (stop) ctrl_buf[0] = 1u;
        stop_u = stop ? 1u : 0u;
    }
    const uint should_stop_sh = simd_broadcast(stop_u, 0u);

    if (should_stop_sh != 0u && p.step_idx + 1u < p.max_k && p.slots_per_step > 0u) {
        device uint4* ind4 = reinterpret_cast<device uint4*>(indirect_args);
        const uint start_slot = (p.step_idx + 1u) * p.slots_per_step;
        const uint total_slots = p.max_k * p.slots_per_step;
        for (uint s = start_slot + simd_lane; s < total_slots; s += 32u) {
            ind4[s] = uint4(0u, 0u, 0u, 0u);
        }
    }
}

struct Q38MtpSampleGatedV2Params {
    uint top_k_cand;           // <= 128
    uint top_k_out;            // <= 128
    uint step_idx;             // 0..7
    uint is_stochastic;        // 0 = greedy, 1 = stochastic
    float inv_temp;
    float top_p;
    float min_p;
    float u_rand;
    uint max_k;                // total steps in chain (<= 8)
    uint slots_per_step;       // indirect arg slots per gated step
    float min_top1_prob;       // early-exit threshold for effective step prob
    float min_cum_prob;        // early-exit threshold for cumulative chain prob
    float emp_step_acc;        // empirical per-step acceptance rate (> 0 enables rate-maximizing + n_eff gate)
    float cur_verify_ms;       // verify latency for current draft length
    float step_draft_ms;       // marginal latency of one additional draft step
    float next_verify_delta_ms;// marginal verify latency increase for +1 draft token
};

// Rate-Maximizing + Nucleus-Calibrated (n_eff) GPU Early-Exit MTP Sampler (V2).
// Supports K <= 128 (4 elements/lane in 1 SG, zero TG barriers!).
// ctrl_buf layout: [0]=stop_flag, [1]=executed_steps, [2]=cum_prob, [3]=reserved, [4]=acc_cum_sum, [5]=n_eff_decay.
// Grid = (1, 1, 1), TG = (32, 1, 1).
kernel void qwen38_rescore_sort_sample_mtp_gated_v2_f32(
    device const uint* cand_ids            [[buffer(0)]],
    device const float* rescored_vals      [[buffer(1)]],
    device uint* next_tok_buf              [[buffer(2)]],
    device uint* out_tokens                [[buffer(3)]], // [8]
    device float* out_top1_probs           [[buffer(4)]], // [8]
    device uint* out_topk_ids              [[buffer(5)]], // [8 * 128]
    device float* out_topk_probs           [[buffer(6)]], // [8 * 128]
    device uint* out_topk_lens             [[buffer(7)]], // [8]
    device uint* ctrl_buf                  [[buffer(8)]], // [8] u32
    device uint* indirect_args             [[buffer(9)]], // [max_k * slots_per_step * 4] u32
    constant Q38MtpSampleGatedV2Params& p  [[buffer(10)]],
    uint simd_lane                         [[thread_index_in_simdgroup]])
{
    const uint K = p.top_k_cand;
    if (K == 0u || K > 128u || ctrl_buf[0] != 0u) return;

    float v[4];
    uint id[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint idx = simd_lane + j * 32u;
        v[j] = (idx < K) ? rescored_vals[idx] : -INFINITY;
        id[j] = (idx < K) ? cand_ids[idx] : 0xffffffffu;
    }

    threadgroup uint s_id[128];
    threadgroup float s_val[128];

    for (uint r = 0u; r < K; ++r) {
        float bv = v[0];
        uint bi = id[0];
        #pragma clang loop unroll(full)
        for (uint j = 1u; j < 4u; ++j) {
            if (v[j] > bv || (v[j] == bv && id[j] < bi)) {
                bv = v[j];
                bi = id[j];
            }
        }
        const float gm = simd_max(bv);
        const uint gi = simd_min((bv == gm) ? bi : 0xffffffffu);
        if (simd_lane == 0u) {
            s_id[r] = gi;
            s_val[r] = gm;
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            if (id[j] == gi) {
                v[j] = -INFINITY;
                id[j] = 0xffffffffu;
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_in = min(K, max(1u, p.top_k_out));
    const uint n_soft = (p.is_stochastic == 0u) ? K : n_in;
    const float gmax = s_val[0];
    const float inv_t_log2 = ((p.is_stochastic != 0u) ? p.inv_temp : 1.0f) * M_LOG2E_F;

    threadgroup float tg_w[128];
    float w_lane_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint idx = simd_lane + j * 32u;
        const float wj = (idx < n_soft && isfinite(s_val[idx]))
            ? exp2((s_val[idx] - gmax) * inv_t_log2)
            : 0.0f;
        tg_w[idx] = wj;
        w_lane_sum += wj;
    }
    const float w_sum = simd_sum(w_lane_sum);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint stop_u = 0u;
    if (simd_lane == 0u) {
        const uint base_out = p.step_idx * 128u;
        float top1_p = 0.0f;
        uint tok = 0u;
        uint n_eff_step = 1u;

        if (p.is_stochastic == 0u || !(w_sum > 0.0f) || !isfinite(w_sum)) {
            tok = (s_id[0] != 0xffffffffu) ? s_id[0] : 0u;
            top1_p = (w_sum > 0.0f && isfinite(w_sum)) ? (tg_w[0] / w_sum) : 0.0f;
            next_tok_buf[0] = tok;
            out_tokens[p.step_idx] = tok;
            out_top1_probs[p.step_idx] = top1_p;
            out_topk_ids[base_out] = tok;
            out_topk_probs[base_out] = 1.0f;
            out_topk_lens[p.step_idx] = 1u;
        } else {
            uint n_eff = n_in;
            if (p.min_p > 0.0f) {
                const float thresh = tg_w[0] * p.min_p;
                uint keep = 1u;
                while (keep < n_eff && tg_w[keep] >= thresh) ++keep;
                n_eff = keep;
            }
            if (p.top_p > 0.0f && p.top_p < 1.0f) {
                float csum = 0.0f;
                uint keep = 0u;
                while (keep < n_eff) {
                    csum += tg_w[keep] / w_sum;
                    ++keep;
                    if (csum >= p.top_p) break;
                }
                n_eff = max(1u, min(keep, n_eff));
            }
            float eff_sum = 0.0f;
            for (uint i = 0u; i < n_eff; ++i) eff_sum += tg_w[i];
            const float inv_eff = (eff_sum > 0.0f) ? (1.0f / eff_sum) : 0.0f;

            float cdf = 0.0f;
            uint picked = n_eff - 1u;
            bool found = false;
            for (uint i = 0u; i < n_eff; ++i) {
                const float pi = tg_w[i] * inv_eff;
                out_topk_ids[base_out + i] = s_id[i];
                out_topk_probs[base_out + i] = pi;
                cdf += pi;
                if (!found && p.u_rand <= cdf) {
                    picked = i;
                    found = true;
                }
            }
            tok = (s_id[picked] != 0xffffffffu) ? s_id[picked] : 0u;
            top1_p = tg_w[0] * inv_eff;
            next_tok_buf[0] = tok;
            out_tokens[p.step_idx] = tok;
            out_top1_probs[p.step_idx] = top1_p;
            out_topk_lens[p.step_idx] = n_eff;
            n_eff_step = n_eff;
        }

        const bool gating_enabled = (p.min_top1_prob > 0.0f || p.min_cum_prob > 0.0f || p.emp_step_acc > 0.0f);
        const bool use_ext_ctrl = (p.emp_step_acc > 0.0f);
        const float emp = clamp(use_ext_ctrl ? p.emp_step_acc : 0.78f, 0.35f, 0.94f);
        float eff_step_p = top1_p;
        if (p.is_stochastic != 0u && use_ext_ctrl) {
            const float conc_acc = (n_eff_step <= 2u) ? max(top1_p, 0.88f)
                : (n_eff_step <= 6u)  ? max(top1_p, 0.80f)
                : (n_eff_step <= 12u) ? max(top1_p, 0.72f)
                : (n_eff_step <= 24u) ? max(top1_p, 0.62f)
                : (n_eff_step <= 48u) ? max(top1_p, 0.52f)
                : (n_eff_step <= 88u) ? max(top1_p, 0.44f)
                                      : max(top1_p, 0.38f);
            const float prev_decay = (p.step_idx == 0u) ? 1.0f : as_type<float>(ctrl_buf[5]);
            eff_step_p = clamp((0.60f * conc_acc + 0.40f * emp) * prev_decay, 0.0f, 0.98f);
            const float next_decay = prev_decay * ((n_eff_step <= 6u) ? 0.95f : ((n_eff_step <= 24u) ? 0.88f : 0.80f));
            ctrl_buf[5] = as_type<uint>(next_decay);
        } else if (p.is_stochastic == 0u && use_ext_ctrl && top1_p >= 0.20f) {
            eff_step_p = max(top1_p, min(0.95f, sqrt(top1_p) * (0.45f + 0.55f * emp)));
        }

        const float prev_cum = (p.step_idx == 0u) ? 1.0f : as_type<float>(ctrl_buf[2]);
        const float next_cum = prev_cum * eff_step_p;
        ctrl_buf[2] = as_type<uint>(next_cum);
        ctrl_buf[1] = p.step_idx + 1u;

        bool stop = false;
        if (gating_enabled && (p.step_idx + 1u < p.max_k)) {
            if (p.min_top1_prob > 0.0f && eff_step_p < p.min_top1_prob) stop = true;
            if (p.min_cum_prob > 0.0f && next_cum < p.min_cum_prob) stop = true;
            if (use_ext_ctrl) {
                const float prev_acc = (p.step_idx == 0u) ? 0.0f : as_type<float>(ctrl_buf[4]);
                const float new_acc = prev_acc + next_cum;
                ctrl_buf[4] = as_type<uint>(new_acc);
                if (!stop && p.next_verify_delta_ms > 0.0f) {
                    const float cur_total_ms = p.cur_verify_ms + (float)(p.step_idx + 1u) * p.step_draft_ms;
                    const float delta_ms = p.step_draft_ms + p.next_verify_delta_ms;
                    const float p_next_opt = min(0.92f, max(eff_step_p, emp));
                    if (next_cum * p_next_opt * cur_total_ms <= (1.0f + new_acc) * delta_ms) {
                        stop = true;
                    }
                }
            }
        }
        if (stop) ctrl_buf[0] = 1u;
        stop_u = stop ? 1u : 0u;
    }
    const uint should_stop_sh = simd_broadcast(stop_u, 0u);

    if (should_stop_sh != 0u && p.step_idx + 1u < p.max_k && p.slots_per_step > 0u) {
        device uint4* ind4 = reinterpret_cast<device uint4*>(indirect_args);
        const uint start_slot = (p.step_idx + 1u) * p.slots_per_step;
        const uint total_slots = p.max_k * p.slots_per_step;
        for (uint s = start_slot + simd_lane; s < total_slots; s += 32u) {
            ind4[s] = uint4(0u, 0u, 0u, 0u);
        }
    }
}


// ===========================================================================
// WAVE 2: Single-Read M=17..64 Static-Slice Split-K NAX, Fused 64x256 Prefill
//         MLP Gate+Up+SiLU+FWHT-256+RotAmax, & Batched Q4-G64 MTP-N (B=1..8)
// ===========================================================================

// ---------------------------------------------------------------------------
// 24. Single-Read M=17..64 Static-Slice BLOCK_K=128 Split-K W8A8-PC NAX
//     - 32x32 (4 SGs = 4 K-splits, 16 KiB SRAM) for M=17..32
//     - 64x32 (8 SGs = 2 M-halves x 4 K-splits, 32 KiB SRAM) for M=33..64
//     Reads all 28.88 GiB weights ONCE instead of 2x-3x across x2..x8 batching!
// ---------------------------------------------------------------------------

struct Q38W8A8SrParams {
    uint m;
    uint n;
    uint k;
    uint num_k128; // k / 128
    uint flags;    // bit 0 = add_residual, bit 1 = x_padded (alignUp(m, 32/64))
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Q38W8A8Stacked4SrParams {
    uint m;
    uint k;
    uint num_k128;
    uint num_slices;
    uint total_rows;
    uint flags; // bit 1 = x_padded
    uint _pad0;
    uint _pad1;
    uint slice_rows[4];
    uint slice_row_offsets[4];
    uint slice_scale_offsets[4];
    uint slice_tile_starts[4];
};

template <typename CoopT>
static inline bool q38_is_canonical_32x32_ct(thread const CoopT& cT, uint simd_lane) {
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
static inline void q38_store_pc_32x32(
    thread const CoopT& cT,
    device const float* x_scales,
    device const float* w_scales,
    device const float* residual,
    device float* out,
    uint m_total,
    uint n_stride,
    bool add_res,
    int block_m,
    uint dst_col_base,
    uint simd_lane)
{
    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const float xs_lane = (lane_gm < m_total) ? x_scales[lane_gm] : 0.0f;
    const float ws_lo = (dst_col_base + simd_lane < n_stride) ? w_scales[simd_lane] : 0.0f;

    if (dst_col_base + 32u <= n_stride && q38_is_canonical_32x32_ct(cT, simd_lane)) {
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
        const ulong n_u = (ulong)n_stride;
        const ulong col_off = (ulong)(dst_col_base + static_cast<uint>(c0));
        const bool aligned4 = ((n_stride & 3u) == 0u) && ((dst_col_base & 3u) == 0u);

        #pragma clang loop unroll(full)
        for (uint16_t nc = 0u; nc < 2u; ++nc) {
            const ushort col_base = c0 + static_cast<ushort>(nc * 16u);
            const uint16_t b0 = nc * 8u;
            const uint16_t b1 = 16u + nc * 8u;
            const float4 wv = float4(
                simd_shuffle(ws_lo, col_base + 0u),
                simd_shuffle(ws_lo, col_base + 1u),
                simd_shuffle(ws_lo, col_base + 2u),
                simd_shuffle(ws_lo, col_base + 3u));
            const ulong co = col_off + (ulong)nc * 16ul;

            if (gm0 < m_total) {
                float4 v0 = float4(float(cT[b0 + 0u]), float(cT[b0 + 1u]), float(cT[b0 + 2u]), float(cT[b0 + 3u])) * (xs0 * wv);
                const ulong off = (ulong)gm0 * n_u + co;
                if (aligned4) {
                    if (add_res) v0 += *reinterpret_cast<device const float4*>(residual + off);
                    *reinterpret_cast<device float4*>(out + off) = v0;
                } else {
                    if (add_res) v0 += float4(residual[off], residual[off + 1ul], residual[off + 2ul], residual[off + 3ul]);
                    out[off] = v0.x; out[off + 1ul] = v0.y; out[off + 2ul] = v0.z; out[off + 3ul] = v0.w;
                }
            }
            if (gm1 < m_total) {
                float4 v1 = float4(float(cT[b0 + 4u]), float(cT[b0 + 5u]), float(cT[b0 + 6u]), float(cT[b0 + 7u])) * (xs1 * wv);
                const ulong off = (ulong)gm1 * n_u + co;
                if (aligned4) {
                    if (add_res) v1 += *reinterpret_cast<device const float4*>(residual + off);
                    *reinterpret_cast<device float4*>(out + off) = v1;
                } else {
                    if (add_res) v1 += float4(residual[off], residual[off + 1ul], residual[off + 2ul], residual[off + 3ul]);
                    out[off] = v1.x; out[off + 1ul] = v1.y; out[off + 2ul] = v1.z; out[off + 3ul] = v1.w;
                }
            }
            if (gm2 < m_total) {
                float4 v2 = float4(float(cT[b1 + 0u]), float(cT[b1 + 1u]), float(cT[b1 + 2u]), float(cT[b1 + 3u])) * (xs2 * wv);
                const ulong off = (ulong)gm2 * n_u + co;
                if (aligned4) {
                    if (add_res) v2 += *reinterpret_cast<device const float4*>(residual + off);
                    *reinterpret_cast<device float4*>(out + off) = v2;
                } else {
                    if (add_res) v2 += float4(residual[off], residual[off + 1ul], residual[off + 2ul], residual[off + 3ul]);
                    out[off] = v2.x; out[off + 1ul] = v2.y; out[off + 2ul] = v2.z; out[off + 3ul] = v2.w;
                }
            }
            if (gm3 < m_total) {
                float4 v3 = float4(float(cT[b1 + 4u]), float(cT[b1 + 5u]), float(cT[b1 + 6u]), float(cT[b1 + 7u])) * (xs3 * wv);
                const ulong off = (ulong)gm3 * n_u + co;
                if (aligned4) {
                    if (add_res) v3 += *reinterpret_cast<device const float4*>(residual + off);
                    *reinterpret_cast<device float4*>(out + off) = v3;
                } else {
                    if (add_res) v3 += float4(residual[off], residual[off + 1ul], residual[off + 2ul], residual[off + 3ul]);
                    out[off] = v3.x; out[off + 1ul] = v3.y; out[off + 2ul] = v3.z; out[off + 3ul] = v3.w;
                }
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
        const float ws_v = simd_shuffle(ws_lo, c & 31u);
        if (valid) {
            const uint gm = static_cast<uint>(block_m) + static_cast<uint>(r);
            const uint gn = dst_col_base + static_cast<uint>(c);
            if (gm < m_total && gn < n_stride) {
                float y = float(cT[i]) * (xs_v * ws_v);
                const ulong off = (ulong)gm * (ulong)n_stride + (ulong)gn;
                if (add_res) y += residual[off];
                out[off] = y;
            }
        }
    }
}

template <typename CoopT>
static inline bool q38_is_canonical_32x64_ct(thread const CoopT& cT, uint simd_lane) {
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
static inline void q38_store_pc_32x64(
    thread const CoopT& cT,
    device const float* x_scales,
    device const float* w_scales,
    device const float* residual,
    device float* out,
    uint m_total,
    uint n_stride,
    bool add_res,
    int block_m,
    uint dst_col_base,
    uint simd_lane)
{
    const uint lane_gm = static_cast<uint>(block_m) + simd_lane;
    const float xs_lane = (lane_gm < m_total) ? x_scales[lane_gm] : 0.0f;
    const float ws_lo = (dst_col_base + simd_lane < n_stride) ? w_scales[simd_lane] : 0.0f;
    const float ws_hi = (dst_col_base + simd_lane + 32u < n_stride) ? w_scales[simd_lane + 32u] : 0.0f;

    if (dst_col_base + 64u <= n_stride && q38_is_canonical_32x64_ct(cT, simd_lane)) {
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
        const ulong n_u = (ulong)n_stride;
        const ulong col_off = (ulong)(dst_col_base + static_cast<uint>(c0));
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
            const ulong co = col_off + (ulong)nc * 16ul;

            if (gm0 < m_total) {
                float4 v0 = float4(float(cT[b0 + 0u]), float(cT[b0 + 1u]), float(cT[b0 + 2u]), float(cT[b0 + 3u])) * (xs0 * wv);
                const ulong off = (ulong)gm0 * n_u + co;
                if (aligned4) {
                    if (add_res) v0 += *reinterpret_cast<device const float4*>(residual + off);
                    *reinterpret_cast<device float4*>(out + off) = v0;
                } else {
                    if (add_res) v0 += float4(residual[off], residual[off + 1ul], residual[off + 2ul], residual[off + 3ul]);
                    out[off] = v0.x; out[off + 1ul] = v0.y; out[off + 2ul] = v0.z; out[off + 3ul] = v0.w;
                }
            }
            if (gm1 < m_total) {
                float4 v1 = float4(float(cT[b0 + 4u]), float(cT[b0 + 5u]), float(cT[b0 + 6u]), float(cT[b0 + 7u])) * (xs1 * wv);
                const ulong off = (ulong)gm1 * n_u + co;
                if (aligned4) {
                    if (add_res) v1 += *reinterpret_cast<device const float4*>(residual + off);
                    *reinterpret_cast<device float4*>(out + off) = v1;
                } else {
                    if (add_res) v1 += float4(residual[off], residual[off + 1ul], residual[off + 2ul], residual[off + 3ul]);
                    out[off] = v1.x; out[off + 1ul] = v1.y; out[off + 2ul] = v1.z; out[off + 3ul] = v1.w;
                }
            }
            if (gm2 < m_total) {
                float4 v2 = float4(float(cT[b1 + 0u]), float(cT[b1 + 1u]), float(cT[b1 + 2u]), float(cT[b1 + 3u])) * (xs2 * wv);
                const ulong off = (ulong)gm2 * n_u + co;
                if (aligned4) {
                    if (add_res) v2 += *reinterpret_cast<device const float4*>(residual + off);
                    *reinterpret_cast<device float4*>(out + off) = v2;
                } else {
                    if (add_res) v2 += float4(residual[off], residual[off + 1ul], residual[off + 2ul], residual[off + 3ul]);
                    out[off] = v2.x; out[off + 1ul] = v2.y; out[off + 2ul] = v2.z; out[off + 3ul] = v2.w;
                }
            }
            if (gm3 < m_total) {
                float4 v3 = float4(float(cT[b1 + 4u]), float(cT[b1 + 5u]), float(cT[b1 + 6u]), float(cT[b1 + 7u])) * (xs3 * wv);
                const ulong off = (ulong)gm3 * n_u + co;
                if (aligned4) {
                    if (add_res) v3 += *reinterpret_cast<device const float4*>(residual + off);
                    *reinterpret_cast<device float4*>(out + off) = v3;
                } else {
                    if (add_res) v3 += float4(residual[off], residual[off + 1ul], residual[off + 2ul], residual[off + 3ul]);
                    out[off] = v3.x; out[off + 1ul] = v3.y; out[off + 2ul] = v3.z; out[off + 3ul] = v3.w;
                }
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
            const uint gm = static_cast<uint>(block_m) + static_cast<uint>(r);
            const uint gn = dst_col_base + static_cast<uint>(c);
            if (gm < m_total && gn < n_stride) {
                float y = float(cT[i]) * (xs_v * ws_v);
                const ulong off = (ulong)gm * (ulong)n_stride + (ulong)gn;
                if (add_res) y += residual[off];
                out[off] = y;
            }
        }
    }
}

template <uint TILE_M_TOTAL, uint NUM_M_HALVES>
static inline void qwen38_w8a8_pc_sr_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* w_i8,
    device const float* w_scales,
    device const float* residual,
    device float* out,
    constant Q38W8A8SrParams& p,
    threadgroup int32_t* tg_partials,
    uint2 tg_id,
    uint tid,
    uint simd_id)
{
#if QWEN38_HAS_MPP_NAX
    constexpr int SUB_M = 32;
    constexpr int TILE_N = 32;
    constexpr uint SUB_ELEMS = 32u * 32u;
    constexpr uint K_SPLITS = 4u;

    const int block_n = static_cast<int>(tg_id.x) * TILE_N;
    const int block_m_base = static_cast<int>(tg_id.y) * static_cast<int>(TILE_M_TOTAL);
    const int M = static_cast<int>(p.m);
    const int N = static_cast<int>(p.n);
    const int K = static_cast<int>(p.k);
    if (block_n >= N || block_m_base >= M || p.num_k128 == 0u) return;

    const uint m_half = (NUM_M_HALVES == 2u) ? (simd_id >> 2) : 0u;
    const uint k_split = simd_id & 3u;
    const int block_m = block_m_base + static_cast<int>(m_half) * SUB_M;
    const bool x_padded = (p.flags & 2u) != 0u;
    const int M_eff = x_padded ? ((M + static_cast<int>(TILE_M_TOTAL) - 1) & ~(static_cast<int>(TILE_M_TOTAL) - 1)) : M;

    threadgroup int32_t* sg_dst = tg_partials + simd_id * SUB_ELEMS;

    const bool use_k256_tile = ((p.k & 255u) == 0u) && (p.num_k128 >= 2u) && (block_m + SUB_M <= M_eff) && (block_n + TILE_N <= N);
    const uint num_k_tiles = use_k256_tile ? (p.num_k128 >> 1) : p.num_k128;

    if (block_m < M && k_split < num_k_tiles) {
        if (use_k256_tile) {
            constexpr int BLOCK_K256 = 256;
            constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
                SUB_M, TILE_N, BLOCK_K256, false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
            constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
                SUB_M, TILE_N, BLOCK_K256, false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
            mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;
            auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
            auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
            auto sA0 = tA.template slice<BLOCK_K256, SUB_M>(static_cast<int>(k_split) * BLOCK_K256, block_m);
            auto sB0 = tB.template slice<BLOCK_K256, TILE_N>(static_cast<int>(k_split) * BLOCK_K256, block_n);
            auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
            op_mul.run(sA0, sB0, cT);
            for (uint g = k_split + K_SPLITS; g < num_k_tiles; g += K_SPLITS) {
                const int k0 = static_cast<int>(g) * BLOCK_K256;
                auto sA = tA.template slice<BLOCK_K256, SUB_M>(k0, block_m);
                auto sB = tB.template slice<BLOCK_K256, TILE_N>(k0, block_n);
                op_mac.run(sA, sB, cT);
            }
            auto tTG = tensor<threadgroup int32_t, extents<int32_t, TILE_N, SUB_M>, tensor_inline>(
                sg_dst, extents<int32_t, TILE_N, SUB_M>());
            cT.store(tTG);
        } else {
            constexpr int BLOCK_K = 128;
            constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
                SUB_M, TILE_N, BLOCK_K, false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
            constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
                SUB_M, TILE_N, BLOCK_K, false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
            mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

            if (block_m + SUB_M <= M_eff && block_n + TILE_N <= N) {
                auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
                auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
                auto sA0 = tA.template slice<BLOCK_K, SUB_M>(static_cast<int>(k_split) * BLOCK_K, block_m);
                auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(k_split) * BLOCK_K, block_n);
                auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
                op_mul.run(sA0, sB0, cT);
                for (uint g = k_split + K_SPLITS; g < p.num_k128; g += K_SPLITS) {
                    const int k0 = static_cast<int>(g) * BLOCK_K;
                    auto sA = tA.template slice<BLOCK_K, SUB_M>(k0, block_m);
                    auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, block_n);
                    op_mac.run(sA, sB, cT);
                }
                auto tTG = tensor<threadgroup int32_t, extents<int32_t, TILE_N, SUB_M>, tensor_inline>(
                    sg_dst, extents<int32_t, TILE_N, SUB_M>());
                cT.store(tTG);
            } else {
                const size_t k0_init = (size_t)k_split * (size_t)BLOCK_K;
                auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(x_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
                auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
                auto mA0 = tA0.slice(0, block_m);
                auto mB0 = tB0.slice(0, block_n);
                auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
                op_mul.run(mA0, mB0, cT);
                for (uint g = k_split + K_SPLITS; g < p.num_k128; g += K_SPLITS) {
                    const size_t k0 = (size_t)g * (size_t)BLOCK_K;
                    auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                        const_cast<device int8_t*>(x_i8 + k0), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
                    auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                        const_cast<device int8_t*>(w_i8 + k0), dextents<int32_t, 2>(BLOCK_K, N), array<int32_t, 2>{1, K});
                    auto mAg = tAg.slice(0, block_m);
                    auto mBg = tBg.slice(0, block_n);
                    op_mac.run(mAg, mBg, cT);
                }
                const uint lane = tid & 31u;
                for (uint i = lane; i < SUB_ELEMS; i += 32u) sg_dst[i] = 0;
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
    } else {
        const uint lane = tid & 31u;
        for (uint i = lane; i < SUB_ELEMS; i += 32u) sg_dst[i] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint active_splits = min(K_SPLITS, num_k_tiles);
    const bool add_res = (p.flags & 1u) != 0u;
    const uint total_threads = NUM_M_HALVES * 128u;
    const uint total_out_elems = TILE_M_TOTAL * 32u;
    for (uint idx = tid; idx < total_out_elems; idx += total_threads) {
        const uint r_tot = idx >> 5;
        const uint c = idx & 31u;
        const uint gm = static_cast<uint>(block_m_base) + r_tot;
        const uint gn = static_cast<uint>(block_n) + c;
        if (gm < p.m && gn < p.n) {
            const uint mh = r_tot >> 5;
            const uint r_loc = r_tot & 31u;
            const uint off = r_loc * 32u + c;
            const uint base_sg = mh * K_SPLITS;
            int32_t acc = tg_partials[(base_sg + 0u) * SUB_ELEMS + off];
            if (active_splits > 1u) acc += tg_partials[(base_sg + 1u) * SUB_ELEMS + off];
            if (active_splits > 2u) acc += tg_partials[(base_sg + 2u) * SUB_ELEMS + off];
            if (active_splits > 3u) acc += tg_partials[(base_sg + 3u) * SUB_ELEMS + off];
            float y = float(acc) * (x_scales[gm] * w_scales[gn]);
            const ulong out_off = (ulong)gm * (ulong)p.n + (ulong)gn;
            if (add_res) y += residual[out_off];
            out[out_off] = y;
        }
    }
#endif
}

kernel void qwen38_w8a8_pc_sr_32x32_sg4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* residual [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Q38W8A8SrParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup int32_t tg_partials[4u * 32u * 32u];
    qwen38_w8a8_pc_sr_impl<32u, 1u>(x_i8, x_scales, w_i8, w_scales, residual, out, p, tg_partials, tg_id, tid, simd_id);
}

// ZERO-SRAM 4-SG 64x64 Single-Read W8A8-PC NAX (M=33..64, 2x2 of 32x32, canonical float4 epilogue, 0 B SRAM!).
// TG = (128, 1, 1): 2 M-halves x 2 N-halves -> 2x occupancy (8 SGs/core on N=5120) + 2x X & W L1 reuse!
kernel void qwen38_w8a8_pc_sr_64x32_sg8_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_i8 [[buffer(2)]],
    device const float* w_scales [[buffer(3)]],
    device const float* residual [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Q38W8A8SrParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
#if QWEN38_HAS_MPP_NAX
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 64;
    constexpr int SG_M = 32;
    constexpr int SG_N = 32;

    const uint m_half = simd_id >> 1; // 0..1
    const uint n_half = simd_id & 1u; // 0..1
    const int block_m = static_cast<int>(tg_id.y) * TILE_M + static_cast<int>(m_half) * SG_M;
    const int block_n = static_cast<int>(tg_id.x) * TILE_N + static_cast<int>(n_half) * SG_N;
    const int M = static_cast<int>(p.m);
    const int N = static_cast<int>(p.n);
    const int K = static_cast<int>(p.k);
    if (block_n >= N || block_m >= M) return;

    const bool add_res = (p.flags & 1u) != 0u;
    const bool x_padded = (p.flags & 2u) != 0u;
    const int M_eff = x_padded ? ((M + 63) & ~63) : M;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));

    if (block_m + SG_M <= M_eff && block_n + SG_N <= N) {
        auto sA = tA.template slice<dynamic_extent, SG_M>(0, block_m);
        auto sB = tB.template slice<dynamic_extent, SG_N>(0, block_n);
        auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
        op_full.run(sA, sB, cT);
        q38_store_pc_32x32(cT, x_scales, w_scales + block_n, residual, out, p.m, p.n, add_res, block_m, static_cast<uint>(block_n), simd_lane);
        return;
    }

    auto mA = tA.slice(0, block_m);
    auto mB = tB.slice(0, block_n);
    auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op_full.run(mA, mB, cT);
    q38_store_pc_32x32(cT, x_scales, w_scales + block_n, residual, out, p.m, p.n, add_res, block_m, static_cast<uint>(block_n), simd_lane);
#endif
}

template <uint TILE_M_TOTAL, uint NUM_M_HALVES>
static inline void qwen38_w8a8_pc_stacked4_sr_impl(
    device const int8_t* x_i8,
    device const float* x_scales,
    device const int8_t* w_stacked,
    device const float* s_stacked,
    device float* out0,
    device float* out1,
    device float* out2,
    device float* out3,
    constant Q38W8A8Stacked4SrParams& p,
    threadgroup int32_t* tg_partials,
    uint2 tg_id,
    uint tid,
    uint simd_id)
{
#if QWEN38_HAS_MPP_NAX
    constexpr int SUB_M = 32;
    constexpr int TILE_N = 32;
    constexpr uint SUB_ELEMS = 32u * 32u;
    constexpr uint K_SPLITS = 4u;

    uint si = 0u;
    for (uint s = 1u; s < p.num_slices; ++s) {
        if (tg_id.x >= p.slice_tile_starts[s]) si = s;
    }
    const uint local_tile = tg_id.x - p.slice_tile_starts[si];
    const uint local_n0 = local_tile * 32u;
    const uint slice_n = p.slice_rows[si];
    if (local_n0 >= slice_n || p.num_k128 == 0u) return;

    const int global_n0 = static_cast<int>(p.slice_row_offsets[si] + local_n0);
    const uint scale_off = p.slice_scale_offsets[si];
    const int block_m_base = static_cast<int>(tg_id.y) * static_cast<int>(TILE_M_TOTAL);
    const int M = static_cast<int>(p.m);
    const int N_tot = static_cast<int>(p.total_rows);
    const int K = static_cast<int>(p.k);
    if (block_m_base >= M) return;

    const uint m_half = (NUM_M_HALVES == 2u) ? (simd_id >> 2) : 0u;
    const uint k_split = simd_id & 3u;
    const int block_m = block_m_base + static_cast<int>(m_half) * SUB_M;
    const bool x_padded = (p.flags & 2u) != 0u;
    const int M_eff = x_padded ? ((M + static_cast<int>(TILE_M_TOTAL) - 1) & ~(static_cast<int>(TILE_M_TOTAL) - 1)) : M;

    threadgroup int32_t* sg_dst = tg_partials + simd_id * SUB_ELEMS;

    const bool use_k256_tile = ((p.k & 255u) == 0u) && (p.num_k128 >= 2u) && (block_m + SUB_M <= M_eff) && (global_n0 + TILE_N <= N_tot);
    const uint num_k_tiles = use_k256_tile ? (p.num_k128 >> 1) : p.num_k128;

    if (block_m < M && k_split < num_k_tiles) {
        if (use_k256_tile) {
            constexpr int BLOCK_K256 = 256;
            constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
                SUB_M, TILE_N, BLOCK_K256, false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
            constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
                SUB_M, TILE_N, BLOCK_K256, false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
            mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;
            auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
            auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N_tot));
            auto sA0 = tA.template slice<BLOCK_K256, SUB_M>(static_cast<int>(k_split) * BLOCK_K256, block_m);
            auto sB0 = tB.template slice<BLOCK_K256, TILE_N>(static_cast<int>(k_split) * BLOCK_K256, global_n0);
            auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
            op_mul.run(sA0, sB0, cT);
            for (uint g = k_split + K_SPLITS; g < num_k_tiles; g += K_SPLITS) {
                const int k0 = static_cast<int>(g) * BLOCK_K256;
                auto sA = tA.template slice<BLOCK_K256, SUB_M>(k0, block_m);
                auto sB = tB.template slice<BLOCK_K256, TILE_N>(k0, global_n0);
                op_mac.run(sA, sB, cT);
            }
            auto tTG = tensor<threadgroup int32_t, extents<int32_t, TILE_N, SUB_M>, tensor_inline>(
                sg_dst, extents<int32_t, TILE_N, SUB_M>());
            cT.store(tTG);
        } else {
            constexpr int BLOCK_K = 128;
            constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
                SUB_M, TILE_N, BLOCK_K, false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
            constexpr auto desc_mac = mpp::tensor_ops::matmul2d_descriptor(
                SUB_M, TILE_N, BLOCK_K, false, true, false,
                mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroup> op_mul;
            mpp::tensor_ops::matmul2d<desc_mac, execution_simdgroup> op_mac;

            if (block_m + SUB_M <= M_eff && global_n0 + TILE_N <= N_tot) {
                auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
                auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N_tot));
                auto sA0 = tA.template slice<BLOCK_K, SUB_M>(static_cast<int>(k_split) * BLOCK_K, block_m);
                auto sB0 = tB.template slice<BLOCK_K, TILE_N>(static_cast<int>(k_split) * BLOCK_K, global_n0);
                auto cT = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
                op_mul.run(sA0, sB0, cT);
                for (uint g = k_split + K_SPLITS; g < p.num_k128; g += K_SPLITS) {
                    const int k0 = static_cast<int>(g) * BLOCK_K;
                    auto sA = tA.template slice<BLOCK_K, SUB_M>(k0, block_m);
                    auto sB = tB.template slice<BLOCK_K, TILE_N>(k0, global_n0);
                    op_mac.run(sA, sB, cT);
                }
                auto tTG = tensor<threadgroup int32_t, extents<int32_t, TILE_N, SUB_M>, tensor_inline>(
                    sg_dst, extents<int32_t, TILE_N, SUB_M>());
                cT.store(tTG);
            } else {
                const size_t k0_init = (size_t)k_split * (size_t)BLOCK_K;
                auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(x_i8 + k0_init), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
                auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device int8_t*>(w_stacked + k0_init), dextents<int32_t, 2>(BLOCK_K, N_tot), array<int32_t, 2>{1, K});
                auto mA0 = tA0.slice(0, block_m);
                auto mB0 = tB0.slice(0, global_n0);
                auto cT = op_mul.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
                op_mul.run(mA0, mB0, cT);
                for (uint g = k_split + K_SPLITS; g < p.num_k128; g += K_SPLITS) {
                    const size_t k0 = (size_t)g * (size_t)BLOCK_K;
                    auto tAg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                        const_cast<device int8_t*>(x_i8 + k0), dextents<int32_t, 2>(BLOCK_K, M), array<int32_t, 2>{1, K});
                    auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                        const_cast<device int8_t*>(w_stacked + k0), dextents<int32_t, 2>(BLOCK_K, N_tot), array<int32_t, 2>{1, K});
                    auto mAg = tAg.slice(0, block_m);
                    auto mBg = tBg.slice(0, global_n0);
                    op_mac.run(mAg, mBg, cT);
                }
                const uint lane = tid & 31u;
                for (uint i = lane; i < SUB_ELEMS; i += 32u) sg_dst[i] = 0;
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
    } else {
        const uint lane = tid & 31u;
        for (uint i = lane; i < SUB_ELEMS; i += 32u) sg_dst[i] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst_out = (si == 0u) ? out0 : ((si == 1u) ? out1 : ((si == 2u) ? out2 : out3));
    const uint active_splits = min(K_SPLITS, num_k_tiles);
    const uint total_threads = NUM_M_HALVES * 128u;
    const uint total_out_elems = TILE_M_TOTAL * 32u;
    for (uint idx = tid; idx < total_out_elems; idx += total_threads) {
        const uint r_tot = idx >> 5;
        const uint c = idx & 31u;
        const uint gm = static_cast<uint>(block_m_base) + r_tot;
        const uint ln = local_n0 + c;
        if (gm < p.m && ln < slice_n) {
            const uint mh = r_tot >> 5;
            const uint r_loc = r_tot & 31u;
            const uint off = r_loc * 32u + c;
            const uint base_sg = mh * K_SPLITS;
            int32_t acc = tg_partials[(base_sg + 0u) * SUB_ELEMS + off];
            if (active_splits > 1u) acc += tg_partials[(base_sg + 1u) * SUB_ELEMS + off];
            if (active_splits > 2u) acc += tg_partials[(base_sg + 2u) * SUB_ELEMS + off];
            if (active_splits > 3u) acc += tg_partials[(base_sg + 3u) * SUB_ELEMS + off];
            dst_out[(ulong)gm * (ulong)slice_n + (ulong)ln] = float(acc) * (x_scales[gm] * s_stacked[scale_off + ln]);
        }
    }
#endif
}

kernel void qwen38_w8a8_pc_stacked4_sr_32x32_sg4_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_stacked [[buffer(2)]],
    device const float* s_stacked [[buffer(3)]],
    device float* out0 [[buffer(4)]],
    device float* out1 [[buffer(5)]],
    device float* out2 [[buffer(6)]],
    device float* out3 [[buffer(7)]],
    constant Q38W8A8Stacked4SrParams& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup int32_t tg_partials[4u * 32u * 32u];
    qwen38_w8a8_pc_stacked4_sr_impl<32u, 1u>(x_i8, x_scales, w_stacked, s_stacked, out0, out1, out2, out3, p, tg_partials, tg_id, tid, simd_id);
}

// ZERO-SRAM 4-SG 64x64 Single-Read Stacked4 W8A8-PC NAX (M=33..64, 2x2 of 32x32, canonical float4 epilogue, 0 B SRAM!).
// TG = (128, 1, 1).
kernel void qwen38_w8a8_pc_stacked4_sr_64x32_sg8_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_stacked [[buffer(2)]],
    device const float* s_stacked [[buffer(3)]],
    device float* out0 [[buffer(4)]],
    device float* out1 [[buffer(5)]],
    device float* out2 [[buffer(6)]],
    device float* out3 [[buffer(7)]],
    constant Q38W8A8Stacked4SrParams& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
#if QWEN38_HAS_MPP_NAX
    constexpr int TILE_M = 64;
    constexpr int SG_M = 32;
    constexpr int SG_N = 32;

    uint si = 0u;
    for (uint s = 1u; s < p.num_slices; ++s) {
        if (tg_id.x >= p.slice_tile_starts[s]) si = s;
    }
    const uint m_half = simd_id >> 1; // 0..1
    const uint n_half = simd_id & 1u; // 0..1
    const uint local_tile = tg_id.x - p.slice_tile_starts[si];
    const uint local_n0 = local_tile * 64u + n_half * 32u;
    const uint slice_n = p.slice_rows[si];
    const int block_m = static_cast<int>(tg_id.y) * TILE_M + static_cast<int>(m_half) * SG_M;
    const int M = static_cast<int>(p.m);
    const int N_tot = static_cast<int>(p.total_rows);
    const int K = static_cast<int>(p.k);
    if (local_n0 >= slice_n || block_m >= M) return;

    const int global_n0 = static_cast<int>(p.slice_row_offsets[si] + local_n0);
    const uint scale_off = p.slice_scale_offsets[si];
    const bool x_padded = (p.flags & 2u) != 0u;
    const int M_eff = x_padded ? ((M + 63) & ~63) : M;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M_eff));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N_tot));
    device float* dst_out = (si == 0u) ? out0 : ((si == 1u) ? out1 : ((si == 2u) ? out2 : out3));

    if (block_m + SG_M <= M_eff && global_n0 + SG_N <= N_tot) {
        auto sA = tA.template slice<dynamic_extent, SG_M>(0, block_m);
        auto sB = tB.template slice<dynamic_extent, SG_N>(0, global_n0);
        auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
        op_full.run(sA, sB, cT);
        q38_store_pc_32x32(cT, x_scales, s_stacked + scale_off + local_n0, dst_out, dst_out, p.m, slice_n, false, block_m, local_n0, simd_lane);
        return;
    }

    auto mA = tA.slice(0, block_m);
    auto mB = tB.slice(0, global_n0);
    auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op_full.run(mA, mB, cT);
    q38_store_pc_32x32(cT, x_scales, s_stacked + scale_off + local_n0, dst_out, dst_out, p.m, slice_n, false, block_m, local_n0, simd_lane);
#endif
}

// Zero-Cross-SG-Barrier Single-Read M=17..64 Fused Per-Row INT8 LM Head + Argmax Stage 1.
// 2 SGs = 2 M-halves (32x32 dynamic_extent, 8 KiB total SRAM, ZERO TG barriers!).
// Both SGs sweep the same 32-col vocab tiles so `w_i8[32, K]` stays L1/L2-hot -> 1x lm_head read!
// Grid = (num_blocks, 1, 1), TG = (64, 1, 1).
kernel void qwen38_lm_head_argmax_nax_f16_sr_stage1(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* part_vals [[buffer(3)]],
    device uint* part_idxs [[buffer(4)]],
    constant Q38LmHeadArgmaxParams& p [[buffer(5)]],
    uint blk [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
#if QWEN38_HAS_MPP_NAX
    constexpr int SG_M = 32;
    constexpr int TILE_N = 32;
    constexpr uint SUB_ELEMS = 32u * 32u;

    const int M = static_cast<int>(p.m);
    const int N = static_cast<int>(p.vocab_size);
    const int K = static_cast<int>(p.k);
    const int bm = static_cast<int>(simd_id) * SG_M;
    if (blk >= p.num_blocks || M <= 0 || M > 64 || bm >= M || K < 64) return;

    const uint n_begin = blk * p.cols_per_block;
    const uint n_end = min(p.vocab_size, n_begin + p.cols_per_block);
    const uint rows_valid = min(static_cast<uint>(SG_M), p.m - static_cast<uint>(bm));
    const bool full_m = (bm + SG_M <= M);

    threadgroup float tg_out[2u * SUB_ELEMS];
    threadgroup float* sg_dst = tg_out + simd_id * SUB_ELEMS;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, TILE_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x_f16), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_i8), dextents<int32_t, 2>(K, N));
    auto tTG = tensor<threadgroup float, extents<int32_t, TILE_N, SG_M>, tensor_inline>(
        sg_dst, extents<int32_t, TILE_N, SG_M>());

    float bv[SG_M];
    uint bi[SG_M];
    bool bnan[SG_M];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < static_cast<uint>(SG_M); ++r) {
        bv[r] = -INFINITY;
        bi[r] = 0xffffffffu;
        bnan[r] = false;
    }

    for (uint block_n = n_begin; block_n < n_end; block_n += 32u) {
        const bool full_n = (block_n + 32u <= p.vocab_size);
        if (full_m && full_n) {
            auto sA = tA.template slice<dynamic_extent, SG_M>(0, bm);
            auto sB = tB.template slice<dynamic_extent, TILE_N>(0, static_cast<int>(block_n));
            auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
            op_full.run(sA, sB, cT);
            cT.store(tTG);
        } else {
            auto mA = tA.slice(0, bm);
            auto mB = tB.slice(0, static_cast<int>(block_n));
            auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
            op_full.run(mA, mB, cT);
            for (uint i = simd_lane; i < SUB_ELEMS; i += 32u) sg_dst[i] = 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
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
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn = block_n + simd_lane;
        if (gn < n_end) {
            const float ws = w_scales[gn];
            for (uint r = 0u; r < rows_valid; ++r) {
                const float v = sg_dst[r * 32u + simd_lane] * ws;
                if (!isfinite(v)) {
                    bnan[r] = true;
                } else if (v > bv[r] || (v == bv[r] && gn < bi[r])) {
                    bv[r] = v;
                    bi[r] = gn;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < rows_valid; ++r) {
        const bool any_n = simd_any(bnan[r]);
        const float sm = simd_max(bv[r]);
        const uint si = simd_min((bv[r] == sm) ? bi[r] : 0xffffffffu);
        if (simd_lane == 0u) {
            const ulong out_idx = (ulong)(static_cast<uint>(bm) + r) * (ulong)p.num_blocks + (ulong)blk;
            part_vals[out_idx] = any_n ? NAN : sm;
            part_idxs[out_idx] = any_n ? 0xffffffffu : si;
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 25. Fused Prefill 64x256 16-SG MLP Gate+Up+SiLU+FWHT-256+RotAmax (M >= 128)
//     16 SGs = 4x4 of 16x64 (64 int32 accs/thread -> 0 spills!), 32 KiB FP32
//     tg_act[32][256] processed in two 32-row halves with exact photon_int8
//     signed FWHT-256 -> eliminates 18.25 GiB/chunk DRAM + 64 barriers!
// ---------------------------------------------------------------------------

struct Q38MlpFused64x256Params {
    uint m;
    uint ff;         // multiple of 256 (17408)
    uint d;          // multiple of 256 (5120)
    uint num_blocks; // ff / 256 (68)
    uint seed;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

static inline float q38_hadamard_sign_f32(uint col, uint seed) {
    uint h = (col ^ seed) * 0x9E3779B1u;
    h ^= (h >> 16u);
    h *= 0x85EBCA6Bu;
    h ^= (h >> 13u);
    return ((h & 1u) != 0u) ? -1.0f : 1.0f;
}

static inline void q38_fwht256_in_register(thread float (&v)[8], uint simd_lane) {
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

kernel void qwen38_mlp_gate_up_silu_fwht_rot_amax_64x256_f32(
    device const int8_t* x_i8 [[buffer(0)]],
    device const float* x_scales [[buffer(1)]],
    device const int8_t* w_gate [[buffer(2)]],
    device const float* s_gate [[buffer(3)]],
    device const int8_t* w_up [[buffer(4)]],
    device const float* s_up [[buffer(5)]],
    device float* rot_out [[buffer(6)]],
    device float* block_amax [[buffer(7)]],
    constant Q38MlpFused64x256Params& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
#if QWEN38_HAS_MPP_NAX
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 256;
    constexpr int SG_M = 16;
    constexpr int SG_N = 64;

    const uint tiles_x = p.num_blocks;
    const uint tiles_y = (p.m + 63u) >> 6;
    if (tg_id.x >= tiles_x || tg_id.y >= tiles_y) return;
    const uint2 tile = q38_swizzle_tile_8x8(tg_id, tiles_x, tiles_y);

    const uint blk = tile.x;
    const uint tg_m0 = tile.y * static_cast<uint>(TILE_M);
    const uint tg_n0 = blk * static_cast<uint>(TILE_N);
    const uint sg_m = simd_id >> 2;  // 0..3
    const uint sg_n = simd_id & 3u;  // 0..3
    const int block_m = static_cast<int>(tg_m0 + sg_m * static_cast<uint>(SG_M));
    const int block_n = static_cast<int>(tg_n0 + sg_n * static_cast<uint>(SG_N));
    const int M = static_cast<int>(p.m);
    const int N = static_cast<int>(p.ff);
    const int K = static_cast<int>(p.d);

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        SG_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(x_i8), dextents<int32_t, 2>(K, M));
    auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_gate), dextents<int32_t, 2>(K, N));
    auto tBu = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_up), dextents<int32_t, 2>(K, N));

    auto mA = tA.slice(0, min(block_m, max(0, M - 1)));
    auto mBg = tBg.slice(0, block_n);
    auto mBu = tBu.slice(0, block_n);
    auto cT_g = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mBg), int32_t>();
    auto cT_u = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mBu), int32_t>();

    if (block_m < M) {
        if (block_m + SG_M <= M && block_n + SG_N <= N) {
            auto sA = tA.template slice<dynamic_extent, SG_M>(0, block_m);
            auto sBg = tBg.template slice<dynamic_extent, SG_N>(0, block_n);
            auto sBu = tBu.template slice<dynamic_extent, SG_N>(0, block_n);
            op_full.run(sA, sBg, cT_g);
            op_full.run(sA, sBu, cT_u);
        } else {
            op_full.run(mA, mBg, cT_g);
            op_full.run(mA, mBu, cT_u);
        }
    }

    const float xs_lane = (simd_lane < 16u && (static_cast<uint>(block_m) + simd_lane) < p.m)
        ? x_scales[static_cast<uint>(block_m) + simd_lane] : 0.0f;
    const uint gn0 = static_cast<uint>(block_n) + simd_lane;
    const uint gn1 = gn0 + 32u;
    const float wsg0 = (gn0 < p.ff) ? s_gate[gn0] : 0.0f;
    const float wsg1 = (gn1 < p.ff) ? s_gate[gn1] : 0.0f;
    const float wsu0 = (gn0 < p.ff) ? s_up[gn0] : 0.0f;
    const float wsu1 = (gn1 < p.ff) ? s_up[gn1] : 0.0f;

    threadgroup float tg_act[32][256];

    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        const uint half_m0 = tg_m0 + half_m * 32u;
        if (half_m0 >= p.m) break;

        if ((sg_m >> 1) == half_m && block_m < M) {
            const uint row_off_tg = (sg_m & 1u) * 16u;
            const uint col_off_tg = sg_n * 64u;
            const uint16_t cap = cT_g.get_capacity();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cap; ++i) {
                const bool valid = cT_g.is_valid_element(i);
                auto idx = cT_g.get_multidimensional_index(i);
                const ushort r = valid ? static_cast<ushort>(idx[1]) : 0u;
                const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
                const float xs_v = simd_shuffle(xs_lane, r);
                const bool hi_c = (c >= 32u);
                const ushort cl = hi_c ? (c - 32u) : c;
                const float wsg_v = hi_c ? simd_shuffle(wsg1, cl) : simd_shuffle(wsg0, cl);
                const float wsu_v = hi_c ? simd_shuffle(wsu1, cl) : simd_shuffle(wsu0, cl);
                if (valid) {
                    const uint gm = static_cast<uint>(block_m) + static_cast<uint>(r);
                    const uint gn = static_cast<uint>(block_n) + static_cast<uint>(c);
                    if (gm < p.m && gn < p.ff) {
                        const float g = float(cT_g[i]) * (xs_v * wsg_v);
                        const float u = float(cT_u[i]) * (xs_v * wsu_v);
                        const float act = precise::divide(g, 1.0f + exp(-g)) * u;
                        tg_act[row_off_tg + static_cast<uint>(r)][col_off_tg + static_cast<uint>(c)] =
                            act * q38_hadamard_sign_f32(gn, p.seed);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // All 16 SGs execute FWHT-256 on 2 rows each -> store rotated FP32 + block_amax!
        const uint col_base_local = simd_lane * 8u;
        const uint col_base_global = tg_n0 + col_base_local;
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint r = simd_id + pass * 16u;
            const uint gm = half_m0 + r;
            if (gm < p.m) {
                float v[8];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    v[j] = tg_act[r][col_base_local + j];
                }
                q38_fwht256_in_register(v, simd_lane);
                const ulong dst_off = (ulong)gm * (ulong)p.ff + (ulong)col_base_global;
                *(device packed_float4*)(rot_out + dst_off) = packed_float4(v[0], v[1], v[2], v[3]);
                *(device packed_float4*)(rot_out + dst_off + 4u) = packed_float4(v[4], v[5], v[6], v[7]);
                const float m0 = max(max(fabs(v[0]), fabs(v[1])), max(fabs(v[2]), fabs(v[3])));
                const float m1 = max(max(fabs(v[4]), fabs(v[5])), max(fabs(v[6]), fabs(v[7])));
                const float bmax = simd_max(max(m0, m1));
                if (simd_lane == 0u) {
                    block_amax[(ulong)gm * (ulong)p.num_blocks + (ulong)blk] = bmax;
                }
            }
        }
        if (half_m == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 26. FP16-Input Pre-Rotated Per-Channel HINT8 Small-M GEMV (M = 2..8)
//     Uses Apple10 2x-rate FP16 FMA (half4 * half4(char4)) + 0.5x activation BW
//     to crush the verify(M=2..8) cliff straight down to the DRAM floor.
// ---------------------------------------------------------------------------

static inline float q38_dot_f16x16_u4(half4 x0, half4 x1, half4 x2, half4 x3, uint4 wv) {
    const half4 p = fma(
        x0, half4(as_type<char4>(wv.x)),
        fma(x1, half4(as_type<char4>(wv.y)),
            fma(x2, half4(as_type<char4>(wv.z)),
                x3 * half4(as_type<char4>(wv.w)))));
    return (float(p.x) + float(p.y)) + (float(p.z) + float(p.w));
}

template <uint FIXED_M>
static inline void qwen38_gemv_hint8_pc_f16in_add_res_impl(
    device const half* x_f16,
    device const int8_t* w_i8,
    device const float* w_scales,
    device const float* residual,
    device float* out,
    constant Q38W8A8SrParams& p,
    uint tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= p.n) return;
    const bool has_r1 = (r0 + 1u < p.n);
    const uint r1 = has_r1 ? (r0 + 1u) : r0;
    const uint n16 = p.k >> 4;
    const bool add_res = (p.flags & 1u) != 0u;

    device const uint4* w0 = reinterpret_cast<device const uint4*>(w_i8 + (ulong)r0 * (ulong)p.k);
    device const uint4* w1 = reinterpret_cast<device const uint4*>(w_i8 + (ulong)r1 * (ulong)p.k);
    device const half4* xm[FIXED_M];
    float a0[FIXED_M];
    float a1[FIXED_M];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < FIXED_M; ++m) {
        xm[m] = reinterpret_cast<device const half4*>(x_f16 + (ulong)m * (ulong)p.k);
        a0[m] = 0.0f;
        a1[m] = 0.0f;
    }

    for (uint i = simd_lane; i < n16; i += 32u) {
        const uint4 wv0 = w0[i];
        const uint4 wv1 = has_r1 ? w1[i] : wv0;
        const uint xo = i << 2;
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < FIXED_M; ++m) {
            const half4 x0 = xm[m][xo + 0u];
            const half4 x1 = xm[m][xo + 1u];
            const half4 x2 = xm[m][xo + 2u];
            const half4 x3 = xm[m][xo + 3u];
            a0[m] += q38_dot_f16x16_u4(x0, x1, x2, x3, wv0);
            if (has_r1) a1[m] += q38_dot_f16x16_u4(x0, x1, x2, x3, wv1);
        }
    }

    const float s0 = w_scales[r0];
    const float s1 = has_r1 ? w_scales[r1] : 0.0f;
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < FIXED_M; ++m) {
        const float y0 = simd_sum(a0[m]) * s0;
        const float y1 = has_r1 ? (simd_sum(a1[m]) * s1) : 0.0f;
        if (simd_lane == 0u) {
            const ulong off0 = (ulong)m * (ulong)p.n + (ulong)r0;
            out[off0] = add_res ? (residual[off0] + y0) : y0;
            if (has_r1) {
                const ulong off1 = (ulong)m * (ulong)p.n + (ulong)r1;
                out[off1] = add_res ? (residual[off1] + y1) : y1;
            }
        }
    }
}

// Grid = (ceil(N/8), 1, 1) for M=2..4 (2 rows/SG), (ceil(N/4), 1, 1) for M=5..8 (1 row/SG), TG = (128, 1, 1).
template <uint FIXED_M>
static inline void qwen38_gemv_hint8_pc_f16in_add_res_1row_impl(
    device const half* x_f16,
    device const int8_t* w_i8,
    device const float* w_scales,
    device const float* residual,
    device float* out,
    constant Q38W8A8SrParams& p,
    uint tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint r0 = tg_id * 4u + simd_id;
    if (r0 >= p.n) return;
    const uint n16 = p.k >> 4;
    const bool add_res = (p.flags & 1u) != 0u;

    device const uint4* w0 = reinterpret_cast<device const uint4*>(w_i8 + (ulong)r0 * (ulong)p.k);
    device const half4* xm[FIXED_M];
    float a0[FIXED_M];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < FIXED_M; ++m) {
        xm[m] = reinterpret_cast<device const half4*>(x_f16 + (ulong)m * (ulong)p.k);
        a0[m] = 0.0f;
    }

    for (uint i = simd_lane; i < n16; i += 32u) {
        const uint4 wv0 = w0[i];
        const uint xo = i << 2;
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < FIXED_M; ++m) {
            a0[m] += q38_dot_f16x16_u4(xm[m][xo + 0u], xm[m][xo + 1u], xm[m][xo + 2u], xm[m][xo + 3u], wv0);
        }
    }

    const float s0 = w_scales[r0];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < FIXED_M; ++m) {
        const float y0 = simd_sum(a0[m]) * s0;
        if (simd_lane == 0u) {
            const ulong off0 = (ulong)m * (ulong)p.n + (ulong)r0;
            out[off0] = add_res ? (residual[off0] + y0) : y0;
        }
    }
}

kernel void qwen38_gemv_hint8_pc_f16in_add_res_f32(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Q38W8A8SrParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (p.m < 2u || p.m > 8u || (p.k & 15u) != 0u) return;
    if (p.m == 2u) {
        qwen38_gemv_hint8_pc_f16in_add_res_impl<2u>(x_f16, w_i8, w_scales, residual, out, p, tg_id, simd_lane, simd_id);
    } else if (p.m == 3u) {
        qwen38_gemv_hint8_pc_f16in_add_res_impl<3u>(x_f16, w_i8, w_scales, residual, out, p, tg_id, simd_lane, simd_id);
    } else if (p.m == 4u) {
        qwen38_gemv_hint8_pc_f16in_add_res_impl<4u>(x_f16, w_i8, w_scales, residual, out, p, tg_id, simd_lane, simd_id);
    } else if (p.m == 5u) {
        qwen38_gemv_hint8_pc_f16in_add_res_1row_impl<5u>(x_f16, w_i8, w_scales, residual, out, p, tg_id, simd_lane, simd_id);
    } else if (p.m == 6u) {
        qwen38_gemv_hint8_pc_f16in_add_res_1row_impl<6u>(x_f16, w_i8, w_scales, residual, out, p, tg_id, simd_lane, simd_id);
    } else if (p.m == 7u) {
        qwen38_gemv_hint8_pc_f16in_add_res_1row_impl<7u>(x_f16, w_i8, w_scales, residual, out, p, tg_id, simd_lane, simd_id);
    } else {
        qwen38_gemv_hint8_pc_f16in_add_res_1row_impl<8u>(x_f16, w_i8, w_scales, residual, out, p, tg_id, simd_lane, simd_id);
    }
}

template <uint FIXED_M>
static inline void qwen38_gemv_hint8_pc_f16in_stacked4_impl(
    device const half* x_f16,
    device const int8_t* w_stacked,
    device const float* s_stacked,
    device float* out0,
    device float* out1,
    device float* out2,
    device float* out3,
    constant Q38W8A8Stacked4SrParams& p,
    uint tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint gr0 = tg_id * 8u + simd_id * 2u;
    if (gr0 >= p.total_rows) return;
    const bool has_r1 = (gr0 + 1u < p.total_rows);
    const uint gr1 = has_r1 ? (gr0 + 1u) : gr0;
    const uint n16 = p.k >> 4;

    device const uint4* w0 = reinterpret_cast<device const uint4*>(w_stacked + (ulong)gr0 * (ulong)p.k);
    device const uint4* w1 = reinterpret_cast<device const uint4*>(w_stacked + (ulong)gr1 * (ulong)p.k);
    device const half4* xm[FIXED_M];
    float a0[FIXED_M];
    float a1[FIXED_M];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < FIXED_M; ++m) {
        xm[m] = reinterpret_cast<device const half4*>(x_f16 + (ulong)m * (ulong)p.k);
        a0[m] = 0.0f;
        a1[m] = 0.0f;
    }

    for (uint i = simd_lane; i < n16; i += 32u) {
        const uint4 wv0 = w0[i];
        const uint4 wv1 = has_r1 ? w1[i] : wv0;
        const uint xo = i << 2;
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < FIXED_M; ++m) {
            const half4 x0 = xm[m][xo + 0u];
            const half4 x1 = xm[m][xo + 1u];
            const half4 x2 = xm[m][xo + 2u];
            const half4 x3 = xm[m][xo + 3u];
            a0[m] += q38_dot_f16x16_u4(x0, x1, x2, x3, wv0);
            if (has_r1) a1[m] += q38_dot_f16x16_u4(x0, x1, x2, x3, wv1);
        }
    }

    uint si0 = 0u, si1 = 0u;
    for (uint s = 1u; s < p.num_slices; ++s) {
        if (gr0 >= p.slice_row_offsets[s]) si0 = s;
        if (gr1 >= p.slice_row_offsets[s]) si1 = s;
    }
    const uint lr0 = gr0 - p.slice_row_offsets[si0];
    const uint lr1 = gr1 - p.slice_row_offsets[si1];
    const float sc0 = s_stacked[p.slice_scale_offsets[si0] + lr0];
    const float sc1 = has_r1 ? s_stacked[p.slice_scale_offsets[si1] + lr1] : 0.0f;
    device float* dst0 = (si0 == 0u) ? out0 : ((si0 == 1u) ? out1 : ((si0 == 2u) ? out2 : out3));
    device float* dst1 = (si1 == 0u) ? out0 : ((si1 == 1u) ? out1 : ((si1 == 2u) ? out2 : out3));
    const ulong n0 = (ulong)p.slice_rows[si0];
    const ulong n1 = (ulong)p.slice_rows[si1];

    #pragma clang loop unroll(full)
    for (uint m = 0u; m < FIXED_M; ++m) {
        const float y0 = simd_sum(a0[m]) * sc0;
        const float y1 = has_r1 ? (simd_sum(a1[m]) * sc1) : 0.0f;
        if (simd_lane == 0u) {
            dst0[(ulong)m * n0 + (ulong)lr0] = y0;
            if (has_r1) dst1[(ulong)m * n1 + (ulong)lr1] = y1;
        }
    }
}

template <uint FIXED_M>
static inline void qwen38_gemv_hint8_pc_f16in_stacked4_1row_impl(
    device const half* x_f16,
    device const int8_t* w_stacked,
    device const float* s_stacked,
    device float* out0,
    device float* out1,
    device float* out2,
    device float* out3,
    constant Q38W8A8Stacked4SrParams& p,
    uint tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint gr0 = tg_id * 4u + simd_id;
    if (gr0 >= p.total_rows) return;
    const uint n16 = p.k >> 4;

    device const uint4* w0 = reinterpret_cast<device const uint4*>(w_stacked + (ulong)gr0 * (ulong)p.k);
    device const half4* xm[FIXED_M];
    float a0[FIXED_M];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < FIXED_M; ++m) {
        xm[m] = reinterpret_cast<device const half4*>(x_f16 + (ulong)m * (ulong)p.k);
        a0[m] = 0.0f;
    }

    for (uint i = simd_lane; i < n16; i += 32u) {
        const uint4 wv0 = w0[i];
        const uint xo = i << 2;
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < FIXED_M; ++m) {
            a0[m] += q38_dot_f16x16_u4(xm[m][xo + 0u], xm[m][xo + 1u], xm[m][xo + 2u], xm[m][xo + 3u], wv0);
        }
    }

    uint si0 = 0u;
    for (uint s = 1u; s < p.num_slices; ++s) {
        if (gr0 >= p.slice_row_offsets[s]) si0 = s;
    }
    const uint lr0 = gr0 - p.slice_row_offsets[si0];
    const float sc0 = s_stacked[p.slice_scale_offsets[si0] + lr0];
    device float* dst0 = (si0 == 0u) ? out0 : ((si0 == 1u) ? out1 : ((si0 == 2u) ? out2 : out3));
    const ulong n0 = (ulong)p.slice_rows[si0];

    #pragma clang loop unroll(full)
    for (uint m = 0u; m < FIXED_M; ++m) {
        const float y0 = simd_sum(a0[m]) * sc0;
        if (simd_lane == 0u) {
            dst0[(ulong)m * n0 + (ulong)lr0] = y0;
        }
    }
}

// Grid = (ceil(total_rows/8), 1, 1) for M=2..4, (ceil(total_rows/4), 1, 1) for M=5..8, TG = (128, 1, 1).
kernel void qwen38_gemv_hint8_pc_f16in_stacked4_f32(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device float* out0 [[buffer(3)]],
    device float* out1 [[buffer(4)]],
    device float* out2 [[buffer(5)]],
    device float* out3 [[buffer(6)]],
    constant Q38W8A8Stacked4SrParams& p [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (p.m < 2u || p.m > 8u || (p.k & 15u) != 0u) return;
    if (p.m == 2u) {
        qwen38_gemv_hint8_pc_f16in_stacked4_impl<2u>(x_f16, w_stacked, s_stacked, out0, out1, out2, out3, p, tg_id, simd_lane, simd_id);
    } else if (p.m == 3u) {
        qwen38_gemv_hint8_pc_f16in_stacked4_impl<3u>(x_f16, w_stacked, s_stacked, out0, out1, out2, out3, p, tg_id, simd_lane, simd_id);
    } else if (p.m == 4u) {
        qwen38_gemv_hint8_pc_f16in_stacked4_impl<4u>(x_f16, w_stacked, s_stacked, out0, out1, out2, out3, p, tg_id, simd_lane, simd_id);
    } else if (p.m == 5u) {
        qwen38_gemv_hint8_pc_f16in_stacked4_1row_impl<5u>(x_f16, w_stacked, s_stacked, out0, out1, out2, out3, p, tg_id, simd_lane, simd_id);
    } else if (p.m == 6u) {
        qwen38_gemv_hint8_pc_f16in_stacked4_1row_impl<6u>(x_f16, w_stacked, s_stacked, out0, out1, out2, out3, p, tg_id, simd_lane, simd_id);
    } else if (p.m == 7u) {
        qwen38_gemv_hint8_pc_f16in_stacked4_1row_impl<7u>(x_f16, w_stacked, s_stacked, out0, out1, out2, out3, p, tg_id, simd_lane, simd_id);
    } else {
        qwen38_gemv_hint8_pc_f16in_stacked4_1row_impl<8u>(x_f16, w_stacked, s_stacked, out0, out1, out2, out3, p, tg_id, simd_lane, simd_id);
    }
}

template <uint FIXED_M>
static inline void qwen38_gemv_hint8_pc_f16in_swiglu_impl(
    device const half* x_f16,
    device const int8_t* w_stacked,
    device const float* s_stacked,
    device float* out,
    constant Q38W8A8Stacked4SrParams& p,
    uint tg_id,
    uint simd_lane,
    uint simd_id)
{
    const uint r = tg_id * 4u + simd_id;
    const uint ff = p.slice_rows[0];
    if (r >= ff) return;
    const uint n16 = p.k >> 4;

    device const uint4* wg = reinterpret_cast<device const uint4*>(w_stacked + (ulong)r * (ulong)p.k);
    device const uint4* wu = reinterpret_cast<device const uint4*>(w_stacked + (ulong)(p.slice_row_offsets[1] + r) * (ulong)p.k);
    device const half4* xm[FIXED_M];
    float ag[FIXED_M];
    float au[FIXED_M];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < FIXED_M; ++m) {
        xm[m] = reinterpret_cast<device const half4*>(x_f16 + (ulong)m * (ulong)p.k);
        ag[m] = 0.0f;
        au[m] = 0.0f;
    }

    for (uint i = simd_lane; i < n16; i += 32u) {
        const uint4 wvg = wg[i];
        const uint4 wvu = wu[i];
        const uint xo = i << 2;
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < FIXED_M; ++m) {
            const half4 x0 = xm[m][xo + 0u];
            const half4 x1 = xm[m][xo + 1u];
            const half4 x2 = xm[m][xo + 2u];
            const half4 x3 = xm[m][xo + 3u];
            ag[m] += q38_dot_f16x16_u4(x0, x1, x2, x3, wvg);
            au[m] += q38_dot_f16x16_u4(x0, x1, x2, x3, wvu);
        }
    }

    const float sg = s_stacked[p.slice_scale_offsets[0] + r];
    const float su = s_stacked[p.slice_scale_offsets[1] + r];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < FIXED_M; ++m) {
        const float g = simd_sum(ag[m]) * sg;
        const float u = simd_sum(au[m]) * su;
        if (simd_lane == 0u) {
            out[(ulong)m * (ulong)ff + (ulong)r] = (g / (1.0f + exp(-g))) * u;
        }
    }
}

// Grid = (ceil(ff/4), 1, 1), TG = (128, 1, 1).
kernel void qwen38_gemv_hint8_pc_f16in_swiglu_stacked_f32(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Q38W8A8Stacked4SrParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (p.m < 2u || p.m > 8u || (p.k & 15u) != 0u) return;
    if (p.m == 2u) {
        qwen38_gemv_hint8_pc_f16in_swiglu_impl<2u>(x_f16, w_stacked, s_stacked, out, p, tg_id, simd_lane, simd_id);
    } else if (p.m == 3u) {
        qwen38_gemv_hint8_pc_f16in_swiglu_impl<3u>(x_f16, w_stacked, s_stacked, out, p, tg_id, simd_lane, simd_id);
    } else if (p.m == 4u) {
        qwen38_gemv_hint8_pc_f16in_swiglu_impl<4u>(x_f16, w_stacked, s_stacked, out, p, tg_id, simd_lane, simd_id);
    } else if (p.m == 5u) {
        qwen38_gemv_hint8_pc_f16in_swiglu_impl<5u>(x_f16, w_stacked, s_stacked, out, p, tg_id, simd_lane, simd_id);
    } else if (p.m == 6u) {
        qwen38_gemv_hint8_pc_f16in_swiglu_impl<6u>(x_f16, w_stacked, s_stacked, out, p, tg_id, simd_lane, simd_id);
    } else if (p.m == 7u) {
        qwen38_gemv_hint8_pc_f16in_swiglu_impl<7u>(x_f16, w_stacked, s_stacked, out, p, tg_id, simd_lane, simd_id);
    } else {
        qwen38_gemv_hint8_pc_f16in_swiglu_impl<8u>(x_f16, w_stacked, s_stacked, out, p, tg_id, simd_lane, simd_id);
    }
}

// 4-SG Split-K Apple10 NAX FP16-input x INT8-weight -> FP32 Verify GEMM (M = 2..16).
// 160 TGs x 4 SGs = 16 SGs/core on N=5120 (vs 4 SGs/core without Split-K), 8 KiB SRAM, 1 barrier!
// Grid = (ceil(N/32), 1, 1), TG = (128, 1, 1).
kernel void qwen38_gemv_hint8_pc_f16in_nax_add_res_f32(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_i8 [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Q38W8A8SrParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
#if QWEN38_HAS_MPP_NAX
    constexpr int TILE_M = 16;
    constexpr int TILE_N = 32;
    const uint u_block_n = tg_id * 32u;
    if (p.m == 0u || p.m > 16u || u_block_n >= p.n || (p.k & 15u) != 0u) return;

    const int M = static_cast<int>(p.m);
    const int N = static_cast<int>(p.n);
    const int K = static_cast<int>(p.k);
    const int block_n = static_cast<int>(u_block_n);
    const bool add_res = (p.flags & 1u) != 0u;

    // Split K across 4 SGs along 32-element boundaries for 4x MLP/out_proj occupancy on N=5120.
    const uint k_chunks32 = (p.k + 31u) >> 5;
    const uint k_per_sg32 = (k_chunks32 + 3u) >> 2;
    const int k_begin = static_cast<int>(min(p.k, simd_id * k_per_sg32 * 32u));
    const int k_end = static_cast<int>(min(p.k, (simd_id + 1u) * k_per_sg32 * 32u));
    const int k_len = k_end - k_begin;

    threadgroup float tg_partials[4u * 16u * 32u];
    threadgroup float* sg_dst = tg_partials + simd_id * 512u;

    if (k_len > 0) {
        constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, static_cast<int>(dynamic_extent), false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

        auto tTG = tensor<threadgroup float, extents<int32_t, TILE_N, TILE_M>, tensor_inline>(
            sg_dst, extents<int32_t, TILE_N, TILE_M>());

        if (M == TILE_M && block_n + TILE_N <= N) {
            auto sA_sub = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device half*>(x_f16 + k_begin), dextents<int32_t, 2>(k_len, M), array<int32_t, 2>{1, K});
            auto sB_sub = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_i8 + (ulong)block_n * (ulong)K + (ulong)k_begin), dextents<int32_t, 2>(k_len, TILE_N), array<int32_t, 2>{1, K});
            auto sA_k = sA_sub.template slice<dynamic_extent, TILE_M>(0, 0);
            auto sB_k = sB_sub.template slice<dynamic_extent, TILE_N>(0, 0);
            auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA_k), decltype(sB_k), float>();
            op_full.run(sA_k, sB_k, cT);
            cT.store(tTG);
        } else {
            const int n_rem = min(TILE_N, N - block_n);
            auto mA_sub = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device half*>(x_f16 + k_begin), dextents<int32_t, 2>(k_len, M), array<int32_t, 2>{1, K});
            auto mB_sub = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device int8_t*>(w_i8 + (ulong)block_n * (ulong)K + (ulong)k_begin), dextents<int32_t, 2>(k_len, n_rem), array<int32_t, 2>{1, K});
            auto mA = mA_sub.slice(0, 0);
            auto mB = mB_sub.slice(0, 0);
            auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
            op_full.run(mA, mB, cT);
            for (uint i = simd_lane; i < 512u; i += 32u) sg_dst[i] = 0.0f;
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
        }
    } else {
        for (uint i = simd_lane; i < 512u; i += 32u) sg_dst[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads reduce 512 elements (4 elements/thread) and write output!
    const uint c = tid & 31u;
    const uint gn = u_block_n + c;
    if (gn < p.n) {
        const float ws = w_scales[gn];
        const uint r_base = tid >> 5;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint gm = r_base + k * 4u;
            if (gm < p.m) {
                const uint idx = gm * 32u + c;
                const float acc = (tg_partials[idx] + tg_partials[512u + idx])
                                + (tg_partials[1024u + idx] + tg_partials[1536u + idx]);
                const ulong off = (ulong)gm * (ulong)p.n + (ulong)gn;
                const float y = acc * ws;
                out[off] = add_res ? (residual[off] + y) : y;
            }
        }
    }
#endif
}

// Zero-SRAM Apple10 NAX FP16-input x INT8-weight -> FP32 Stacked4 Verify GEMM (M = 2..16).
// Grid = (ceil(total_rows/128), 1, 1), TG = (128, 1, 1).
kernel void qwen38_gemv_hint8_pc_f16in_nax_stacked4_f32(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device float* out0 [[buffer(3)]],
    device float* out1 [[buffer(4)]],
    device float* out2 [[buffer(5)]],
    device float* out3 [[buffer(6)]],
    constant Q38W8A8Stacked4SrParams& p [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
#if QWEN38_HAS_MPP_NAX
    constexpr int TILE_M = 16;
    constexpr int SG_N = 32;
    const uint u_block_n = tg_id * 128u + simd_id * 32u;
    if (p.m == 0u || p.m > 16u || u_block_n >= p.total_rows || (p.k & 15u) != 0u) return;

    const int M = static_cast<int>(p.m);
    const int N_tot = static_cast<int>(p.total_rows);
    const int K = static_cast<int>(p.k);
    const int block_n = static_cast<int>(u_block_n);

    const uint lane_gn = u_block_n + simd_lane;
    float ws_lane = 0.0f;
    if (lane_gn < p.total_rows) {
        uint lsi = 0u;
        for (uint s = 1u; s < p.num_slices; ++s) {
            if (lane_gn >= p.slice_row_offsets[s]) lsi = s;
        }
        ws_lane = s_stacked[p.slice_scale_offsets[lsi] + (lane_gn - p.slice_row_offsets[lsi])];
    }

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x_f16), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, N_tot));

    if (M == TILE_M && block_n + SG_N <= N_tot) {
        auto sA = tA.template slice<dynamic_extent, TILE_M>(0, 0);
        auto sB = tB.template slice<dynamic_extent, SG_N>(0, block_n);
        auto cT = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
        op_full.run(sA, sB, cT);

        const uint16_t cap = cT.get_capacity();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cT.is_valid_element(i);
            auto idx = cT.get_multidimensional_index(i);
            const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
            const float ws_v = simd_shuffle(ws_lane, c);
            if (valid) {
                const uint gm = static_cast<uint>(idx[1]);
                const uint gn = u_block_n + static_cast<uint>(c);
                uint si = 0u;
                for (uint s = 1u; s < p.num_slices; ++s) {
                    if (gn >= p.slice_row_offsets[s]) si = s;
                }
                const uint lr = gn - p.slice_row_offsets[si];
                device float* dst = (si == 0u) ? out0 : ((si == 1u) ? out1 : ((si == 2u) ? out2 : out3));
                dst[(ulong)gm * (ulong)p.slice_rows[si] + (ulong)lr] = cT[i] * ws_v;
            }
        }
        return;
    }

    auto mA = tA.slice(0, 0);
    auto mB = tB.slice(0, block_n);
    auto cT = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op_full.run(mA, mB, cT);

    const uint16_t cap = cT.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        const bool valid = cT.is_valid_element(i);
        auto idx = cT.get_multidimensional_index(i);
        const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
        const float ws_v = simd_shuffle(ws_lane, c);
        if (valid) {
            const uint gm = static_cast<uint>(idx[1]);
            const uint gn = u_block_n + static_cast<uint>(c);
            if (gm < p.m && gn < p.total_rows) {
                uint si = 0u;
                for (uint s = 1u; s < p.num_slices; ++s) {
                    if (gn >= p.slice_row_offsets[s]) si = s;
                }
                const uint lr = gn - p.slice_row_offsets[si];
                device float* dst = (si == 0u) ? out0 : ((si == 1u) ? out1 : ((si == 2u) ? out2 : out3));
                dst[(ulong)gm * (ulong)p.slice_rows[si] + (ulong)lr] = cT[i] * ws_v;
            }
        }
    }
#endif
}

// Zero-SRAM Apple10 NAX FP16-input x INT8-weight -> FP32 Fused Gate+Up SwiGLU Verify GEMM (M = 2..16).
// Grid = (ceil(ff/128), 1, 1), TG = (128, 1, 1).
kernel void qwen38_gemv_hint8_pc_f16in_nax_swiglu_stacked_f32(
    device const half* x_f16 [[buffer(0)]],
    device const int8_t* w_stacked [[buffer(1)]],
    device const float* s_stacked [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Q38W8A8Stacked4SrParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
#if QWEN38_HAS_MPP_NAX
    constexpr int TILE_M = 16;
    constexpr int SG_N = 32;
    const uint ff = p.slice_rows[0];
    const uint u_block_n = tg_id * 128u + simd_id * 32u;
    if (p.m == 0u || p.m > 16u || u_block_n >= ff || (p.k & 15u) != 0u) return;

    const int M = static_cast<int>(p.m);
    const int FF = static_cast<int>(ff);
    const int K = static_cast<int>(p.k);
    const int block_n = static_cast<int>(u_block_n);

    const uint lane_gn = u_block_n + simd_lane;
    const float sg_lane = (lane_gn < ff) ? s_stacked[p.slice_scale_offsets[0] + lane_gn] : 0.0f;
    const float su_lane = (lane_gn < ff) ? s_stacked[p.slice_scale_offsets[1] + lane_gn] : 0.0f;

    constexpr auto desc_full = mpp::tensor_ops::matmul2d_descriptor(
        TILE_M, SG_N, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_full, execution_simdgroup> op_full;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x_f16), dextents<int32_t, 2>(K, M));
    auto tBg = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_stacked), dextents<int32_t, 2>(K, FF));
    auto tBu = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(w_stacked + (ulong)p.slice_row_offsets[1] * (ulong)p.k), dextents<int32_t, 2>(K, FF));

    if (M == TILE_M && block_n + SG_N <= FF) {
        auto sA = tA.template slice<dynamic_extent, TILE_M>(0, 0);
        auto sBg = tBg.template slice<dynamic_extent, SG_N>(0, block_n);
        auto sBu = tBu.template slice<dynamic_extent, SG_N>(0, block_n);
        auto cTg = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sBg), float>();
        auto cTu = op_full.template get_destination_cooperative_tensor<decltype(sA), decltype(sBu), float>();
        op_full.run(sA, sBg, cTg);
        op_full.run(sA, sBu, cTu);

        const uint16_t cap = cTg.get_capacity();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cap; ++i) {
            const bool valid = cTg.is_valid_element(i);
            auto idx = cTg.get_multidimensional_index(i);
            const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
            const float sg_v = simd_shuffle(sg_lane, c);
            const float su_v = simd_shuffle(su_lane, c);
            if (valid) {
                const uint gm = static_cast<uint>(idx[1]);
                const uint gn = u_block_n + static_cast<uint>(c);
                const float g = cTg[i] * sg_v;
                const float u = cTu[i] * su_v;
                out[(ulong)gm * (ulong)ff + (ulong)gn] = (g / (1.0f + exp(-g))) * u;
            }
        }
        return;
    }

    auto mA = tA.slice(0, 0);
    auto mBg = tBg.slice(0, block_n);
    auto mBu = tBu.slice(0, block_n);
    auto cTg = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mBg), float>();
    auto cTu = op_full.template get_destination_cooperative_tensor<decltype(mA), decltype(mBu), float>();
    op_full.run(mA, mBg, cTg);
    op_full.run(mA, mBu, cTu);

    const uint16_t cap = cTg.get_capacity();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cap; ++i) {
        const bool valid = cTg.is_valid_element(i);
        auto idx = cTg.get_multidimensional_index(i);
        const ushort c = valid ? static_cast<ushort>(idx[0]) : 0u;
        const float sg_v = simd_shuffle(sg_lane, c);
        const float su_v = simd_shuffle(su_lane, c);
        if (valid) {
            const uint gm = static_cast<uint>(idx[1]);
            const uint gn = u_block_n + static_cast<uint>(c);
            if (gm < p.m && gn < ff) {
                const float g = cTg[i] * sg_v;
                const float u = cTu[i] * su_v;
                out[(ulong)gm * (ulong)ff + (ulong)gn] = (g / (1.0f + exp(-g))) * u;
            }
        }
    }
#endif
}

// Fast per-row quantization from precomputed rotated FP32 + per-block amax -> x_i8 + x_scales.
// Grid = (M, 1, 1), TG = (256, 1, 1).
kernel void qwen38_quantize_f32_pc_from_block_amax(
    device const float* rot_in [[buffer(0)]],
    device const float* block_amax [[buffer(1)]],
    device int8_t* out_i8 [[buffer(2)]],
    device float* out_scales [[buffer(3)]],
    constant Q38MlpFused64x256Params& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    if (row >= p.m) return;

    const ulong b_base = (ulong)row * (ulong)p.num_blocks;
    float local_m = 0.0f;
    for (uint b = tid; b < p.num_blocks; b += 256u) {
        local_m = max(local_m, block_amax[b_base + b]);
    }
    const float sg_m = simd_max(local_m);
    threadgroup float tg_m[8];
    if (simd_lane == 0u) tg_m[simd_id] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_amax = 0.0f;
    for (uint s = 0u; s < 8u; ++s) row_amax = max(row_amax, tg_m[s]);

    const float scale = (row_amax > 0.0f) ? precise::divide(row_amax, 127.0f) : 0.0f;
    const float inv_scale = (row_amax > 1e-20f) ? precise::divide(127.0f, row_amax) : 0.0f;
    if (tid == 0u) out_scales[row] = scale;

    const ulong r_base = (ulong)row * (ulong)p.ff;
    const uint n4 = p.ff >> 2;
    device const packed_float4* src4 = reinterpret_cast<device const packed_float4*>(rot_in + r_base);
    device packed_char4* dst4 = reinterpret_cast<device packed_char4*>(out_i8 + r_base);
    for (uint i = tid; i < n4; i += 256u) {
        const float4 x = float4(src4[i]) * inv_scale;
        dst4[i] = packed_char4(
            static_cast<int8_t>(clamp(rint(x.x), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(x.y), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(x.z), -127.0f, 127.0f)),
            static_cast<int8_t>(clamp(rint(x.w), -127.0f, 127.0f)));
    }
}

// ---------------------------------------------------------------------------
// 26. Batched Q4-G64 MTP-N + Batched Windowed Coarse-2 LM Head (B = 1..8)
//     Reads all 239 MB Q4-G64 MTP body + windowed Coarse-2 weights ONCE
//     across all B active continuous-batching slots (up to 8x less DRAM!).
// ---------------------------------------------------------------------------

struct Q38Q4G64BatchParams {
    uint batch_size; // 1..8
    uint rows;
    uint cols;
    uint groups;     // cols / 64
    uint add_res;    // 0 or 1
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Q38Q4G64QkvBatchParams {
    uint batch_size; // 1..8
    uint n_q;
    uint n_kv;
    uint k;
    uint groups;     // k / 64
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Q38Coarse2BatchWindowParams {
    uint batch_size; // 1..8
    uint vocab_size;
    uint d;
    uint groups;     // d / 64
    uint top_k;      // <= 32
    uint prefix_len;
    uint tail_start;
    uint _pad0;
};

struct Q38MtpBatchSlotSampleParam {
    uint is_stochastic;
    uint top_k_out;
    float inv_temp;
    float top_p;
    float min_p;
    float u_rand;
    uint _pad0;
    uint _pad1;
};

struct Q38MtpBatchSampleParams {
    uint batch_size; // 1..8
    uint top_k_cand; // <= 32
    uint step_idx;   // 0..7
    uint _pad0;
};

kernel void qwen38_gemv_q4_g64_batch_f32(
    device const float* x [[buffer(0)]],        // [B, cols]
    device const uchar* w [[buffer(1)]],        // [rows, cols/2]
    device const half2* sb [[buffer(2)]],       // [rows, groups]
    device const float* residual [[buffer(3)]], // [B, rows]
    device float* out [[buffer(4)]],            // [B, rows]
    constant Q38Q4G64BatchParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint r = tg_id * 4u + simd_id;
    const uint B = p.batch_size;
    if (r >= p.rows || B == 0u || B > 8u) return;

    device const uint2* rw2 = reinterpret_cast<device const uint2*>(w + (ulong)r * (ulong)(p.cols >> 1));
    device const half2* rsb = sb + (ulong)r * (ulong)p.groups;
    const uint n_u2 = p.cols >> 4;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint u = simd_lane; u < n_u2; u += 32u) {
        const uint g = u >> 2;
        float4 d0, d1, d2, d3;
        q38_q4_unpack_f32x16_u2(rw2[u], rsb[g], d0, d1, d2, d3);
        const uint x_off = u << 2;
        for (uint b = 0u; b < B; ++b) {
            device const float4* xb = reinterpret_cast<device const float4*>(x + (ulong)b * (ulong)p.cols);
            acc[b] += (dot(xb[x_off + 0u], d0) + dot(xb[x_off + 1u], d1))
                    + (dot(xb[x_off + 2u], d2) + dot(xb[x_off + 3u], d3));
        }
    }
    for (uint b = 0u; b < B; ++b) {
        const float y = simd_sum(acc[b]);
        if (simd_lane == 0u) {
            const ulong out_idx = (ulong)b * (ulong)p.rows + (ulong)r;
            out[out_idx] = (p.add_res != 0u) ? (residual[out_idx] + y) : y;
        }
    }
}

kernel void qwen38_gemv_q4_g64_qkv_batch_f32(
    device const float* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const half2* sbq [[buffer(2)]],
    device const uchar* wk [[buffer(3)]],
    device const half2* sbk [[buffer(4)]],
    device const uchar* wv [[buffer(5)]],
    device const half2* sbv [[buffer(6)]],
    device float* out_q [[buffer(7)]],
    device float* out_k [[buffer(8)]],
    device float* out_v [[buffer(9)]],
    constant Q38Q4G64QkvBatchParams& p [[buffer(10)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint r = tg_id * 4u + simd_id;
    const uint B = p.batch_size;
    const uint n_qk = p.n_q + p.n_kv;
    const uint total = n_qk + p.n_kv;
    if (r >= total || B == 0u || B > 8u) return;

    const ulong row_w_stride = (ulong)(p.k >> 1);
    const ulong row_sb_stride = (ulong)p.groups;
    device const uchar* rw;
    device const half2* rsb;
    device float* dst;
    uint dst_stride;
    uint dst_idx;
    if (r < p.n_q) {
        rw = wq + (ulong)r * row_w_stride;
        rsb = sbq + (ulong)r * row_sb_stride;
        dst = out_q;
        dst_stride = p.n_q;
        dst_idx = r;
    } else if (r < n_qk) {
        const uint lr = r - p.n_q;
        rw = wk + (ulong)lr * row_w_stride;
        rsb = sbk + (ulong)lr * row_sb_stride;
        dst = out_k;
        dst_stride = p.n_kv;
        dst_idx = lr;
    } else {
        const uint lr = r - n_qk;
        rw = wv + (ulong)lr * row_w_stride;
        rsb = sbv + (ulong)lr * row_sb_stride;
        dst = out_v;
        dst_stride = p.n_kv;
        dst_idx = lr;
    }

    device const uint2* rw2 = reinterpret_cast<device const uint2*>(rw);
    const uint n_u2 = p.k >> 4;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint u = simd_lane; u < n_u2; u += 32u) {
        const uint g = u >> 2;
        float4 d0, d1, d2, d3;
        q38_q4_unpack_f32x16_u2(rw2[u], rsb[g], d0, d1, d2, d3);
        const uint x_off = u << 2;
        for (uint b = 0u; b < B; ++b) {
            device const float4* xb = reinterpret_cast<device const float4*>(x + (ulong)b * (ulong)p.k);
            acc[b] += (dot(xb[x_off + 0u], d0) + dot(xb[x_off + 1u], d1))
                    + (dot(xb[x_off + 2u], d2) + dot(xb[x_off + 3u], d3));
        }
    }
    for (uint b = 0u; b < B; ++b) {
        const float y = simd_sum(acc[b]);
        if (simd_lane == 0u) {
            dst[(ulong)b * (ulong)dst_stride + (ulong)dst_idx] = y;
        }
    }
}

kernel void qwen38_gemv_q4_g64_swiglu_batch_f32(
    device const float* x [[buffer(0)]],
    device const uchar* wg [[buffer(1)]],
    device const half2* sbg [[buffer(2)]],
    device const uchar* wu [[buffer(3)]],
    device const half2* sbu [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Q38Q4G64BatchParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint r = tg_id * 4u + simd_id;
    const uint B = p.batch_size;
    if (r >= p.rows || B == 0u || B > 8u) return;

    const ulong w_off = (ulong)r * (ulong)(p.cols >> 1);
    const ulong sb_off = (ulong)r * (ulong)p.groups;
    device const uint2* rwg2 = reinterpret_cast<device const uint2*>(wg + w_off);
    device const half2* rsbg = sbg + sb_off;
    device const uint2* rwu2 = reinterpret_cast<device const uint2*>(wu + w_off);
    device const half2* rsbu = sbu + sb_off;
    const uint n_u2 = p.cols >> 4;

    float acc_g[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint u = simd_lane; u < n_u2; u += 32u) {
        const uint g = u >> 2;
        float4 g0, g1, g2, g3, u0, u1, u2, u3;
        q38_q4_unpack_f32x16_u2(rwg2[u], rsbg[g], g0, g1, g2, g3);
        q38_q4_unpack_f32x16_u2(rwu2[u], rsbu[g], u0, u1, u2, u3);
        const uint x_off = u << 2;
        for (uint b = 0u; b < B; ++b) {
            device const float4* xb = reinterpret_cast<device const float4*>(x + (ulong)b * (ulong)p.cols);
            const float4 x0 = xb[x_off + 0u], x1 = xb[x_off + 1u], x2 = xb[x_off + 2u], x3 = xb[x_off + 3u];
            acc_g[b] += (dot(x0, g0) + dot(x1, g1)) + (dot(x2, g2) + dot(x3, g3));
            acc_u[b] += (dot(x0, u0) + dot(x1, u1)) + (dot(x2, u2) + dot(x3, u3));
        }
    }
    for (uint b = 0u; b < B; ++b) {
        const float gv = simd_sum(acc_g[b]);
        const float uv = simd_sum(acc_u[b]);
        if (simd_lane == 0u) {
            out[(ulong)b * (ulong)p.rows + (ulong)r] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

// Batched Windowed 2-bit Coarse LM Head Stage 1 (B <= 8). Reads 2-bit weights ONCE across all B slots!
// Grid = (128, 1, 1), TG = (128, 1, 1).
kernel void qwen38_coarse2_lm_head_topk_windowed_batch_stage1_f32(
    device const float* x_in [[buffer(0)]],       // [B, D]
    device const uchar* coarse_w [[buffer(1)]],   // [V, D/4]
    device const half2* coarse_sb [[buffer(2)]],  // [V, D/64]
    device uint* part_ids [[buffer(3)]],          // [B, 2048]
    device float* part_vals [[buffer(4)]],        // [B, 2048]
    constant Q38Coarse2BatchWindowParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint B = p.batch_size;
    if (B == 0u || B > 8u) return;

    threadgroup float tg_xsum[8][80];
    threadgroup float tg_bv[4][8][4];
    threadgroup uint tg_bi[4][8][4];
    const uint groups = p.groups;
    const bool use_xsum = (groups <= 80u);
    if (use_xsum) {
        for (uint b = 0u; b < B; ++b) {
            device const float* xb = x_in + (ulong)b * (ulong)p.d;
            for (uint g = simd_id; g < groups; g += 4u) {
                const uint base = g * 64u + simd_lane * 2u;
                const float s = simd_sum(xb[base] + xb[base + 1u]);
                if (simd_lane == 0u) tg_xsum[b][g] = s;
            }
        }
    }
    if (simd_lane < 4u) {
        for (uint b = 0u; b < B; ++b) {
            tg_bv[simd_id][b][simd_lane] = -INFINITY;
            tg_bi[simd_id][b][simd_lane] = 0xffffffffu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_global = tg_id * 4u + simd_id;
    const uint num_sgs = 512u;
    const uint row_bytes = p.d >> 2;

    const bool windowed = (p.prefix_len > 0u && p.prefix_len < p.vocab_size);
    const uint pref_len = windowed ? p.prefix_len : p.vocab_size;
    const uint tail_start = (windowed && p.tail_start >= pref_len && p.tail_start < p.vocab_size) ? p.tail_start : p.vocab_size;
    const uint eff_total = pref_len + (p.vocab_size - tail_start);

    for (uint idx = sg_global; idx < eff_total; idx += num_sgs) {
        const uint r = (idx < pref_len) ? idx : (tail_start + (idx - pref_len));
        device const uint4* rw = reinterpret_cast<device const uint4*>(coarse_w + (ulong)r * (ulong)row_bytes);
        device const half2* rsb = coarse_sb + (ulong)r * (ulong)groups;

        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint g = simd_lane; g < groups; g += 32u) {
            const uint4 w4 = rw[g];
            const half2 sb = rsb[g];
            const float sc = float(sb.x);
            const float bi = float(sb.y);
            const uint x_off = g * 64u;
            const uint words[4] = { w4.x, w4.y, w4.z, w4.w };
            for (uint b = 0u; b < B; ++b) {
                device const float* xb = x_in + (ulong)b * (ulong)p.d + x_off;
                float dq = 0.0f;
                float xs = use_xsum ? tg_xsum[b][g] : 0.0f;
                for (uint wi = 0u; wi < 4u; ++wi) {
                    uint word = words[wi];
                    const uint base_i = wi * 16u;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 16u; ++j) {
                        const float xv = xb[base_i + j];
                        if (!use_xsum) xs += xv;
                        dq = fma(float(word & 3u), xv, dq);
                        word >>= 2;
                    }
                }
                acc[b] += fma(dq, sc, bi * xs);
            }
        }
        for (uint b = 0u; b < B; ++b) {
            const float dot_val = simd_sum(acc[b]);
            if (simd_lane == 0u && dot_val > tg_bv[simd_id][b][3]) {
                if (dot_val > tg_bv[simd_id][b][0]) {
                    tg_bv[simd_id][b][3] = tg_bv[simd_id][b][2]; tg_bi[simd_id][b][3] = tg_bi[simd_id][b][2];
                    tg_bv[simd_id][b][2] = tg_bv[simd_id][b][1]; tg_bi[simd_id][b][2] = tg_bi[simd_id][b][1];
                    tg_bv[simd_id][b][1] = tg_bv[simd_id][b][0]; tg_bi[simd_id][b][1] = tg_bi[simd_id][b][0];
                    tg_bv[simd_id][b][0] = dot_val; tg_bi[simd_id][b][0] = r;
                } else if (dot_val > tg_bv[simd_id][b][1]) {
                    tg_bv[simd_id][b][3] = tg_bv[simd_id][b][2]; tg_bi[simd_id][b][3] = tg_bi[simd_id][b][2];
                    tg_bv[simd_id][b][2] = tg_bv[simd_id][b][1]; tg_bi[simd_id][b][2] = tg_bi[simd_id][b][1];
                    tg_bv[simd_id][b][1] = dot_val; tg_bi[simd_id][b][1] = r;
                } else if (dot_val > tg_bv[simd_id][b][2]) {
                    tg_bv[simd_id][b][3] = tg_bv[simd_id][b][2]; tg_bi[simd_id][b][3] = tg_bi[simd_id][b][2];
                    tg_bv[simd_id][b][2] = dot_val; tg_bi[simd_id][b][2] = r;
                } else {
                    tg_bv[simd_id][b][3] = dot_val; tg_bi[simd_id][b][3] = r;
                }
            }
        }
    }

    if (simd_lane < 4u) {
        const uint out_local = sg_global * 4u + simd_lane;
        for (uint b = 0u; b < B; ++b) {
            const uint base = b * 2048u + out_local;
            part_ids[base] = tg_bi[simd_id][b][simd_lane];
            part_vals[base] = tg_bv[simd_id][b][simd_lane];
        }
    }
}

// Batched Stage 2 Top-K Reduction: Grid = (1, B, 1), TG = (256, 1, 1).
kernel void qwen38_coarse2_lm_head_topk_stage2_batch_f32(
    device const uint* part_ids [[buffer(0)]],   // [B, 2048]
    device const float* part_vals [[buffer(1)]], // [B, 2048]
    device uint* out_ids [[buffer(2)]],          // [B, top_k]
    constant Q38Coarse2BatchWindowParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint b = tg_id.y;
    if (b >= p.batch_size) return;
    const uint total_cands = 2048u;
    const uint K = min(p.top_k, 128u);
    const uint base = b * 2048u;

    float lv[8];
    uint li[8];
    for (uint j = 0u; j < 8u; ++j) {
        const uint idx = tid + j * 256u;
        lv[j] = (idx < total_cands) ? part_vals[base + idx] : -INFINITY;
        li[j] = (idx < total_cands) ? part_ids[base + idx] : 0xffffffffu;
    }

    threadgroup float red_v[8];
    threadgroup uint red_i[8];

    for (uint k = 0u; k < K; ++k) {
        float bm = -INFINITY;
        uint bi = 0xffffffffu;
        for (uint j = 0u; j < 8u; ++j) {
            if (lv[j] > bm || (lv[j] == bm && li[j] < bi)) {
                bm = lv[j];
                bi = li[j];
            }
        }
        const float sm = simd_max(bm);
        const uint si = simd_min((bm == sm) ? bi : 0xffffffffu);
        if (simd_lane == 0u) {
            red_v[simd_id] = sm;
            red_i[simd_id] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const float tv = (simd_lane < 8u) ? red_v[simd_lane] : -INFINITY;
            const uint ti = (simd_lane < 8u) ? red_i[simd_lane] : 0xffffffffu;
            const float gm = simd_max(tv);
            const uint gi = simd_min((tv == gm) ? ti : 0xffffffffu);
            if (simd_lane == 0u) {
                red_i[0] = gi;
                out_ids[b * K + k] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint win = red_i[0];
        for (uint j = 0u; j < 8u; ++j) {
            if (li[j] == win) {
                lv[j] = -INFINITY;
                li[j] = 0xffffffffu;
            }
        }
    }
}

// Batched Exact Per-Row INT8 Rescore: Grid = (K, B, 1), TG = (128, 1, 1).
kernel void qwen38_coarse2_rescore_i8_batch_f32(
    device const float* x_in [[buffer(0)]],      // [B, D]
    device const char* lm_w [[buffer(1)]],       // [V, D]
    device const float* lm_s [[buffer(2)]],      // [V]
    device const uint* cand_ids [[buffer(3)]],   // [B, K]
    device float* rescored [[buffer(4)]],        // [B, K]
    constant Q38Coarse2BatchWindowParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint c = tg_id.x;
    const uint b = tg_id.y;
    const uint K = min(p.top_k, 128u);
    if (c >= K || b >= p.batch_size) return;

    const uint tok = cand_ids[b * K + c];
    if (tok >= p.vocab_size) {
        if (tid == 0u) rescored[b * K + c] = -INFINITY;
        return;
    }

    device const float4* x4 = reinterpret_cast<device const float4*>(x_in + (ulong)b * (ulong)p.d);
    device const uint4* w4 = reinterpret_cast<device const uint4*>(lm_w + (ulong)tok * (ulong)p.d);
    const uint n16 = p.d >> 4;
    float acc = 0.0f;
    for (uint i = tid; i < n16; i += 128u) {
        const uint4 wv = w4[i];
        const uint xo = i << 2;
        acc += q38_dot_f32x16_u4(x4[xo + 0u], x4[xo + 1u], x4[xo + 2u], x4[xo + 3u], wv);
    }
    const float s = simd_sum(acc);
    threadgroup float red[4];
    if (simd_lane == 0u) red[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        rescored[b * K + c] = ((red[0] + red[1]) + (red[2] + red[3])) * lm_s[tok];
    }
}

// Batched Rescore Sort & Sample: Grid = (B, 1, 1), TG = (32, 1, 1).
// Supports K <= 128 (4 elements/lane in 1 SG, zero TG barriers!).
kernel void qwen38_rescore_sort_sample_mtp_batch_f32(
    device const uint* cand_ids [[buffer(0)]],                         // [B, K]
    device const float* rescored_vals [[buffer(1)]],                   // [B, K]
    device const Q38MtpBatchSlotSampleParam* slot_params [[buffer(2)]],// [B]
    device uint* next_tok_buf [[buffer(3)]],                           // [B]
    device uint* out_tokens [[buffer(4)]],                             // [B, 8]
    device float* out_top1_probs [[buffer(5)]],                        // [B, 8]
    device uint* out_topk_ids [[buffer(6)]],                           // [B, 8, 128]
    device float* out_topk_probs [[buffer(7)]],                        // [B, 8, 128]
    device uint* out_topk_lens [[buffer(8)]],                          // [B, 8]
    constant Q38MtpBatchSampleParams& p [[buffer(9)]],
    uint b [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint K = p.top_k_cand;
    if (b >= p.batch_size || K == 0u || K > 128u) return;

    const Q38MtpBatchSlotSampleParam sp = slot_params[b];
    const uint cand_base = b * K;
    float v[4];
    uint id[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint idx = simd_lane + j * 32u;
        v[j] = (idx < K) ? rescored_vals[cand_base + idx] : -INFINITY;
        id[j] = (idx < K) ? cand_ids[cand_base + idx] : 0xffffffffu;
    }

    threadgroup uint s_id[128];
    threadgroup float s_val[128];
    for (uint r = 0u; r < K; ++r) {
        float bv = v[0];
        uint bi = id[0];
        #pragma clang loop unroll(full)
        for (uint j = 1u; j < 4u; ++j) {
            if (v[j] > bv || (v[j] == bv && id[j] < bi)) {
                bv = v[j];
                bi = id[j];
            }
        }
        const float gm = simd_max(bv);
        const uint gi = simd_min((bv == gm) ? bi : 0xffffffffu);
        if (simd_lane == 0u) {
            s_id[r] = gi;
            s_val[r] = gm;
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            if (id[j] == gi) {
                v[j] = -INFINITY;
                id[j] = 0xffffffffu;
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_in = min(K, max(1u, sp.top_k_out));
    const uint n_soft = (sp.is_stochastic == 0u) ? K : n_in;
    const float gmax = s_val[0];
    const float inv_t_log2 = ((sp.is_stochastic != 0u) ? sp.inv_temp : 1.0f) * M_LOG2E_F;

    threadgroup float tg_w[128];
    float w_lane_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint idx = simd_lane + j * 32u;
        const float wj = (idx < n_soft && isfinite(s_val[idx]))
            ? exp2((s_val[idx] - gmax) * inv_t_log2)
            : 0.0f;
        tg_w[idx] = wj;
        w_lane_sum += wj;
    }
    const float w_sum = simd_sum(w_lane_sum);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_lane == 0u) {
        const uint step_slot = b * 8u + p.step_idx;
        const uint base_out = step_slot * 128u;
        if (sp.is_stochastic == 0u || !(w_sum > 0.0f) || !isfinite(w_sum)) {
            const uint tok = (s_id[0] != 0xffffffffu) ? s_id[0] : 0u;
            const float top1_p = (w_sum > 0.0f && isfinite(w_sum)) ? (tg_w[0] / w_sum) : 0.0f;
            next_tok_buf[b] = tok;
            out_tokens[step_slot] = tok;
            out_top1_probs[step_slot] = top1_p;
            out_topk_ids[base_out] = tok;
            out_topk_probs[base_out] = 1.0f;
            out_topk_lens[step_slot] = 1u;
        } else {
            uint n_eff = n_in;
            if (sp.min_p > 0.0f) {
                const float thresh = tg_w[0] * sp.min_p;
                uint keep = 1u;
                while (keep < n_eff && tg_w[keep] >= thresh) ++keep;
                n_eff = keep;
            }
            if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
                float csum = 0.0f;
                uint keep = 0u;
                while (keep < n_eff) {
                    csum += tg_w[keep] / w_sum;
                    ++keep;
                    if (csum >= sp.top_p) break;
                }
                n_eff = max(1u, min(keep, n_eff));
            }
            float eff_sum = 0.0f;
            for (uint i = 0u; i < n_eff; ++i) eff_sum += tg_w[i];
            const float inv_eff = (eff_sum > 0.0f) ? (1.0f / eff_sum) : 0.0f;

            float cdf = 0.0f;
            uint picked = n_eff - 1u;
            bool found = false;
            for (uint i = 0u; i < n_eff; ++i) {
                const float pi = tg_w[i] * inv_eff;
                out_topk_ids[base_out + i] = s_id[i];
                out_topk_probs[base_out + i] = pi;
                cdf += pi;
                if (!found && sp.u_rand <= cdf) {
                    picked = i;
                    found = true;
                }
            }
            const uint tok = (s_id[picked] != 0xffffffffu) ? s_id[picked] : 0u;
            next_tok_buf[b] = tok;
            out_tokens[step_slot] = tok;
            out_top1_probs[step_slot] = tg_w[0] * inv_eff;
            out_topk_lens[step_slot] = n_eff;
        }
    }
}

// ============================================================================
// WAVE 3: Full-Attn hd=256 BN=32 Zero-Spill NAX SDPA (M=1, M=2..5, M=6+/Prefill)
//         + Fused Split-K Merge + Sigmoid Gate + FWHT-256 (F32 & I8-PC)
// ============================================================================

template <uint NUM_SGS, bool FULL_TILE>
static inline void q38_load_kv_i8_hd128_half(
    device const char* kv_i8,
    device const float* scales,
    threadgroup half (&kv_tile)[32][128],
    ulong head_tok_base,
    uint tile_start,
    uint tile_len,
    uint d_half,
    uint simd_lane,
    uint simd_id)
{
    const ulong d_off = (ulong)(d_half * 128u);
    #pragma clang loop unroll(full)
    for (uint tk = simd_id; tk < 32u; tk += NUM_SGS) {
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(kv_tile[tk]);
        if (FULL_TILE || tk < tile_len) {
            const ulong tok_idx = head_tok_base + (ulong)(tile_start + tk);
            const float sc = scales[tok_idx];
            device const packed_char4* src4 = reinterpret_cast<device const packed_char4*>(
                kv_i8 + tok_idx * 256ul + d_off);
            dst4[simd_lane] = half4(float4(char4(src4[simd_lane])) * sc);
        } else {
            dst4[simd_lane] = half4(0.0h);
        }
    }
}

// 1. 4-SG M=1 NAX Split-K FlashDecode (16x32, BN=32, hd=256, 10.1 KiB SRAM -> 3 TGs/core, 1.0x KV reads!).
// Reads pre-scaled GQA-packed FP16 Q from `qwen38_full_q_prep_gqa_f16` (0 B Q SRAM).
// Grid: (n_kv_heads, num_splits, 1), TG: (128, 1, 1).
struct SdpaHd256M1Bn32Shared {
    half kv_tile[32][128]; // 8,192 B
    union {
        float s_nax[16][32]; // 2,048 B
        half  p_nax[16][32]; // 1,024 B
    } sp;
    float rs_tg[16];       // 64 B
};                         // Total = 10,304 B (~10.1 KiB)

kernel void qwen38_dense_sdpa_m1_hd256_nax_splitk_i8(
    device const half* q_f16            [[buffer(0)]],
    device const char* k_i8             [[buffer(1)]],
    device const char* v_i8             [[buffer(2)]],
    device const float* k_scales        [[buffer(3)]],
    device const float* v_scales        [[buffer(4)]],
    device float* partial_out           [[buffer(5)]],
    device float* partial_ml            [[buffer(6)]],
    constant BlockSparseSdpaParams& p   [[buffer(7)]],
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]])
{
#if QWEN38_HAS_MPP_NAX
    const uint kv_head = tg_id.x;
    const uint split_id = tg_id.y;
    const uint num_splits = max(1u, p._pad0);
    if (p.head_dim != 256u || p.q_len != 1u || p.n_kv_heads == 0u || kv_head >= p.n_kv_heads || split_id >= num_splits) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    if (gqa == 0u || gqa > 16u) return;
    const uint h_base = kv_head * gqa;
    const uint valid_kv = min(p.kv_len, p.q_pos_offset + 1u);
    const uint total_tiles = (valid_kv + 31u) >> 5;
    const uint base_t = total_tiles / num_splits;
    const uint rem_t = total_tiles - base_t * num_splits;
    const uint ti_begin = split_id * base_t + min(split_id, rem_t);
    const uint ti_end = ti_begin + base_t + ((split_id < rem_t) ? 1u : 0u);

    if (ti_begin >= ti_end) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            if (r < gqa) {
                const uint head = h_base + r;
                const ulong part_slot = (ulong)head * (ulong)num_splits + (ulong)split_id;
                if (simd_lane == 0u) {
                    partial_ml[part_slot * 2ul + 0ul] = -FLT_MAX;
                    partial_ml[part_slot * 2ul + 1ul] = 0.0f;
                }
                device float4* dst4 = reinterpret_cast<device float4*>(partial_out + part_slot * 256ul);
                dst4[simd_lane] = float4(0.0f);
                dst4[32u + simd_lane] = float4(0.0f);
            }
        }
        return;
    }

    threadgroup SdpaHd256M1Bn32Shared sh;
    const uint padded_rows = (gqa + 63u) & ~63u;
    const ulong q_kv_base = (ulong)kv_head * (ulong)padded_rows * 256ul;
    const ulong head_tok_base = (ulong)kv_head * (ulong)p.max_seq;

    constexpr auto desc_qk_mul = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_qk_mac = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 128, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

    mpp::tensor_ops::matmul2d<desc_qk_mul, execution_simdgroups<4>> op_qk_mul;
    mpp::tensor_ops::matmul2d<desc_qk_mac, execution_simdgroups<4>> op_qk_mac;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ_all = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(q_f16 + q_kv_base), dextents<int32_t, 2>(256, (int32_t)padded_rows));
    auto tQ_lo = tQ_all.template slice<128, 16>(0, 0);
    auto tQ_hi = tQ_all.template slice<128, 16>(128, 0);
    auto tKV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0], dextents<int32_t, 2>(128, 32));
    auto tS  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.sp.s_nax[0][0], dextents<int32_t, 2>(32, 16));
    auto tP  = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.sp.p_nax[0][0], dextents<int32_t, 2>(32, 16));

    auto cT_s  = op_qk_mul.template get_destination_cooperative_tensor<decltype(tQ_lo), decltype(tKV), float>();
    auto cT_o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    auto cT_o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o0.get_capacity(); ++i) {
        if (cT_o0.is_valid_element(i)) cT_o0[i] = 0.0f;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o1.get_capacity(); ++i) {
        if (cT_o1.is_valid_element(i)) cT_o1[i] = 0.0f;
    }

    float m_i[4] = { -FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX };
    float l_i[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const bool has_tail = (ti_end == total_tiles) && ((valid_kv & 31u) != 0u);
    const uint ti_full_end = has_tail ? (ti_end - 1u) : ti_end;

    // Branchless interior loop: full 32-token KV tiles
    for (uint ti = ti_begin; ti < ti_full_end; ++ti) {
        const uint tile_start = ti << 5;
        q38_load_kv_i8_hd128_half<4u, true>(k_i8, k_scales, sh.kv_tile, head_tok_base, tile_start, 32u, 0u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk_mul.run(tQ_lo, tKV, cT_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q38_load_kv_i8_hd128_half<4u, true>(k_i8, k_scales, sh.kv_tile, head_tok_base, tile_start, 32u, 1u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk_mac.run(tQ_hi, tKV, cT_s);
        cT_s.store(tS);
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
            const float rs = (l_i[k] > 0.0f) ? exp2((m_i[k] - new_max) * M_LOG2E_F) : 0.0f;
            const float w = exp2((s - new_max) * M_LOG2E_F);
            const float tile_sum = simd_sum(w);
            sh.sp.p_nax[r][simd_lane] = half(w);
            if (simd_lane == 0u) sh.rs_tg[r] = (l_i[k] > 0.0f) ? rs : 1.0f;
            l_i[k] = l_i[k] * rs + tile_sum;
            m_i[k] = new_max;
        }

        q38_load_kv_i8_hd128_half<4u, true>(v_i8, v_scales, sh.kv_tile, head_tok_base, tile_start, 32u, 0u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o0.get_capacity(); ++i) {
            if (cT_o0.is_valid_element(i)) {
                auto idx = cT_o0.get_multidimensional_index(i);
                cT_o0[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o1.get_capacity(); ++i) {
            if (cT_o1.is_valid_element(i)) {
                auto idx = cT_o1.get_multidimensional_index(i);
                cT_o1[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }
        op_pv.run(tP, tKV, cT_o0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q38_load_kv_i8_hd128_half<4u, true>(v_i8, v_scales, sh.kv_tile, head_tok_base, tile_start, 32u, 1u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP, tKV, cT_o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (has_tail) {
        const uint tile_start = ti_full_end << 5;
        const uint tile_len = valid_kv - tile_start;
        q38_load_kv_i8_hd128_half<4u, false>(k_i8, k_scales, sh.kv_tile, head_tok_base, tile_start, tile_len, 0u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk_mul.run(tQ_lo, tKV, cT_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q38_load_kv_i8_hd128_half<4u, false>(k_i8, k_scales, sh.kv_tile, head_tok_base, tile_start, tile_len, 1u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk_mac.run(tQ_hi, tKV, cT_s);
        cT_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s_row[4];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) s_row[k] = sh.sp.s_nax[simd_id + k * 4u][simd_lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool lane_ok = (simd_lane < tile_len);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            const float s = lane_ok ? s_row[k] : -FLT_MAX;
            const float tile_max = simd_max(s);
            const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
            const float rs = (l_i[k] > 0.0f) ? exp2((m_i[k] - new_max) * M_LOG2E_F) : 0.0f;
            const float w = lane_ok ? exp2((s - new_max) * M_LOG2E_F) : 0.0f;
            const float tile_sum = simd_sum(w);
            sh.sp.p_nax[r][simd_lane] = half(w);
            if (simd_lane == 0u) sh.rs_tg[r] = (l_i[k] > 0.0f) ? rs : 1.0f;
            l_i[k] = l_i[k] * rs + tile_sum;
            m_i[k] = new_max;
        }

        q38_load_kv_i8_hd128_half<4u, false>(v_i8, v_scales, sh.kv_tile, head_tok_base, tile_start, tile_len, 0u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o0.get_capacity(); ++i) {
            if (cT_o0.is_valid_element(i)) {
                auto idx = cT_o0.get_multidimensional_index(i);
                cT_o0[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o1.get_capacity(); ++i) {
            if (cT_o1.is_valid_element(i)) {
                auto idx = cT_o1.get_multidimensional_index(i);
                cT_o1[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }
        op_pv.run(tP, tKV, cT_o0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q38_load_kv_i8_hd128_half<4u, false>(v_i8, v_scales, sh.kv_tile, head_tok_base, tile_start, tile_len, 1u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP, tKV, cT_o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 4u;
            if (r < gqa) {
                const uint head = h_base + r;
                const ulong part_slot = (ulong)head * (ulong)num_splits + (ulong)split_id;
                partial_ml[part_slot * 2ul + 0ul] = (l_i[k] > 0.0f) ? m_i[k] : -FLT_MAX;
                partial_ml[part_slot * 2ul + 1ul] = l_i[k];
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o0.get_capacity(); ++i) {
        if (cT_o0.is_valid_element(i)) {
            auto idx = cT_o0.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            if (r < gqa) {
                const uint head = h_base + r;
                const ulong part_slot = (ulong)head * (ulong)num_splits + (ulong)split_id;
                partial_out[part_slot * 256ul + (ulong)(uint)idx[0]] = cT_o0[i];
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o1.get_capacity(); ++i) {
        if (cT_o1.is_valid_element(i)) {
            auto idx = cT_o1.get_multidimensional_index(i);
            const uint r = (uint)idx[1];
            if (r < gqa) {
                const uint head = h_base + r;
                const ulong part_slot = (ulong)head * (ulong)num_splits + (ulong)split_id;
                partial_out[part_slot * 256ul + 128ul + (ulong)(uint)idx[0]] = cT_o1[i];
            }
        }
    }
#endif
}

// 2. 8-SG BM=32xBN=32 1-TG NAX Prefill & Split-K SDPA (M>=2, 14.25 KiB SRAM -> 2 TGs/core, TRUE 1.0x KV reads, 0 spills!).
// Disjoint s_nax / p_nax eliminates 1 TG barrier per 32-token tile (8 barriers/32t, full 32-lane SIMD softmax).
struct SdpaHd256Bm32Bn32Shared {
    half  kv_tile[32][128]; // 8,192 B
    float s_nax[32][32];    // 4,096 B (disjoint from p_nax -> eliminates 1 barrier/tile!)
    half  p_nax[32][32];    // 2,048 B
    float rs_tg[32];        //   128 B
    float inv_l_tg[32];     //   128 B
};                          // Total = 14,592 B (14.25 KiB <= 16 KiB -> 2 TGs/core!)

template <bool SPLIT_K>
static inline void qwen38_dense_sdpa_hd256_bm32_bn32_nax_i8_impl(
    device const half* q_f16,
    device const char* k_i8,
    device const char* v_i8,
    device const float* k_scales,
    device const float* v_scales,
    device float* out,
    device float* partial_ml,
    constant BlockSparseSdpaParams& p,
    threadgroup SdpaHd256Bm32Bn32Shared& sh,
    uint kv_head,
    uint q_tile,
    uint split_id,
    uint num_splits,
    uint simd_lane,
    uint simd_id)
{
#if QWEN38_HAS_MPP_NAX
    if (p.head_dim != 256u || p.q_len == 0u || p.n_kv_heads == 0u || kv_head >= p.n_kv_heads) return;
    if (SPLIT_K && split_id >= num_splits) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint active_rows = p.q_len * gqa;
    const uint padded_rows = (active_rows + 63u) & ~63u;
    const uint r_start = q_tile * 32u;
    if (r_start >= active_rows) return;

    const uint h_base = kv_head * gqa;
    const uint r_last = min(r_start + 31u, active_rows - 1u);
    const uint q_first = r_start / gqa;
    const uint q_last = r_last / gqa;
    const uint min_vkv = min(p.kv_len, p.q_pos_offset + q_first + 1u);
    const uint max_vkv = min(p.kv_len, p.q_pos_offset + q_last + 1u);
    const uint total_tiles = (max_vkv + 31u) >> 5;
    const uint base_t = SPLIT_K ? (total_tiles / num_splits) : total_tiles;
    const uint rem_t = SPLIT_K ? (total_tiles - base_t * num_splits) : 0u;
    const uint ti_begin = SPLIT_K ? (split_id * base_t + min(split_id, rem_t)) : 0u;
    const uint ti_end = SPLIT_K ? (ti_begin + base_t + ((split_id < rem_t) ? 1u : 0u)) : total_tiles;

    if (SPLIT_K && ti_begin >= ti_end) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r0 = r_start + simd_id + k * 8u;
            if (r0 < active_rows) {
                const uint q_idx = r0 / gqa;
                const uint head = h_base + (r0 - q_idx * gqa);
                const ulong part_slot = ((ulong)q_idx * (ulong)p.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                if (simd_lane == 0u) {
                    partial_ml[part_slot * 2ul + 0ul] = -FLT_MAX;
                    partial_ml[part_slot * 2ul + 1ul] = 0.0f;
                }
                device float4* dst4 = reinterpret_cast<device float4*>(out + part_slot * 256ul);
                dst4[simd_lane] = float4(0.0f);
                dst4[32u + simd_lane] = float4(0.0f);
            }
        }
        return;
    }

    const ulong q_kv_base = (ulong)kv_head * (ulong)padded_rows * 256ul;
    const ulong head_tok_base = (ulong)kv_head * (ulong)p.max_seq;

    constexpr auto desc_qk_mul = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_qk_mac = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        32, 128, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

    mpp::tensor_ops::matmul2d<desc_qk_mul, execution_simdgroups<8>> op_qk_mul;
    mpp::tensor_ops::matmul2d<desc_qk_mac, execution_simdgroups<8>> op_qk_mac;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto tQ_all = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(q_f16 + q_kv_base), dextents<int32_t, 2>(256, (int32_t)padded_rows));
    auto tQ_lo = tQ_all.template slice<128, 32>(0, (int32_t)r_start);
    auto tQ_hi = tQ_all.template slice<128, 32>(128, (int32_t)r_start);
    auto tKV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.kv_tile[0][0], dextents<int32_t, 2>(128, 32));
    auto tS  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.s_nax[0][0], dextents<int32_t, 2>(32, 32));
    auto tP  = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.p_nax[0][0], dextents<int32_t, 2>(32, 32));

    auto cT_s  = op_qk_mul.template get_destination_cooperative_tensor<decltype(tQ_lo), decltype(tKV), float>();
    auto cT_o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    auto cT_o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o0.get_capacity(); ++i) {
        if (cT_o0.is_valid_element(i)) cT_o0[i] = 0.0f;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o1.get_capacity(); ++i) {
        if (cT_o1.is_valid_element(i)) cT_o1[i] = 0.0f;
    }

    float m_i[4], l_i[4];
    uint vkv[4];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        m_i[k] = -FLT_MAX;
        l_i[k] = 0.0f;
        const uint r0 = r_start + simd_id + k * 8u;
        vkv[k] = (r0 < active_rows) ? min(p.kv_len, p.q_pos_offset + (r0 / gqa) + 1u) : 0u;
    }

    const uint ti_full_end = min(ti_end, min_vkv >> 5);

    // Fast path: 100% branchless full 32-token causal interior tiles
    for (uint ti = ti_begin; ti < ti_full_end; ++ti) {
        const uint tile_start = ti << 5;
        q38_load_kv_i8_hd128_half<8u, true>(k_i8, k_scales, sh.kv_tile, head_tok_base, tile_start, 32u, 0u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk_mul.run(tQ_lo, tKV, cT_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q38_load_kv_i8_hd128_half<8u, true>(k_i8, k_scales, sh.kv_tile, head_tok_base, tile_start, 32u, 1u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk_mac.run(tQ_hi, tKV, cT_s);
        cT_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Disjoint s_nax & p_nax -> zero intermediate barrier + overlapped V_lo load!
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 8u;
            const float s = sh.s_nax[r][simd_lane];
            const float tile_max = simd_max(s);
            const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
            const float rs = (l_i[k] > 0.0f) ? exp2((m_i[k] - new_max) * M_LOG2E_F) : 0.0f;
            const float w = exp2((s - new_max) * M_LOG2E_F);
            const float tile_sum = simd_sum(w);
            sh.p_nax[r][simd_lane] = half(w);
            if (simd_lane == 0u) sh.rs_tg[r] = (l_i[k] > 0.0f) ? rs : 1.0f;
            l_i[k] = l_i[k] * rs + tile_sum;
            m_i[k] = new_max;
        }
        q38_load_kv_i8_hd128_half<8u, true>(v_i8, v_scales, sh.kv_tile, head_tok_base, tile_start, 32u, 0u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o0.get_capacity(); ++i) {
            if (cT_o0.is_valid_element(i)) {
                auto idx = cT_o0.get_multidimensional_index(i);
                cT_o0[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o1.get_capacity(); ++i) {
            if (cT_o1.is_valid_element(i)) {
                auto idx = cT_o1.get_multidimensional_index(i);
                cT_o1[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }
        op_pv.run(tP, tKV, cT_o0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q38_load_kv_i8_hd128_half<8u, true>(v_i8, v_scales, sh.kv_tile, head_tok_base, tile_start, 32u, 1u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP, tKV, cT_o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Masked causal boundary / tail tiles
    for (uint ti = max(ti_begin, ti_full_end); ti < ti_end; ++ti) {
        const uint tile_start = ti << 5;
        const uint tile_len = min(32u, max_vkv - tile_start);
        q38_load_kv_i8_hd128_half<8u, false>(k_i8, k_scales, sh.kv_tile, head_tok_base, tile_start, tile_len, 0u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk_mul.run(tQ_lo, tKV, cT_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q38_load_kv_i8_hd128_half<8u, false>(k_i8, k_scales, sh.kv_tile, head_tok_base, tile_start, tile_len, 1u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk_mac.run(tQ_hi, tKV, cT_s);
        cT_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = simd_id + k * 8u;
            const uint my_tile_len = (vkv[k] > tile_start) ? min(tile_len, vkv[k] - tile_start) : 0u;
            if (my_tile_len > 0u) {
                const bool ok = (simd_lane < my_tile_len);
                const float s = ok ? sh.s_nax[r][simd_lane] : -FLT_MAX;
                const float tile_max = simd_max(s);
                const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                const float rs = (l_i[k] > 0.0f) ? exp2((m_i[k] - new_max) * M_LOG2E_F) : 0.0f;
                const float w = ok ? exp2((s - new_max) * M_LOG2E_F) : 0.0f;
                const float tile_sum = simd_sum(w);
                sh.p_nax[r][simd_lane] = half(w);
                if (simd_lane == 0u) sh.rs_tg[r] = (l_i[k] > 0.0f) ? rs : 1.0f;
                l_i[k] = l_i[k] * rs + tile_sum;
                m_i[k] = new_max;
            } else {
                sh.p_nax[r][simd_lane] = half(0.0h);
                if (simd_lane == 0u) sh.rs_tg[r] = 1.0f;
            }
        }
        q38_load_kv_i8_hd128_half<8u, false>(v_i8, v_scales, sh.kv_tile, head_tok_base, tile_start, tile_len, 0u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o0.get_capacity(); ++i) {
            if (cT_o0.is_valid_element(i)) {
                auto idx = cT_o0.get_multidimensional_index(i);
                cT_o0[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o1.get_capacity(); ++i) {
            if (cT_o1.is_valid_element(i)) {
                auto idx = cT_o1.get_multidimensional_index(i);
                cT_o1[i] *= sh.rs_tg[(uint)idx[1]];
            }
        }
        op_pv.run(tP, tKV, cT_o0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q38_load_kv_i8_hd128_half<8u, false>(v_i8, v_scales, sh.kv_tile, head_tok_base, tile_start, tile_len, 1u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP, tKV, cT_o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (SPLIT_K) {
        if (simd_lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const uint r0 = r_start + simd_id + k * 8u;
                if (r0 < active_rows) {
                    const uint q_idx = r0 / gqa;
                    const uint head = h_base + (r0 - q_idx * gqa);
                    const ulong part_slot = ((ulong)q_idx * (ulong)p.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                    partial_ml[part_slot * 2ul + 0ul] = (l_i[k] > 0.0f) ? m_i[k] : -FLT_MAX;
                    partial_ml[part_slot * 2ul + 1ul] = l_i[k];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o0.get_capacity(); ++i) {
            if (cT_o0.is_valid_element(i)) {
                auto idx = cT_o0.get_multidimensional_index(i);
                const uint r0 = r_start + (uint)idx[1];
                if (r0 < active_rows) {
                    const uint q_idx = r0 / gqa;
                    const uint head = h_base + (r0 - q_idx * gqa);
                    const ulong part_slot = ((ulong)q_idx * (ulong)p.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                    out[part_slot * 256ul + (ulong)(uint)idx[0]] = cT_o0[i];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o1.get_capacity(); ++i) {
            if (cT_o1.is_valid_element(i)) {
                auto idx = cT_o1.get_multidimensional_index(i);
                const uint r0 = r_start + (uint)idx[1];
                if (r0 < active_rows) {
                    const uint q_idx = r0 / gqa;
                    const uint head = h_base + (r0 - q_idx * gqa);
                    const ulong part_slot = ((ulong)q_idx * (ulong)p.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                    out[part_slot * 256ul + 128ul + (ulong)(uint)idx[0]] = cT_o1[i];
                }
            }
        }
    } else {
        if (simd_lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const uint r = simd_id + k * 8u;
                sh.inv_l_tg[r] = (l_i[k] > 0.0f) ? (1.0f / l_i[k]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o0.get_capacity(); ++i) {
            if (cT_o0.is_valid_element(i)) {
                auto idx = cT_o0.get_multidimensional_index(i);
                const uint rl = (uint)idx[1];
                const uint r0 = r_start + rl;
                if (r0 < active_rows) {
                    const uint q_idx = r0 / gqa;
                    const uint head = h_base + (r0 - q_idx * gqa);
                    const ulong q_base = ((ulong)q_idx * (ulong)p.n_heads + (ulong)head) * 256ul;
                    out[q_base + (ulong)(uint)idx[0]] = cT_o0[i] * sh.inv_l_tg[rl];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o1.get_capacity(); ++i) {
            if (cT_o1.is_valid_element(i)) {
                auto idx = cT_o1.get_multidimensional_index(i);
                const uint rl = (uint)idx[1];
                const uint r0 = r_start + rl;
                if (r0 < active_rows) {
                    const uint q_idx = r0 / gqa;
                    const uint head = h_base + (r0 - q_idx * gqa);
                    const ulong q_base = ((ulong)q_idx * (ulong)p.n_heads + (ulong)head) * 256ul;
                    out[q_base + 128ul + (ulong)(uint)idx[0]] = cT_o1[i] * sh.inv_l_tg[rl];
                }
            }
        }
    }
#endif
}

kernel void qwen38_dense_sdpa_hd256_bm32_bn32_prefill_nax_i8(
    device const half* q_f16            [[buffer(0)]],
    device const char* k_i8             [[buffer(1)]],
    device const char* v_i8             [[buffer(2)]],
    device const float* k_scales        [[buffer(3)]],
    device const float* v_scales        [[buffer(4)]],
    device float* out                   [[buffer(5)]],
    constant BlockSparseSdpaParams& p   [[buffer(6)]],
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Bm32Bn32Shared sh;
    qwen38_dense_sdpa_hd256_bm32_bn32_nax_i8_impl<false>(
        q_f16, k_i8, v_i8, k_scales, v_scales, out, nullptr, p, sh,
        tg_id.x, tg_id.y, 0u, 1u, simd_lane, simd_id);
}

kernel void qwen38_dense_sdpa_hd256_bm32_bn32_splitk_nax_i8(
    device const half* q_f16            [[buffer(0)]],
    device const char* k_i8             [[buffer(1)]],
    device const char* v_i8             [[buffer(2)]],
    device const float* k_scales        [[buffer(3)]],
    device const float* v_scales        [[buffer(4)]],
    device float* partial_out           [[buffer(5)]],
    device float* partial_ml            [[buffer(6)]],
    constant BlockSparseSdpaParams& p   [[buffer(7)]],
    uint3 tg_id                         [[threadgroup_position_in_grid]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Bm32Bn32Shared sh;
    qwen38_dense_sdpa_hd256_bm32_bn32_nax_i8_impl<true>(
        q_f16, k_i8, v_i8, k_scales, v_scales, partial_out, partial_ml, p, sh,
        tg_id.x, tg_id.z, tg_id.y, max(1u, p._pad0), simd_lane, simd_id);
}

// 3. 8-SG BM=64xBN=32 d_v-Split (2x128) NAX SDPA for M>=6 Verify (Split-K) & Prefill (12.5 KiB SRAM -> 2 TGs/core, 0 spills!).
struct SdpaHd256Bm64Bn32Shared {
    union {
        half  kv_tile[32][128]; // 8,192 B
        float s_nax[64][32];    // 8,192 B
    } u;
    half  p_nax[64][32];        // 4,096 B
    float rs_tg[64];            //   256 B
    float inv_l_tg[64];         //   256 B
};                              // Total = 12,800 B (12.5 KiB)

template <bool SPLIT_K>
static inline void qwen38_dense_sdpa_hd256_bm64_bn32_nax_i8_impl(
    device const half* q_f16,
    device const char* k_i8,
    device const char* v_i8,
    device const float* k_scales,
    device const float* v_scales,
    device float* out,
    device float* partial_ml,
    constant BlockSparseSdpaParams& p,
    threadgroup SdpaHd256Bm64Bn32Shared& sh,
    uint kv_head,
    uint d_half,
    uint q_tile,
    uint split_id,
    uint num_splits,
    uint simd_lane,
    uint simd_id)
{
#if QWEN38_HAS_MPP_NAX
    if (p.head_dim != 256u || p.q_len == 0u || p.n_kv_heads == 0u || kv_head >= p.n_kv_heads) return;
    if (SPLIT_K && split_id >= num_splits) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint active_rows = p.q_len * gqa;
    const uint padded_rows = (active_rows + 63u) & ~63u;
    const uint r_start = q_tile * 64u;
    if (r_start >= active_rows) return;

    const uint h_base = kv_head * gqa;
    const uint r_last = min(r_start + 63u, active_rows - 1u);
    const uint q_first = r_start / gqa;
    const uint q_last = r_last / gqa;
    const uint min_vkv = min(p.kv_len, p.q_pos_offset + q_first + 1u);
    const uint max_vkv = min(p.kv_len, p.q_pos_offset + q_last + 1u);
    const uint total_tiles = (max_vkv + 31u) >> 5;
    const uint ti_begin = SPLIT_K ? (split_id * (total_tiles / num_splits) + min(split_id, total_tiles - (total_tiles / num_splits) * num_splits)) : 0u;
    const uint ti_end = SPLIT_K ? (ti_begin + (total_tiles / num_splits) + ((split_id < (total_tiles - (total_tiles / num_splits) * num_splits)) ? 1u : 0u)) : total_tiles;

    if (SPLIT_K && ti_begin >= ti_end) {
        const ulong d_off = (ulong)(d_half * 128u);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r0 = r_start + simd_id + k * 8u;
            if (r0 < active_rows) {
                const uint q_idx = r0 / gqa;
                const uint head = h_base + (r0 - q_idx * gqa);
                const ulong part_slot = ((ulong)q_idx * (ulong)p.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                if (d_half == 0u && simd_lane == 0u) {
                    partial_ml[part_slot * 2ul + 0ul] = -FLT_MAX;
                    partial_ml[part_slot * 2ul + 1ul] = 0.0f;
                }
                reinterpret_cast<device float4*>(out + part_slot * 256ul + d_off)[simd_lane] = float4(0.0f);
            }
        }
        return;
    }

    const ulong q_kv_base = (ulong)kv_head * (ulong)padded_rows * 256ul;
    const ulong head_tok_base = (ulong)kv_head * (ulong)p.max_seq;

    constexpr auto desc_qk_mul = mpp::tensor_ops::matmul2d_descriptor(
        64, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto desc_qk_mac = mpp::tensor_ops::matmul2d_descriptor(
        64, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        64, 128, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

    mpp::tensor_ops::matmul2d<desc_qk_mul, execution_simdgroups<8>> op_qk_mul;
    mpp::tensor_ops::matmul2d<desc_qk_mac, execution_simdgroups<8>> op_qk_mac;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto tQ_all = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(q_f16 + q_kv_base), dextents<int32_t, 2>(256, (int32_t)padded_rows));
    auto tQ_lo = tQ_all.template slice<128, 64>(0, (int32_t)r_start);
    auto tQ_hi = tQ_all.template slice<128, 64>(128, (int32_t)r_start);
    auto tKV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.u.kv_tile[0][0], dextents<int32_t, 2>(128, 32));
    auto tS  = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&sh.u.s_nax[0][0], dextents<int32_t, 2>(32, 64));
    auto tP  = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(&sh.p_nax[0][0], dextents<int32_t, 2>(32, 64));

    auto cT_s = op_qk_mul.template get_destination_cooperative_tensor<decltype(tQ_lo), decltype(tKV), float>();
    auto cT_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
        if (cT_o.is_valid_element(i)) cT_o[i] = 0.0f;
    }

    float m_i[8], l_i[8];
    uint vkv[8];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        m_i[k] = -FLT_MAX;
        l_i[k] = 0.0f;
        const uint r0 = r_start + simd_id + k * 8u;
        vkv[k] = (r0 < active_rows) ? min(p.kv_len, p.q_pos_offset + (r0 / gqa) + 1u) : 0u;
    }

    const uint ti_full_end = min(ti_end, min_vkv >> 5);

    // Branchless interior loop: full 32-token causal tiles
    for (uint ti = ti_begin; ti < ti_full_end; ++ti) {
        const uint tile_start = ti << 5;
        q38_load_kv_i8_hd128_half<8u, true>(k_i8, k_scales, sh.u.kv_tile, head_tok_base, tile_start, 32u, 0u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk_mul.run(tQ_lo, tKV, cT_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q38_load_kv_i8_hd128_half<8u, true>(k_i8, k_scales, sh.u.kv_tile, head_tok_base, tile_start, 32u, 1u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk_mac.run(tQ_hi, tKV, cT_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        cT_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r = simd_id + k * 8u;
            const float s = sh.u.s_nax[r][simd_lane];
            const float tile_max = simd_max(s);
            const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
            const float rs = (l_i[k] > 0.0f) ? exp2((m_i[k] - new_max) * M_LOG2E_F) : 0.0f;
            const float w = exp2((s - new_max) * M_LOG2E_F);
            const float tile_sum = simd_sum(w);
            sh.p_nax[r][simd_lane] = half(w);
            if (simd_lane == 0u) sh.rs_tg[r] = (l_i[k] > 0.0f) ? rs : 1.0f;
            l_i[k] = l_i[k] * rs + tile_sum;
            m_i[k] = new_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q38_load_kv_i8_hd128_half<8u, true>(v_i8, v_scales, sh.u.kv_tile, head_tok_base, tile_start, 32u, d_half, simd_lane, simd_id);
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

    // Masked causal boundary / tail tiles
    for (uint ti = max(ti_begin, ti_full_end); ti < ti_end; ++ti) {
        const uint tile_start = ti << 5;
        const uint tile_len = min(32u, max_vkv - tile_start);
        q38_load_kv_i8_hd128_half<8u, false>(k_i8, k_scales, sh.u.kv_tile, head_tok_base, tile_start, tile_len, 0u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk_mul.run(tQ_lo, tKV, cT_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q38_load_kv_i8_hd128_half<8u, false>(k_i8, k_scales, sh.u.kv_tile, head_tok_base, tile_start, tile_len, 1u, simd_lane, simd_id);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk_mac.run(tQ_hi, tKV, cT_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        cT_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const uint r = simd_id + k * 8u;
            const uint my_tile_len = (vkv[k] > tile_start) ? min(tile_len, vkv[k] - tile_start) : 0u;
            if (my_tile_len > 0u) {
                const bool ok = (simd_lane < my_tile_len);
                const float s = ok ? sh.u.s_nax[r][simd_lane] : -FLT_MAX;
                const float tile_max = simd_max(s);
                const float new_max = (l_i[k] > 0.0f) ? max(m_i[k], tile_max) : tile_max;
                const float rs = (l_i[k] > 0.0f) ? exp2((m_i[k] - new_max) * M_LOG2E_F) : 0.0f;
                const float w = ok ? exp2((s - new_max) * M_LOG2E_F) : 0.0f;
                const float tile_sum = simd_sum(w);
                sh.p_nax[r][simd_lane] = half(w);
                if (simd_lane == 0u) sh.rs_tg[r] = (l_i[k] > 0.0f) ? rs : 1.0f;
                l_i[k] = l_i[k] * rs + tile_sum;
                m_i[k] = new_max;
            } else {
                sh.p_nax[r][simd_lane] = half(0.0h);
                if (simd_lane == 0u) sh.rs_tg[r] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q38_load_kv_i8_hd128_half<8u, false>(v_i8, v_scales, sh.u.kv_tile, head_tok_base, tile_start, tile_len, d_half, simd_lane, simd_id);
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

    const ulong d_off = (ulong)(d_half * 128u);
    if (SPLIT_K) {
        if (d_half == 0u && simd_lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                const uint r0 = r_start + simd_id + k * 8u;
                if (r0 < active_rows) {
                    const uint q_idx = r0 / gqa;
                    const uint head = h_base + (r0 - q_idx * gqa);
                    const ulong part_slot = ((ulong)q_idx * (ulong)p.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                    partial_ml[part_slot * 2ul + 0ul] = (l_i[k] > 0.0f) ? m_i[k] : -FLT_MAX;
                    partial_ml[part_slot * 2ul + 1ul] = l_i[k];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                const uint r0 = r_start + (uint)idx[1];
                if (r0 < active_rows) {
                    const uint q_idx = r0 / gqa;
                    const uint head = h_base + (r0 - q_idx * gqa);
                    const ulong part_slot = ((ulong)q_idx * (ulong)p.n_heads + (ulong)head) * (ulong)num_splits + (ulong)split_id;
                    out[part_slot * 256ul + d_off + (ulong)(uint)idx[0]] = cT_o[i];
                }
            }
        }
    } else {
        if (simd_lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                const uint r = simd_id + k * 8u;
                sh.inv_l_tg[r] = (l_i[k] > 0.0f) ? (1.0f / l_i[k]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT_o.get_capacity(); ++i) {
            if (cT_o.is_valid_element(i)) {
                auto idx = cT_o.get_multidimensional_index(i);
                const uint rl = (uint)idx[1];
                const uint r0 = r_start + rl;
                if (r0 < active_rows) {
                    const uint q_idx = r0 / gqa;
                    const uint head = h_base + (r0 - q_idx * gqa);
                    const ulong q_base = ((ulong)q_idx * (ulong)p.n_heads + (ulong)head) * 256ul;
                    out[q_base + d_off + (ulong)(uint)idx[0]] = cT_o[i] * sh.inv_l_tg[rl];
                }
            }
        }
    }
#endif
}

kernel void qwen38_dense_sdpa_hd256_bm64_bn32_prefill_nax_i8(
    device const half* q_f16            [[buffer(0)]],
    device const char* k_i8             [[buffer(1)]],
    device const char* v_i8             [[buffer(2)]],
    device const float* k_scales        [[buffer(3)]],
    device const float* v_scales        [[buffer(4)]],
    device float* out                   [[buffer(5)]],
    constant BlockSparseSdpaParams& p   [[buffer(6)]],
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Bm64Bn32Shared sh;
    qwen38_dense_sdpa_hd256_bm64_bn32_nax_i8_impl<false>(
        q_f16, k_i8, v_i8, k_scales, v_scales, out, nullptr, p, sh,
        tg_id.x >> 1, tg_id.x & 1u, tg_id.y, 0u, 1u, simd_lane, simd_id);
}

kernel void qwen38_dense_sdpa_hd256_bm64_bn32_splitk_nax_i8(
    device const half* q_f16            [[buffer(0)]],
    device const char* k_i8             [[buffer(1)]],
    device const char* v_i8             [[buffer(2)]],
    device const float* k_scales        [[buffer(3)]],
    device const float* v_scales        [[buffer(4)]],
    device float* partial_out           [[buffer(5)]],
    device float* partial_ml            [[buffer(6)]],
    constant BlockSparseSdpaParams& p   [[buffer(7)]],
    uint3 tg_id                         [[threadgroup_position_in_grid]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]])
{
    threadgroup SdpaHd256Bm64Bn32Shared sh;
    qwen38_dense_sdpa_hd256_bm64_bn32_nax_i8_impl<true>(
        q_f16, k_i8, v_i8, k_scales, v_scales, partial_out, partial_ml, p, sh,
        tg_id.x >> 1, tg_id.x & 1u, tg_id.z, tg_id.y, max(1u, p._pad0), simd_lane, simd_id);
}

// 4. Fused Split-K Merge + Sigmoid Gate + Signed FWHT-256 (F32 for HINT8 & I8-PC for W8A8-PC)
struct Q38ReduceGateFwhtParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint num_splits;
    uint q_dim;
    uint num_blocks; // q_dim / 256
    uint seed;
    uint has_gate;   // 1 = multiply by sigmoid(gate_buf), 0 = skip gate
};

// Grid: (num_blocks, seq_len, 1), TG: (32, 1, 1) -> spreads 24 TGs/token across GPU at M=1..2!
kernel void qwen38_sdpa_splitk_merge_gate_fwht_f32(
    device const float* partial_out        [[buffer(0)]],
    device const float* partial_ml         [[buffer(1)]],
    device const float* gate_buf           [[buffer(2)]],
    device float* out_rot                  [[buffer(3)]],
    constant Q38ReduceGateFwhtParams& p    [[buffer(4)]],
    uint lane                              [[thread_index_in_simdgroup]],
    uint2 tg_pos                           [[threadgroup_position_in_grid]])
{
    const uint blk_id = tg_pos.x;
    const uint qi = tg_pos.y;
    if (qi >= p.seq_len || blk_id >= p.num_blocks) return;

    const uint c0 = blk_id * 256u + lane * 8u;
    const uint hi = c0 / p.head_dim;
    const uint d0 = c0 - hi * p.head_dim;
    const ulong base_slot = ((ulong)qi * (ulong)p.n_heads + (ulong)hi) * (ulong)p.num_splits;

    float m_max = -FLT_MAX;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        const float l_sp = partial_ml[(base_slot + sp) * 2ul + 1ul];
        if (l_sp > 0.0f) {
            m_max = max(m_max, partial_ml[(base_slot + sp) * 2ul + 0ul]);
        }
    }

    float l_sum = 0.0f;
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        const float l_sp = partial_ml[(base_slot + sp) * 2ul + 1ul];
        if (l_sp > 0.0f) {
            const float m_sp = partial_ml[(base_slot + sp) * 2ul + 0ul];
            const float w = exp2((m_sp - m_max) * M_LOG2E_F);
            l_sum += l_sp * w;
            const ulong po_off = (base_slot + sp) * (ulong)p.head_dim + (ulong)d0;
            a0 = fma(w, *reinterpret_cast<device const float4*>(partial_out + po_off), a0);
            a1 = fma(w, *reinterpret_cast<device const float4*>(partial_out + po_off + 4ul), a1);
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    const ulong row_base = (ulong)qi * (ulong)p.q_dim;
    float4 s0 = a0 * inv_l;
    float4 s1 = a1 * inv_l;
    if (p.has_gate != 0u) {
        const float4 g0 = *reinterpret_cast<device const float4*>(gate_buf + row_base + (ulong)c0);
        const float4 g1 = *reinterpret_cast<device const float4*>(gate_buf + row_base + (ulong)c0 + 4ul);
        s0 = s0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F));
        s1 = s1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F));
    }

    float v[8] = {
        s0.x * q38_hadamard_sign_f32(c0 + 0u, p.seed),
        s0.y * q38_hadamard_sign_f32(c0 + 1u, p.seed),
        s0.z * q38_hadamard_sign_f32(c0 + 2u, p.seed),
        s0.w * q38_hadamard_sign_f32(c0 + 3u, p.seed),
        s1.x * q38_hadamard_sign_f32(c0 + 4u, p.seed),
        s1.y * q38_hadamard_sign_f32(c0 + 5u, p.seed),
        s1.z * q38_hadamard_sign_f32(c0 + 6u, p.seed),
        s1.w * q38_hadamard_sign_f32(c0 + 7u, p.seed),
    };
    q38_fwht256_in_register(v, lane);
    *reinterpret_cast<device float4*>(out_rot + row_base + (ulong)c0) = float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<device float4*>(out_rot + row_base + (ulong)c0 + 4ul) = float4(v[4], v[5], v[6], v[7]);
}

// Grid: (seq_len, 1, 1), TG: (num_blocks * 32, 1, 1) where num_blocks <= 32 (Qwen3.8: 24 SGs = 768t).
kernel void qwen38_sdpa_splitk_merge_gate_fwht_i8_pc(
    device const float* partial_out        [[buffer(0)]],
    device const float* partial_ml         [[buffer(1)]],
    device const float* gate_buf           [[buffer(2)]],
    device int8_t* out_i8                  [[buffer(3)]],
    device float* out_scales               [[buffer(4)]],
    constant Q38ReduceGateFwhtParams& p    [[buffer(5)]],
    uint lane                              [[thread_index_in_simdgroup]],
    uint sg_id                             [[simdgroup_index_in_threadgroup]],
    uint qi                                [[threadgroup_position_in_grid]])
{
    if (qi >= p.seq_len || sg_id >= p.num_blocks) return;

    const uint c0 = sg_id * 256u + lane * 8u;
    const uint hi = c0 / p.head_dim;
    const uint d0 = c0 - hi * p.head_dim;
    const ulong base_slot = ((ulong)qi * (ulong)p.n_heads + (ulong)hi) * (ulong)p.num_splits;

    float m_max = -FLT_MAX;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        const float l_sp = partial_ml[(base_slot + sp) * 2ul + 1ul];
        if (l_sp > 0.0f) {
            m_max = max(m_max, partial_ml[(base_slot + sp) * 2ul + 0ul]);
        }
    }

    float l_sum = 0.0f;
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        const float l_sp = partial_ml[(base_slot + sp) * 2ul + 1ul];
        if (l_sp > 0.0f) {
            const float m_sp = partial_ml[(base_slot + sp) * 2ul + 0ul];
            const float w = exp2((m_sp - m_max) * M_LOG2E_F);
            l_sum += l_sp * w;
            const ulong po_off = (base_slot + sp) * (ulong)p.head_dim + (ulong)d0;
            a0 = fma(w, *reinterpret_cast<device const float4*>(partial_out + po_off), a0);
            a1 = fma(w, *reinterpret_cast<device const float4*>(partial_out + po_off + 4ul), a1);
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    const ulong row_base = (ulong)qi * (ulong)p.q_dim;
    float4 s0 = a0 * inv_l;
    float4 s1 = a1 * inv_l;
    if (p.has_gate != 0u) {
        const float4 g0 = *reinterpret_cast<device const float4*>(gate_buf + row_base + (ulong)c0);
        const float4 g1 = *reinterpret_cast<device const float4*>(gate_buf + row_base + (ulong)c0 + 4ul);
        s0 = s0 / (float4(1.0f) + exp2(-g0 * M_LOG2E_F));
        s1 = s1 / (float4(1.0f) + exp2(-g1 * M_LOG2E_F));
    }

    float v[8] = {
        s0.x * q38_hadamard_sign_f32(c0 + 0u, p.seed),
        s0.y * q38_hadamard_sign_f32(c0 + 1u, p.seed),
        s0.z * q38_hadamard_sign_f32(c0 + 2u, p.seed),
        s0.w * q38_hadamard_sign_f32(c0 + 3u, p.seed),
        s1.x * q38_hadamard_sign_f32(c0 + 4u, p.seed),
        s1.y * q38_hadamard_sign_f32(c0 + 5u, p.seed),
        s1.z * q38_hadamard_sign_f32(c0 + 6u, p.seed),
        s1.w * q38_hadamard_sign_f32(c0 + 7u, p.seed),
    };
    q38_fwht256_in_register(v, lane);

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
            out_scales[qi] = (row_amax > 0.0f) ? precise::divide(row_amax, 127.0f) : 0.0f;
            smem[0] = (row_amax > 1e-20f) ? precise::divide(127.0f, row_amax) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = smem[0];

    *reinterpret_cast<device char4*>(out_i8 + row_base + (ulong)c0) =
        char4(clamp(rint(vf0 * inv_sc), float4(-127.0f), float4(127.0f)));
    *reinterpret_cast<device char4*>(out_i8 + row_base + (ulong)c0 + 4ul) =
        char4(clamp(rint(vf1 * inv_sc), float4(-127.0f), float4(127.0f)));
}

// ============================================================================
// Wave 4: 192-TG dv-Split Fused Conv1d + Multi-Token GDN Ping-Pong (M=1..17)
//         + In-Register Pending Replay + Zero-SRAM Norm+SiLU(z)+FWHT-256
//         + Single-Dispatch Batched Multi-Slot GDN
// ============================================================================

struct Q38GdnConvCommitParams {
    uint seq_len;
    uint conv_dim;
    uint kernel_size;
    uint max_c;
};

struct Q38GdnDvSplitParams {
    uint seq_len;
    uint num_k_heads;
    uint num_v_heads;
    uint replay_acc;
    float eps;
    float norm_eps;
    float q_scale;
    uint flags; // bit 0: write_qk_conv, bit 1: capture_replay, bit 2: is_pingpong, bit 3: write_cap_qkv
};

struct Q38GdnNormGateFwhtParams {
    uint seq_len;
    uint num_v_heads;
    uint val_dim;
    uint num_blocks; // val_dim / 256
    float norm_eps;
    uint seed;
    uint gate_mode; // 0 = silu (Qwen3.8), 1 = sigmoid
    uint _pad0;
};

struct Q38GdnBatchDvSplitParams {
    uint batch_size;
    uint num_k_heads;
    uint num_v_heads;
    uint _pad0;
    float eps;
    float norm_eps;
    float q_scale;
    uint _pad1;
};

struct Q38GdnBatchSlotDesc {
    device const float* conv_state_in;
    device float* conv_state_out;
    device float* ssm_state_base;
    device float* ssm_state_alt;
    device float* cap_qkv_in;
    device float* cap_sk;
    device float* cap_delta;
    device float* cap_decay;
    device const float* rep_sk;
    device const float* rep_delta;
    device const float* rep_decay;
    uint row_off;
    uint seq_len;
    uint replay_acc;
    uint flags;
};

static inline float q38_silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

static inline float q38_sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// Safe in-place or base->alt shift of conv_state[0..max_c) by p.seq_len tokens from cap_qkv_in.
kernel void qwen38_gdn_conv_commit_replay_f32(
    device const float* cap_qkv_in       [[buffer(0)]],
    device const float* conv_base        [[buffer(1)]],
    device float* conv_alt               [[buffer(2)]],
    constant Q38GdnConvCommitParams& p   [[buffer(3)]],
    uint c                               [[thread_position_in_grid]])
{
    if (c >= p.max_c || p.kernel_size <= 1u || p.seq_len == 0u) return;
    const uint K = p.kernel_size;
    const uint hist_len = K - 1u;
    const uint base_w = c * K;
    const ulong stride = (ulong)p.conv_dim;
    if (K == 4u) {
        const float h1 = conv_base[base_w + 1u];
        const float h2 = conv_base[base_w + 2u];
        float o0, o1, o2;
        if (p.seq_len == 1u) {
            o0 = h1;
            o1 = h2;
            o2 = cap_qkv_in[c];
        } else if (p.seq_len == 2u) {
            o0 = h2;
            o1 = cap_qkv_in[c];
            o2 = cap_qkv_in[stride + c];
        } else {
            const ulong s0 = (ulong)(p.seq_len - 3u) * stride + c;
            o0 = cap_qkv_in[s0];
            o1 = cap_qkv_in[s0 + stride];
            o2 = cap_qkv_in[s0 + 2ul * stride];
        }
        conv_alt[base_w + 0u] = o0;
        conv_alt[base_w + 1u] = o1;
        conv_alt[base_w + 2u] = o2;
        return;
    }
    if (p.seq_len >= hist_len) {
        const uint start = p.seq_len - hist_len;
        for (uint j = 0u; j < hist_len; ++j) {
            conv_alt[base_w + j] = cap_qkv_in[(ulong)(start + j) * stride + c];
        }
    } else {
        float tmp[8];
        for (uint j = 0u; j < hist_len; ++j) {
            tmp[j] = (j + p.seq_len < hist_len)
                ? conv_base[base_w + j + p.seq_len]
                : cap_qkv_in[(ulong)(j + p.seq_len - hist_len) * stride + c];
        }
        for (uint j = 0u; j < hist_len; ++j) {
            conv_alt[base_w + j] = tmp[j];
        }
    }
}

// Single-dispatch batched in-place K=4 conv_state[0..max_c) shift across all B slots (for M=1 Q/K commit).
// Grid: (max_c, batch_size, 1) threads.
kernel void qwen38_gdn_conv_commit_batch_m1_f32(
    device const float* qkv_in                [[buffer(0)]],
    constant Q38GdnConvCommitParams& p        [[buffer(1)]],
    constant Q38GdnBatchSlotDesc* slots       [[buffer(2)]],
    uint2 gid                                 [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint bi = gid.y;
    if (c >= p.max_c || bi >= p.seq_len) return; // p.seq_len holds batch_size here
    const Q38GdnBatchSlotDesc desc = slots[bi];
    const uint base_w = c * 4u;
    const float h1 = desc.conv_state_in[base_w + 1u];
    const float h2 = desc.conv_state_in[base_w + 2u];
    const float x0 = qkv_in[(ulong)desc.row_off * (ulong)p.conv_dim + (ulong)c];
    desc.conv_state_out[base_w + 0u] = h1;
    desc.conv_state_out[base_w + 1u] = h2;
    desc.conv_state_out[base_w + 2u] = x0;
}

template <uint FIXED_ACC>
static inline void qwen38_gdn_commit_replay_hd128_impl(
    device const float* state_base,
    device float* state_alt,
    device const float* cap_sk,
    device const float* cap_delta,
    device const float* cap_decay,
    constant Q38GdnDvSplitParams& p,
    threadgroup float (&sk)[16][128],
    uint h_v,
    uint dv_tile,
    uint lid)
{
    const uint gva_ratio = p.num_v_heads / p.num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const uint local_col = lid & 31u;
    const uint k_part = lid >> 5;
    const uint col = dv_tile * 32u + local_col;
    const uint k0 = k_part * 32u;

    float del[FIXED_ACC];
    float dec[FIXED_ACC];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < FIXED_ACC; ++t) {
        sk[t][lid] = cap_sk[((ulong)t * (ulong)p.num_k_heads + (ulong)h_k) * 128ul + (ulong)lid];
        del[t] = cap_delta[((ulong)t * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)col];
        dec[t] = cap_decay[(ulong)t * (ulong)p.num_v_heads + (ulong)h_v];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* S_base_col = state_base + (ulong)h_v * 16384ul + (ulong)col;
    device float* S_alt_col = state_alt + (ulong)h_v * 16384ul + (ulong)col;

    for (uint r = 0u; r < 32u; r += 4u) {
        float s0 = S_base_col[(k0 + r + 0u) * 128u];
        float s1 = S_base_col[(k0 + r + 1u) * 128u];
        float s2 = S_base_col[(k0 + r + 2u) * 128u];
        float s3 = S_base_col[(k0 + r + 3u) * 128u];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < FIXED_ACC; ++t) {
            const float dt = dec[t];
            const float dl = del[t];
            s0 = fma(sk[t][k0 + r + 0u], dl, s0 * dt);
            s1 = fma(sk[t][k0 + r + 1u], dl, s1 * dt);
            s2 = fma(sk[t][k0 + r + 2u], dl, s2 * dt);
            s3 = fma(sk[t][k0 + r + 3u], dl, s3 * dt);
        }
        S_alt_col[(k0 + r + 0u) * 128u] = s0;
        S_alt_col[(k0 + r + 1u) * 128u] = s1;
        S_alt_col[(k0 + r + 2u) * 128u] = s2;
        S_alt_col[(k0 + r + 3u) * 128u] = s3;
    }
}

// 192-TG dv-split single-pass exact GDN SSM commit replay for `acc in 1..16` (safe in-place!).
// Grid: (num_v_heads * 4, 1, 1), TG: (128, 1, 1).
kernel void qwen38_gdn_commit_replay_hd128_f32(
    device const float* state_base      [[buffer(0)]],
    device float* state_alt             [[buffer(1)]],
    device const float* cap_sk          [[buffer(2)]],
    device const float* cap_delta       [[buffer(3)]],
    device const float* cap_decay       [[buffer(4)]],
    constant Q38GdnDvSplitParams& p     [[buffer(5)]],
    uint tg_id                          [[threadgroup_position_in_grid]],
    uint lid                            [[thread_position_in_threadgroup]])
{
    const uint acc = p.replay_acc;
    const uint h_v = tg_id >> 2;
    const uint dv_tile = tg_id & 3u;
    if (h_v >= p.num_v_heads || acc == 0u || acc > 16u) return;
    threadgroup float sk[16][128];
    switch (acc) {
        case 1u: qwen38_gdn_commit_replay_hd128_impl<1u>(state_base, state_alt, cap_sk, cap_delta, cap_decay, p, sk, h_v, dv_tile, lid); break;
        case 2u: qwen38_gdn_commit_replay_hd128_impl<2u>(state_base, state_alt, cap_sk, cap_delta, cap_decay, p, sk, h_v, dv_tile, lid); break;
        case 3u: qwen38_gdn_commit_replay_hd128_impl<3u>(state_base, state_alt, cap_sk, cap_delta, cap_decay, p, sk, h_v, dv_tile, lid); break;
        case 4u: qwen38_gdn_commit_replay_hd128_impl<4u>(state_base, state_alt, cap_sk, cap_delta, cap_decay, p, sk, h_v, dv_tile, lid); break;
        case 5u: qwen38_gdn_commit_replay_hd128_impl<5u>(state_base, state_alt, cap_sk, cap_delta, cap_decay, p, sk, h_v, dv_tile, lid); break;
        case 6u: qwen38_gdn_commit_replay_hd128_impl<6u>(state_base, state_alt, cap_sk, cap_delta, cap_decay, p, sk, h_v, dv_tile, lid); break;
        case 7u: qwen38_gdn_commit_replay_hd128_impl<7u>(state_base, state_alt, cap_sk, cap_delta, cap_decay, p, sk, h_v, dv_tile, lid); break;
        case 8u: qwen38_gdn_commit_replay_hd128_impl<8u>(state_base, state_alt, cap_sk, cap_delta, cap_decay, p, sk, h_v, dv_tile, lid); break;
        default: {
            const uint gva_ratio = p.num_v_heads / p.num_k_heads;
            const uint h_k = h_v / gva_ratio;
            const uint local_col = lid & 31u;
            const uint k_part = lid >> 5;
            const uint col = dv_tile * 32u + local_col;
            const uint k0 = k_part * 32u;
            float del[16];
            float dec[16];
            for (uint t = 0u; t < acc; ++t) {
                sk[t][lid] = cap_sk[((ulong)t * (ulong)p.num_k_heads + (ulong)h_k) * 128ul + (ulong)lid];
                del[t] = cap_delta[((ulong)t * (ulong)p.num_v_heads + (ulong)h_v) * 128ul + (ulong)col];
                dec[t] = cap_decay[(ulong)t * (ulong)p.num_v_heads + (ulong)h_v];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device const float* S_base_col = state_base + (ulong)h_v * 16384ul + (ulong)col;
            device float* S_alt_col = state_alt + (ulong)h_v * 16384ul + (ulong)col;
            for (uint r = 0u; r < 32u; r += 4u) {
                float s0 = S_base_col[(k0 + r + 0u) * 128u];
                float s1 = S_base_col[(k0 + r + 1u) * 128u];
                float s2 = S_base_col[(k0 + r + 2u) * 128u];
                float s3 = S_base_col[(k0 + r + 3u) * 128u];
                for (uint t = 0u; t < acc; ++t) {
                    const float dt = dec[t];
                    const float dl = del[t];
                    s0 = fma(sk[t][k0 + r + 0u], dl, s0 * dt);
                    s1 = fma(sk[t][k0 + r + 1u], dl, s1 * dt);
                    s2 = fma(sk[t][k0 + r + 2u], dl, s2 * dt);
                    s3 = fma(sk[t][k0 + r + 3u], dl, s3 * dt);
                }
                S_alt_col[(k0 + r + 0u) * 128u] = s0;
                S_alt_col[(k0 + r + 1u) * 128u] = s1;
                S_alt_col[(k0 + r + 2u) * 128u] = s2;
                S_alt_col[(k0 + r + 3u) * 128u] = s3;
            }
            break;
        }
    }
}

struct Q38GdnM1DvSplitShared {
    float sq[128];
    float sk[128];
    float sv[32];
    union {
        float rep_sk[2][128];
        struct {
            float red_kv[4][32];
            float red_o[4][32];
        } r;
    } u;
    float sg_q[4];
    float sg_k[4];
};

// Core 192-TG dv-split M=1 fused Conv1d(K=4)+SiLU+L2+GDN + optional in-register pending replay.
// Outputs raw `o_j[val_dim]` (RMSNorm + SiLU(z) + FWHT-256 fuse into post-pass).
static inline void qwen38_gdn_conv_step_m1_hd128_dvsplit_core(
    device const float* qkv_in,
    device const float* conv_w,
    device const float* conv_state_in,
    device float* conv_state_out,
    device const float* a_in,
    device const float* b_in,
    device const float* a_log,
    device const float* dt_bias,
    device float* state,
    device float* raw_out,
    device const float* rep_sk,
    device const float* rep_delta,
    device const float* rep_decay,
    uint num_k_heads,
    uint num_v_heads,
    uint replay_acc,
    float eps,
    float q_scale,
    uint flags,
    threadgroup Q38GdnM1DvSplitShared& sh,
    uint h_v,
    uint dv_tile,
    uint lid,
    uint simd_lane,
    uint simd_id)
{
    const uint local_col = lid & 31u;
    const uint k_part = lid >> 5;
    const uint col = dv_tile * 32u + local_col;

    const uint key_dim = num_k_heads * 128u;
    const uint gva_ratio = num_v_heads / num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const bool write_qk_conv = ((flags & 1u) != 0u) && ((h_v % gva_ratio) == 0u) && (dv_tile == 0u);

    {
        const uint cq = h_k * 128u + lid;
        const uint ck = key_dim + h_k * 128u + lid;
        const float4 wq = *reinterpret_cast<device const float4*>(conv_w + cq * 4u);
        const float4 wk = *reinterpret_cast<device const float4*>(conv_w + ck * 4u);
        const float qh0 = conv_state_in[cq * 4u + 0u], qh1 = conv_state_in[cq * 4u + 1u], qh2 = conv_state_in[cq * 4u + 2u];
        const float kh0 = conv_state_in[ck * 4u + 0u], kh1 = conv_state_in[ck * 4u + 1u], kh2 = conv_state_in[ck * 4u + 2u];
        const float q_raw = qkv_in[cq], k_raw = qkv_in[ck];
        const float qa = ((wq.x * qh0 + wq.y * qh1) + wq.z * qh2) + wq.w * q_raw;
        const float ka = ((wk.x * kh0 + wk.y * kh1) + wk.z * kh2) + wk.w * k_raw;
        const float qv = q38_silu_f32(qa);
        const float kv = q38_silu_f32(ka);
        if (write_qk_conv) {
            conv_state_out[cq * 4u + 0u] = qh1; conv_state_out[cq * 4u + 1u] = qh2; conv_state_out[cq * 4u + 2u] = q_raw;
            conv_state_out[ck * 4u + 0u] = kh1; conv_state_out[ck * 4u + 1u] = kh2; conv_state_out[ck * 4u + 2u] = k_raw;
        }
        const float rq = simd_sum(qv * qv);
        const float rk = simd_sum(kv * kv);
        if (simd_lane == 0u) { sh.sg_q[simd_id] = rq; sh.sg_k[simd_id] = rk; }
        sh.sq[lid] = qv;
        sh.sk[lid] = kv;
    }

    if (k_part == 0u) {
        const uint cv = 2u * key_dim + h_v * 128u + col;
        const float4 wv = *reinterpret_cast<device const float4*>(conv_w + cv * 4u);
        const float vh0 = conv_state_in[cv * 4u + 0u], vh1 = conv_state_in[cv * 4u + 1u], vh2 = conv_state_in[cv * 4u + 2u];
        const float v_raw = qkv_in[cv];
        const float va = ((wv.x * vh0 + wv.y * vh1) + wv.z * vh2) + wv.w * v_raw;
        conv_state_out[cv * 4u + 0u] = vh1; conv_state_out[cv * 4u + 1u] = vh2; conv_state_out[cv * 4u + 2u] = v_raw;
        sh.sv[local_col] = q38_silu_f32(va);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const float inv_q = rsqrt((sh.sg_q[0] + sh.sg_q[1] + sh.sg_q[2] + sh.sg_q[3]) + eps) * q_scale;
        const float inv_k = rsqrt((sh.sg_k[0] + sh.sg_k[1] + sh.sg_k[2] + sh.sg_k[3]) + eps);
        sh.sq[lid] *= inv_q;
        sh.sk[lid] *= inv_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta = q38_sigmoid_f32(b_in[h_v]);
    const float g_val = -exp(a_log[h_v]) * stable_softplus_f32(a_in[h_v] + dt_bias[h_v]);
    const float decay = exp(g_val);

    device float* S_col = state + (ulong)h_v * 16384ul + (ulong)col;
    const uint k0 = k_part * 32u;

    float s_reg[32];
    float kv_part = 0.0f;
    if (replay_acc == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 32u; ++r) {
            const float sd = S_col[(k0 + r) * 128u] * decay;
            s_reg[r] = sd;
            kv_part = fma(sd, sh.sk[k0 + r], kv_part);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 32u; ++r) {
            s_reg[r] = S_col[(k0 + r) * 128u];
        }
        for (uint t0 = 0u; t0 < replay_acc; t0 += 2u) {
            const uint cnt = min(2u, replay_acc - t0);
            for (uint c = 0u; c < cnt; ++c) {
                sh.u.rep_sk[c][lid] = rep_sk[((ulong)(t0 + c) * (ulong)num_k_heads + (ulong)h_k) * 128ul + (ulong)lid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = 0u; c < cnt; ++c) {
                const uint t = t0 + c;
                const float rdel = rep_delta[((ulong)t * (ulong)num_v_heads + (ulong)h_v) * 128ul + (ulong)col];
                const float rdec = rep_decay[(ulong)t * (ulong)num_v_heads + (ulong)h_v];
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 32u; ++r) {
                    s_reg[r] = fma(sh.u.rep_sk[c][k0 + r], rdel, s_reg[r] * rdec);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 32u; ++r) {
            const float sd = s_reg[r] * decay;
            s_reg[r] = sd;
            kv_part = fma(sd, sh.sk[k0 + r], kv_part);
        }
    }
    sh.u.r.red_kv[k_part][local_col] = kv_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float kv_mem = (sh.u.r.red_kv[0][local_col] + sh.u.r.red_kv[1][local_col])
                       + (sh.u.r.red_kv[2][local_col] + sh.u.r.red_kv[3][local_col]);
    const float delta_j = (sh.sv[local_col] - kv_mem) * beta;

    float o_part = 0.0f;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 32u; ++r) {
        const float s_new = fma(sh.sk[k0 + r], delta_j, s_reg[r]);
        S_col[(k0 + r) * 128u] = s_new;
        o_part = fma(s_new, sh.sq[k0 + r], o_part);
    }
    sh.u.r.red_o[k_part][local_col] = o_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_part == 0u) {
        raw_out[h_v * 128u + col] = (sh.u.r.red_o[0][local_col] + sh.u.r.red_o[1][local_col])
                                  + (sh.u.r.red_o[2][local_col] + sh.u.r.red_o[3][local_col]);
    }
}

// Grid: (num_v_heads * 4, 1, 1), TG: (128, 1, 1).
kernel void qwen38_gdn_conv_step_m1_hd128_dvsplit_f32(
    device const float* qkv_in         [[buffer(0)]],
    device const float* conv_w         [[buffer(1)]],
    device const float* conv_state_in  [[buffer(2)]],
    device float* conv_state_out       [[buffer(3)]],
    device const float* a_in           [[buffer(4)]],
    device const float* b_in           [[buffer(5)]],
    device const float* a_log          [[buffer(6)]],
    device const float* dt_bias        [[buffer(7)]],
    device float* state                [[buffer(8)]],
    device float* raw_out              [[buffer(9)]],
    device const float* rep_sk         [[buffer(10)]],
    device const float* rep_delta      [[buffer(11)]],
    device const float* rep_decay      [[buffer(12)]],
    constant Q38GdnDvSplitParams& p    [[buffer(13)]],
    uint tg_id                         [[threadgroup_position_in_grid]],
    uint lid                           [[thread_index_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]])
{
    const uint h_v = tg_id >> 2;
    const uint dv_tile = tg_id & 3u;
    if (h_v >= p.num_v_heads) return;
    threadgroup Q38GdnM1DvSplitShared sh;
    qwen38_gdn_conv_step_m1_hd128_dvsplit_core(
        qkv_in, conv_w, conv_state_in, conv_state_out,
        a_in, b_in, a_log, dt_bias, state, raw_out,
        rep_sk, rep_delta, rep_decay,
        p.num_k_heads, p.num_v_heads, p.replay_acc, p.eps, p.q_scale, p.flags,
        sh, h_v, dv_tile, lid, simd_lane, simd_id);
}

// Single-dispatch Batched M=1 192-TG dv-split GDN across all B slots!
// Grid: (num_v_heads * 4, batch_size, 1), TG: (128, 1, 1).
kernel void qwen38_gdn_conv_step_batch_m1_hd128_dvsplit_f32(
    device const float* qkv_in               [[buffer(0)]],
    device const float* conv_w               [[buffer(1)]],
    device const float* a_in                 [[buffer(2)]],
    device const float* b_in                 [[buffer(3)]],
    device const float* a_log                [[buffer(4)]],
    device const float* dt_bias              [[buffer(5)]],
    device float* raw_out                    [[buffer(6)]],
    constant Q38GdnBatchDvSplitParams& p     [[buffer(7)]],
    constant Q38GdnBatchSlotDesc* slots      [[buffer(8)]],
    uint2 tg_id                              [[threadgroup_position_in_grid]],
    uint lid                                 [[thread_index_in_threadgroup]],
    uint simd_lane                           [[thread_index_in_simdgroup]],
    uint simd_id                             [[simdgroup_index_in_threadgroup]])
{
    const uint h_v = tg_id.x >> 2;
    const uint dv_tile = tg_id.x & 3u;
    const uint bi = tg_id.y;
    if (h_v >= p.num_v_heads || bi >= p.batch_size) return;

    const ulong key_dim = (ulong)p.num_k_heads * 128ul;
    const ulong val_dim = (ulong)p.num_v_heads * 128ul;
    const ulong conv_dim = 2ul * key_dim + val_dim;
    const Q38GdnBatchSlotDesc desc = slots[bi];
    const ulong ro = (ulong)desc.row_off;

    threadgroup Q38GdnM1DvSplitShared sh;
    qwen38_gdn_conv_step_m1_hd128_dvsplit_core(
        qkv_in + ro * conv_dim,
        conv_w,
        desc.conv_state_in,
        desc.conv_state_out,
        a_in + ro * (ulong)p.num_v_heads,
        b_in + ro * (ulong)p.num_v_heads,
        a_log,
        dt_bias,
        desc.ssm_state_base,
        raw_out + ro * val_dim,
        desc.rep_sk,
        desc.rep_delta,
        desc.rep_decay,
        p.num_k_heads, p.num_v_heads, desc.replay_acc, p.eps, p.q_scale, desc.flags,
        sh, h_v, dv_tile, lid, simd_lane, simd_id);
}

template <uint MAX_M>
struct Q38GdnMultiHd128DvSplitShared {
    float sq[MAX_M][128];
    float sk[MAX_M][128];
    float sv[MAX_M][32];
    float sg_red_qk[MAX_M][2][4];
    float kk_sg[(MAX_M > 1u) ? ((MAX_M * (MAX_M - 1u)) >> 1) : 1u][4];
    union {
        float rep_sk[MAX_M][128];
        float red_part[MAX_M][4][32];
    } u;
    float tg_decay[MAX_M];
    float tg_beta[MAX_M];
};

// Fixed-M (M in 2..8) 192-TG dv-split Single-Read Multi-Token Fused Conv1d + GDN Step (5 TG barriers!)
template <uint FIXED_M, uint SH_M>
static inline void qwen38_gdn_conv_step_multi_hd128_fixed_impl(
    device const float* qkv_in,
    device const float* conv_w,
    device const float* conv_base,
    device float* conv_alt,
    device const float* a_in,
    device const float* b_in,
    device const float* a_log,
    device const float* dt_bias,
    device float* state_base,
    device float* state_alt,
    device float* raw_out,
    device float* cap_qkv_in,
    device float* cap_sk,
    device float* cap_delta,
    device float* cap_decay,
    device const float* rep_sk,
    device const float* rep_delta,
    device const float* rep_decay,
    uint num_k_heads,
    uint num_v_heads,
    uint replay_acc,
    float eps,
    float q_scale,
    uint flags,
    threadgroup Q38GdnMultiHd128DvSplitShared<SH_M>& sh,
    uint h_v,
    uint dv_tile,
    uint lid,
    uint simd_lane,
    uint simd_id)
{
    const uint local_col = lid & 31u;
    const uint k_part = lid >> 5;
    const uint col = dv_tile * 32u + local_col;

    const uint key_dim = num_k_heads * 128u;
    const uint val_dim = num_v_heads * 128u;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = num_v_heads / num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const bool owns_qk = ((h_v % gva_ratio) == 0u) && (dv_tile == 0u);
    const bool write_qk_conv = ((flags & 1u) != 0u) && owns_qk;
    const bool capture_replay = ((flags & 2u) != 0u);
    const bool is_pingpong = ((flags & 4u) != 0u);
    const bool write_cap_qkv = ((flags & 8u) != 0u);

    // Phase 1: ALL 128 threads compute q/k conv1d+SiLU+L2 norm
    {
        const uint cq = h_k * 128u + lid;
        const uint ck = key_dim + h_k * 128u + lid;
        const float4 wq = *reinterpret_cast<device const float4*>(conv_w + cq * 4u);
        const float4 wk = *reinterpret_cast<device const float4*>(conv_w + ck * 4u);
        float qh0 = conv_base[cq * 4u + 0u], qh1 = conv_base[cq * 4u + 1u], qh2 = conv_base[cq * 4u + 2u];
        float kh0 = conv_base[ck * 4u + 0u], kh1 = conv_base[ck * 4u + 1u], kh2 = conv_base[ck * 4u + 2u];

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < FIXED_M; ++t) {
            const ulong row_off = (ulong)t * (ulong)conv_dim;
            const float qr = qkv_in[row_off + cq];
            const float kr = qkv_in[row_off + ck];
            if (write_cap_qkv && owns_qk && (t + 1u < FIXED_M)) {
                cap_qkv_in[row_off + cq] = qr;
                cap_qkv_in[row_off + ck] = kr;
            }
            const float qa = ((wq.x * qh0 + wq.y * qh1) + wq.z * qh2) + wq.w * qr;
            const float ka = ((wk.x * kh0 + wk.y * kh1) + wk.z * kh2) + wk.w * kr;
            qh0 = qh1; qh1 = qh2; qh2 = qr;
            kh0 = kh1; kh1 = kh2; kh2 = kr;
            const float qv = q38_silu_f32(qa);
            const float kv = q38_silu_f32(ka);
            sh.sq[t][lid] = qv;
            sh.sk[t][lid] = kv;
            const float rq = simd_sum(qv * qv);
            const float rk = simd_sum(kv * kv);
            if (simd_lane == 0u) {
                sh.sg_red_qk[t][0][simd_id] = rq;
                sh.sg_red_qk[t][1][simd_id] = rk;
            }
        }
        if (write_qk_conv) {
            conv_alt[cq * 4u + 0u] = qh0; conv_alt[cq * 4u + 1u] = qh1; conv_alt[cq * 4u + 2u] = qh2;
            conv_alt[ck * 4u + 0u] = kh0; conv_alt[ck * 4u + 1u] = kh1; conv_alt[ck * 4u + 2u] = kh2;
        }
    }

    if (k_part == 0u) {
        const uint cv = 2u * key_dim + h_v * 128u + col;
        const float4 wv = *reinterpret_cast<device const float4*>(conv_w + cv * 4u);
        float vh0 = conv_base[cv * 4u + 0u], vh1 = conv_base[cv * 4u + 1u], vh2 = conv_base[cv * 4u + 2u];

        #pragma clang loop unroll(full)
        for (uint t = 0u; t < FIXED_M; ++t) {
            const ulong row_off = (ulong)t * (ulong)conv_dim;
            const float vr = qkv_in[row_off + cv];
            if (write_cap_qkv && (t + 1u < FIXED_M)) {
                cap_qkv_in[row_off + cv] = vr;
            }
            const float va = ((wv.x * vh0 + wv.y * vh1) + wv.z * vh2) + wv.w * vr;
            vh0 = vh1; vh1 = vh2; vh2 = vr;
            sh.sv[t][local_col] = q38_silu_f32(va);
        }
        conv_alt[cv * 4u + 0u] = vh0; conv_alt[cv * 4u + 1u] = vh1; conv_alt[cv * 4u + 2u] = vh2;
    } else if (k_part == 1u && local_col < FIXED_M) {
        const uint t = local_col;
        const float exp_alog = exp(a_log[h_v]);
        const float b_t = q38_sigmoid_f32(b_in[t * num_v_heads + h_v]);
        const float d_t = exp(-exp_alog * stable_softplus_f32(a_in[t * num_v_heads + h_v] + dt_bias[h_v]));
        sh.tg_beta[t] = b_t;
        sh.tg_decay[t] = d_t;
        if (capture_replay && dv_tile == 0u && (t + 1u < FIXED_M)) {
            cap_decay[(ulong)t * (ulong)num_v_heads + (ulong)h_v] = d_t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #1

    // Phase 2: ALL 128 threads normalize sq/sk and compute kk_sg pairs!
    {
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < FIXED_M; ++t) {
            const float inv_q = rsqrt((sh.sg_red_qk[t][0][0] + sh.sg_red_qk[t][0][1] + sh.sg_red_qk[t][0][2] + sh.sg_red_qk[t][0][3]) + eps) * q_scale;
            const float inv_k = rsqrt((sh.sg_red_qk[t][1][0] + sh.sg_red_qk[t][1][1] + sh.sg_red_qk[t][1][2] + sh.sg_red_qk[t][1][3]) + eps);
            const float k_n = sh.sk[t][lid] * inv_k;
            sh.sq[t][lid] *= inv_q;
            sh.sk[t][lid] = k_n;
            if (capture_replay && owns_qk && (t + 1u < FIXED_M)) {
                cap_sk[((ulong)t * (ulong)num_k_heads + (ulong)h_k) * 128ul + (ulong)lid] = k_n;
            }
        }
        uint pair = 0u;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < FIXED_M; ++u) {
            float g_ut = 1.0f;
            const float ku = sh.sk[u][lid];
            #pragma clang loop unroll(full)
            for (uint t = u + 1u; t < FIXED_M; ++t) {
                g_ut *= sh.tg_decay[t];
                const float rkk = simd_sum((ku * g_ut) * sh.sk[t][lid]);
                if (simd_lane == 0u) sh.kk_sg[pair][simd_id] = rkk;
                pair += 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #2

    float d_reg[FIXED_M];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < FIXED_M; ++t) d_reg[t] = sh.tg_decay[t];

    device float* S_base_col = state_base + (ulong)h_v * 16384ul + (ulong)col;
    device float* S_alt_col = state_alt + (ulong)h_v * 16384ul + (ulong)col;
    const uint k0 = k_part * 32u;

    // Phase 3: Single DRAM read of S_base into `s_reg[32]` (+ optional TG-cached replay!)
    float s_reg[32];
    float bk_part[FIXED_M];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < FIXED_M; ++t) bk_part[t] = 0.0f;

    if (replay_acc == 0u) {
        for (uint r = 0u; r < 32u; ++r) {
            float sc = S_base_col[(k0 + r) * 128u];
            s_reg[r] = sc;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < FIXED_M; ++t) {
                sc *= d_reg[t];
                bk_part[t] = fma(sc, sh.sk[t][k0 + r], bk_part[t]);
            }
        }
    } else {
        for (uint r = 0u; r < 32u; ++r) {
            s_reg[r] = S_base_col[(k0 + r) * 128u];
        }
        for (uint u0 = 0u; u0 < replay_acc; u0 += SH_M) {
            const uint cnt = min(SH_M, replay_acc - u0);
            for (uint c = 0u; c < cnt; ++c) {
                sh.u.rep_sk[c][lid] = rep_sk[((ulong)(u0 + c) * (ulong)num_k_heads + (ulong)h_k) * 128ul + (ulong)lid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = 0u; c < cnt; ++c) {
                const uint u = u0 + c;
                const float rdel = rep_delta[((ulong)u * (ulong)num_v_heads + (ulong)h_v) * 128ul + (ulong)col];
                const float rdec = rep_decay[(ulong)u * (ulong)num_v_heads + (ulong)h_v];
                for (uint r = 0u; r < 32u; ++r) {
                    s_reg[r] = fma(sh.u.rep_sk[c][k0 + r], rdel, s_reg[r] * rdec);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint r = 0u; r < 32u; ++r) {
            float sc = s_reg[r];
            if (is_pingpong) S_base_col[(k0 + r) * 128u] = sc;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < FIXED_M; ++t) {
                sc *= d_reg[t];
                bk_part[t] = fma(sc, sh.sk[t][k0 + r], bk_part[t]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < FIXED_M; ++t) {
        sh.u.red_part[t][k_part][local_col] = bk_part[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #3

    // Phase 4: Solve ALL FIXED_M deltas in k_part == 0 with ZERO per-step barriers!
    if (k_part == 0u) {
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < FIXED_M; ++t) {
            float kv = (sh.u.red_part[t][0][local_col] + sh.u.red_part[t][1][local_col])
                     + (sh.u.red_part[t][2][local_col] + sh.u.red_part[t][3][local_col]);
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < t; ++u) {
                const uint pr = u * FIXED_M - ((u * (u + 1u)) >> 1) + (t - u - 1u);
                kv += sh.sv[u][local_col] * (sh.kk_sg[pr][0] + sh.kk_sg[pr][1] + sh.kk_sg[pr][2] + sh.kk_sg[pr][3]);
            }
            const float dl = (sh.sv[t][local_col] - kv) * sh.tg_beta[t];
            sh.sv[t][local_col] = dl;
            if (capture_replay && (t + 1u < FIXED_M)) {
                cap_delta[((ulong)t * (ulong)num_v_heads + (ulong)h_v) * 128ul + (ulong)col] = dl;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #4

    // Phase 5: Update `s_reg[32]` -> write `S_alt` ONCE and accumulate `oo_part[FIXED_M]`!
    float oo_part[FIXED_M];
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < FIXED_M; ++t) oo_part[t] = 0.0f;

    for (uint r = 0u; r < 32u; ++r) {
        float s = s_reg[r];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < FIXED_M; ++t) {
            s = fma(sh.sk[t][k0 + r], sh.sv[t][local_col], s * d_reg[t]);
            oo_part[t] = fma(s, sh.sq[t][k0 + r], oo_part[t]);
        }
        S_alt_col[(k0 + r) * 128u] = s;
    }

    #pragma clang loop unroll(full)
    for (uint t = 0u; t < FIXED_M; ++t) {
        sh.u.red_part[t][k_part][local_col] = oo_part[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #5

    if (k_part == 0u) {
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < FIXED_M; ++t) {
            const float o_j = (sh.u.red_part[t][0][local_col] + sh.u.red_part[t][1][local_col])
                            + (sh.u.red_part[t][2][local_col] + sh.u.red_part[t][3][local_col]);
            raw_out[(ulong)t * (ulong)val_dim + (ulong)h_v * 128ul + (ulong)col] = o_j;
        }
    }
}

// Dynamic-M (M in 2..17) 192-TG dv-split Single-Read Multi-Token Fused Conv1d + GDN Step (5 TG barriers, < 32 KiB SRAM!)
template <uint SH_M>
static inline void qwen38_gdn_conv_step_multi_hd128_dyn_impl(
    device const float* qkv_in,
    device const float* conv_w,
    device const float* conv_base,
    device float* conv_alt,
    device const float* a_in,
    device const float* b_in,
    device const float* a_log,
    device const float* dt_bias,
    device float* state_base,
    device float* state_alt,
    device float* raw_out,
    device float* cap_qkv_in,
    device float* cap_sk,
    device float* cap_delta,
    device float* cap_decay,
    device const float* rep_sk,
    device const float* rep_delta,
    device const float* rep_decay,
    uint M,
    uint num_k_heads,
    uint num_v_heads,
    uint replay_acc,
    float eps,
    float q_scale,
    uint flags,
    threadgroup Q38GdnMultiHd128DvSplitShared<SH_M>& sh,
    uint h_v,
    uint dv_tile,
    uint lid,
    uint simd_lane,
    uint simd_id)
{
    const uint local_col = lid & 31u;
    const uint k_part = lid >> 5;
    const uint col = dv_tile * 32u + local_col;

    const uint key_dim = num_k_heads * 128u;
    const uint val_dim = num_v_heads * 128u;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = num_v_heads / num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const bool owns_qk = ((h_v % gva_ratio) == 0u) && (dv_tile == 0u);
    const bool write_qk_conv = ((flags & 1u) != 0u) && owns_qk;
    const bool capture_replay = ((flags & 2u) != 0u);
    const bool is_pingpong = ((flags & 4u) != 0u);
    const bool write_cap_qkv = ((flags & 8u) != 0u);

    {
        const uint cq = h_k * 128u + lid;
        const uint ck = key_dim + h_k * 128u + lid;
        const float4 wq = *reinterpret_cast<device const float4*>(conv_w + cq * 4u);
        const float4 wk = *reinterpret_cast<device const float4*>(conv_w + ck * 4u);
        float qh0 = conv_base[cq * 4u + 0u], qh1 = conv_base[cq * 4u + 1u], qh2 = conv_base[cq * 4u + 2u];
        float kh0 = conv_base[ck * 4u + 0u], kh1 = conv_base[ck * 4u + 1u], kh2 = conv_base[ck * 4u + 2u];

        for (uint t = 0u; t < M; ++t) {
            const ulong row_off = (ulong)t * (ulong)conv_dim;
            const float qr = qkv_in[row_off + cq];
            const float kr = qkv_in[row_off + ck];
            if (write_cap_qkv && owns_qk && (t + 1u < M)) {
                cap_qkv_in[row_off + cq] = qr;
                cap_qkv_in[row_off + ck] = kr;
            }
            const float qa = ((wq.x * qh0 + wq.y * qh1) + wq.z * qh2) + wq.w * qr;
            const float ka = ((wk.x * kh0 + wk.y * kh1) + wk.z * kh2) + wk.w * kr;
            qh0 = qh1; qh1 = qh2; qh2 = qr;
            kh0 = kh1; kh1 = kh2; kh2 = kr;
            const float qv = q38_silu_f32(qa);
            const float kv = q38_silu_f32(ka);
            sh.sq[t][lid] = qv;
            sh.sk[t][lid] = kv;
            const float rq = simd_sum(qv * qv);
            const float rk = simd_sum(kv * kv);
            if (simd_lane == 0u) {
                sh.sg_red_qk[t][0][simd_id] = rq;
                sh.sg_red_qk[t][1][simd_id] = rk;
            }
        }
        if (write_qk_conv) {
            conv_alt[cq * 4u + 0u] = qh0; conv_alt[cq * 4u + 1u] = qh1; conv_alt[cq * 4u + 2u] = qh2;
            conv_alt[ck * 4u + 0u] = kh0; conv_alt[ck * 4u + 1u] = kh1; conv_alt[ck * 4u + 2u] = kh2;
        }
    }

    if (k_part == 0u) {
        const uint cv = 2u * key_dim + h_v * 128u + col;
        const float4 wv = *reinterpret_cast<device const float4*>(conv_w + cv * 4u);
        float vh0 = conv_base[cv * 4u + 0u], vh1 = conv_base[cv * 4u + 1u], vh2 = conv_base[cv * 4u + 2u];

        for (uint t = 0u; t < M; ++t) {
            const ulong row_off = (ulong)t * (ulong)conv_dim;
            const float vr = qkv_in[row_off + cv];
            if (write_cap_qkv && (t + 1u < M)) {
                cap_qkv_in[row_off + cv] = vr;
            }
            const float va = ((wv.x * vh0 + wv.y * vh1) + wv.z * vh2) + wv.w * vr;
            vh0 = vh1; vh1 = vh2; vh2 = vr;
            sh.sv[t][local_col] = q38_silu_f32(va);
        }
        conv_alt[cv * 4u + 0u] = vh0; conv_alt[cv * 4u + 1u] = vh1; conv_alt[cv * 4u + 2u] = vh2;
    } else if (k_part == 1u && local_col < M) {
        const uint t = local_col;
        const float exp_alog = exp(a_log[h_v]);
        const float b_t = q38_sigmoid_f32(b_in[t * num_v_heads + h_v]);
        const float d_t = exp(-exp_alog * stable_softplus_f32(a_in[t * num_v_heads + h_v] + dt_bias[h_v]));
        sh.tg_beta[t] = b_t;
        sh.tg_decay[t] = d_t;
        if (capture_replay && dv_tile == 0u && (t + 1u < M)) {
            cap_decay[(ulong)t * (ulong)num_v_heads + (ulong)h_v] = d_t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #1

    {
        for (uint t = 0u; t < M; ++t) {
            const float inv_q = rsqrt((sh.sg_red_qk[t][0][0] + sh.sg_red_qk[t][0][1] + sh.sg_red_qk[t][0][2] + sh.sg_red_qk[t][0][3]) + eps) * q_scale;
            const float inv_k = rsqrt((sh.sg_red_qk[t][1][0] + sh.sg_red_qk[t][1][1] + sh.sg_red_qk[t][1][2] + sh.sg_red_qk[t][1][3]) + eps);
            const float k_n = sh.sk[t][lid] * inv_k;
            sh.sq[t][lid] *= inv_q;
            sh.sk[t][lid] = k_n;
            if (capture_replay && owns_qk && (t + 1u < M)) {
                cap_sk[((ulong)t * (ulong)num_k_heads + (ulong)h_k) * 128ul + (ulong)lid] = k_n;
            }
        }
        uint pair = 0u;
        for (uint u = 0u; u < M; ++u) {
            float g_ut = 1.0f;
            const float ku = sh.sk[u][lid];
            for (uint t = u + 1u; t < M; ++t) {
                g_ut *= sh.tg_decay[t];
                const float rkk = simd_sum((ku * g_ut) * sh.sk[t][lid]);
                if (simd_lane == 0u) sh.kk_sg[pair][simd_id] = rkk;
                pair += 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #2

    device float* S_base_col = state_base + (ulong)h_v * 16384ul + (ulong)col;
    device float* S_alt_col = state_alt + (ulong)h_v * 16384ul + (ulong)col;
    const uint k0 = k_part * 32u;

    float s_reg[32];
    float bk_part[SH_M];
    for (uint t = 0u; t < M; ++t) bk_part[t] = 0.0f;

    if (replay_acc == 0u) {
        for (uint r = 0u; r < 32u; ++r) {
            float sc = S_base_col[(k0 + r) * 128u];
            s_reg[r] = sc;
            for (uint t = 0u; t < M; ++t) {
                sc *= sh.tg_decay[t];
                bk_part[t] = fma(sc, sh.sk[t][k0 + r], bk_part[t]);
            }
        }
    } else {
        for (uint r = 0u; r < 32u; ++r) {
            s_reg[r] = S_base_col[(k0 + r) * 128u];
        }
        for (uint u0 = 0u; u0 < replay_acc; u0 += SH_M) {
            const uint cnt = min(SH_M, replay_acc - u0);
            for (uint c = 0u; c < cnt; ++c) {
                sh.u.rep_sk[c][lid] = rep_sk[((ulong)(u0 + c) * (ulong)num_k_heads + (ulong)h_k) * 128ul + (ulong)lid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = 0u; c < cnt; ++c) {
                const uint u = u0 + c;
                const float rdel = rep_delta[((ulong)u * (ulong)num_v_heads + (ulong)h_v) * 128ul + (ulong)col];
                const float rdec = rep_decay[(ulong)u * (ulong)num_v_heads + (ulong)h_v];
                for (uint r = 0u; r < 32u; ++r) {
                    s_reg[r] = fma(sh.u.rep_sk[c][k0 + r], rdel, s_reg[r] * rdec);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint r = 0u; r < 32u; ++r) {
            float sc = s_reg[r];
            if (is_pingpong) S_base_col[(k0 + r) * 128u] = sc;
            for (uint t = 0u; t < M; ++t) {
                sc *= sh.tg_decay[t];
                bk_part[t] = fma(sc, sh.sk[t][k0 + r], bk_part[t]);
            }
        }
    }

    for (uint t = 0u; t < M; ++t) {
        sh.u.red_part[t][k_part][local_col] = bk_part[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #3

    if (k_part == 0u) {
        for (uint t = 0u; t < M; ++t) {
            float kv = (sh.u.red_part[t][0][local_col] + sh.u.red_part[t][1][local_col])
                     + (sh.u.red_part[t][2][local_col] + sh.u.red_part[t][3][local_col]);
            for (uint u = 0u; u < t; ++u) {
                const uint pr = u * M - ((u * (u + 1u)) >> 1) + (t - u - 1u);
                kv += sh.sv[u][local_col] * (sh.kk_sg[pr][0] + sh.kk_sg[pr][1] + sh.kk_sg[pr][2] + sh.kk_sg[pr][3]);
            }
            const float dl = (sh.sv[t][local_col] - kv) * sh.tg_beta[t];
            sh.sv[t][local_col] = dl;
            if (capture_replay && (t + 1u < M)) {
                cap_delta[((ulong)t * (ulong)num_v_heads + (ulong)h_v) * 128ul + (ulong)col] = dl;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #4

    // Reuse bk_part[] as oo_part[] to keep register usage minimal!
    for (uint t = 0u; t < M; ++t) bk_part[t] = 0.0f;

    for (uint r = 0u; r < 32u; ++r) {
        float s = s_reg[r];
        for (uint t = 0u; t < M; ++t) {
            s = fma(sh.sk[t][k0 + r], sh.sv[t][local_col], s * sh.tg_decay[t]);
            bk_part[t] = fma(s, sh.sq[t][k0 + r], bk_part[t]);
        }
        S_alt_col[(k0 + r) * 128u] = s;
    }

    for (uint t = 0u; t < M; ++t) {
        sh.u.red_part[t][k_part][local_col] = bk_part[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #5

    if (k_part == 0u) {
        for (uint t = 0u; t < M; ++t) {
            const float o_j = (sh.u.red_part[t][0][local_col] + sh.u.red_part[t][1][local_col])
                            + (sh.u.red_part[t][2][local_col] + sh.u.red_part[t][3][local_col]);
            raw_out[(ulong)t * (ulong)val_dim + (ulong)h_v * 128ul + (ulong)col] = o_j;
        }
    }
}

// 512-thread (16-SG) Zero-Spill Fused Conv1d(K=4) + Multi-Token GDN Ping-Pong + In-Register Replay!
// Double-buffered tg_kv[2] & tg_o[2] cuts inner recurrence to ONE TG barrier per token,
// holds ONLY s_reg[32] in registers (ZERO bk_part/oo_part stack spills), fits <= 16.0 KiB for M<=8
// (2 TGs/core = 32 SGs/core!) and 25.0 KiB for M=9..17 (16 SGs/core)!
template <uint MAX_M, bool SRAM_V>
struct Q38GdnMultiHd128Tg512Shared {
    float Q_c[MAX_M][128];
    float K_c[MAX_M][128];
    union {
        float rep_sk[4][128];
        float tg_kv[2][4][128];
    } u;
    float tg_o[2][3][128]; // seg=0 holds its own o_part_prev in register -> saves 1 KiB (M<=8 fits <= 15.1 KiB -> 2 TGs/core!)
    float beta_c[MAX_M];
    float decay_c[MAX_M];
};

template <uint MAX_M>
struct Q38GdnMultiHd128Tg512Shared<MAX_M, true> {
    float Q_c[MAX_M][128];
    float K_c[MAX_M][128];
    float V_c[MAX_M][128];
    union {
        float rep_sk[4][128];
        float tg_kv[2][4][128];
    } u;
    float tg_o[2][3][128]; // seg=0 holds its own o_part_prev in register -> m2..m5 <= 14.5 KiB (2 TGs/core!)
    float beta_c[MAX_M];
    float decay_c[MAX_M];
};

template <uint MAX_M>
static inline void q38_gdn_512t_store_v(
    threadgroup Q38GdnMultiHd128Tg512Shared<MAX_M, true>& sh,
    device float* raw_out,
    uint t,
    uint val_dim,
    uint h_v,
    uint col,
    float vs)
{
    (void)raw_out; (void)val_dim; (void)h_v;
    sh.V_c[t][col] = vs;
}

template <uint MAX_M>
static inline void q38_gdn_512t_store_v(
    threadgroup Q38GdnMultiHd128Tg512Shared<MAX_M, false>& sh,
    device float* raw_out,
    uint t,
    uint val_dim,
    uint h_v,
    uint col,
    float vs)
{
    (void)sh;
    raw_out[(ulong)t * (ulong)val_dim + (ulong)h_v * 128ul + (ulong)col] = vs;
}

template <uint MAX_M>
static inline float q38_gdn_512t_load_v(
    threadgroup const Q38GdnMultiHd128Tg512Shared<MAX_M, true>& sh,
    device const float* raw_out,
    uint t,
    uint val_dim,
    uint h_v,
    uint col)
{
    (void)raw_out; (void)val_dim; (void)h_v;
    return sh.V_c[t][col];
}

template <uint MAX_M>
static inline float q38_gdn_512t_load_v(
    threadgroup const Q38GdnMultiHd128Tg512Shared<MAX_M, false>& sh,
    device const float* raw_out,
    uint t,
    uint val_dim,
    uint h_v,
    uint col)
{
    (void)sh;
    return raw_out[(ulong)t * (ulong)val_dim + (ulong)h_v * 128ul + (ulong)col];
}

template <uint MAX_M, bool SRAM_V>
static inline void qwen38_gdn_conv_step_multi_hd128_512t_impl(
    device const float* qkv_in,
    device const float* conv_w,
    device const float* conv_base,
    device float* conv_alt,
    device const float* a_in,
    device const float* b_in,
    device const float* a_log,
    device const float* dt_bias,
    device float* state_base,
    device float* state_alt,
    device float* raw_out,
    device float* cap_qkv_in,
    device float* cap_sk,
    device float* cap_delta,
    device float* cap_decay,
    device const float* rep_sk,
    device const float* rep_delta,
    device const float* rep_decay,
    uint M,
    uint num_k_heads,
    uint num_v_heads,
    uint replay_acc,
    float eps,
    float q_scale,
    uint flags,
    threadgroup Q38GdnMultiHd128Tg512Shared<MAX_M, SRAM_V>& sh,
    uint h_v,
    uint lid,
    uint simd_lane,
    uint simd_id)
{
    if (M < 2u || M > MAX_M) return;

    const uint col = lid & 127u;
    const uint seg = lid >> 7; // 0..3
    const uint r0 = seg * 32u;

    const uint key_dim = num_k_heads * 128u;
    const uint val_dim = num_v_heads * 128u;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint gva_ratio = num_v_heads / num_k_heads;
    const uint h_k = h_v / gva_ratio;
    const bool owns_qk = ((h_v % gva_ratio) == 0u);
    const bool write_qk_conv = ((flags & 1u) != 0u) && owns_qk;
    const bool capture_replay = ((flags & 2u) != 0u);
    const bool is_pingpong = ((flags & 4u) != 0u);
    const bool write_cap_qkv = ((flags & 8u) != 0u);

    // Phase 1: 4-way parallel Conv1d(K=4) + SiLU + beta/decay across seg=0(Q), seg=1(K), seg=2(V), seg=3(beta/decay)
    if (seg == 0u) {
        const uint cq = h_k * 128u + col;
        const float4 wq = *reinterpret_cast<device const float4*>(conv_w + cq * 4u);
        const float4 chq = *reinterpret_cast<device const float4*>(conv_base + cq * 4u);
        float qh0 = chq.x, qh1 = chq.y, qh2 = chq.z;
        for (uint t = 0u; t < M; ++t) {
            const ulong row_off = (ulong)t * (ulong)conv_dim;
            const float qr = qkv_in[row_off + cq];
            if (write_cap_qkv && owns_qk && (t + 1u < M)) {
                cap_qkv_in[row_off + cq] = qr;
            }
            const float qa = ((wq.x * qh0 + wq.y * qh1) + wq.z * qh2) + wq.w * qr;
            qh0 = qh1; qh1 = qh2; qh2 = qr;
            sh.Q_c[t][col] = q38_silu_f32(qa);
        }
        if (write_qk_conv) {
            conv_alt[cq * 4u + 0u] = qh0; conv_alt[cq * 4u + 1u] = qh1; conv_alt[cq * 4u + 2u] = qh2;
        }
    } else if (seg == 1u) {
        const uint ck = key_dim + h_k * 128u + col;
        const float4 wk = *reinterpret_cast<device const float4*>(conv_w + ck * 4u);
        const float4 chk = *reinterpret_cast<device const float4*>(conv_base + ck * 4u);
        float kh0 = chk.x, kh1 = chk.y, kh2 = chk.z;
        for (uint t = 0u; t < M; ++t) {
            const ulong row_off = (ulong)t * (ulong)conv_dim;
            const float kr = qkv_in[row_off + ck];
            if (write_cap_qkv && owns_qk && (t + 1u < M)) {
                cap_qkv_in[row_off + ck] = kr;
            }
            const float ka = ((wk.x * kh0 + wk.y * kh1) + wk.z * kh2) + wk.w * kr;
            kh0 = kh1; kh1 = kh2; kh2 = kr;
            sh.K_c[t][col] = q38_silu_f32(ka);
        }
        if (write_qk_conv) {
            conv_alt[ck * 4u + 0u] = kh0; conv_alt[ck * 4u + 1u] = kh1; conv_alt[ck * 4u + 2u] = kh2;
        }
    } else if (seg == 2u) {
        const uint cv = 2u * key_dim + h_v * 128u + col;
        const float4 wv = *reinterpret_cast<device const float4*>(conv_w + cv * 4u);
        const float4 chv = *reinterpret_cast<device const float4*>(conv_base + cv * 4u);
        float vh0 = chv.x, vh1 = chv.y, vh2 = chv.z;
        for (uint t = 0u; t < M; ++t) {
            const ulong row_off = (ulong)t * (ulong)conv_dim;
            const float vr = qkv_in[row_off + cv];
            if (write_cap_qkv && (t + 1u < M)) {
                cap_qkv_in[row_off + cv] = vr;
            }
            const float va = ((wv.x * vh0 + wv.y * vh1) + wv.z * vh2) + wv.w * vr;
            vh0 = vh1; vh1 = vh2; vh2 = vr;
            q38_gdn_512t_store_v(sh, raw_out, t, val_dim, h_v, col, q38_silu_f32(va));
        }
        conv_alt[cv * 4u + 0u] = vh0; conv_alt[cv * 4u + 1u] = vh1; conv_alt[cv * 4u + 2u] = vh2;
    } else if (col < M) {
        const uint ab_idx = col * num_v_heads + h_v;
        const float decay = exp(-exp(a_log[h_v]) * stable_softplus_f32(a_in[ab_idx] + dt_bias[h_v]));
        const float beta = q38_sigmoid_f32(b_in[ab_idx]);
        sh.decay_c[col] = decay;
        sh.beta_c[col] = beta;
        if (capture_replay && (col + 1u < M)) {
            cap_decay[(ulong)ab_idx] = decay;
        }
    }

    threadgroup_barrier(SRAM_V ? mem_flags::mem_threadgroup : (mem_flags::mem_device | mem_flags::mem_threadgroup));

    // Phase 2: Parallel 16-SG L2-norm of Q_c & K_c + overlapped single DRAM read of S_base into s_reg[32]!
    for (uint t = simd_id; t < M; t += 16u) {
        const float4 qv = reinterpret_cast<threadgroup float4*>(sh.Q_c[t])[simd_lane];
        const float4 kv = reinterpret_cast<threadgroup float4*>(sh.K_c[t])[simd_lane];
        const float inv_q = rsqrt(simd_sum(dot(qv, qv)) + eps) * q_scale;
        const float inv_k = rsqrt(simd_sum(dot(kv, kv)) + eps);
        const float4 kn = kv * inv_k;
        reinterpret_cast<threadgroup float4*>(sh.Q_c[t])[simd_lane] = qv * inv_q;
        reinterpret_cast<threadgroup float4*>(sh.K_c[t])[simd_lane] = kn;
        if (capture_replay && owns_qk && (t + 1u < M)) {
            reinterpret_cast<device float4*>(cap_sk + ((ulong)t * (ulong)num_k_heads + (ulong)h_k) * 128ul)[simd_lane] = kn;
        }
    }

    device float* S_base_col = state_base + (ulong)h_v * 16384ul + (ulong)col;
    device float* S_alt_col = state_alt + (ulong)h_v * 16384ul + (ulong)col;
    float s_reg[32];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 32u; ++r) {
        s_reg[r] = S_base_col[(r0 + r) * 128u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2b: Optional in-register compact replay of accepted prefix from prior partial-accept verify!
    if (replay_acc > 0u) {
        for (uint u0 = 0u; u0 < replay_acc; u0 += 4u) {
            const uint cnt = min(4u, replay_acc - u0);
            if (seg < cnt) {
                sh.u.rep_sk[seg][col] = rep_sk[((ulong)(u0 + seg) * (ulong)num_k_heads + (ulong)h_k) * 128ul + (ulong)col];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = 0u; c < cnt; ++c) {
                const uint u = u0 + c;
                const float rdel = rep_delta[((ulong)u * (ulong)num_v_heads + (ulong)h_v) * 128ul + (ulong)col];
                const float rdec = rep_decay[(ulong)u * (ulong)num_v_heads + (ulong)h_v];
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 32u; ++r) {
                    s_reg[r] = fma(sh.u.rep_sk[c][r0 + r], rdel, s_reg[r] * rdec);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (is_pingpong) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 32u; ++r) {
                S_base_col[(r0 + r) * 128u] = s_reg[r];
            }
        }
    }

    // Phase 3: Zero-spill register-resident recurrence with 1 TG barrier per token (double-buffered tg_kv & tg_o)!
    float o_part_prev = 0.0f;
    for (uint t = 0u; t < M; ++t) {
        const uint cur = t & 1u;
        const uint prev = cur ^ 1u;
        const float decay = sh.decay_c[t];
        const float beta = sh.beta_c[t];

        float kv_part = 0.0f;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 32u; ++r) {
            const float sv = s_reg[r] * decay;
            s_reg[r] = sv;
            kv_part = fma(sv, sh.K_c[t][r0 + r], kv_part);
        }
        sh.u.tg_kv[cur][seg][col] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Drain previous token's raw_out[t-1] while tg_kv[cur] is ready (strictly t-1 < t, race-free!)
        if (t > 0u && seg == 0u) {
            const float o_prev = (o_part_prev + sh.tg_o[prev][0][col])
                               + (sh.tg_o[prev][1][col] + sh.tg_o[prev][2][col]);
            raw_out[(ulong)(t - 1u) * (ulong)val_dim + (ulong)h_v * 128ul + (ulong)col] = o_prev;
        }

        const float kv_mem = (sh.u.tg_kv[cur][0][col] + sh.u.tg_kv[cur][1][col])
                           + (sh.u.tg_kv[cur][2][col] + sh.u.tg_kv[cur][3][col]);
        const float v_tj = q38_gdn_512t_load_v(sh, raw_out, t, val_dim, h_v, col);
        const float delta_j = (v_tj - kv_mem) * beta;
        if (capture_replay && seg == 0u && (t + 1u < M)) {
            cap_delta[((ulong)t * (ulong)num_v_heads + (ulong)h_v) * 128ul + (ulong)col] = delta_j;
        }

        float o_part = 0.0f;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 32u; ++r) {
            const float s_new = fma(sh.K_c[t][r0 + r], delta_j, s_reg[r]);
            s_reg[r] = s_new;
            o_part = fma(s_new, sh.Q_c[t][r0 + r], o_part);
        }
        if (seg == 0u) {
            o_part_prev = o_part;
        } else {
            sh.tg_o[cur][seg - 1u][col] = o_part;
        }
    }

    // Write final S_alt ONCE (100% coalesced) overlapped before final tg_o drain barrier!
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 32u; ++r) {
        S_alt_col[(r0 + r) * 128u] = s_reg[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (seg == 0u) {
        const uint last = (M - 1u) & 1u;
        const float o_last = (o_part_prev + sh.tg_o[last][0][col])
                           + (sh.tg_o[last][1][col] + sh.tg_o[last][2][col]);
        raw_out[(ulong)(M - 1u) * (ulong)val_dim + (ulong)h_v * 128ul + (ulong)col] = o_last;
    }
}

// 192-TG dv-split Single-Read Multi-Token Fused Conv1d + GDN Step (M=2..8, 6.9-13.8 KiB SRAM, 0 wave tail on 40 cores!).
// Grid: (num_v_heads * 4, 1, 1), TG: (128, 1, 1).
#define Q38_GDN_MULTI_DVSPLIT_ENTRY(SUFFIX, FIXED_M_VAL) \
kernel void qwen38_gdn_conv_step_multi_pingpong_hd128_##SUFFIX##_f32( \
    device const float* qkv_in         [[buffer(0)]], \
    device const float* conv_w         [[buffer(1)]], \
    device const float* conv_base      [[buffer(2)]], \
    device float* conv_alt             [[buffer(3)]], \
    device const float* a_in           [[buffer(4)]], \
    device const float* b_in           [[buffer(5)]], \
    device const float* a_log          [[buffer(6)]], \
    device const float* dt_bias        [[buffer(7)]], \
    device float* state_base           [[buffer(8)]], \
    device float* state_alt            [[buffer(9)]], \
    device float* raw_out              [[buffer(10)]], \
    device float* cap_qkv_in           [[buffer(11)]], \
    device float* cap_sk               [[buffer(12)]], \
    device float* cap_delta            [[buffer(13)]], \
    device float* cap_decay            [[buffer(14)]], \
    device const float* rep_sk         [[buffer(15)]], \
    device const float* rep_delta      [[buffer(16)]], \
    device const float* rep_decay      [[buffer(17)]], \
    constant Q38GdnDvSplitParams& p    [[buffer(18)]], \
    uint tg_id                         [[threadgroup_position_in_grid]], \
    uint lid                           [[thread_position_in_threadgroup]], \
    uint simd_lane                     [[thread_index_in_simdgroup]], \
    uint simd_id                       [[simdgroup_index_in_threadgroup]]) \
{ \
    const uint h_v = tg_id >> 2; \
    const uint dv_tile = tg_id & 3u; \
    if (h_v >= p.num_v_heads) return; \
    threadgroup Q38GdnMultiHd128DvSplitShared<FIXED_M_VAL> sh; \
    qwen38_gdn_conv_step_multi_hd128_fixed_impl<FIXED_M_VAL, FIXED_M_VAL>( \
        qkv_in, conv_w, conv_base, conv_alt, a_in, b_in, a_log, dt_bias, \
        state_base, state_alt, raw_out, cap_qkv_in, cap_sk, cap_delta, cap_decay, \
        rep_sk, rep_delta, rep_decay, \
        p.num_k_heads, p.num_v_heads, p.replay_acc, p.eps, p.q_scale, p.flags, \
        sh, h_v, dv_tile, lid, simd_lane, simd_id); \
}

Q38_GDN_MULTI_DVSPLIT_ENTRY(m2, 2u)
Q38_GDN_MULTI_DVSPLIT_ENTRY(m3, 3u)
Q38_GDN_MULTI_DVSPLIT_ENTRY(m4, 4u)
#undef Q38_GDN_MULTI_DVSPLIT_ENTRY

#define Q38_GDN_MULTI_512T_ENTRY(SUFFIX, FIXED_M_VAL, USE_SRAM_V) \
kernel void qwen38_gdn_conv_step_multi_pingpong_hd128_##SUFFIX##_f32( \
    device const float* qkv_in         [[buffer(0)]], \
    device const float* conv_w         [[buffer(1)]], \
    device const float* conv_base      [[buffer(2)]], \
    device float* conv_alt             [[buffer(3)]], \
    device const float* a_in           [[buffer(4)]], \
    device const float* b_in           [[buffer(5)]], \
    device const float* a_log          [[buffer(6)]], \
    device const float* dt_bias        [[buffer(7)]], \
    device float* state_base           [[buffer(8)]], \
    device float* state_alt            [[buffer(9)]], \
    device float* raw_out              [[buffer(10)]], \
    device float* cap_qkv_in           [[buffer(11)]], \
    device float* cap_sk               [[buffer(12)]], \
    device float* cap_delta            [[buffer(13)]], \
    device float* cap_decay            [[buffer(14)]], \
    device const float* rep_sk         [[buffer(15)]], \
    device const float* rep_delta      [[buffer(16)]], \
    device const float* rep_decay      [[buffer(17)]], \
    constant Q38GdnDvSplitParams& p    [[buffer(18)]], \
    uint h_v                           [[threadgroup_position_in_grid]], \
    uint lid                           [[thread_position_in_threadgroup]], \
    uint simd_lane                     [[thread_index_in_simdgroup]], \
    uint simd_id                       [[simdgroup_index_in_threadgroup]]) \
{ \
    if (h_v >= p.num_v_heads) return; \
    threadgroup Q38GdnMultiHd128Tg512Shared<FIXED_M_VAL, USE_SRAM_V> sh; \
    qwen38_gdn_conv_step_multi_hd128_512t_impl<FIXED_M_VAL, USE_SRAM_V>( \
        qkv_in, conv_w, conv_base, conv_alt, a_in, b_in, a_log, dt_bias, \
        state_base, state_alt, raw_out, cap_qkv_in, cap_sk, cap_delta, cap_decay, \
        rep_sk, rep_delta, rep_decay, \
        FIXED_M_VAL, p.num_k_heads, p.num_v_heads, p.replay_acc, p.eps, p.q_scale, p.flags, \
        sh, h_v, lid, simd_lane, simd_id); \
}

Q38_GDN_MULTI_512T_ENTRY(m5, 5u, true)
Q38_GDN_MULTI_512T_ENTRY(m6, 6u, false)
Q38_GDN_MULTI_512T_ENTRY(m7, 7u, false)
Q38_GDN_MULTI_512T_ENTRY(m8, 8u, false)
#undef Q38_GDN_MULTI_512T_ENTRY

kernel void qwen38_gdn_conv_step_multi_pingpong_hd128_m9to17_f32(
    device const float* qkv_in         [[buffer(0)]],
    device const float* conv_w         [[buffer(1)]],
    device const float* conv_base      [[buffer(2)]],
    device float* conv_alt             [[buffer(3)]],
    device const float* a_in           [[buffer(4)]],
    device const float* b_in           [[buffer(5)]],
    device const float* a_log          [[buffer(6)]],
    device const float* dt_bias        [[buffer(7)]],
    device float* state_base           [[buffer(8)]],
    device float* state_alt            [[buffer(9)]],
    device float* raw_out              [[buffer(10)]],
    device float* cap_qkv_in           [[buffer(11)]],
    device float* cap_sk               [[buffer(12)]],
    device float* cap_delta            [[buffer(13)]],
    device float* cap_decay            [[buffer(14)]],
    device const float* rep_sk         [[buffer(15)]],
    device const float* rep_delta      [[buffer(16)]],
    device const float* rep_decay      [[buffer(17)]],
    constant Q38GdnDvSplitParams& p    [[buffer(18)]],
    uint h_v                           [[threadgroup_position_in_grid]],
    uint lid                           [[thread_position_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]])
{
    if (h_v >= p.num_v_heads || p.seq_len < 2u || p.seq_len > 17u) return;
    threadgroup Q38GdnMultiHd128Tg512Shared<17u, false> sh;
    qwen38_gdn_conv_step_multi_hd128_512t_impl<17u, false>(
        qkv_in, conv_w, conv_base, conv_alt, a_in, b_in, a_log, dt_bias,
        state_base, state_alt, raw_out, cap_qkv_in, cap_sk, cap_delta, cap_decay,
        rep_sk, rep_delta, rep_decay,
        p.seq_len, p.num_k_heads, p.num_v_heads, p.replay_acc, p.eps, p.q_scale, p.flags,
        sh, h_v, lid, simd_lane, simd_id);
}

// Single-dispatch Batched Multi-Token Ping-Pong GDN (m_b in 2..8 per slot, 14.3 KiB SRAM -> 2 TGs/core!)
// Grid: (num_v_heads * 4, batch_size, 1), TG: (128, 1, 1).
kernel void qwen38_gdn_conv_step_batch_pingpong_hd128_m8_f32(
    device const float* qkv_in               [[buffer(0)]],
    device const float* conv_w               [[buffer(1)]],
    device const float* a_in                 [[buffer(2)]],
    device const float* b_in                 [[buffer(3)]],
    device const float* a_log                [[buffer(4)]],
    device const float* dt_bias              [[buffer(5)]],
    device float* raw_out                    [[buffer(6)]],
    constant Q38GdnBatchDvSplitParams& p     [[buffer(7)]],
    constant Q38GdnBatchSlotDesc* slots      [[buffer(8)]],
    uint2 tg_id                              [[threadgroup_position_in_grid]],
    uint lid                                 [[thread_index_in_threadgroup]],
    uint simd_lane                           [[thread_index_in_simdgroup]],
    uint simd_id                             [[simdgroup_index_in_threadgroup]])
{
    const uint h_v = tg_id.x;
    const uint bi = tg_id.y;
    if (h_v >= p.num_v_heads || bi >= p.batch_size) return;

    const Q38GdnBatchSlotDesc desc = slots[bi];
    if (desc.seq_len < 2u || desc.seq_len > 8u) return;

    const ulong key_dim = (ulong)p.num_k_heads * 128ul;
    const ulong val_dim = (ulong)p.num_v_heads * 128ul;
    const ulong conv_dim = 2ul * key_dim + val_dim;
    const ulong ro = (ulong)desc.row_off;

    threadgroup Q38GdnMultiHd128Tg512Shared<8u, false> sh;
    qwen38_gdn_conv_step_multi_hd128_512t_impl<8u, false>(
        qkv_in + ro * conv_dim, conv_w, desc.conv_state_in, desc.conv_state_out,
        a_in + ro * (ulong)p.num_v_heads, b_in + ro * (ulong)p.num_v_heads, a_log, dt_bias,
        desc.ssm_state_base, desc.ssm_state_alt, raw_out + ro * val_dim,
        desc.cap_qkv_in, desc.cap_sk, desc.cap_delta, desc.cap_decay,
        desc.rep_sk, desc.rep_delta, desc.rep_decay,
        desc.seq_len, p.num_k_heads, p.num_v_heads, desc.replay_acc, p.eps, p.q_scale, desc.flags,
        sh, h_v, lid, simd_lane, simd_id);
}

// Single-dispatch Batched Multi-Token Ping-Pong GDN (m_b in 2..17 per slot, 31.1 KiB SRAM)
// Grid: (num_v_heads * 4, batch_size, 1), TG: (128, 1, 1).
kernel void qwen38_gdn_conv_step_batch_pingpong_hd128_m17_f32(
    device const float* qkv_in               [[buffer(0)]],
    device const float* conv_w               [[buffer(1)]],
    device const float* a_in                 [[buffer(2)]],
    device const float* b_in                 [[buffer(3)]],
    device const float* a_log                [[buffer(4)]],
    device const float* dt_bias              [[buffer(5)]],
    device float* raw_out                    [[buffer(6)]],
    constant Q38GdnBatchDvSplitParams& p     [[buffer(7)]],
    constant Q38GdnBatchSlotDesc* slots      [[buffer(8)]],
    uint2 tg_id                              [[threadgroup_position_in_grid]],
    uint lid                                 [[thread_index_in_threadgroup]],
    uint simd_lane                           [[thread_index_in_simdgroup]],
    uint simd_id                             [[simdgroup_index_in_threadgroup]])
{
    const uint h_v = tg_id.x;
    const uint bi = tg_id.y;
    if (h_v >= p.num_v_heads || bi >= p.batch_size) return;

    const Q38GdnBatchSlotDesc desc = slots[bi];
    if (desc.seq_len < 2u || desc.seq_len > 17u) return;

    const ulong key_dim = (ulong)p.num_k_heads * 128ul;
    const ulong val_dim = (ulong)p.num_v_heads * 128ul;
    const ulong conv_dim = 2ul * key_dim + val_dim;
    const ulong ro = (ulong)desc.row_off;

    threadgroup Q38GdnMultiHd128Tg512Shared<17u, false> sh;
    qwen38_gdn_conv_step_multi_hd128_512t_impl<17u, false>(
        qkv_in + ro * conv_dim, conv_w, desc.conv_state_in, desc.conv_state_out,
        a_in + ro * (ulong)p.num_v_heads, b_in + ro * (ulong)p.num_v_heads, a_log, dt_bias,
        desc.ssm_state_base, desc.ssm_state_alt, raw_out + ro * val_dim,
        desc.cap_qkv_in, desc.cap_sk, desc.cap_delta, desc.cap_decay,
        desc.rep_sk, desc.rep_delta, desc.rep_decay,
        desc.seq_len, p.num_k_heads, p.num_v_heads, desc.replay_acc, p.eps, p.q_scale, desc.flags,
        sh, h_v, lid, simd_lane, simd_id);
}

// ============================================================================
// Wave 4b: Zero-SRAM GDN Post-Pass: RMSNorm + SiLU(z) [+ FWHT-256 + I8-PC]
// Works for arbitrary even num_v_heads regardless of odd gva_ratio (48/16 = 3)!
// ============================================================================

// Plain RMSNorm + SiLU(z) (supports in-place raw_out == out).
// Grid: (num_v_heads, seq_len, 1), TG: (32, 1, 1).
kernel void qwen38_gdn_norm_gate_f32(
    device const float* raw_out             [[buffer(0)]],
    device const float* z_in                [[buffer(1)]],
    device const float* norm_w              [[buffer(2)]],
    device float* out                       [[buffer(3)]],
    constant Q38GdnNormGateFwhtParams& p    [[buffer(4)]],
    uint lane                               [[thread_index_in_simdgroup]],
    uint2 tg_pos                            [[threadgroup_position_in_grid]])
{
    const uint h_v = tg_pos.x;
    const uint qi = tg_pos.y;
    if (h_v >= p.num_v_heads || qi >= p.seq_len) return;

    const ulong off = (ulong)qi * (ulong)p.val_dim + (ulong)h_v * 128ul + (ulong)lane * 4ul;
    const float4 o = *reinterpret_cast<device const float4*>(raw_out + off);
    const float inv_rms = rsqrt(simd_sum(dot(o, o)) / 128.0f + p.norm_eps);
    const float4 nw = *reinterpret_cast<device const float4*>(norm_w + (ulong)lane * 4ul);
    const float4 z = *reinterpret_cast<device const float4*>(z_in + off);
    const float4 gz = (p.gate_mode != 0u) ? (float4(1.0f) / (float4(1.0f) + exp(-z)))
                                          : (z / (float4(1.0f) + exp(-z)));
    *reinterpret_cast<device float4*>(out + off) = (o * inv_rms * nw) * gz;
}

// Fused RMSNorm + SiLU(z) + Signed FWHT-256 -> FP32 `x_rot` (for HINT8 M=1..2)!
// Zero TG SRAM via `simd_shuffle` across 2 adjacent V-heads per 256-col block.
// Grid: (num_blocks, seq_len, 1), TG: (32, 1, 1).
kernel void qwen38_gdn_norm_gate_fwht_f32(
    device const float* raw_out             [[buffer(0)]],
    device const float* z_in                [[buffer(1)]],
    device const float* norm_w              [[buffer(2)]],
    device float* out_rot                   [[buffer(3)]],
    constant Q38GdnNormGateFwhtParams& p    [[buffer(4)]],
    uint lane                               [[thread_index_in_simdgroup]],
    uint2 tg_pos                            [[threadgroup_position_in_grid]])
{
    const uint blk = tg_pos.x;
    const uint qi = tg_pos.y;
    if (blk >= p.num_blocks || qi >= p.seq_len) return;

    const ulong row_base = (ulong)qi * (ulong)p.val_dim;
    const uint blk_base = blk * 256u;
    const ulong off0 = row_base + (ulong)blk_base + (ulong)lane * 4ul;
    const ulong off1 = off0 + 128ul;

    const float4 o0 = *reinterpret_cast<device const float4*>(raw_out + off0);
    const float4 o1 = *reinterpret_cast<device const float4*>(raw_out + off1);
    const float inv_rms0 = rsqrt(simd_sum(dot(o0, o0)) / 128.0f + p.norm_eps);
    const float inv_rms1 = rsqrt(simd_sum(dot(o1, o1)) / 128.0f + p.norm_eps);
    const float4 nw = *reinterpret_cast<device const float4*>(norm_w + (ulong)lane * 4ul);
    const float4 z0 = *reinterpret_cast<device const float4*>(z_in + off0);
    const float4 z1 = *reinterpret_cast<device const float4*>(z_in + off1);
    const float4 gz0 = (p.gate_mode != 0u) ? (float4(1.0f) / (float4(1.0f) + exp2(-z0 * M_LOG2E_F)))
                                           : (z0 / (float4(1.0f) + exp2(-z0 * M_LOG2E_F)));
    const float4 gz1 = (p.gate_mode != 0u) ? (float4(1.0f) / (float4(1.0f) + exp2(-z1 * M_LOG2E_F)))
                                           : (z1 / (float4(1.0f) + exp2(-z1 * M_LOG2E_F)));
    const float4 g0 = (o0 * inv_rms0 * nw) * gz0;
    const float4 g1 = (o1 * inv_rms1 * nw) * gz1;

    const uint src_lo = (lane & 15u) * 2u;
    const uint src_hi = src_lo + 1u;
    const float4 p0_0 = simd_shuffle(g0, src_lo);
    const float4 p0_1 = simd_shuffle(g0, src_hi);
    const float4 p1_0 = simd_shuffle(g1, src_lo);
    const float4 p1_1 = simd_shuffle(g1, src_hi);
    const float4 s0 = (lane < 16u) ? p0_0 : p1_0;
    const float4 s1 = (lane < 16u) ? p0_1 : p1_1;

    const uint c0 = blk_base + lane * 8u;
    float v[8] = {
        s0.x * q38_hadamard_sign_f32(c0 + 0u, p.seed),
        s0.y * q38_hadamard_sign_f32(c0 + 1u, p.seed),
        s0.z * q38_hadamard_sign_f32(c0 + 2u, p.seed),
        s0.w * q38_hadamard_sign_f32(c0 + 3u, p.seed),
        s1.x * q38_hadamard_sign_f32(c0 + 4u, p.seed),
        s1.y * q38_hadamard_sign_f32(c0 + 5u, p.seed),
        s1.z * q38_hadamard_sign_f32(c0 + 6u, p.seed),
        s1.w * q38_hadamard_sign_f32(c0 + 7u, p.seed),
    };
    q38_fwht256_in_register(v, lane);
    *reinterpret_cast<device float4*>(out_rot + row_base + (ulong)c0) = float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<device float4*>(out_rot + row_base + (ulong)c0 + 4ul) = float4(v[4], v[5], v[6], v[7]);
}

// Fused RMSNorm + SiLU(z) + Signed FWHT-256 + Per-Row INT8 Quantize -> `(x_i8, x_scales)` (for W8A8-PC M=3..64)!
// Grid: (seq_len, 1, 1), TG: (num_blocks * 32, 1, 1) where num_blocks = val_dim / 256 <= 32.
kernel void qwen38_gdn_norm_gate_fwht_i8_pc(
    device const float* raw_out             [[buffer(0)]],
    device const float* z_in                [[buffer(1)]],
    device const float* norm_w              [[buffer(2)]],
    device int8_t* out_i8                   [[buffer(3)]],
    device float* out_scales                [[buffer(4)]],
    constant Q38GdnNormGateFwhtParams& p    [[buffer(5)]],
    uint lane                               [[thread_index_in_simdgroup]],
    uint sg_id                              [[simdgroup_index_in_threadgroup]],
    uint qi                                 [[threadgroup_position_in_grid]])
{
    if (qi >= p.seq_len || sg_id >= p.num_blocks) return;

    const ulong row_base = (ulong)qi * (ulong)p.val_dim;
    const uint blk_base = sg_id * 256u;
    const ulong off0 = row_base + (ulong)blk_base + (ulong)lane * 4ul;
    const ulong off1 = off0 + 128ul;

    const float4 o0 = *reinterpret_cast<device const float4*>(raw_out + off0);
    const float4 o1 = *reinterpret_cast<device const float4*>(raw_out + off1);
    const float inv_rms0 = rsqrt(simd_sum(dot(o0, o0)) / 128.0f + p.norm_eps);
    const float inv_rms1 = rsqrt(simd_sum(dot(o1, o1)) / 128.0f + p.norm_eps);
    const float4 nw = *reinterpret_cast<device const float4*>(norm_w + (ulong)lane * 4ul);
    const float4 z0 = *reinterpret_cast<device const float4*>(z_in + off0);
    const float4 z1 = *reinterpret_cast<device const float4*>(z_in + off1);
    const float4 gz0 = (p.gate_mode != 0u) ? (float4(1.0f) / (float4(1.0f) + exp2(-z0 * M_LOG2E_F)))
                                           : (z0 / (float4(1.0f) + exp2(-z0 * M_LOG2E_F)));
    const float4 gz1 = (p.gate_mode != 0u) ? (float4(1.0f) / (float4(1.0f) + exp2(-z1 * M_LOG2E_F)))
                                           : (z1 / (float4(1.0f) + exp2(-z1 * M_LOG2E_F)));
    const float4 g0 = (o0 * inv_rms0 * nw) * gz0;
    const float4 g1 = (o1 * inv_rms1 * nw) * gz1;

    const uint src_lo = (lane & 15u) * 2u;
    const uint src_hi = src_lo + 1u;
    const float4 p0_0 = simd_shuffle(g0, src_lo);
    const float4 p0_1 = simd_shuffle(g0, src_hi);
    const float4 p1_0 = simd_shuffle(g1, src_lo);
    const float4 p1_1 = simd_shuffle(g1, src_hi);
    const float4 s0 = (lane < 16u) ? p0_0 : p1_0;
    const float4 s1 = (lane < 16u) ? p0_1 : p1_1;

    const uint c0 = blk_base + lane * 8u;
    float v[8] = {
        s0.x * q38_hadamard_sign_f32(c0 + 0u, p.seed),
        s0.y * q38_hadamard_sign_f32(c0 + 1u, p.seed),
        s0.z * q38_hadamard_sign_f32(c0 + 2u, p.seed),
        s0.w * q38_hadamard_sign_f32(c0 + 3u, p.seed),
        s1.x * q38_hadamard_sign_f32(c0 + 4u, p.seed),
        s1.y * q38_hadamard_sign_f32(c0 + 5u, p.seed),
        s1.z * q38_hadamard_sign_f32(c0 + 6u, p.seed),
        s1.w * q38_hadamard_sign_f32(c0 + 7u, p.seed),
    };
    q38_fwht256_in_register(v, lane);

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
            out_scales[qi] = (row_amax > 0.0f) ? precise::divide(row_amax, 127.0f) : 0.0f;
            smem[0] = (row_amax > 1e-20f) ? precise::divide(127.0f, row_amax) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sc = smem[0];

    *reinterpret_cast<device char4*>(out_i8 + row_base + (ulong)c0) =
        char4(clamp(rint(vf0 * inv_sc), float4(-127.0f), float4(127.0f)));
    *reinterpret_cast<device char4*>(out_i8 + row_base + (ulong)c0 + 4ul) =
        char4(clamp(rint(vf1 * inv_sc), float4(-127.0f), float4(127.0f)));
}
