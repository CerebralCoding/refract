#include <metal_stdlib>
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
    uint _pad;
};

struct DFlash2TopKParams {
    uint rows;
    uint vocab_size;
    uint top_k;
    uint _pad;
};

struct DFlash2ConcatTapsParams {
    uint count;
    uint num_taps;
    uint hidden_size;
    uint _pad;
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

// ---------------------------------------------------------------------------
// 2. O(1) Sliding-Window KV Ring Append / Backup / Restore
//    - k_ring, v_ring: [ring_cap, n_kv_heads, head_dim] FP32
//    - k_aux,  v_aux:  [count, n_kv_heads, head_dim] FP32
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

// ---------------------------------------------------------------------------
// 3. Non-Causal Cross/Self GQA SDPA Over [Sliding-Window Ctx KV, Draft Noise KV]
//    1 threadgroup (128 threads = 4 SIMD-groups) per (h_q, q_pos)
//    - q:       [q_len, n_heads, head_dim] FP32
//    - k_ring:  [ring_cap, n_kv_heads, head_dim] FP32
//    - v_ring:  [ring_cap, n_kv_heads, head_dim] FP32
//    - k_noise: [q_len, n_kv_heads, head_dim] FP32
//    - v_noise: [q_len, n_kv_heads, head_dim] FP32
//    - out:     [q_len, n_heads, head_dim] FP32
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

    float q_reg[8];
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) {
        const uint d = simd_lane + r * 32u;
        q_reg[r] = (d < p.head_dim) ? q_ptr[d] : 0.0f;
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
        const float score = simd_sum(partial) * p.scale;

        if (score > m_s) {
            const float corr = isfinite(m_s) ? exp(m_s - score) : 0.0f;
            l_s = l_s * corr + 1.0f;
            for (uint r = 0u; r < 8u; ++r) {
                const uint d = simd_lane + r * 32u;
                if (d < p.head_dim) {
                    acc[r] = acc[r] * corr + v_ptr[d];
                }
            }
            m_s = score;
        } else {
            const float wt = exp(score - m_s);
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
        w_sg[s] = (sg_l[s] > 0.0f) ? exp(sg_m[s] - global_m) : 0.0f;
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
