#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline float refract_safe_inv_scale_i8(float amax) {
    return (amax > 0.0f && isfinite(amax)) ? precise::divide(127.0f, max(amax, 1e-20f)) : 0.0f;
}

// ---------------------------------------------------------------------------
// Parameter blocks (explicit 4/8-byte aligned ABI matching src/metal/photon_kernels.zig)
// ---------------------------------------------------------------------------

struct RmsNormParams {
    uint rows;
    uint dim;
    float eps;
    uint _pad;
};

struct RopeParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint pos_offset;
    float rope_theta;
    uint rotary_dim; // 0 or >= head_dim => full head_dim
};

struct RopeScaledParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint pos_offset;
    float rope_theta;
    uint rope_type; // 0 = none, 1 = linear, 2 = llama3, 3 = yarn, 4 = nyquist_stride
    float factor;
    float param_a; // llama3: low_freq_factor, yarn: low
    float param_b; // llama3: high_freq_factor, yarn: high
    float orig_max_pos; // llama3: original_max_position_embeddings
    float attention_factor; // yarn mscale, 1.0 otherwise
    uint rotary_dim; // 0 or >= head_dim => full head_dim
};

struct BatchedRopeStrideParams {
    uint batch_size;
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint pos_offset;
    float rope_theta;
    float rope_stride; // 0.0 = NoPE (no-op), 1.0 = standard RoPE, > 1.0 = Nyquist-clamped stride RoPE
    float dir; // +1.0f forward, -1.0f backward
};

struct AxpyParams {
    uint count;
    float alpha;
};

struct ElementwiseParams {
    uint count;
    uint _pad;
};

struct RowBroadcastParams {
    uint rows;
    uint dim;
};

struct EmbedParams {
    uint seq_len;
    uint vocab_size;
    uint dim;
    uint _pad;
};

struct LinearParams {
    uint m;
    uint n;
    uint k;
    uint has_bias;
};

struct ConverterParams {
    uint num_chunks;
    uint d_in;
    uint prefix_len;
    uint d_out;
};

struct ChunkConcatParams {
    uint num_chunks;
    uint chunk_size;
    uint d_in;
    uint src_row_offset;
};

struct KvCacheAppendParams {
    uint seq_len;
    uint n_kv_heads;
    uint head_dim;
    uint cache_offset;
    uint max_seq;
    uint _pad;
};

struct KvCacheAppendTailParams {
    uint num_blocks;
    uint span_len;
    uint keep_tail;
    uint n_kv_heads;
    uint head_dim;
    uint cache_offset;
    uint max_seq;
    uint _pad;
};

struct CausalSdpaParams {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint q_pos_offset;
    float scale;
    uint _pad;
};

struct CausalSdpaSplitKParams {
    uint kv_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint q_pos_offset;
    uint num_splits;
    float scale;
    uint _pad;
};

struct KvRingAppendParams {
    uint seq_len;
    uint n_kv_heads;
    uint head_dim;
    uint start_tok_pos;
    uint ring_cap;
    uint _pad;
};

struct RopeChunkedPrefixParams {
    uint num_chunks;
    uint prefix_len;
    uint chunk_size;
    uint n_heads;
    uint head_dim;
    float rope_theta;
    uint start_chunk_idx;
    uint rotary_dim; // 0 or >= head_dim => full head_dim
};

struct CausalSdpaChunkedPrefixParams {
    uint num_chunks;
    uint prefix_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
};

struct CausalSdpaSwaParams {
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
    uint halo_len;
    uint _pad1;
};

struct RopeBlocksIndexedParams {
    uint num_blocks;
    uint block_len;
    uint n_heads;
    uint head_dim;
    float rope_theta;
    uint rotary_dim; // 0 or >= head_dim => full head_dim
};

struct CausalSdpaSwaRecallParams {
    uint q_len;
    uint prefix_len;
    uint recall_len;
    uint chunk_size;
    uint swa_window;
    uint start_tok_pos;
    uint ring_cap;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
    uint _pad;
};

struct CausalSdpaSwaRecallPrefillParams {
    uint q_len;
    uint prefix_len;
    uint chunk_size;
    uint meta_stride;
    uint max_k;
    uint swa_window;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
    uint tile_tok_off;
    uint halo_len;
};

struct LightningIndexerParams {
    uint q_len;
    uint k_len;
    uint q_pos_offset;
    uint n_heads;
    uint head_dim;
    float scale;
    uint out_stride;
    uint _pad;
};

struct ArgmaxParams {
    uint count;
    uint num_blocks;
};

struct RopeQkKvParams {
    uint seq_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint rope_pos_offset;
    uint kv_pos_offset;
    uint kv_cap;
    float rope_theta;
    float rope_stride; // 0.0 = NoPE, 1.0 = standard RoPE, > 1.0 = Nyquist-clamped stride RoPE
    uint rotary_dim; // 0 or >= head_dim => full head_dim
};

struct SummarizeKvBlocksParams {
    uint start_tok_pos;
    uint dst_block_offset;
    uint num_blocks;
    uint block_size;
    uint ring_cap; // 0 => contiguous [start_tok_pos + b*B + s], >0 => ring % ring_cap
    uint n_kv_heads;
    uint head_dim;
    uint _pad;
};

struct CausalSdpaSwaRecallBgParams {
    uint q_len;
    uint prefix_len;
    uint recall_len;
    uint bg_count;
    uint chunk_size;
    uint swa_window;
    uint start_tok_pos;
    uint ring_cap;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
};

struct ScoreBlocksQueryParams {
    uint elig_blocks;
    uint block_size;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint mode; // 0 = mean_key dot, 1 = QUEST minmax upper bound, 2 = QUEST hybrid (0.5*(mean+ub)), 3 = exact logsumexp mass oracle
    float scale;
    float extra; // optional temp/weight
};

struct SoftmaxAccumBlocksParams {
    uint elig_blocks;
    uint n_heads;
    uint accumulate; // 0 = overwrite out_scores, 1 = add to out_scores
    uint _pad0;
    float inv_temp;
    float layer_weight;
    float _pad1;
    float _pad2;
};

struct QuantizeKvBlocksI8Params {
    uint start_tok_pos;
    uint num_blocks;
    uint block_size;
    uint ring_cap; // 0 => contiguous [start_tok_pos + b*B + s], >0 => ring % ring_cap
    uint n_kv_heads;
    uint head_dim;
    uint dst_slot_cap; // 0 => unchecked upper bound; >0 => skip dst_slot >= dst_slot_cap
    uint _pad1;
};

struct DequantizeKvBlocksI8Params {
    uint num_blocks;
    uint block_size;
    uint n_kv_heads;
    uint head_dim;
};

struct CausalSdpaDensePrefixParams {
    uint q_len;
    uint prefix_len;
    uint chunk_size;
    uint start_tok_pos;
    uint start_chunk_idx;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
    uint _pad0;
};

struct CausalSdpaGroupFrontierParams {
    uint q_len;
    uint prefix_len;
    uint recall_len;
    uint bg_count;
    uint chunk_size;
    uint start_chunk_idx;
    uint start_tok_pos;
    uint hist_boundary;
    uint ring_cap;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct BuildKvExtremaI8Params {
    uint start_tok_pos;
    uint dst_block_offset;
    uint num_blocks;
    uint block_size;
    uint subblock_count; // 1 (B_sub=B) or 2 (B_sub=B/2)
    uint ring_cap;       // 0 => contiguous [start_tok_pos + t], >0 => ring % ring_cap
    uint n_kv_heads;
    uint head_dim;
};

struct P6Stage1ScoreExtremaParams {
    uint elig_blocks;
    uint block_size;
    uint subblock_count; // 1 or 2
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
    uint _pad0;
};

struct P6Stage1ShortlistParams {
    uint elig_blocks;
    uint n_heads;
    uint shortlist_cap;
    uint pin_sink_blocks;
    uint has_block_mask;     // 0 => ignore block_mask, 1 => skip block_mask[m] == 0
    uint use_sticky;         // 0 => ignore sticky_scores, 1 => rank = max(prio, sticky_gamma * u_{t-1})
    float sticky_gamma;      // in [0, 1]
    uint use_xlayer;         // 1 => also boost with xlayer_sticky_scores
    uint xlayer_pre_decayed; // 0 => layer 0 (scale by sticky_gamma * xlayer_alpha), 1 => layer > 0 (scale by xlayer_alpha)
    float xlayer_alpha;      // in [0, 1]
    uint shortlist_resident_backfill; // 1 => retain original evicted entries + backfill up to eff_cap residents
    uint max_out_cap;                 // max entries written into out_shortlist_* (0 => eff_cap; <= 256)
};

struct P6Stage2ScoreCkvI8Params {
    uint elig_blocks;
    uint max_shortlist_stride;
    uint block_size;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
    float evicted_slack_bias;
};

struct P6SubmodularTopKParams {
    uint elig_blocks;
    uint max_shortlist_stride;
    uint n_heads;
    uint k_min;
    uint k_max;
    uint pin_sink_blocks;
    uint use_head_weights; // 0 => uniform 1.0, 1 => head_weights[h]
    uint require_resident; // 1 => exclude slot == 0xFFFFFFFFu from exact selection
    uint write_bitset;     // 1 => zero and populate out_selected_bitset
    uint use_sticky;       // 1 => add sticky_beta * u_{t-1}[b] + post-loop decay/max update
    float inv_temp;
    float submodular_tau;
    float adaptive_thresh; // <= 0 disables early stop (instantaneous coverage ONLY)
    float sticky_gamma;    // in [0, 1]
    float sticky_beta;     // >= 0
    uint emit_hier_bg;     // 1 => emit disjoint L3->L2->L1->L0 bg frontier into out_bg_* and router_meta[4]
    uint bg_tree_l1_base;  // 0 => L1 unavailable
    uint bg_tree_l2_base;  // 0 => L2 unavailable
    uint bg_tree_l3_base;  // 0 => L3 unavailable
    float bg_l0_log_w;     // log(B) + bg_log_w_bias
    uint bg_out_cap;       // capacity of out_bg_node_ids / out_bg_log_w
    uint use_xlayer;       // 1 => combine u_eff = max(u_layer, xlayer_alpha * u_xlayer) & update u_xlayer post-loop
    uint decay_xlayer;     // 1 => decay u_xlayer by sticky_gamma once (layer_ord == 0); 0 => monotonic max only
    float xlayer_alpha;    // in [0, 1]
    uint router_meta_words; // length of out_router_meta in u32 words (>= 16 enables P7 telemetry; >= 32 enables per-layer ck)
    uint record_layer_ord;  // < 16 => write ck into out_router_meta[16 + record_layer_ord]; 0xFFFFFFFFu => disabled
    uint norm_resident_only;   // 1 => mask invalid/evicted slots before Stage-2 softmax max & sum
    uint sticky_resident_only; // 1 => restrict post-selection sticky/xlayer boost to valid/resident entries
};

struct CausalSdpaSwaCkvI8BgIndirectParams {
    uint prefix_len;
    uint elig_blocks;
    uint bg_count;
    uint bg_use_l0_bitset; // 1 => L0 [0..elig_blocks) skipping selected_bitset, 0 => indexed bg_node_ids/bg_log_w
    uint block_size;
    uint swa_window;
    uint start_tok_pos;
    uint ring_cap;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint bg_count_from_meta; // 1 => read bg_count from router_meta[4] when bg_use_l0_bitset == 0
    float scale;
    float bg_l0_log_w;
    uint p8_probe;
    uint _pad2;
};

struct CausalSdpaGroupFrontierCkvI8IndirectParams {
    uint q_len;
    uint prefix_len;
    uint elig_blocks;
    uint bg_count;
    uint bg_use_l0_bitset;   // 1 => L0 [0..elig_blocks) skipping selected_bitset, 0 => indexed bg_node_ids/bg_log_w
    uint bg_count_from_meta; // 1 => read bg_count from router_meta[4] when bg_use_l0_bitset == 0
    uint block_size;
    uint chunk_size;
    uint start_chunk_idx;
    uint start_tok_pos;
    uint hist_boundary;      // h = B * floor(max(0, sub_anchor - W) / B)
    uint ring_cap;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
    float bg_l0_log_w;
    uint _pad0;
    uint p8_probe;
    uint _pad2;
};

struct P6ExpandBgFrontierParams {
    uint elig_blocks;
    uint l1_base;
    uint l2_base;
    uint l3_base;
    uint bg_out_cap;
    uint expand_budget;
    uint _pad0;
    uint _pad1;
};

inline float nyquist_stride_inv_freq(float base_inv_freq, float rope_stride) {
    if (rope_stride <= 1.0f) {
        return base_inv_freq;
    }
    const float scaled_w = base_inv_freq * rope_stride;
    const float pi = 3.14159265358979323846f;
    const float nyq_lo = 0.75f * pi;
    if (scaled_w <= nyq_lo) {
        return scaled_w;
    } else if (scaled_w >= pi) {
        return base_inv_freq;
    } else {
        const float t = (pi - scaled_w) / (0.25f * pi);
        return base_inv_freq * (1.0f + t * (rope_stride - 1.0f));
    }
}

// ---------------------------------------------------------------------------
// 1. RMSNorm: row-wise FP32 RMSNorm with SIMD-group + threadgroup reduction
// ---------------------------------------------------------------------------

kernel void rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RmsNormParams& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    if (tg_id >= params.rows) {
        return;
    }

    threadgroup float sg_partials[32];

    const size_t row_off = (size_t)tg_id * (size_t)params.dim;
    device const float* x_row = x + row_off;
    device float* out_row = out + row_off;

    float local_sq = 0.0f;
    for (uint d = tid; d < params.dim; d += tg_size) {
        float v = x_row[d];
        local_sq += v * v;
    }

    float sg_sum = simd_sum(local_sq);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        float total_sq = simd_sum(lane_val);
        if (simd_lane == 0u) {
            float mean_sq = total_sq / float(params.dim);
            sg_partials[0] = 1.0f / sqrt(mean_sq + params.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_partials[0];
    for (uint d = tid; d < params.dim; d += tg_size) {
        out_row[d] = x_row[d] * inv_rms * weight[d];
    }
}

// ---------------------------------------------------------------------------
// 2. Canonical half-split LLaMA RoPE (in-place on [seq_len, n_heads, head_dim])
// ---------------------------------------------------------------------------

kernel void rope_f32(
    device float* data [[buffer(0)]],
    constant RopeParams& params [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint eff_rot = (params.rotary_dim == 0u || params.rotary_dim >= params.head_dim) ? params.head_dim : params.rotary_dim;
    const uint half_rot = eff_rot >> 1;
    const uint pair_idx = gid.x;
    const uint head_idx = gid.y;
    const uint seq_idx = gid.z;

    if (pair_idx >= half_rot || head_idx >= params.n_heads || seq_idx >= params.seq_len) {
        return;
    }

    const float pos = float(params.pos_offset + seq_idx);
    const float exponent = float(2u * pair_idx) / float(eff_rot);
    const float inv_freq = 1.0f / pow(params.rope_theta, exponent);
    const float angle = pos * inv_freq;
    const float cos_a = cos(angle);
    const float sin_a = sin(angle);

    const size_t base = ((size_t)seq_idx * (size_t)params.n_heads + (size_t)head_idx) * (size_t)params.head_dim;
    const float x0 = data[base + pair_idx];
    const float x1 = data[base + pair_idx + half_rot];

    data[base + pair_idx] = x0 * cos_a - x1 * sin_a;
    data[base + pair_idx + half_rot] = x0 * sin_a + x1 * cos_a;
}

kernel void rope_scaled_f32(
    device float* data [[buffer(0)]],
    constant RopeScaledParams& params [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint eff_rot = (params.rotary_dim == 0u || params.rotary_dim >= params.head_dim) ? params.head_dim : params.rotary_dim;
    const uint half_rot = eff_rot >> 1;
    const uint pair_idx = gid.x;
    const uint head_idx = gid.y;
    const uint seq_idx = gid.z;

    if (pair_idx >= half_rot || head_idx >= params.n_heads || seq_idx >= params.seq_len) {
        return;
    }

    const float pos = float(params.pos_offset + seq_idx);
    const float exponent = float(2u * pair_idx) / float(eff_rot);
    const float base_inv_freq = 1.0f / pow(params.rope_theta, exponent);
    float inv_freq = base_inv_freq;

    if (params.rope_type == 1u) {
        inv_freq = base_inv_freq / params.factor;
    } else if (params.rope_type == 2u) {
        // Llama-3 smooth-step frequency scaling
        const float old_ctx = params.orig_max_pos;
        const float low_freq_wavelen = old_ctx / params.param_a;
        const float high_freq_wavelen = old_ctx / params.param_b;
        const float wavelen = (2.0f * 3.14159265358979323846f) / base_inv_freq;
        if (wavelen > low_freq_wavelen) {
            inv_freq = base_inv_freq / params.factor;
        } else if (wavelen >= high_freq_wavelen) {
            const float smooth = (old_ctx / wavelen - params.param_a) / (params.param_b - params.param_a);
            inv_freq = (1.0f - smooth) * (base_inv_freq / params.factor) + smooth * base_inv_freq;
        }
    } else if (params.rope_type == 3u) {
        // YaRN NTK-by-parts ramp interpolation
        const float ramp = clamp((float(pair_idx) - params.param_a) / (params.param_b - params.param_a), 0.0f, 1.0f);
        inv_freq = (base_inv_freq / params.factor) * ramp + base_inv_freq * (1.0f - ramp);
    } else if (params.rope_type == 4u) {
        inv_freq = nyquist_stride_inv_freq(base_inv_freq, params.factor);
    }

    const float angle = pos * inv_freq;
    const float attn_f = params.attention_factor;
    const float cos_a = cos(angle) * attn_f;
    const float sin_a = sin(angle) * attn_f;

    const size_t base = ((size_t)seq_idx * (size_t)params.n_heads + (size_t)head_idx) * (size_t)params.head_dim;
    const float x0 = data[base + pair_idx];
    const float x1 = data[base + pair_idx + half_rot];

    data[base + pair_idx] = x0 * cos_a - x1 * sin_a;
    data[base + pair_idx + half_rot] = x0 * sin_a + x1 * cos_a;
}

// ---------------------------------------------------------------------------
// 3. SwiGLU gating: out[i] = silu(gate[i]) * up[i]
// ---------------------------------------------------------------------------

kernel void silu_mul_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant ElementwiseParams& params [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < params.count) {
        float g = gate[gid];
        float silu_g = g / (1.0f + exp(-g));
        out[gid] = silu_g * up[gid];
    }
}

// ---------------------------------------------------------------------------
// 4. Residual add: out[i] = a[i] + b[i]
// ---------------------------------------------------------------------------

kernel void residual_add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant ElementwiseParams& params [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < params.count) {
        out[gid] = a[gid] + b[gid];
    }
}

// ---------------------------------------------------------------------------
// 5. Row-broadcast add: out[r, d] = x[r, d] + row_vec[d] (for pos_linear chunker)
// ---------------------------------------------------------------------------

kernel void add_row_broadcast_f32(
    device const float* x [[buffer(0)]],
    device const float* row_vec [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RowBroadcastParams& params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint r = gid.y;
    if (d >= params.dim || r >= params.rows) {
        return;
    }
    const size_t idx = (size_t)r * (size_t)params.dim + (size_t)d;
    out[idx] = x[idx] + row_vec[d];
}

// ---------------------------------------------------------------------------
// 6. Token embedding lookup (arbitrary D, including odd-head-ratio D_0_enc)
// ---------------------------------------------------------------------------

kernel void embed_lookup_f32(
    device const uint* tokens [[buffer(0)]],
    device const float* table [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedParams& params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint s = gid.y;
    if (d >= params.dim || s >= params.seq_len) {
        return;
    }
    const uint tok = tokens[s];
    const size_t dst = (size_t)s * (size_t)params.dim + (size_t)d;
    if (tok < params.vocab_size) {
        out[dst] = table[(size_t)tok * (size_t)params.dim + (size_t)d];
    } else {
        out[dst] = NAN;
    }
}

/// 0-ULP lossless BF16 (`ushort` upper 16 bits of zero-padded FP32) embedding lookup:
/// reconstructs IEEE-754 FP32 via 1-cycle `uint(v) << 16`.
kernel void embed_lookup_bf16(
    device const uint* tokens [[buffer(0)]],
    device const ushort* table [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedParams& params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint s = gid.y;
    if (d >= params.dim || s >= params.seq_len) {
        return;
    }
    const uint tok = tokens[s];
    const size_t dst = (size_t)s * (size_t)params.dim + (size_t)d;
    if (tok < params.vocab_size) {
        const uint bits = ((uint)table[(size_t)tok * (size_t)params.dim + (size_t)d]) << 16u;
        out[dst] = as_type<float>(bits);
    } else {
        out[dst] = NAN;
    }
}

/// Batched 0-ULP lossless BF16 embedding lookup (`seq_len >= 1`, arbitrary `dim`).
kernel void embed_lookup_batched_bf16(
    device const uint* tokens [[buffer(0)]],
    device const ushort* table [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedParams& params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint s = gid.y;
    if (d >= params.dim || s >= params.seq_len) {
        return;
    }
    const uint tok = tokens[s];
    const size_t dst = (size_t)s * (size_t)params.dim + (size_t)d;
    if (tok < params.vocab_size) {
        const uint bits = ((uint)table[(size_t)tok * (size_t)params.dim + (size_t)d]) << 16u;
        out[dst] = as_type<float>(bits);
    } else {
        out[dst] = NAN;
    }
}

/// Zero-fills `params.count` contiguous FP32 elements in place without a host/shared source buffer.
kernel void zero_f32(
    device float* dst [[buffer(0)]],
    constant ElementwiseParams& params [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < params.count) {
        dst[gid] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// 7. Matvec (decode / small M): Y[M, N] = X[M, K] @ W[N, K]^T + optional bias[N]
//    4 SIMD-groups (128 threads) per threadgroup; 1 SIMD-group per output (m, n).
// ---------------------------------------------------------------------------

kernel void matvec_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LinearParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n = tg_id.x * simd_groups + simd_id;
    const uint m = tg_id.y;
    if (n >= params.n || m >= params.m) {
        return;
    }

    device const float* x_row = x + (size_t)m * (size_t)params.k;
    device const float* w_row = w + (size_t)n * (size_t)params.k;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    uint k = simd_lane;
    const uint k_unroll = (params.k >= 128u) ? (params.k - 96u) : 0u;
    for (; k < k_unroll; k += 128u) {
        acc0 += x_row[k] * w_row[k];
        acc1 += x_row[k + 32u] * w_row[k + 32u];
        acc2 += x_row[k + 64u] * w_row[k + 64u];
        acc3 += x_row[k + 96u] * w_row[k + 96u];
    }
    float acc = (acc0 + acc1) + (acc2 + acc3);
    for (; k < params.k; k += 32u) {
        acc += x_row[k] * w_row[k];
    }

    float total = simd_sum(acc);
    if (simd_lane == 0u) {
        if (params.has_bias != 0u) {
            total += bias[n];
        }
        out[(size_t)m * (size_t)params.n + (size_t)n] = total;
    }
}

// ---------------------------------------------------------------------------
// 7b. Bandwidth-optimal small-M FP32 matvec (2 <= M <= 4, MTP speculation, ADR-0005)
//     Reads each W[n, k] element ONCE across all M rows in the exact same 4-way
//     unrolled K-order as `matvec_f32` -> 0.0 ULP bit-identical to M=1 matvec.
// ---------------------------------------------------------------------------

kernel void matvec_small_m_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LinearParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint n = tg_id.x * simd_groups + simd_id;
    if (n >= params.n || params.m == 0u) {
        return;
    }

    const uint m_cnt = params.m;
    const size_t k_stride = (size_t)params.k;
    device const float* x0 = x;
    device const float* x1 = (m_cnt > 1u) ? (x + k_stride) : x0;
    device const float* x2 = (m_cnt > 2u) ? (x + 2u * k_stride) : x0;
    device const float* x3 = (m_cnt > 3u) ? (x + 3u * k_stride) : x0;
    device const float* w_row = w + (size_t)n * k_stride;

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a2_0 = 0.0f, a2_1 = 0.0f, a2_2 = 0.0f, a2_3 = 0.0f;
    float a3_0 = 0.0f, a3_1 = 0.0f, a3_2 = 0.0f, a3_3 = 0.0f;

    uint k = simd_lane;
    const uint k_unroll = (params.k >= 128u) ? (params.k - 96u) : 0u;
    for (; k < k_unroll; k += 128u) {
        const float w0 = w_row[k];
        const float w1 = w_row[k + 32u];
        const float w2 = w_row[k + 64u];
        const float w3 = w_row[k + 96u];

        a0_0 += x0[k] * w0; a0_1 += x0[k + 32u] * w1; a0_2 += x0[k + 64u] * w2; a0_3 += x0[k + 96u] * w3;
        if (m_cnt > 1u) {
            a1_0 += x1[k] * w0; a1_1 += x1[k + 32u] * w1; a1_2 += x1[k + 64u] * w2; a1_3 += x1[k + 96u] * w3;
        }
        if (m_cnt > 2u) {
            a2_0 += x2[k] * w0; a2_1 += x2[k + 32u] * w1; a2_2 += x2[k + 64u] * w2; a2_3 += x2[k + 96u] * w3;
        }
        if (m_cnt > 3u) {
            a3_0 += x3[k] * w0; a3_1 += x3[k + 32u] * w1; a3_2 += x3[k + 64u] * w2; a3_3 += x3[k + 96u] * w3;
        }
    }

    float acc0 = (a0_0 + a0_1) + (a0_2 + a0_3);
    float acc1 = (a1_0 + a1_1) + (a1_2 + a1_3);
    float acc2 = (a2_0 + a2_1) + (a2_2 + a2_3);
    float acc3 = (a3_0 + a3_1) + (a3_2 + a3_3);

    for (; k < params.k; k += 32u) {
        const float wv = w_row[k];
        acc0 += x0[k] * wv;
        if (m_cnt > 1u) acc1 += x1[k] * wv;
        if (m_cnt > 2u) acc2 += x2[k] * wv;
        if (m_cnt > 3u) acc3 += x3[k] * wv;
    }

    const float b_val = (params.has_bias != 0u) ? bias[n] : 0.0f;
    const size_t n_stride = (size_t)params.n;

    float t0 = simd_sum(acc0);
    if (simd_lane == 0u) out[(size_t)n] = t0 + b_val;
    if (m_cnt > 1u) {
        float t1 = simd_sum(acc1);
        if (simd_lane == 0u) out[n_stride + (size_t)n] = t1 + b_val;
    }
    if (m_cnt > 2u) {
        float t2 = simd_sum(acc2);
        if (simd_lane == 0u) out[2u * n_stride + (size_t)n] = t2 + b_val;
    }
    if (m_cnt > 3u) {
        float t3 = simd_sum(acc3);
        if (simd_lane == 0u) out[3u * n_stride + (size_t)n] = t3 + b_val;
    }
}

// ---------------------------------------------------------------------------
// 8. Tiled SIMD-group GEMM: Y[M, N] = X[M, K] @ W[N, K]^T + optional bias[N]
//    Block tile: 32x32 output, K-tile 16, 4 SIMD-groups (128 threads),
//    each SIMD-group computes a 16x16 sub-tile via 2x2 simdgroup_float8x8.
//    Handles arbitrary non-divisible M, N, K with zero out-of-bounds access.
// ---------------------------------------------------------------------------

kernel void matmul_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant LinearParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tile_a[32 * 16];
    threadgroup float tile_b[16 * 32];
    threadgroup float tile_c[32 * 32];

    const uint block_n = tg_id.x * 32u;
    const uint block_m = tg_id.y * 32u;
    if (block_n >= params.n || block_m >= params.m) {
        return;
    }

    const uint sg_m = simd_id >> 1; // 0 or 1
    const uint sg_n = simd_id & 1u; // 0 or 1

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint load_col = tid & 15u;      // 0..15 along K
    const uint load_row_base = tid >> 4;  // 0..7

    for (uint k_base = 0u; k_base < params.k; k_base += 16u) {
        const uint gk = k_base + load_col;
        const bool k_in_bounds = (gk < params.k);

        // Coalesced load of X tile [32, 16]
        for (uint i = 0u; i < 4u; ++i) {
            const uint r = load_row_base + i * 8u;
            const uint gm = block_m + r;
            tile_a[r * 16u + load_col] =
                (gm < params.m && k_in_bounds) ? x[(size_t)gm * (size_t)params.k + (size_t)gk] : 0.0f;
        }

        // Coalesced load of W tile [32, 16] stored transposed as [16, 32]
        for (uint i = 0u; i < 4u; ++i) {
            const uint c = load_row_base + i * 8u;
            const uint gn = block_n + c;
            tile_b[load_col * 32u + c] =
                (gn < params.n && k_in_bounds) ? w[(size_t)gn * (size_t)params.k + (size_t)gk] : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, tile_a + (sg_m * 16u + 0u) * 16u + kk, 16);
            simdgroup_load(a1, tile_a + (sg_m * 16u + 8u) * 16u + kk, 16);
            simdgroup_load(b0, tile_b + kk * 32u + (sg_n * 16u + 0u), 32);
            simdgroup_load(b1, tile_b + kk * 32u + (sg_n * 16u + 8u), 32);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store 32x32 accumulators into threadgroup tile for bounds-safe epilogue writeback
    simdgroup_store(acc00, tile_c + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 0u), 32);
    simdgroup_store(acc01, tile_c + (sg_m * 16u + 0u) * 32u + (sg_n * 16u + 8u), 32);
    simdgroup_store(acc10, tile_c + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 0u), 32);
    simdgroup_store(acc11, tile_c + (sg_m * 16u + 8u) * 32u + (sg_n * 16u + 8u), 32);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_col = tid & 31u;
    const uint out_row_base = tid >> 5; // 0..3
    const uint gn = block_n + out_col;
    if (gn < params.n) {
        const float b_val = (params.has_bias != 0u) ? bias[gn] : 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint r = out_row_base + i * 4u;
            const uint gm = block_m + r;
            if (gm < params.m) {
                out[(size_t)gm * (size_t)params.n + (size_t)gn] = tile_c[r * 32u + out_col] + b_val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Context Chunker level-1 concat: packs [num_chunks, chunk_size, d_in]
//    starting at `src_row_offset` into [num_chunks, chunk_size * d_in].
// ---------------------------------------------------------------------------

kernel void chunk_concat_f32(
    device const float* input [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant ChunkConcatParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const size_t total = (size_t)params.num_chunks * (size_t)params.chunk_size * (size_t)params.d_in;
    if ((size_t)gid < total) {
        const size_t src_base = (size_t)params.src_row_offset * (size_t)params.d_in;
        out[gid] = input[src_base + (size_t)gid];
    }
}

// ---------------------------------------------------------------------------
// 10. Context Converter affine expansion: [num_chunks, d_in] -> [num_chunks, R_l, d_out]
//     with bias (prefix index r is the outer axis within each chunk).
// ---------------------------------------------------------------------------

kernel void converter_proj_f32(
    device const float* latents [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant ConverterParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const size_t expanded = (size_t)params.prefix_len * (size_t)params.d_out;
    const size_t o = (size_t)tg_id.x * (size_t)simd_groups + (size_t)simd_id;
    const uint g = tg_id.y;
    if (o >= expanded || g >= params.num_chunks) {
        return;
    }

    device const float* x_row = latents + (size_t)g * (size_t)params.d_in;
    device const float* w_row = weight + o * (size_t)params.d_in;

    float acc = 0.0f;
    for (uint k = simd_lane; k < params.d_in; k += 32u) {
        acc += x_row[k] * w_row[k];
    }
    float total = simd_sum(acc);
    if (simd_lane == 0u) {
        out[(size_t)g * expanded + o] = total + bias[o];
    }
}

// ---------------------------------------------------------------------------
// 11. GPU-side KV cache scatter/append: writes K and V rows [seq_len, n_kv_heads, head_dim]
//     into cache[cache_offset .. cache_offset + seq_len) without CPU round-trips.
// ---------------------------------------------------------------------------

kernel void kv_cache_append_f32(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device float* k_cache [[buffer(2)]],
    device float* v_cache [[buffer(3)]],
    constant KvCacheAppendParams& params [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const size_t kv_row_dim = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t col = (size_t)gid.x;
    const uint s = gid.y;
    if (col >= kv_row_dim || s >= params.seq_len) {
        return;
    }
    const uint dst_pos = params.cache_offset + s;
    if (dst_pos >= params.max_seq) {
        return;
    }
    const size_t src_idx = (size_t)s * kv_row_dim + col;
    const size_t dst_idx = (size_t)dst_pos * kv_row_dim + col;
    k_cache[dst_idx] = k_in[src_idx];
    v_cache[dst_idx] = v_in[src_idx];
}

// Writes ONLY the trailing `keep_tail` rows of each `span_len`-row recall block into
// `k_cache`/`v_cache[cache_offset .. cache_offset + num_blocks * keep_tail)` (zero-parameter causal halo).
kernel void kv_cache_append_strided_tail_f32(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device float* k_cache [[buffer(2)]],
    device float* v_cache [[buffer(3)]],
    constant KvCacheAppendTailParams& params [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const size_t kv_row_dim = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t col = (size_t)gid.x;
    const uint out_s = gid.y;
    const uint total_out = params.num_blocks * params.keep_tail;
    if (col >= kv_row_dim || out_s >= total_out) {
        return;
    }
    const uint dst_pos = params.cache_offset + out_s;
    if (dst_pos >= params.max_seq) {
        return;
    }
    const uint bi = out_s / params.keep_tail;
    const uint ti = out_s % params.keep_tail;
    const uint src_s = bi * params.span_len + (params.span_len - params.keep_tail) + ti;
    const size_t src_idx = (size_t)src_s * kv_row_dim + col;
    const size_t dst_idx = (size_t)dst_pos * kv_row_dim + col;
    k_cache[dst_idx] = k_in[src_idx];
    v_cache[dst_idx] = v_in[src_idx];
}

// Writes trailing `keep_tail` rows of each `span_len`-row recall block into
// arbitrary target block slots `dst_slots[bi] * keep_tail + ti` (incremental recall cache).
kernel void kv_cache_append_strided_tail_indexed_f32(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device float* k_cache [[buffer(2)]],
    device float* v_cache [[buffer(3)]],
    device const uint* dst_slots [[buffer(4)]],
    constant KvCacheAppendTailParams& params [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const size_t kv_row_dim = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t col = (size_t)gid.x;
    const uint out_s = gid.y;
    const uint total_out = params.num_blocks * params.keep_tail;
    if (col >= kv_row_dim || out_s >= total_out) {
        return;
    }
    const uint bi = out_s / params.keep_tail;
    const uint ti = out_s % params.keep_tail;
    const uint dst_pos = dst_slots[bi] * params.keep_tail + ti;
    if (dst_pos >= params.max_seq) {
        return;
    }
    const uint src_s = bi * params.span_len + (params.span_len - params.keep_tail) + ti;
    const size_t src_idx = (size_t)src_s * kv_row_dim + col;
    const size_t dst_idx = (size_t)dst_pos * kv_row_dim + col;
    k_cache[dst_idx] = k_in[src_idx];
    v_cache[dst_idx] = v_in[src_idx];
}

// ---------------------------------------------------------------------------
// 12. Causal Multi-Head / GQA Scaled Dot-Product Attention (FP32)
//     Supports prefill (q_len > 1), incremental prefill (q_pos_offset > 0),
//     and cached single-token decode (q_len = 1, attending 0..kv_len-1).
//     Strict causal bound: k_pos <= q_pos_offset + q_idx (future keys never read).
//     4 SIMD-groups (128 threads) per (q_idx, head) with online softmax combine.
// ---------------------------------------------------------------------------

kernel void causal_sdpa_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant CausalSdpaParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (head >= params.n_heads || q_idx >= params.q_len) {
        return;
    }

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;
    const uint q_abs = params.q_pos_offset + q_idx;
    const uint valid_kv = min(params.kv_len, q_abs + 1u);

    const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;

    if (valid_kv == 0u) {
        for (uint d = tid; d < params.head_dim; d += tg_size.x) {
            out[q_base + d] = 0.0f;
        }
        return;
    }

    threadgroup float tg_max[4];
    threadgroup float tg_sum[4];
    threadgroup float tg_factor[4];
    threadgroup float tg_acc[4][32];

    if (params.head_dim <= 256u) {
        const uint num_chunks = (params.head_dim + 31u) >> 5;
        float q_reg[8];
        float acc[8];

        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            q_reg[c] = (d < params.head_dim) ? q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }

        float sg_max = -FLT_MAX;
        float sg_sum = 0.0f;
        bool sg_active = false;

        for (uint k_pos = simd_id; k_pos < valid_kv; k_pos += 4u) {
            const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;

            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    partial += q_reg[c] * k_cache[kv_base + d];
                }
            }
            const float score = simd_sum(partial) * params.scale;

            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = v_cache[kv_base + d];
                    }
                }
                sg_active = true;
            } else {
                const float new_max = max(sg_max, score);
                const float rescale = exp(sg_max - new_max);
                const float weight = exp(score - new_max);
                sg_sum = sg_sum * rescale + weight;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = acc[c] * rescale + weight * v_cache[kv_base + d];
                    }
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
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    g_max = any ? max(g_max, tg_max[s]) : tg_max[s];
                    any = true;
                }
            }
            float g_sum = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    float f = exp(tg_max[s] - g_max);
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
                if (d < params.head_dim) {
                    float total = (tg_acc[0][simd_lane] + tg_acc[1][simd_lane]) +
                                  (tg_acc[2][simd_lane] + tg_acc[3][simd_lane]);
                    out[q_base + d] = total * inv_g_sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        // General fallback for arbitrarily large head_dim > 256 (two-pass stable softmax)
        float sg_max = -FLT_MAX;
        bool sg_active = false;
        for (uint k_pos = simd_id; k_pos < valid_kv; k_pos += 4u) {
            const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q[q_base + d] * k_cache[kv_base + d];
            }
            const float score = simd_sum(partial) * params.scale;
            sg_max = sg_active ? max(sg_max, score) : score;
            sg_active = true;
        }
        if (simd_lane == 0u) {
            tg_max[simd_id] = sg_max;
            tg_sum[simd_id] = sg_active ? 1.0f : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float g_max = -FLT_MAX;
            bool any = false;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    g_max = any ? max(g_max, tg_max[s]) : tg_max[s];
                    any = true;
                }
            }
            tg_max[0] = g_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_max = tg_max[0];

        float sg_sum = 0.0f;
        for (uint k_pos = simd_id; k_pos < valid_kv; k_pos += 4u) {
            const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q[q_base + d] * k_cache[kv_base + d];
            }
            const float score = simd_sum(partial) * params.scale;
            sg_sum += exp(score - g_max);
        }
        if (simd_lane == 0u) {
            tg_sum[simd_id] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float g_sum = (tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3]);
            tg_sum[0] = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_g_sum = tg_sum[0];

        for (uint d_base = 0u; d_base < params.head_dim; d_base += 32u) {
            const uint d = d_base + simd_lane;
            float val_acc = 0.0f;
            for (uint k_pos = simd_id; k_pos < valid_kv; k_pos += 4u) {
                const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
                float partial = 0.0f;
                for (uint dd = simd_lane; dd < params.head_dim; dd += 32u) {
                    partial += q[q_base + dd] * k_cache[kv_base + dd];
                }
                const float prob = exp(simd_sum(partial) * params.scale - g_max) * inv_g_sum;
                if (d < params.head_dim) {
                    val_acc += prob * v_cache[kv_base + d];
                }
            }
            tg_acc[simd_id][simd_lane] = val_acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u && d < params.head_dim) {
                out[q_base + d] = (tg_acc[0][simd_lane] + tg_acc[1][simd_lane]) +
                                  (tg_acc[2][simd_lane] + tg_acc[3][simd_lane]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---------------------------------------------------------------------------
// 13. Split-Region SWA KV Ring Append (ADR-0002)
//     Writes K/V rows `0..seq_len-1` into ring slots `(start_tok_pos + s) % ring_cap`.
// ---------------------------------------------------------------------------

kernel void kv_ring_append_f32(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device float* k_ring [[buffer(2)]],
    device float* v_ring [[buffer(3)]],
    constant KvRingAppendParams& params [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint kv_row_dim = params.n_kv_heads * params.head_dim;
    const uint elem = gid.x;
    const uint s = gid.y;
    if (elem >= kv_row_dim || s >= params.seq_len || params.ring_cap == 0u) {
        return;
    }

    const uint slot = (params.start_tok_pos + s) % params.ring_cap;
    const size_t src = (size_t)s * (size_t)kv_row_dim + (size_t)elem;
    const size_t dst = (size_t)slot * (size_t)kv_row_dim + (size_t)elem;
    k_ring[dst] = k_in[src];
    v_ring[dst] = v_in[src];
}

// Unpacks `seq_len` prior post-RoPE K/V rows starting at absolute position `start_tok_pos`
// from `k_ring`/`v_ring` (`ring_cap`) into contiguous `k_out[0..seq_len-1]`/`v_out[0..seq_len-1]`
// for tiled SWA prefill halo propagation across arbitrarily long contexts (16K..256K).
kernel void kv_ring_unpack_halo_f32(
    device const float* k_ring [[buffer(0)]],
    device const float* v_ring [[buffer(1)]],
    device float* k_out [[buffer(2)]],
    device float* v_out [[buffer(3)]],
    constant KvRingAppendParams& params [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint kv_row_dim = params.n_kv_heads * params.head_dim;
    const uint elem = gid.x;
    const uint s = gid.y;
    if (elem >= kv_row_dim || s >= params.seq_len || params.ring_cap == 0u) {
        return;
    }

    const uint slot = (params.start_tok_pos + s) % params.ring_cap;
    const size_t src = (size_t)slot * (size_t)kv_row_dim + (size_t)elem;
    const size_t dst = (size_t)s * (size_t)kv_row_dim + (size_t)elem;
    k_out[dst] = k_ring[src];
    v_out[dst] = v_ring[src];
}

// ---------------------------------------------------------------------------
// 14. Chunked Ephemeral Prefix RoPE (ADR-0002)
//     Applies in-place RoPE at global position `k * chunk_size + r` for chunk `k`,
//     prefix slot `r` over `[num_chunks * prefix_len, n_heads, head_dim]`.
// ---------------------------------------------------------------------------

kernel void rope_chunked_prefix_f32(
    device float* data [[buffer(0)]],
    constant RopeChunkedPrefixParams& params [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint eff_rot = (params.rotary_dim == 0u || params.rotary_dim >= params.head_dim) ? params.head_dim : params.rotary_dim;
    const uint half_rot = eff_rot >> 1;
    const uint pair_idx = gid.x;
    const uint head_idx = gid.y;
    const uint row_idx = gid.z;
    const uint total_rows = params.num_chunks * params.prefix_len;

    if (pair_idx >= half_rot || head_idx >= params.n_heads || row_idx >= total_rows) {
        return;
    }

    const uint chunk_idx = params.start_chunk_idx + (row_idx / params.prefix_len);
    const uint pref_idx = row_idx % params.prefix_len;
    const float pos = float(chunk_idx * params.chunk_size + pref_idx);
    const float exponent = float(2u * pair_idx) / float(eff_rot);
    const float inv_freq = 1.0f / pow(params.rope_theta, exponent);
    const float angle = pos * inv_freq;
    const float cos_a = cos(angle);
    const float sin_a = sin(angle);

    const size_t base = ((size_t)row_idx * (size_t)params.n_heads + (size_t)head_idx) * (size_t)params.head_dim;
    const float x0 = data[base + pair_idx];
    const float x1 = data[base + pair_idx + half_rot];

    data[base + pair_idx] = x0 * cos_a - x1 * sin_a;
    data[base + pair_idx + half_rot] = x0 * sin_a + x1 * cos_a;
}

// ---------------------------------------------------------------------------
// 15. Batched Chunked Ephemeral Prefix Causal SDPA (ADR-0002)
//     Grid: (n_heads, prefix_len, num_chunks); TG: (128, 1, 1) = 4 SIMD-groups.
//     Each chunk k's prefix slot r attends strictly causally to 0..r within chunk k.
// ---------------------------------------------------------------------------

kernel void causal_sdpa_chunked_prefix_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant CausalSdpaChunkedPrefixParams& params [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    const uint chunk_idx = tg_id.z;
    if (head >= params.n_heads || q_idx >= params.prefix_len || chunk_idx >= params.num_chunks) {
        return;
    }

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;
    const uint valid_kv = q_idx + 1u;

    const size_t row_q = (size_t)chunk_idx * (size_t)params.prefix_len + (size_t)q_idx;
    const size_t q_base = (row_q * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_chunk_base = (size_t)chunk_idx * (size_t)params.prefix_len * kv_stride + (size_t)kv_head * (size_t)params.head_dim;

    threadgroup float tg_max[4];
    threadgroup float tg_sum[4];
    threadgroup float tg_factor[4];
    threadgroup float tg_acc[4][32];

    if (params.head_dim <= 256u) {
        const uint num_chunks = (params.head_dim + 31u) >> 5;
        float q_reg[8];
        float acc[8];

        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            q_reg[c] = (d < params.head_dim) ? q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }

        float sg_max = -FLT_MAX;
        float sg_sum = 0.0f;
        bool sg_active = false;

        for (uint k_pos = simd_id; k_pos < valid_kv; k_pos += 4u) {
            const size_t kv_base = kv_chunk_base + (size_t)k_pos * kv_stride;
            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    partial += q_reg[c] * k[kv_base + d];
                }
            }
            const float score = simd_sum(partial) * params.scale;

            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = v[kv_base + d];
                    }
                }
                sg_active = true;
            } else {
                const float new_max = max(sg_max, score);
                const float rescale = exp(sg_max - new_max);
                const float weight = exp(score - new_max);
                sg_sum = sg_sum * rescale + weight;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = acc[c] * rescale + weight * v[kv_base + d];
                    }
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
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    g_max = any ? max(g_max, tg_max[s]) : tg_max[s];
                    any = true;
                }
            }
            float g_sum = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    float f = exp(tg_max[s] - g_max);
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
                if (d < params.head_dim) {
                    float total = (tg_acc[0][simd_lane] + tg_acc[1][simd_lane]) +
                                  (tg_acc[2][simd_lane] + tg_acc[3][simd_lane]);
                    out[q_base + d] = total * inv_g_sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        float sg_max = -FLT_MAX;
        bool sg_active = false;
        for (uint k_pos = simd_id; k_pos < valid_kv; k_pos += 4u) {
            const size_t kv_base = kv_chunk_base + (size_t)k_pos * kv_stride;
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q[q_base + d] * k[kv_base + d];
            }
            const float score = simd_sum(partial) * params.scale;
            sg_max = sg_active ? max(sg_max, score) : score;
            sg_active = true;
        }
        if (simd_lane == 0u) {
            tg_max[simd_id] = sg_max;
            tg_sum[simd_id] = sg_active ? 1.0f : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float g_max = -FLT_MAX;
            bool any = false;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    g_max = any ? max(g_max, tg_max[s]) : tg_max[s];
                    any = true;
                }
            }
            tg_max[0] = g_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_max = tg_max[0];

        float sg_sum = 0.0f;
        for (uint k_pos = simd_id; k_pos < valid_kv; k_pos += 4u) {
            const size_t kv_base = kv_chunk_base + (size_t)k_pos * kv_stride;
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q[q_base + d] * k[kv_base + d];
            }
            sg_sum += exp(simd_sum(partial) * params.scale - g_max);
        }
        if (simd_lane == 0u) {
            tg_sum[simd_id] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float g_sum = (tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3]);
            tg_sum[0] = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_g_sum = tg_sum[0];

        for (uint d_base = 0u; d_base < params.head_dim; d_base += 32u) {
            const uint d = d_base + simd_lane;
            float val_acc = 0.0f;
            for (uint k_pos = simd_id; k_pos < valid_kv; k_pos += 4u) {
                const size_t kv_base = kv_chunk_base + (size_t)k_pos * kv_stride;
                float partial = 0.0f;
                for (uint dd = simd_lane; dd < params.head_dim; dd += 32u) {
                    partial += q[q_base + dd] * k[kv_base + dd];
                }
                const float prob = exp(simd_sum(partial) * params.scale - g_max) * inv_g_sum;
                if (d < params.head_dim) {
                    val_acc += prob * v[kv_base + d];
                }
            }
            tg_acc[simd_id][simd_lane] = val_acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u && d < params.head_dim) {
                out[q_base + d] = (tg_acc[0][simd_lane] + tg_acc[1][simd_lane]) +
                                  (tg_acc[2][simd_lane] + tg_acc[3][simd_lane]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---------------------------------------------------------------------------
// 16. Split-Region SWA Causal SDPA for dec[1] (ADR-0002)
//     Grid: (n_heads, q_len, 1); TG: (128, 1, 1) = 4 SIMD-groups.
//     Supports BOTH:
//       - Multi-token linear prefill (`ring_cap == 0`):
//         k_pref/v_pref hold `[N_pref, prefix_len, n_kv_heads, head_dim]`,
//         k_ring/v_ring hold linear `[T_p, n_kv_heads, head_dim]`.
//       - Single-token cached ring decode (`ring_cap == W + 1`):
//         k_pref/v_pref hold active chunk `[prefix_len, n_kv_heads, head_dim]`,
//         k_ring/v_ring hold persistent ring `[W + 1, n_kv_heads, head_dim]`.
// ---------------------------------------------------------------------------

kernel void causal_sdpa_swa_f32(
    device const float* q [[buffer(0)]],
    device const float* k_pref [[buffer(1)]],
    device const float* v_pref [[buffer(2)]],
    device const float* k_ring [[buffer(3)]],
    device const float* v_ring [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant CausalSdpaSwaParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (head >= params.n_heads || q_idx >= params.q_len) {
        return;
    }

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;

    const uint p = params.start_tok_pos + q_idx;
    const uint q_start = (p > params.swa_window) ? (p - params.swa_window) : 0u;
    const uint tok_keys = p - q_start + 1u;
    const uint total_keys = params.prefix_len + tok_keys;
    const size_t pref_chunk_row = (params.ring_cap == 0u)
        ? ((size_t)(q_idx / params.chunk_size) * (size_t)params.prefix_len)
        : (size_t)0u;
    const uint linear_base = (params.ring_cap == 0u) ? (params.start_tok_pos - params.halo_len) : 0u;
    const uint ring_start = (params.ring_cap != 0u) ? (q_start % params.ring_cap) : 0u;
    const bool fast_ring = (params.ring_cap != 0u) && (tok_keys <= params.ring_cap);

    const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;

    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];
    threadgroup float tg_factor[8];
    threadgroup float tg_acc[8][256];

    if (params.head_dim == 64u) {
        const float q0 = q[q_base + simd_lane] * params.scale;
        const float q1 = q[q_base + simd_lane + 32u] * params.scale;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float sg_max = -FLT_MAX;
        float sg_sum = 0.0f;
        bool sg_active = false;

        for (uint key_idx = simd_id; key_idx < total_keys; key_idx += simd_groups) {
            device const float* k_src;
            device const float* v_src;
            if (key_idx < params.prefix_len) {
                const size_t kv_base = (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
                k_src = k_pref + kv_base;
                v_src = v_pref + kv_base;
            } else {
                const uint tok_off = key_idx - params.prefix_len;
                uint slot;
                if (params.ring_cap == 0u) {
                    slot = (q_start + tok_off) - linear_base;
                } else if (fast_ring) {
                    slot = ring_start + tok_off;
                    if (slot >= params.ring_cap) slot -= params.ring_cap;
                } else {
                    slot = (q_start + tok_off) % params.ring_cap;
                }
                const size_t kv_base = (size_t)slot * kv_stride + kv_head_off;
                k_src = k_ring + kv_base;
                v_src = v_ring + kv_base;
            }

            const float score = simd_sum(fma(q0, k_src[simd_lane], q1 * k_src[simd_lane + 32u]));
            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                acc0 = v_src[simd_lane];
                acc1 = v_src[simd_lane + 32u];
                sg_active = true;
            } else {
                const float new_max = max(sg_max, score);
                const float rescale = exp(sg_max - new_max);
                const float weight = exp(score - new_max);
                sg_sum = sg_sum * rescale + weight;
                acc0 = fma(weight, v_src[simd_lane], acc0 * rescale);
                acc1 = fma(weight, v_src[simd_lane + 32u], acc1 * rescale);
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
        tg_acc[simd_id][simd_lane] = acc0 * my_factor;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < simd_groups; ++s) total += tg_acc[s][simd_lane];
            out[q_base + simd_lane] = total * inv_g_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_acc[simd_id][simd_lane] = acc1 * my_factor;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < simd_groups; ++s) total += tg_acc[s][simd_lane];
            out[q_base + simd_lane + 32u] = total * inv_g_sum;
        }
    } else if (params.head_dim <= 256u) {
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
            const bool is_pref = (key_idx < params.prefix_len);
            device const float* k_src;
            device const float* v_src;
            if (is_pref) {
                const size_t kv_base = (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
                k_src = k_pref + kv_base;
                v_src = v_pref + kv_base;
            } else {
                const uint tok_off = key_idx - params.prefix_len;
                uint slot;
                if (params.ring_cap == 0u) {
                    slot = (q_start + tok_off) - linear_base;
                } else if (fast_ring) {
                    slot = ring_start + tok_off;
                    if (slot >= params.ring_cap) slot -= params.ring_cap;
                } else {
                    slot = (q_start + tok_off) % params.ring_cap;
                }
                const size_t kv_base = (size_t)slot * kv_stride + kv_head_off;
                k_src = k_ring + kv_base;
                v_src = v_ring + kv_base;
            }

            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    partial = fma(q_reg[c], k_src[d], partial);
                }
            }
            const float score = simd_sum(partial);

            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = v_src[d];
                    }
                }
                sg_active = true;
            } else {
                const float new_max = max(sg_max, score);
                const float rescale = exp(sg_max - new_max);
                const float weight = exp(score - new_max);
                sg_sum = sg_sum * rescale + weight;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = fma(weight, v_src[d], acc[c] * rescale);
                    }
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
                    float f = exp(tg_max[s] - g_max);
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
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) {
                tg_acc[simd_id][d] = acc[c] * my_factor;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint tid = simd_id * 32u + simd_lane;
        const uint tg_threads = simd_groups * 32u;
        for (uint d = tid; d < params.head_dim; d += tg_threads) {
            float total = 0.0f;
            for (uint s = 0u; s < simd_groups; ++s) total += tg_acc[s][d];
            out[q_base + d] = total * inv_g_sum;
        }
    } else {
        float sg_max = -FLT_MAX;
        bool sg_active = false;
        for (uint key_idx = simd_id; key_idx < total_keys; key_idx += simd_groups) {
            const bool is_pref = (key_idx < params.prefix_len);
            device const float* k_src;
            if (is_pref) {
                k_src = k_pref + (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
            } else {
                const uint q_pos = q_start + (key_idx - params.prefix_len);
                const uint slot = (params.ring_cap == 0u) ? (q_pos - linear_base) : (q_pos % params.ring_cap);
                k_src = k_ring + (size_t)slot * kv_stride + kv_head_off;
            }
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q[q_base + d] * k_src[d];
            }
            const float score = simd_sum(partial) * params.scale;
            sg_max = sg_active ? max(sg_max, score) : score;
            sg_active = true;
        }
        if (simd_lane == 0u) {
            tg_max[simd_id] = sg_max;
            tg_sum[simd_id] = sg_active ? 1.0f : 0.0f;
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
            tg_max[0] = g_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_max = tg_max[0];

        float sg_sum = 0.0f;
        for (uint key_idx = simd_id; key_idx < total_keys; key_idx += simd_groups) {
            const bool is_pref = (key_idx < params.prefix_len);
            device const float* k_src;
            if (is_pref) {
                k_src = k_pref + (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
            } else {
                const uint q_pos = q_start + (key_idx - params.prefix_len);
                const uint slot = (params.ring_cap == 0u) ? (q_pos - linear_base) : (q_pos % params.ring_cap);
                k_src = k_ring + (size_t)slot * kv_stride + kv_head_off;
            }
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q[q_base + d] * k_src[d];
            }
            sg_sum += exp(simd_sum(partial) * params.scale - g_max);
        }
        if (simd_lane == 0u) {
            tg_sum[simd_id] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float g_sum = 0.0f;
            for (uint s = 0u; s < simd_groups; ++s) g_sum += tg_sum[s];
            tg_sum[0] = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_g_sum = tg_sum[0];

        for (uint d_base = 0u; d_base < params.head_dim; d_base += 32u) {
            const uint d = d_base + simd_lane;
            float val_acc = 0.0f;
            for (uint key_idx = simd_id; key_idx < total_keys; key_idx += simd_groups) {
                const bool is_pref = (key_idx < params.prefix_len);
                device const float* k_src;
                device const float* v_src;
                if (is_pref) {
                    const size_t kv_base = (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
                    k_src = k_pref + kv_base;
                    v_src = v_pref + kv_base;
                } else {
                    const uint q_pos = q_start + (key_idx - params.prefix_len);
                    const uint slot = (params.ring_cap == 0u) ? q_pos : (q_pos % params.ring_cap);
                    const size_t kv_base = (size_t)slot * kv_stride + kv_head_off;
                    k_src = k_ring + kv_base;
                    v_src = v_ring + kv_base;
                }
                float partial = 0.0f;
                for (uint dd = simd_lane; dd < params.head_dim; dd += 32u) {
                    partial += q[q_base + dd] * k_src[dd];
                }
                const float prob = exp(simd_sum(partial) * params.scale - g_max) * inv_g_sum;
                if (d < params.head_dim) {
                    val_acc += prob * v_src[d];
                }
            }
            tg_acc[simd_id][simd_lane] = val_acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u && d < params.head_dim) {
                float total = 0.0f;
                for (uint s = 0u; s < simd_groups; ++s) total += tg_acc[s][simd_lane];
                out[q_base + d] = total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---------------------------------------------------------------------------
// 17. Symmetric Per-Token-Per-Head INT8 KV Cache Append (ADR-0003)
//     Grid: (n_kv_heads, seq_len, 1); TG: (32, 1, 1) = 1 SIMD-group per (kv_head, s).
//     Quantizes K and V rows directly on GPU into `i8` + FP32 scale per `(pos, kv_head)`.
// ---------------------------------------------------------------------------

kernel void kv_cache_append_i8_f32(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device char* k_cache_i8 [[buffer(2)]],
    device char* v_cache_i8 [[buffer(3)]],
    device float* k_scales [[buffer(4)]],
    device float* v_scales [[buffer(5)]],
    constant KvCacheAppendParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    const uint kv_head = tg_id.x;
    const uint s = tg_id.y;
    if (kv_head >= params.n_kv_heads || s >= params.seq_len) {
        return;
    }
    const uint dst_pos = params.cache_offset + s;
    if (dst_pos >= params.max_seq) {
        return;
    }

    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t head_off = (size_t)kv_head * (size_t)params.head_dim;
    const size_t src_base = (size_t)s * kv_stride + head_off;
    const size_t dst_base = (size_t)dst_pos * kv_stride + head_off;
    const size_t scale_idx = (size_t)dst_pos * (size_t)params.n_kv_heads + (size_t)kv_head;

    float local_k_max = 0.0f;
    float local_v_max = 0.0f;
    for (uint d = simd_lane; d < params.head_dim; d += 32u) {
        local_k_max = max(local_k_max, fabs(k_in[src_base + d]));
        local_v_max = max(local_v_max, fabs(v_in[src_base + d]));
    }

    const float k_absmax = simd_max(local_k_max);
    const float v_absmax = simd_max(local_v_max);
    const float k_scale = (k_absmax > 0.0f) ? (k_absmax / 127.0f) : 0.0f;
    const float v_scale = (v_absmax > 0.0f) ? (v_absmax / 127.0f) : 0.0f;
    const float k_inv_scale = refract_safe_inv_scale_i8(k_absmax);
    const float v_inv_scale = refract_safe_inv_scale_i8(v_absmax);

    if (simd_lane == 0u) {
        k_scales[scale_idx] = k_scale;
        v_scales[scale_idx] = v_scale;
    }

    for (uint d = simd_lane; d < params.head_dim; d += 32u) {
        const int qk = clamp(int(round(k_in[src_base + d] * k_inv_scale)), -127, 127);
        const int qv = clamp(int(round(v_in[src_base + d] * v_inv_scale)), -127, 127);
        k_cache_i8[dst_base + d] = (char)qk;
        v_cache_i8[dst_base + d] = (char)qv;
    }
}

// ---------------------------------------------------------------------------
// 18. Causal Multi-Head / GQA SDPA with On-The-Fly INT8 KV Dequant (ADR-0003)
//     Grid: (n_heads, q_len, 1); TG: (128, 1, 1) = 4 SIMD-groups.
//     Supports prefill (q_len > 1), incremental prefill (q_pos_offset > 0), and decode (q_len = 1).
// ---------------------------------------------------------------------------

kernel void causal_sdpa_kv_i8_f32(
    device const float* q [[buffer(0)]],
    device const char* k_cache_i8 [[buffer(1)]],
    device const char* v_cache_i8 [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant CausalSdpaParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (head >= params.n_heads || q_idx >= params.q_len) {
        return;
    }

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;
    const uint q_abs = params.q_pos_offset + q_idx;
    const uint valid_kv = min(params.kv_len, q_abs + 1u);

    const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;

    if (valid_kv == 0u) {
        for (uint d = tid; d < params.head_dim; d += tg_size.x) {
            out[q_base + d] = 0.0f;
        }
        return;
    }

    threadgroup float tg_max[4];
    threadgroup float tg_sum[4];
    threadgroup float tg_factor[4];
    threadgroup float tg_acc[4][32];

    if (params.head_dim <= 256u) {
        const uint num_chunks = (params.head_dim + 31u) >> 5;
        float q_reg[8];
        float acc[8];

        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            q_reg[c] = (d < params.head_dim) ? q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }

        float sg_max = -FLT_MAX;
        float sg_sum = 0.0f;
        bool sg_active = false;

        for (uint k_pos = simd_id; k_pos < valid_kv; k_pos += 4u) {
            const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
            const size_t scale_idx = (size_t)k_pos * (size_t)params.n_kv_heads + (size_t)kv_head;
            const float ks = k_scales[scale_idx];
            const float vs = v_scales[scale_idx];

            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    partial += q_reg[c] * float(k_cache_i8[kv_base + d]);
                }
            }
            const float score = simd_sum(partial) * ks * params.scale;

            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = vs * float(v_cache_i8[kv_base + d]);
                    }
                }
                sg_active = true;
            } else {
                const float new_max = max(sg_max, score);
                const float rescale = exp(sg_max - new_max);
                const float weight = exp(score - new_max);
                const float v_weight = weight * vs;
                sg_sum = sg_sum * rescale + weight;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = acc[c] * rescale + v_weight * float(v_cache_i8[kv_base + d]);
                    }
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
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    g_max = any ? max(g_max, tg_max[s]) : tg_max[s];
                    any = true;
                }
            }
            float g_sum = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    float f = exp(tg_max[s] - g_max);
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
                if (d < params.head_dim) {
                    float total = (tg_acc[0][simd_lane] + tg_acc[1][simd_lane]) +
                                  (tg_acc[2][simd_lane] + tg_acc[3][simd_lane]);
                    out[q_base + d] = total * inv_g_sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        float sg_max = -FLT_MAX;
        bool sg_active = false;
        for (uint k_pos = simd_id; k_pos < valid_kv; k_pos += 4u) {
            const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
            const size_t scale_idx = (size_t)k_pos * (size_t)params.n_kv_heads + (size_t)kv_head;
            const float ks = k_scales[scale_idx];
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q[q_base + d] * float(k_cache_i8[kv_base + d]);
            }
            const float score = simd_sum(partial) * ks * params.scale;
            sg_max = sg_active ? max(sg_max, score) : score;
            sg_active = true;
        }
        if (simd_lane == 0u) {
            tg_max[simd_id] = sg_max;
            tg_sum[simd_id] = sg_active ? 1.0f : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float g_max = -FLT_MAX;
            bool any = false;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    g_max = any ? max(g_max, tg_max[s]) : tg_max[s];
                    any = true;
                }
            }
            tg_max[0] = g_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_max = tg_max[0];

        float sg_sum = 0.0f;
        for (uint k_pos = simd_id; k_pos < valid_kv; k_pos += 4u) {
            const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
            const size_t scale_idx = (size_t)k_pos * (size_t)params.n_kv_heads + (size_t)kv_head;
            const float ks = k_scales[scale_idx];
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q[q_base + d] * float(k_cache_i8[kv_base + d]);
            }
            sg_sum += exp(simd_sum(partial) * ks * params.scale - g_max);
        }
        if (simd_lane == 0u) {
            tg_sum[simd_id] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float g_sum = (tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3]);
            tg_sum[0] = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_g_sum = tg_sum[0];

        for (uint d_base = 0u; d_base < params.head_dim; d_base += 32u) {
            const uint d = d_base + simd_lane;
            float val_acc = 0.0f;
            for (uint k_pos = simd_id; k_pos < valid_kv; k_pos += 4u) {
                const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
                const size_t scale_idx = (size_t)k_pos * (size_t)params.n_kv_heads + (size_t)kv_head;
                const float ks = k_scales[scale_idx];
                const float vs = v_scales[scale_idx];
                float partial = 0.0f;
                for (uint dd = simd_lane; dd < params.head_dim; dd += 32u) {
                    partial += q[q_base + dd] * float(k_cache_i8[kv_base + dd]);
                }
                const float prob = exp(simd_sum(partial) * ks * params.scale - g_max) * inv_g_sum;
                if (d < params.head_dim) {
                    val_acc += prob * (vs * float(v_cache_i8[kv_base + d]));
                }
            }
            tg_acc[simd_id][simd_lane] = val_acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u && d < params.head_dim) {
                out[q_base + d] = (tg_acc[0][simd_lane] + tg_acc[1][simd_lane]) +
                                  (tg_acc[2][simd_lane] + tg_acc[3][simd_lane]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---------------------------------------------------------------------------
// 18b. Tiled FlashAttention-2 Prefill Causal SDPA over INT8 KV Cache (head_dim <= 256)
//      Shared between Refract encoder prefill and benchmark vanilla prefill.
//      Grid: (n_heads, ceil(q_len / 8), 1); TG: (256, 1, 1) = 8 SIMD-groups (1 query/SG).
//      Cooperatively stages BK=32 INT8 K/V rows in threadgroup memory (16.25 KiB),
//      cutting DRAM KV reads by 8x and computing all 32 tile exps in 1 parallel SIMD step.
// ---------------------------------------------------------------------------

kernel void causal_sdpa_kv_i8_prefill_f32(
    device const float* q [[buffer(0)]],
    device const char* k_cache_i8 [[buffer(1)]],
    device const char* v_cache_i8 [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant CausalSdpaParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint head = tg_id.x;
    const uint q_block_start = tg_id.y * 8u;
    if (head >= params.n_heads || q_block_start >= params.q_len || params.head_dim > 256u) {
        return;
    }

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;
    const uint q_idx = q_block_start + simd_id;
    const bool valid_q = (q_idx < params.q_len);
    const uint q_block_end = min(params.q_len, q_block_start + 8u);
    const uint max_valid_kv = min(params.kv_len, params.q_pos_offset + q_block_end);
    const uint valid_kv = valid_q ? min(params.kv_len, params.q_pos_offset + q_idx + 1u) : 0u;

    const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;
    const uint num_chunks = (params.head_dim + 31u) >> 5;

    float q_reg[8];
    float acc[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        q_reg[c] = (valid_q && d < params.head_dim) ? q[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    threadgroup char k_tile[32][256];
    threadgroup char v_tile[32][256];
    threadgroup float k_sc_tile[32];
    threadgroup float v_sc_tile[32];

    for (uint tile_start = 0u; tile_start < max_valid_kv; tile_start += 32u) {
        const uint tile_len = min(32u, max_valid_kv - tile_start);

        if (tid < tile_len) {
            const size_t s_idx = (size_t)(tile_start + tid) * (size_t)params.n_kv_heads + (size_t)kv_head;
            k_sc_tile[tid] = k_scales[s_idx];
            v_sc_tile[tid] = v_scales[s_idx];
        }
        for (uint tk = simd_id; tk < tile_len; tk += 8u) {
            const size_t kv_base = (size_t)(tile_start + tk) * kv_stride + kv_head_off;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    k_tile[tk][d] = k_cache_i8[kv_base + d];
                    v_tile[tk][d] = v_cache_i8[kv_base + d];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint my_tile_len = (valid_kv > tile_start) ? min(tile_len, valid_kv - tile_start) : 0u;
        if (my_tile_len > 0u) {
            float lane_score = -FLT_MAX;
            for (uint tk = 0u; tk < my_tile_len; ++tk) {
                float partial = 0.0f;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        partial = fma(q_reg[c], float(k_tile[tk][d]), partial);
                    }
                }
                const float score = simd_sum(partial) * k_sc_tile[tk] * params.scale;
                if (simd_lane == tk) {
                    lane_score = score;
                }
            }

            const float tile_max = simd_max(lane_score);
            const float new_max = (l_i > 0.0f) ? max(m_i, tile_max) : tile_max;
            const float rescale = (l_i > 0.0f) ? exp(m_i - new_max) : 0.0f;
            const float my_w = (simd_lane < my_tile_len) ? exp(lane_score - new_max) : 0.0f;
            const float my_vw = (simd_lane < my_tile_len) ? (my_w * v_sc_tile[simd_lane]) : 0.0f;
            const float tile_sum = simd_sum(my_w);

            if (l_i > 0.0f) {
                for (uint c = 0u; c < num_chunks; ++c) {
                    acc[c] *= rescale;
                }
            }
            l_i = l_i * rescale + tile_sum;
            m_i = new_max;

            for (uint tk = 0u; tk < my_tile_len; ++tk) {
                const float vw = simd_shuffle(my_vw, ushort(tk));
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = fma(vw, float(v_tile[tk][d]), acc[c]);
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_q) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) {
                out[q_base + d] = acc[c] * inv_l;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 18c. FlashAttention-2 Simdgroup-Matrix (FP32 8x8 MMA) Prefill SDPA over INT8 KV
//      Shared between Refract encoder prefill and benchmark vanilla prefill.
//      Grid: (n_heads, ceil(q_len / 32), 1); TG: (128, 1, 1) = 4 SIMD-groups (8 queries/SG).
//      Each TG shares BK=32 dequantized K/V tiles across BQ=32 queries (32x DRAM KV reuse)
//      and executes Q@K^T and P@V on hardware simdgroup_float8x8 matrix units (head_dim <= 64).
// ---------------------------------------------------------------------------

kernel void causal_sdpa_kv_i8_prefill_mma_f32(
    device const float* q [[buffer(0)]],
    device const char* k_cache_i8 [[buffer(1)]],
    device const char* v_cache_i8 [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant CausalSdpaParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint head = tg_id.x;
    const uint q_tg_start = tg_id.y * 32u;
    if (head >= params.n_heads || q_tg_start >= params.q_len || params.head_dim > 64u) {
        return;
    }

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;
    const uint q_sg_start = q_tg_start + simd_id * 8u;
    const uint q_tg_end = min(params.q_len, q_tg_start + 32u);
    const uint max_valid_kv = min(params.kv_len, params.q_pos_offset + q_tg_end);
    const uint d_pad = (params.head_dim + 7u) & ~7u;
    const uint d_blocks = d_pad >> 3;

    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;

    // 20 KiB total threadgroup SRAM (fits cleanly with multi-TG occupancy on Apple Silicon).
    threadgroup float kv_tile[32][64];
    threadgroup float s_tile[4][8][32];
    threadgroup float o_tile[4][8][64];

    // Stage this SIMD-group's 8 queries into o_tile[simd_id], then load into q_mat registers.
    for (uint r = 0u; r < 8u; ++r) {
        const uint q_idx = q_sg_start + r;
        const bool vq = (q_idx < params.q_len);
        const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
        for (uint d = simd_lane; d < d_pad; d += 32u) {
            o_tile[simd_id][r][d] = (vq && d < params.head_dim) ? q[q_base + d] : 0.0f;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 q_mat[8];
    simdgroup_float8x8 o_mat[8];
    for (uint db = 0u; db < d_blocks; ++db) {
        simdgroup_load(q_mat[db], &o_tile[simd_id][0][db * 8u], 64u);
        o_mat[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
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

    for (uint tile_start = 0u; tile_start < max_valid_kv; tile_start += 32u) {
        const uint tile_len = min(32u, max_valid_kv - tile_start);

        // 1. Cooperatively dequantize K tile * (k_scale * params.scale) into kv_tile[32][64].
        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            if (tk < tile_len) {
                const uint k_pos = tile_start + tk;
                const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
                const size_t sc_idx = (size_t)k_pos * (size_t)params.n_kv_heads + (size_t)kv_head;
                const float ks_scaled = k_scales[sc_idx] * params.scale;
                for (uint d = simd_lane; d < d_pad; d += 32u) {
                    kv_tile[tk][d] = (d < params.head_dim) ? (float(k_cache_i8[kv_base + d]) * ks_scaled) : 0.0f;
                }
            } else {
                for (uint d = simd_lane; d < d_pad; d += 32u) {
                    kv_tile[tk][d] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S[8, 32] = Q[8, D] @ K^T[D, 32] using hardware simdgroup_float8x8 MMA.
        for (uint kb = 0u; kb < 4u; ++kb) {
            simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint db = 0u; db < d_blocks; ++db) {
                simdgroup_float8x8 k_sub;
                simdgroup_load(k_sub, &kv_tile[kb * 8u][db * 8u], 64u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(acc_s, q_mat[db], k_sub, acc_s);
            }
            simdgroup_store(acc_s, &s_tile[simd_id][0][kb * 8u], 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Exact online softmax across the 32 keys (1 lane per key) + rescale tracking.
        float rescale_row[8];
        bool need_rescale = false;
        for (uint r = 0u; r < 8u; ++r) {
            const uint my_tile_len = (valid_kv_row[r] > tile_start) ? min(tile_len, valid_kv_row[r] - tile_start) : 0u;
            if (my_tile_len > 0u) {
                const float s = (simd_lane < my_tile_len) ? s_tile[simd_id][r][simd_lane] : -FLT_MAX;
                const float tile_max = simd_max(s);
                const float new_max = (l_i[r] > 0.0f) ? max(m_i[r], tile_max) : tile_max;
                const float rs = (l_i[r] > 0.0f) ? exp(m_i[r] - new_max) : 0.0f;
                const float w = (simd_lane < my_tile_len) ? exp(s - new_max) : 0.0f;
                const float tile_sum = simd_sum(w);
                s_tile[simd_id][r][simd_lane] = w;
                if (l_i[r] > 0.0f && rs != 1.0f) {
                    need_rescale = true;
                }
                rescale_row[r] = (l_i[r] > 0.0f) ? rs : 1.0f;
                l_i[r] = l_i[r] * rs + tile_sum;
                m_i[r] = new_max;
            } else {
                s_tile[simd_id][r][simd_lane] = 0.0f;
                rescale_row[r] = 1.0f;
            }
        }

        if (need_rescale) {
            for (uint db = 0u; db < d_blocks; ++db) {
                simdgroup_store(o_mat[db], &o_tile[simd_id][0][db * 8u], 64u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0u; r < 8u; ++r) {
                const float rs = rescale_row[r];
                if (rs != 1.0f) {
                    for (uint d = simd_lane; d < d_pad; d += 32u) {
                        o_tile[simd_id][r][d] *= rs;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint db = 0u; db < d_blocks; ++db) {
                simdgroup_load(o_mat[db], &o_tile[simd_id][0][db * 8u], 64u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Cooperatively dequantize V tile * v_scale into kv_tile[32][64].
        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            if (tk < tile_len) {
                const uint k_pos = tile_start + tk;
                const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
                const size_t sc_idx = (size_t)k_pos * (size_t)params.n_kv_heads + (size_t)kv_head;
                const float vs = v_scales[sc_idx];
                for (uint d = simd_lane; d < d_pad; d += 32u) {
                    kv_tile[tk][d] = (d < params.head_dim) ? (float(v_cache_i8[kv_base + d]) * vs) : 0.0f;
                }
            } else {
                for (uint d = simd_lane; d < d_pad; d += 32u) {
                    kv_tile[tk][d] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. O[8, D] += P[8, 32] @ V[32, D] using hardware simdgroup_float8x8 MMA.
        for (uint kb = 0u; kb < 4u; ++kb) {
            simdgroup_float8x8 p_sub;
            simdgroup_load(p_sub, &s_tile[simd_id][0][kb * 8u], 32u);
            for (uint db = 0u; db < d_blocks; ++db) {
                simdgroup_float8x8 v_sub;
                simdgroup_load(v_sub, &kv_tile[kb * 8u][db * 8u], 64u);
                simdgroup_multiply_accumulate(o_mat[db], p_sub, v_sub, o_mat[db]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store normalized outputs from o_mat[db] via o_tile[simd_id].
    for (uint db = 0u; db < d_blocks; ++db) {
        simdgroup_store(o_mat[db], &o_tile[simd_id][0][db * 8u], 64u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < 8u; ++r) {
        const uint q_idx = q_sg_start + r;
        if (q_idx < params.q_len) {
            const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
            const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                out[q_base + d] = o_tile[simd_id][r][d] * inv_l;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 18b. Tiled simdgroup_float8x8 FlashAttention-2 FP32 Causal SDPA Prefill
//      Grid: (n_heads, ceil(q_len / 32), 1); TG: (128, 1, 1) = 4 SIMD-groups.
//      32x KV DRAM reuse in 20 KiB threadgroup SRAM; exact online softmax.
// ---------------------------------------------------------------------------

kernel void causal_sdpa_prefill_mma_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant CausalSdpaParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    (void)tid;
    const uint head = tg_id.x;
    const uint q_tg_start = tg_id.y * 32u;
    if (head >= params.n_heads || q_tg_start >= params.q_len || params.head_dim > 64u) {
        return;
    }

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;
    const uint q_sg_start = q_tg_start + simd_id * 8u;
    const uint q_tg_end = min(params.q_len, q_tg_start + 32u);
    const uint max_valid_kv = min(params.kv_len, params.q_pos_offset + q_tg_end);
    const uint d_pad = (params.head_dim + 7u) & ~7u;
    const uint d_blocks = d_pad >> 3;

    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;

    threadgroup float kv_tile[32][64];
    threadgroup float s_tile[4][8][32];
    threadgroup float o_tile[4][8][64];

    for (uint r = 0u; r < 8u; ++r) {
        const uint q_idx = q_sg_start + r;
        const bool vq = (q_idx < params.q_len);
        const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
        for (uint d = simd_lane; d < d_pad; d += 32u) {
            o_tile[simd_id][r][d] = (vq && d < params.head_dim) ? (q[q_base + d] * params.scale) : 0.0f;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 q_mat[8];
    simdgroup_float8x8 o_mat[8];
    for (uint db = 0u; db < d_blocks; ++db) {
        simdgroup_load(q_mat[db], &o_tile[simd_id][0][db * 8u], 64u);
        o_mat[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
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

    for (uint tile_start = 0u; tile_start < max_valid_kv; tile_start += 32u) {
        const uint tile_len = min(32u, max_valid_kv - tile_start);

        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            if (tk < tile_len) {
                const uint k_pos = tile_start + tk;
                const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
                for (uint d = simd_lane; d < d_pad; d += 32u) {
                    kv_tile[tk][d] = (d < params.head_dim) ? k_cache[kv_base + d] : 0.0f;
                }
            } else {
                for (uint d = simd_lane; d < d_pad; d += 32u) {
                    kv_tile[tk][d] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0u; kb < 4u; ++kb) {
            simdgroup_float8x8 acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint db = 0u; db < d_blocks; ++db) {
                simdgroup_float8x8 k_sub;
                simdgroup_load(k_sub, &kv_tile[kb * 8u][db * 8u], 64u, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(acc_s, q_mat[db], k_sub, acc_s);
            }
            simdgroup_store(acc_s, &s_tile[simd_id][0][kb * 8u], 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float rescale_row[8];
        bool need_rescale = false;
        for (uint r = 0u; r < 8u; ++r) {
            const uint my_tile_len = (valid_kv_row[r] > tile_start) ? min(tile_len, valid_kv_row[r] - tile_start) : 0u;
            if (my_tile_len > 0u) {
                const float s = (simd_lane < my_tile_len) ? s_tile[simd_id][r][simd_lane] : -FLT_MAX;
                const float tile_max = simd_max(s);
                const float new_max = (l_i[r] > 0.0f) ? max(m_i[r], tile_max) : tile_max;
                const float rs = (l_i[r] > 0.0f) ? exp(m_i[r] - new_max) : 0.0f;
                const float w = (simd_lane < my_tile_len) ? exp(s - new_max) : 0.0f;
                const float tile_sum = simd_sum(w);
                s_tile[simd_id][r][simd_lane] = w;
                if (l_i[r] > 0.0f && rs != 1.0f) {
                    need_rescale = true;
                }
                rescale_row[r] = (l_i[r] > 0.0f) ? rs : 1.0f;
                l_i[r] = l_i[r] * rs + tile_sum;
                m_i[r] = new_max;
            } else {
                s_tile[simd_id][r][simd_lane] = 0.0f;
                rescale_row[r] = 1.0f;
            }
        }

        if (need_rescale) {
            for (uint db = 0u; db < d_blocks; ++db) {
                simdgroup_store(o_mat[db], &o_tile[simd_id][0][db * 8u], 64u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0u; r < 8u; ++r) {
                const float rs = rescale_row[r];
                if (rs != 1.0f) {
                    for (uint d = simd_lane; d < d_pad; d += 32u) {
                        o_tile[simd_id][r][d] *= rs;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint db = 0u; db < d_blocks; ++db) {
                simdgroup_load(o_mat[db], &o_tile[simd_id][0][db * 8u], 64u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tk = simd_id; tk < 32u; tk += 4u) {
            if (tk < tile_len) {
                const uint k_pos = tile_start + tk;
                const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
                for (uint d = simd_lane; d < d_pad; d += 32u) {
                    kv_tile[tk][d] = (d < params.head_dim) ? v_cache[kv_base + d] : 0.0f;
                }
            } else {
                for (uint d = simd_lane; d < d_pad; d += 32u) {
                    kv_tile[tk][d] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0u; kb < 4u; ++kb) {
            simdgroup_float8x8 p_sub;
            simdgroup_load(p_sub, &s_tile[simd_id][0][kb * 8u], 32u);
            for (uint db = 0u; db < d_blocks; ++db) {
                simdgroup_float8x8 v_sub;
                simdgroup_load(v_sub, &kv_tile[kb * 8u][db * 8u], 64u);
                simdgroup_multiply_accumulate(o_mat[db], p_sub, v_sub, o_mat[db]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint db = 0u; db < d_blocks; ++db) {
        simdgroup_store(o_mat[db], &o_tile[simd_id][0][db * 8u], 64u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < 8u; ++r) {
        const uint q_idx = q_sg_start + r;
        if (q_idx < params.q_len) {
            const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
            const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                out[q_base + d] = o_tile[simd_id][r][d] * inv_l;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 19. Indexed Per-Block RoPE for Sparse Fine-Block Recall Materialization (ADR-0007)
//     Grid: (half_dim, n_heads, num_blocks * block_len)
//     Row `bi * block_len + b` gets exact global RoPE position `block_rope_starts[bi] + b`.
// ---------------------------------------------------------------------------

kernel void rope_blocks_indexed_f32(
    device float* data [[buffer(0)]],
    device const uint* block_rope_starts [[buffer(1)]],
    constant RopeBlocksIndexedParams& params [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint eff_rot = (params.rotary_dim == 0u || params.rotary_dim >= params.head_dim) ? params.head_dim : params.rotary_dim;
    const uint half_rot = eff_rot >> 1;
    const uint pair_idx = gid.x;
    const uint head_idx = gid.y;
    const uint row_idx = gid.z;
    const uint total_rows = params.num_blocks * params.block_len;

    if (pair_idx >= half_rot || head_idx >= params.n_heads || row_idx >= total_rows) {
        return;
    }

    const uint bi = row_idx / params.block_len;
    const uint b = row_idx % params.block_len;
    const float pos = float(block_rope_starts[bi] + b);
    const float exponent = float(2u * pair_idx) / float(eff_rot);
    const float inv_freq = 1.0f / pow(params.rope_theta, exponent);
    const float angle = pos * inv_freq;
    const float cos_a = cos(angle);
    const float sin_a = sin(angle);

    const size_t base = ((size_t)row_idx * (size_t)params.n_heads + (size_t)head_idx) * (size_t)params.head_dim;
    const float x0 = data[base + pair_idx];
    const float x1 = data[base + pair_idx + half_rot];

    data[base + pair_idx] = x0 * cos_a - x1 * sin_a;
    data[base + pair_idx + half_rot] = x0 * sin_a + x1 * cos_a;
}

// ---------------------------------------------------------------------------
// 25. 3-Region Split-Attention Causal SDPA for dec[1] Decode / MTP Verify (ADR-0006)
//     Grid: (n_heads, q_len, 1); TG: (128, 1, 1) = 4 SIMD-groups.
//     Fuses [Region 1: k_pref | Region 2: k_recall | Region 3: k_ring] in ONE softmax.
// ---------------------------------------------------------------------------

kernel void causal_sdpa_swa_recall_f32(
    device const float* q [[buffer(0)]],
    device const float* k_pref [[buffer(1)]],
    device const float* v_pref [[buffer(2)]],
    device const float* k_recall [[buffer(3)]],
    device const float* v_recall [[buffer(4)]],
    device const float* k_ring [[buffer(5)]],
    device const float* v_ring [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant CausalSdpaSwaRecallParams& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (head >= params.n_heads || q_idx >= params.q_len) {
        return;
    }

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;

    const uint p = params.start_tok_pos + q_idx;
    const uint q_start = (p > params.swa_window) ? (p - params.swa_window) : 0u;
    const uint tok_keys = p - q_start + 1u;
    const uint pref_plus_recall = params.prefix_len + params.recall_len;
    const uint total_keys = pref_plus_recall + tok_keys;
    const size_t pref_chunk_row = (params.ring_cap == 0u)
        ? ((size_t)(p / params.chunk_size) * (size_t)params.prefix_len)
        : (size_t)0u;
    const uint ring_start = (params.ring_cap != 0u) ? (q_start % params.ring_cap) : 0u;
    const bool fast_ring = (params.ring_cap != 0u) && (tok_keys <= params.ring_cap);

    const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;

    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];
    threadgroup float tg_factor[8];
    threadgroup float tg_acc[8][32];

    if (params.head_dim == 64u) {
        const float q0 = q[q_base + simd_lane] * params.scale;
        const float q1 = q[q_base + simd_lane + 32u] * params.scale;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float sg_max = -FLT_MAX;
        float sg_sum = 0.0f;
        bool sg_active = false;

        for (uint key_idx = simd_id; key_idx < total_keys; key_idx += simd_groups) {
            device const float* k_src;
            device const float* v_src;
            if (key_idx < params.prefix_len) {
                const size_t kv_base = (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
                k_src = k_pref + kv_base;
                v_src = v_pref + kv_base;
            } else if (key_idx < pref_plus_recall) {
                const size_t kv_base = (size_t)(key_idx - params.prefix_len) * kv_stride + kv_head_off;
                k_src = k_recall + kv_base;
                v_src = v_recall + kv_base;
            } else {
                const uint tok_off = key_idx - pref_plus_recall;
                uint slot;
                if (params.ring_cap == 0u) {
                    slot = q_start + tok_off;
                } else if (fast_ring) {
                    slot = ring_start + tok_off;
                    if (slot >= params.ring_cap) slot -= params.ring_cap;
                } else {
                    slot = (q_start + tok_off) % params.ring_cap;
                }
                const size_t kv_base = (size_t)slot * kv_stride + kv_head_off;
                k_src = k_ring + kv_base;
                v_src = v_ring + kv_base;
            }

            const float score = simd_sum(fma(q0, k_src[simd_lane], q1 * k_src[simd_lane + 32u]));
            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                acc0 = v_src[simd_lane];
                acc1 = v_src[simd_lane + 32u];
                sg_active = true;
            } else {
                const float new_max = max(sg_max, score);
                const float rescale = exp(sg_max - new_max);
                const float weight = exp(score - new_max);
                sg_sum = sg_sum * rescale + weight;
                acc0 = fma(weight, v_src[simd_lane], acc0 * rescale);
                acc1 = fma(weight, v_src[simd_lane + 32u], acc1 * rescale);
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
        tg_acc[simd_id][simd_lane] = acc0 * my_factor;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < simd_groups; ++s) total += tg_acc[s][simd_lane];
            out[q_base + simd_lane] = total * inv_g_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_acc[simd_id][simd_lane] = acc1 * my_factor;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < simd_groups; ++s) total += tg_acc[s][simd_lane];
            out[q_base + simd_lane + 32u] = total * inv_g_sum;
        }
    } else if (params.head_dim <= 256u) {
        const uint num_chunks = (params.head_dim + 31u) >> 5;
        float q_reg[8];
        float acc[8];

        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            q_reg[c] = (d < params.head_dim) ? q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }

        float sg_max = -FLT_MAX;
        float sg_sum = 0.0f;
        bool sg_active = false;

        for (uint key_idx = simd_id; key_idx < total_keys; key_idx += simd_groups) {
            device const float* k_src;
            device const float* v_src;
            if (key_idx < params.prefix_len) {
                const size_t kv_base = (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
                k_src = k_pref + kv_base;
                v_src = v_pref + kv_base;
            } else if (key_idx < pref_plus_recall) {
                const size_t kv_base = (size_t)(key_idx - params.prefix_len) * kv_stride + kv_head_off;
                k_src = k_recall + kv_base;
                v_src = v_recall + kv_base;
            } else {
                const uint q_pos = q_start + (key_idx - pref_plus_recall);
                const uint slot = (params.ring_cap == 0u) ? q_pos : (q_pos % params.ring_cap);
                const size_t kv_base = (size_t)slot * kv_stride + kv_head_off;
                k_src = k_ring + kv_base;
                v_src = v_ring + kv_base;
            }

            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    partial += q_reg[c] * k_src[d];
                }
            }
            const float score = simd_sum(partial) * params.scale;

            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = v_src[d];
                    }
                }
                sg_active = true;
            } else {
                const float new_max = max(sg_max, score);
                const float rescale = exp(sg_max - new_max);
                const float weight = exp(score - new_max);
                sg_sum = sg_sum * rescale + weight;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = acc[c] * rescale + weight * v_src[d];
                    }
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
                    float f = exp(tg_max[s] - g_max);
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
                if (d < params.head_dim) {
                    float total = 0.0f;
                    for (uint s = 0u; s < simd_groups; ++s) total += tg_acc[s][simd_lane];
                    out[q_base + d] = total * inv_g_sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        float sg_max = -FLT_MAX;
        bool sg_active = false;
        for (uint key_idx = simd_id; key_idx < total_keys; key_idx += simd_groups) {
            device const float* k_src;
            if (key_idx < params.prefix_len) {
                k_src = k_pref + (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
            } else if (key_idx < pref_plus_recall) {
                k_src = k_recall + (size_t)(key_idx - params.prefix_len) * kv_stride + kv_head_off;
            } else {
                const uint q_pos = q_start + (key_idx - pref_plus_recall);
                const uint slot = (params.ring_cap == 0u) ? q_pos : (q_pos % params.ring_cap);
                k_src = k_ring + (size_t)slot * kv_stride + kv_head_off;
            }
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q[q_base + d] * k_src[d];
            }
            const float score = simd_sum(partial) * params.scale;
            sg_max = sg_active ? max(sg_max, score) : score;
            sg_active = true;
        }
        if (simd_lane == 0u) {
            tg_max[simd_id] = sg_max;
            tg_sum[simd_id] = sg_active ? 1.0f : 0.0f;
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
            tg_max[0] = g_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_max = tg_max[0];

        float sg_sum = 0.0f;
        for (uint key_idx = simd_id; key_idx < total_keys; key_idx += simd_groups) {
            device const float* k_src;
            if (key_idx < params.prefix_len) {
                k_src = k_pref + (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
            } else if (key_idx < pref_plus_recall) {
                k_src = k_recall + (size_t)(key_idx - params.prefix_len) * kv_stride + kv_head_off;
            } else {
                const uint q_pos = q_start + (key_idx - pref_plus_recall);
                const uint slot = (params.ring_cap == 0u) ? q_pos : (q_pos % params.ring_cap);
                k_src = k_ring + (size_t)slot * kv_stride + kv_head_off;
            }
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q[q_base + d] * k_src[d];
            }
            sg_sum += exp(simd_sum(partial) * params.scale - g_max);
        }
        if (simd_lane == 0u) {
            tg_sum[simd_id] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float g_sum = 0.0f;
            for (uint s = 0u; s < simd_groups; ++s) g_sum += tg_sum[s];
            tg_sum[0] = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_g_sum = tg_sum[0];

        for (uint d_base = 0u; d_base < params.head_dim; d_base += 32u) {
            const uint d = d_base + simd_lane;
            float val_acc = 0.0f;
            for (uint key_idx = simd_id; key_idx < total_keys; key_idx += simd_groups) {
                device const float* k_src;
                device const float* v_src;
                if (key_idx < params.prefix_len) {
                    const size_t kv_base = (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
                    k_src = k_pref + kv_base;
                    v_src = v_pref + kv_base;
                } else if (key_idx < pref_plus_recall) {
                    const size_t kv_base = (size_t)(key_idx - params.prefix_len) * kv_stride + kv_head_off;
                    k_src = k_recall + kv_base;
                    v_src = v_recall + kv_base;
                } else {
                    const uint q_pos = q_start + (key_idx - pref_plus_recall);
                    const uint slot = (params.ring_cap == 0u) ? q_pos : (q_pos % params.ring_cap);
                    const size_t kv_base = (size_t)slot * kv_stride + kv_head_off;
                    k_src = k_ring + kv_base;
                    v_src = v_ring + kv_base;
                }
                float partial = 0.0f;
                for (uint dd = simd_lane; dd < params.head_dim; dd += 32u) {
                    partial += q[q_base + dd] * k_src[dd];
                }
                const float prob = exp(simd_sum(partial) * params.scale - g_max) * inv_g_sum;
                if (d < params.head_dim) {
                    val_acc += prob * v_src[d];
                }
            }
            tg_acc[simd_id][simd_lane] = val_acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u && d < params.head_dim) {
                float total = 0.0f;
                for (uint s = 0u; s < simd_groups; ++s) total += tg_acc[s][simd_lane];
                out[q_base + d] = total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---------------------------------------------------------------------------
// 26. 3-Region Split-Attention Causal SDPA for Multi-Token Prefill & Trace (ADR-0006)
//     Grid: (n_heads, q_len, 1); TG: (128, 1, 1) = 4 SIMD-groups.
//     Each query `p = q_idx` belongs to meta-context `g = p / meta_stride` and indexes
//     its selected historical blocks via `meta_sel_counts[g]` and `meta_sel_blocks[g * max_k + bi]`.
// ---------------------------------------------------------------------------

kernel void causal_sdpa_swa_recall_prefill_f32(
    device const float* q [[buffer(0)]],
    device const float* k_pref [[buffer(1)]],
    device const float* v_pref [[buffer(2)]],
    device const float* k_recall_all [[buffer(3)]],
    device const float* v_recall_all [[buffer(4)]],
    device const float* k_tok [[buffer(5)]],
    device const float* v_tok [[buffer(6)]],
    device const uint* meta_sel_counts [[buffer(7)]],
    device const uint* meta_sel_blocks [[buffer(8)]],
    device float* out [[buffer(9)]],
    constant CausalSdpaSwaRecallPrefillParams& params [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (head >= params.n_heads || q_idx >= params.q_len) {
        return;
    }

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;

    const uint p = params.tile_tok_off + q_idx;
    const uint g = p / params.meta_stride;
    const uint sel_k = meta_sel_counts[g];
    const uint recall_len = sel_k * params.meta_stride;
    const uint q_start = (p > params.swa_window) ? (p - params.swa_window) : 0u;
    const uint tok_keys = p - q_start + 1u;
    const uint pref_plus_recall = params.prefix_len + recall_len;
    const uint total_keys = pref_plus_recall + tok_keys;
    const size_t pref_chunk_row = (size_t)(q_idx / params.chunk_size) * (size_t)params.prefix_len;
    const uint linear_base = params.tile_tok_off - params.halo_len;

    const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;

    threadgroup float tg_max[4];
    threadgroup float tg_sum[4];
    threadgroup float tg_factor[4];
    threadgroup float tg_acc[4][32];

    if (params.head_dim <= 256u) {
        const uint num_chunks = (params.head_dim + 31u) >> 5;
        float q_reg[8];
        float acc[8];

        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            q_reg[c] = (d < params.head_dim) ? q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }

        float sg_max = -FLT_MAX;
        float sg_sum = 0.0f;
        bool sg_active = false;

        for (uint key_idx = simd_id; key_idx < total_keys; key_idx += 4u) {
            device const float* k_src;
            device const float* v_src;
            if (key_idx < params.prefix_len) {
                const size_t kv_base = (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
                k_src = k_pref + kv_base;
                v_src = v_pref + kv_base;
            } else if (key_idx < pref_plus_recall) {
                const uint ri = key_idx - params.prefix_len;
                const uint bi = ri / params.meta_stride;
                const uint b = ri % params.meta_stride;
                const uint blk = meta_sel_blocks[g * params.max_k + bi];
                const size_t row = (size_t)blk * (size_t)params.meta_stride + (size_t)b;
                const size_t kv_base = row * kv_stride + kv_head_off;
                k_src = k_recall_all + kv_base;
                v_src = v_recall_all + kv_base;
            } else {
                const uint q_pos = (q_start + (key_idx - pref_plus_recall)) - linear_base;
                const size_t kv_base = (size_t)q_pos * kv_stride + kv_head_off;
                k_src = k_tok + kv_base;
                v_src = v_tok + kv_base;
            }

            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    partial += q_reg[c] * k_src[d];
                }
            }
            const float score = simd_sum(partial) * params.scale;

            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = v_src[d];
                    }
                }
                sg_active = true;
            } else {
                const float new_max = max(sg_max, score);
                const float rescale = exp(sg_max - new_max);
                const float weight = exp(score - new_max);
                sg_sum = sg_sum * rescale + weight;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = acc[c] * rescale + weight * v_src[d];
                    }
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
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    g_max = any ? max(g_max, tg_max[s]) : tg_max[s];
                    any = true;
                }
            }
            float g_sum = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    float f = exp(tg_max[s] - g_max);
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
                if (d < params.head_dim) {
                    float total = (tg_acc[0][simd_lane] + tg_acc[1][simd_lane]) +
                                  (tg_acc[2][simd_lane] + tg_acc[3][simd_lane]);
                    out[q_base + d] = total * inv_g_sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        float sg_max = -FLT_MAX;
        bool sg_active = false;
        for (uint key_idx = simd_id; key_idx < total_keys; key_idx += 4u) {
            device const float* k_src;
            if (key_idx < params.prefix_len) {
                k_src = k_pref + (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
            } else if (key_idx < pref_plus_recall) {
                const uint ri = key_idx - params.prefix_len;
                const uint bi = ri / params.meta_stride;
                const uint b = ri % params.meta_stride;
                const uint blk = meta_sel_blocks[g * params.max_k + bi];
                const size_t row = (size_t)blk * (size_t)params.meta_stride + (size_t)b;
                k_src = k_recall_all + row * kv_stride + kv_head_off;
            } else {
                const uint q_pos = (q_start + (key_idx - pref_plus_recall)) - linear_base;
                k_src = k_tok + (size_t)q_pos * kv_stride + kv_head_off;
            }
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q[q_base + d] * k_src[d];
            }
            const float score = simd_sum(partial) * params.scale;
            sg_max = sg_active ? max(sg_max, score) : score;
            sg_active = true;
        }
        if (simd_lane == 0u) {
            tg_max[simd_id] = sg_max;
            tg_sum[simd_id] = sg_active ? 1.0f : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float g_max = -FLT_MAX;
            bool any = false;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    g_max = any ? max(g_max, tg_max[s]) : tg_max[s];
                    any = true;
                }
            }
            tg_max[0] = g_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_max = tg_max[0];

        float sg_sum = 0.0f;
        for (uint key_idx = simd_id; key_idx < total_keys; key_idx += 4u) {
            device const float* k_src;
            if (key_idx < params.prefix_len) {
                k_src = k_pref + (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
            } else if (key_idx < pref_plus_recall) {
                const uint ri = key_idx - params.prefix_len;
                const uint bi = ri / params.meta_stride;
                const uint b = ri % params.meta_stride;
                const uint blk = meta_sel_blocks[g * params.max_k + bi];
                const size_t row = (size_t)blk * (size_t)params.meta_stride + (size_t)b;
                k_src = k_recall_all + row * kv_stride + kv_head_off;
            } else {
                const uint q_pos = (q_start + (key_idx - pref_plus_recall)) - linear_base;
                k_src = k_tok + (size_t)q_pos * kv_stride + kv_head_off;
            }
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q[q_base + d] * k_src[d];
            }
            sg_sum += exp(simd_sum(partial) * params.scale - g_max);
        }
        if (simd_lane == 0u) {
            tg_sum[simd_id] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float g_sum = (tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3]);
            tg_sum[0] = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_g_sum = tg_sum[0];

        for (uint d_base = 0u; d_base < params.head_dim; d_base += 32u) {
            const uint d = d_base + simd_lane;
            float val_acc = 0.0f;
            for (uint key_idx = simd_id; key_idx < total_keys; key_idx += 4u) {
                device const float* k_src;
                device const float* v_src;
                if (key_idx < params.prefix_len) {
                    const size_t kv_base = (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
                    k_src = k_pref + kv_base;
                    v_src = v_pref + kv_base;
                } else if (key_idx < pref_plus_recall) {
                    const uint ri = key_idx - params.prefix_len;
                    const uint bi = ri / params.meta_stride;
                    const uint b = ri % params.meta_stride;
                    const uint blk = meta_sel_blocks[g * params.max_k + bi];
                    const size_t row = (size_t)blk * (size_t)params.meta_stride + (size_t)b;
                    const size_t kv_base = row * kv_stride + kv_head_off;
                    k_src = k_recall_all + kv_base;
                    v_src = v_recall_all + kv_base;
                } else {
                    const uint q_pos = q_start + (key_idx - pref_plus_recall);
                    const size_t kv_base = (size_t)q_pos * kv_stride + kv_head_off;
                    k_src = k_tok + kv_base;
                    v_src = v_tok + kv_base;
                }
                float partial = 0.0f;
                for (uint dd = simd_lane; dd < params.head_dim; dd += 32u) {
                    partial += q[q_base + dd] * k_src[dd];
                }
                const float prob = exp(simd_sum(partial) * params.scale - g_max) * inv_g_sum;
                if (d < params.head_dim) {
                    val_acc += prob * v_src[d];
                }
            }
            tg_acc[simd_id][simd_lane] = val_acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u && d < params.head_dim) {
                out[q_base + d] = (tg_acc[0][simd_lane] + tg_acc[1][simd_lane]) +
                                  (tg_acc[2][simd_lane] + tg_acc[3][simd_lane]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}


// ---------------------------------------------------------------------------
// 26. Lightning Indexer Causal ReLU-Dot Scoring (ADR-0007, DeepSeek-V3.2 DSA)
//     Grid: (k_len, q_len, 1). Computes strictly causal routing scores:
//     I[q_idx, k_idx] = sum_{h=0}^{H_idx-1} w_head[h] * ReLU(dot(q_h, k_h) * scale)
//     for k_idx <= q_pos_offset + q_idx, and 0.0f otherwise.
// ---------------------------------------------------------------------------

kernel void lightning_indexer_scores_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* w_head [[buffer(2)]],
    device float* out_scores [[buffer(3)]],
    constant LightningIndexerParams& params [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint k_idx = gid.x;
    const uint q_idx = gid.y;
    if (k_idx >= params.k_len || q_idx >= params.q_len) {
        return;
    }
    const size_t out_idx = (size_t)q_idx * (size_t)params.out_stride + (size_t)k_idx;
    const uint q_global = params.q_pos_offset + q_idx;
    if (k_idx > q_global) {
        out_scores[out_idx] = 0.0f;
        return;
    }
    const uint d_idx = params.n_heads * params.head_dim;
    device const float* q_row = q + (size_t)q_idx * (size_t)d_idx;
    device const float* k_row = k + (size_t)k_idx * (size_t)d_idx;
    float score = 0.0f;
    for (uint h = 0u; h < params.n_heads; ++h) {
        const uint base = h * params.head_dim;
        float dot = 0.0f;
        for (uint d = 0u; d < params.head_dim; ++d) {
            dot += q_row[base + d] * k_row[base + d];
        }
        const float scaled = dot * params.scale;
        if (scaled > 0.0f) {
            score += w_head[h] * scaled;
        }
    }
    out_scores[out_idx] = score;
}

// ---------------------------------------------------------------------------
// 27. Shared Two-Pass Split-K FlashDecoding for q_len == 1 Decode (FP32 & INT8 KV)
//     Pass 1 partitions 0..valid_kv across `num_splits` KV splits so `n_heads * num_splits`
//     saturates all Apple Silicon GPU cores even for GQA models (e.g. 9-head 135M, 15-head 360M).
//     Each split writes exact online-softmax stats `(m_s, l_s)` and unnormalized `u_s[d]`.
//     Pass 2 performs exact log-sum-exp reduction across splits 0..num_splits-1 into `out`.
// ---------------------------------------------------------------------------

kernel void causal_sdpa_splitk_part_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* partial_max [[buffer(3)]],
    device float* partial_sum [[buffer(4)]],
    device float* partial_out [[buffer(5)]],
    constant CausalSdpaSplitKParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint head = tg_id.x;
    const uint split_idx = tg_id.y;
    if (head >= params.n_heads || split_idx >= params.num_splits || params.num_splits == 0u) {
        return;
    }

    const uint valid_kv = min(params.kv_len, params.q_pos_offset + 1u);
    const ulong chunk = (valid_kv == 0u) ? 0ul : (((ulong)valid_kv + (ulong)params.num_splits - 1ul) / (ulong)params.num_splits);
    const ulong split_start_ul = (ulong)split_idx * chunk;
    const ulong split_end_ul = min((ulong)valid_kv, split_start_ul + chunk);

    const size_t meta_idx = (size_t)head * (size_t)params.num_splits + (size_t)split_idx;
    const size_t out_base = meta_idx * (size_t)params.head_dim;

    if (split_start_ul >= split_end_ul) {
        if (tid == 0u) {
            partial_max[meta_idx] = -FLT_MAX;
            partial_sum[meta_idx] = 0.0f;
        }
        for (uint d = tid; d < params.head_dim; d += tg_size.x) {
            partial_out[out_base + d] = 0.0f;
        }
        return;
    }

    const uint split_start = (uint)split_start_ul;
    const uint split_end = (uint)split_end_ul;
    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;

    const size_t q_base = (size_t)head * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;

    threadgroup float tg_max[4];
    threadgroup float tg_sum[4];
    threadgroup float tg_factor[4];
    threadgroup float tg_acc[4][32];

    if (params.head_dim <= 256u) {
        const uint num_chunks = (params.head_dim + 31u) >> 5;
        float q_reg[8];
        float acc[8];

        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            q_reg[c] = (d < params.head_dim) ? q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }

        float sg_max = -FLT_MAX;
        float sg_sum = 0.0f;
        bool sg_active = false;

        for (uint k_pos = split_start + simd_id; k_pos < split_end; k_pos += 4u) {
            const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;

            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    partial += q_reg[c] * k_cache[kv_base + d];
                }
            }
            const float score = simd_sum(partial) * params.scale;

            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = v_cache[kv_base + d];
                    }
                }
                sg_active = true;
            } else {
                const float new_max = max(sg_max, score);
                const float rescale = exp(sg_max - new_max);
                const float weight = exp(score - new_max);
                sg_sum = sg_sum * rescale + weight;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = acc[c] * rescale + weight * v_cache[kv_base + d];
                    }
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
            float s_max = -FLT_MAX;
            bool any = false;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    s_max = any ? max(s_max, tg_max[s]) : tg_max[s];
                    any = true;
                }
            }
            float s_sum = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    float f = exp(tg_max[s] - s_max);
                    tg_factor[s] = f;
                    s_sum += tg_sum[s] * f;
                } else {
                    tg_factor[s] = 0.0f;
                }
            }
            partial_max[meta_idx] = s_max;
            partial_sum[meta_idx] = s_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float my_factor = tg_factor[simd_id];
        for (uint c = 0u; c < num_chunks; ++c) {
            tg_acc[simd_id][simd_lane] = acc[c] * my_factor;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    partial_out[out_base + d] =
                        (tg_acc[0][simd_lane] + tg_acc[1][simd_lane]) +
                        (tg_acc[2][simd_lane] + tg_acc[3][simd_lane]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        float sg_max = -FLT_MAX;
        bool sg_active = false;
        for (uint k_pos = split_start + simd_id; k_pos < split_end; k_pos += 4u) {
            const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q[q_base + d] * k_cache[kv_base + d];
            }
            const float score = simd_sum(partial) * params.scale;
            sg_max = sg_active ? max(sg_max, score) : score;
            sg_active = true;
        }
        if (simd_lane == 0u) {
            tg_max[simd_id] = sg_max;
            tg_sum[simd_id] = sg_active ? 1.0f : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float s_max = -FLT_MAX;
            bool any = false;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    s_max = any ? max(s_max, tg_max[s]) : tg_max[s];
                    any = true;
                }
            }
            tg_max[0] = s_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float s_max = tg_max[0];

        float sg_sum = 0.0f;
        for (uint k_pos = split_start + simd_id; k_pos < split_end; k_pos += 4u) {
            const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q[q_base + d] * k_cache[kv_base + d];
            }
            sg_sum += exp(simd_sum(partial) * params.scale - s_max);
        }
        if (simd_lane == 0u) {
            tg_sum[simd_id] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            const float s_sum = (tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3]);
            partial_max[meta_idx] = s_max;
            partial_sum[meta_idx] = s_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint d_base = 0u; d_base < params.head_dim; d_base += 32u) {
            const uint d = d_base + simd_lane;
            float val_acc = 0.0f;
            for (uint k_pos = split_start + simd_id; k_pos < split_end; k_pos += 4u) {
                const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
                float partial = 0.0f;
                for (uint dd = simd_lane; dd < params.head_dim; dd += 32u) {
                    partial += q[q_base + dd] * k_cache[kv_base + dd];
                }
                const float w = exp(simd_sum(partial) * params.scale - s_max);
                if (d < params.head_dim) {
                    val_acc += w * v_cache[kv_base + d];
                }
            }
            tg_acc[simd_id][simd_lane] = val_acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u && d < params.head_dim) {
                partial_out[out_base + d] =
                    (tg_acc[0][simd_lane] + tg_acc[1][simd_lane]) +
                    (tg_acc[2][simd_lane] + tg_acc[3][simd_lane]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void causal_sdpa_splitk_kv_i8_part_f32(
    device const float* q [[buffer(0)]],
    device const char* k_cache_i8 [[buffer(1)]],
    device const char* v_cache_i8 [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device float* partial_max [[buffer(5)]],
    device float* partial_sum [[buffer(6)]],
    device float* partial_out [[buffer(7)]],
    constant CausalSdpaSplitKParams& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint head = tg_id.x;
    const uint split_idx = tg_id.y;
    if (head >= params.n_heads || split_idx >= params.num_splits || params.num_splits == 0u) {
        return;
    }

    const uint valid_kv = min(params.kv_len, params.q_pos_offset + 1u);
    const ulong chunk = (valid_kv == 0u) ? 0ul : (((ulong)valid_kv + (ulong)params.num_splits - 1ul) / (ulong)params.num_splits);
    const ulong split_start_ul = (ulong)split_idx * chunk;
    const ulong split_end_ul = min((ulong)valid_kv, split_start_ul + chunk);

    const size_t meta_idx = (size_t)head * (size_t)params.num_splits + (size_t)split_idx;
    const size_t out_base = meta_idx * (size_t)params.head_dim;

    if (split_start_ul >= split_end_ul) {
        if (tid == 0u) {
            partial_max[meta_idx] = -FLT_MAX;
            partial_sum[meta_idx] = 0.0f;
        }
        for (uint d = tid; d < params.head_dim; d += tg_size.x) {
            partial_out[out_base + d] = 0.0f;
        }
        return;
    }

    const uint split_start = (uint)split_start_ul;
    const uint split_end = (uint)split_end_ul;
    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;

    const size_t q_base = (size_t)head * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;

    threadgroup float tg_max[4];
    threadgroup float tg_sum[4];
    threadgroup float tg_factor[4];
    threadgroup float tg_acc[4][32];

    if (params.head_dim <= 256u) {
        const uint num_chunks = (params.head_dim + 31u) >> 5;
        float q_reg[8];
        float acc[8];

        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            q_reg[c] = (d < params.head_dim) ? q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }

        float sg_max = -FLT_MAX;
        float sg_sum = 0.0f;
        bool sg_active = false;

        for (uint k_pos = split_start + simd_id; k_pos < split_end; k_pos += 4u) {
            const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
            const size_t scale_idx = (size_t)k_pos * (size_t)params.n_kv_heads + (size_t)kv_head;
            const float ks = k_scales[scale_idx];
            const float vs = v_scales[scale_idx];

            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    partial += q_reg[c] * float(k_cache_i8[kv_base + d]);
                }
            }
            const float score = simd_sum(partial) * ks * params.scale;

            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = vs * float(v_cache_i8[kv_base + d]);
                    }
                }
                sg_active = true;
            } else {
                const float new_max = max(sg_max, score);
                const float rescale = exp(sg_max - new_max);
                const float weight = exp(score - new_max);
                const float v_weight = weight * vs;
                sg_sum = sg_sum * rescale + weight;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = acc[c] * rescale + v_weight * float(v_cache_i8[kv_base + d]);
                    }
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
            float s_max = -FLT_MAX;
            bool any = false;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    s_max = any ? max(s_max, tg_max[s]) : tg_max[s];
                    any = true;
                }
            }
            float s_sum = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    float f = exp(tg_max[s] - s_max);
                    tg_factor[s] = f;
                    s_sum += tg_sum[s] * f;
                } else {
                    tg_factor[s] = 0.0f;
                }
            }
            partial_max[meta_idx] = s_max;
            partial_sum[meta_idx] = s_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float my_factor = tg_factor[simd_id];
        for (uint c = 0u; c < num_chunks; ++c) {
            tg_acc[simd_id][simd_lane] = acc[c] * my_factor;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    partial_out[out_base + d] =
                        (tg_acc[0][simd_lane] + tg_acc[1][simd_lane]) +
                        (tg_acc[2][simd_lane] + tg_acc[3][simd_lane]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        float sg_max = -FLT_MAX;
        bool sg_active = false;
        for (uint k_pos = split_start + simd_id; k_pos < split_end; k_pos += 4u) {
            const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
            const size_t scale_idx = (size_t)k_pos * (size_t)params.n_kv_heads + (size_t)kv_head;
            const float ks = k_scales[scale_idx];
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q[q_base + d] * float(k_cache_i8[kv_base + d]);
            }
            const float score = simd_sum(partial) * ks * params.scale;
            sg_max = sg_active ? max(sg_max, score) : score;
            sg_active = true;
        }
        if (simd_lane == 0u) {
            tg_max[simd_id] = sg_max;
            tg_sum[simd_id] = sg_active ? 1.0f : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float s_max = -FLT_MAX;
            bool any = false;
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_sum[s] > 0.0f) {
                    s_max = any ? max(s_max, tg_max[s]) : tg_max[s];
                    any = true;
                }
            }
            tg_max[0] = s_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float s_max = tg_max[0];

        float sg_sum = 0.0f;
        for (uint k_pos = split_start + simd_id; k_pos < split_end; k_pos += 4u) {
            const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
            const size_t scale_idx = (size_t)k_pos * (size_t)params.n_kv_heads + (size_t)kv_head;
            const float ks = k_scales[scale_idx];
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q[q_base + d] * float(k_cache_i8[kv_base + d]);
            }
            sg_sum += exp(simd_sum(partial) * ks * params.scale - s_max);
        }
        if (simd_lane == 0u) {
            tg_sum[simd_id] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            const float s_sum = (tg_sum[0] + tg_sum[1]) + (tg_sum[2] + tg_sum[3]);
            partial_max[meta_idx] = s_max;
            partial_sum[meta_idx] = s_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint d_base = 0u; d_base < params.head_dim; d_base += 32u) {
            const uint d = d_base + simd_lane;
            float val_acc = 0.0f;
            for (uint k_pos = split_start + simd_id; k_pos < split_end; k_pos += 4u) {
                const size_t kv_base = (size_t)k_pos * kv_stride + kv_head_off;
                const size_t scale_idx = (size_t)k_pos * (size_t)params.n_kv_heads + (size_t)kv_head;
                const float ks = k_scales[scale_idx];
                const float vs = v_scales[scale_idx];
                float partial = 0.0f;
                for (uint dd = simd_lane; dd < params.head_dim; dd += 32u) {
                    partial += q[q_base + dd] * float(k_cache_i8[kv_base + dd]);
                }
                const float w = exp(simd_sum(partial) * ks * params.scale - s_max);
                if (d < params.head_dim) {
                    val_acc += w * (vs * float(v_cache_i8[kv_base + d]));
                }
            }
            tg_acc[simd_id][simd_lane] = val_acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u && d < params.head_dim) {
                partial_out[out_base + d] =
                    (tg_acc[0][simd_lane] + tg_acc[1][simd_lane]) +
                    (tg_acc[2][simd_lane] + tg_acc[3][simd_lane]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void causal_sdpa_splitk_reduce_f32(
    device const float* partial_max [[buffer(0)]],
    device const float* partial_sum [[buffer(1)]],
    device const float* partial_out [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant CausalSdpaSplitKParams& params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const uint head = tg_id;
    if (head >= params.n_heads) {
        return;
    }

    const size_t meta_base = (size_t)head * (size_t)params.num_splits;
    const size_t out_base = (size_t)head * (size_t)params.head_dim;

    threadgroup float tg_scalars[2]; // [0] = g_max, [1] = inv_g_sum
    threadgroup float tg_w[64];

    if (tid == 0u) {
        float g_max = -FLT_MAX;
        bool any = false;
        for (uint s = 0u; s < params.num_splits; ++s) {
            if (partial_sum[meta_base + (size_t)s] > 0.0f) {
                const float m_s = partial_max[meta_base + (size_t)s];
                g_max = any ? max(g_max, m_s) : m_s;
                any = true;
            }
        }
        if (!any) {
            tg_scalars[0] = -FLT_MAX;
            tg_scalars[1] = 0.0f;
        } else {
            float g_sum = 0.0f;
            for (uint s = 0u; s < params.num_splits; ++s) {
                const float l_s = partial_sum[meta_base + (size_t)s];
                const float w_s = (l_s > 0.0f) ? exp(partial_max[meta_base + (size_t)s] - g_max) : 0.0f;
                if (s < 64u) {
                    tg_w[s] = w_s;
                }
                g_sum += l_s * w_s;
            }
            tg_scalars[0] = g_max;
            tg_scalars[1] = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g_max = tg_scalars[0];
    const float inv_g_sum = tg_scalars[1];
    if (inv_g_sum == 0.0f) {
        for (uint d = tid; d < params.head_dim; d += tg_size) {
            out[out_base + d] = 0.0f;
        }
        return;
    }

    for (uint d = tid; d < params.head_dim; d += tg_size) {
        float acc = 0.0f;
        for (uint s = 0u; s < params.num_splits; ++s) {
            float w_s;
            if (s < 64u) {
                w_s = tg_w[s];
            } else {
                const float l_s = partial_sum[meta_base + (size_t)s];
                w_s = (l_s > 0.0f) ? exp(partial_max[meta_base + (size_t)s] - g_max) : 0.0f;
            }
            if (w_s > 0.0f) {
                acc += partial_out[(meta_base + (size_t)s) * (size_t)params.head_dim + (size_t)d] * w_s;
            }
        }
        out[out_base + d] = acc * inv_g_sum;
    }
}

// ---------------------------------------------------------------------------
// 29. Two-stage GPU Greedy Argmax (FP32 -> u32 token ID)
//     Exact CPU Sampler.sampleGreedy semantics:
//       - Deterministic lowest token-ID tie-breaking (`v > best || (v == best && idx < best_i)`)
//       - Exact non-finite detection: if ANY logit is NaN or +/-Inf, outputs 0xFFFFFFFFu
//         so the host raises `error.NonFiniteLogits`.
//     Stage 1: `num_blocks <= 64` threadgroups of 256 threads (8 SIMD-groups)
//     Stage 2: 1 threadgroup of 64 threads (2 SIMD-groups) -> writes 1 x u32 `out_tok[0]`.
// ---------------------------------------------------------------------------

constant uint ARGMAX_EMPTY_IDX = 0xFFFFFFFFu;
constant uint ARGMAX_NON_FINITE_IDX = 0xFFFFFFFEu;

kernel void argmax_stage1_f32(
    device const float* logits [[buffer(0)]],
    device float* block_vals [[buffer(1)]],
    device uint* block_idxs [[buffer(2)]],
    constant ArgmaxParams& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint blk = tg_id.x;
    const uint row = tg_id.y;
    if (blk >= params.num_blocks) {
        return;
    }

    device const float* row_logits = logits + (size_t)row * (size_t)params.count;

    float best_v = -INFINITY;
    uint best_i = ARGMAX_EMPTY_IDX;
    uint non_finite = 0u;

    const uint stride = params.num_blocks * 256u;
    for (uint idx = blk * 256u + tid; idx < params.count; idx += stride) {
        const float v = row_logits[idx];
        if (!isfinite(v)) {
            non_finite = 1u;
        } else if (best_i == ARGMAX_EMPTY_IDX || v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
        const float ov = simd_shuffle_down(best_v, offset);
        const uint oi = simd_shuffle_down(best_i, offset);
        const uint onf = simd_shuffle_down(non_finite, offset);
        non_finite |= onf;
        if (oi != ARGMAX_EMPTY_IDX) {
            if (best_i == ARGMAX_EMPTY_IDX || ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
    }

    threadgroup float sg_val[8];
    threadgroup uint sg_idx[8];
    threadgroup uint sg_nf[8];

    if (simd_lane == 0u) {
        sg_val[simd_id] = best_v;
        sg_idx[simd_id] = best_i;
        sg_nf[simd_id] = non_finite;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float bv = (simd_lane < 8u) ? sg_val[simd_lane] : -INFINITY;
        uint bi = (simd_lane < 8u) ? sg_idx[simd_lane] : ARGMAX_EMPTY_IDX;
        uint bnf = (simd_lane < 8u) ? sg_nf[simd_lane] : 0u;

        for (ushort offset = 4u; offset > 0u; offset >>= 1u) {
            const float ov = simd_shuffle_down(bv, offset);
            const uint oi = simd_shuffle_down(bi, offset);
            const uint onf = simd_shuffle_down(bnf, offset);
            bnf |= onf;
            if (oi != ARGMAX_EMPTY_IDX) {
                if (bi == ARGMAX_EMPTY_IDX || ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
        }

        if (simd_lane == 0u) {
            const size_t out_off = (size_t)row * (size_t)params.num_blocks + (size_t)blk;
            block_vals[out_off] = bv;
            block_idxs[out_off] = (bnf != 0u) ? ARGMAX_NON_FINITE_IDX : bi;
        }
    }
}

kernel void argmax_stage2_f32(
    device const float* block_vals [[buffer(0)]],
    device const uint* block_idxs [[buffer(1)]],
    device uint* out_tok [[buffer(2)]],
    constant ArgmaxParams& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_id.y;
    const size_t row_blk_base = (size_t)row * (size_t)params.num_blocks;

    float best_v = -INFINITY;
    uint best_i = ARGMAX_EMPTY_IDX;
    uint non_finite = 0u;

    if (tid < params.num_blocks) {
        const uint bi = block_idxs[row_blk_base + tid];
        if (bi == ARGMAX_NON_FINITE_IDX) {
            non_finite = 1u;
        } else if (bi != ARGMAX_EMPTY_IDX) {
            best_v = block_vals[row_blk_base + tid];
            best_i = bi;
        }
    }

    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
        const float ov = simd_shuffle_down(best_v, offset);
        const uint oi = simd_shuffle_down(best_i, offset);
        const uint onf = simd_shuffle_down(non_finite, offset);
        non_finite |= onf;
        if (oi != ARGMAX_EMPTY_IDX) {
            if (best_i == ARGMAX_EMPTY_IDX || ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
    }

    threadgroup float sg_val[2];
    threadgroup uint sg_idx[2];
    threadgroup uint sg_nf[2];

    if (simd_lane == 0u) {
        sg_val[simd_id] = best_v;
        sg_idx[simd_id] = best_i;
        sg_nf[simd_id] = non_finite;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = sg_val[0];
        uint bi = sg_idx[0];
        uint bnf = sg_nf[0] | sg_nf[1];
        const float ov = sg_val[1];
        const uint oi = sg_idx[1];
        if (oi != ARGMAX_EMPTY_IDX) {
            if (bi == ARGMAX_EMPTY_IDX || ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        out_tok[row] = (bnf != 0u || bi == ARGMAX_EMPTY_IDX) ? ARGMAX_EMPTY_IDX : bi;
    }
}

// ---------------------------------------------------------------------------
// 30. Fused Residual Add + RMSNorm (FP32 -> FP32 sum + FP32 normed)
//     Computes out_sum[r, d] = a[r, d] + b[r, d] and out_normed[r, d] = rmsnorm(out_sum[r, :])
//     in ONE pass, keeping up to 8 elements/thread in registers (covers dim <= 2048 at tg=256).
// ---------------------------------------------------------------------------

kernel void residual_add_rmsnorm_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device float* out_sum [[buffer(3)]],
    device float* out_normed [[buffer(4)]],
    constant RmsNormParams& params [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    if (tg_id >= params.rows) {
        return;
    }

    threadgroup float sg_partials[32];

    const size_t row_off = (size_t)tg_id * (size_t)params.dim;
    device const float* a_row = a + row_off;
    device const float* b_row = b + row_off;
    device float* sum_row = out_sum + row_off;
    device float* norm_row = out_normed + row_off;

    float reg_vals[8];
    const bool fits_regs = (params.dim <= tg_size * 8u);

    float local_sq = 0.0f;
    if (fits_regs) {
        uint reg_i = 0u;
        for (uint d = tid; d < params.dim; d += tg_size, ++reg_i) {
            const float v = a_row[d] + b_row[d];
            reg_vals[reg_i] = v;
            sum_row[d] = v;
            local_sq += v * v;
        }
    } else {
        for (uint d = tid; d < params.dim; d += tg_size) {
            const float v = a_row[d] + b_row[d];
            sum_row[d] = v;
            local_sq += v * v;
        }
    }

    const float sg_sum = simd_sum(local_sq);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        const float total_sq = simd_sum(lane_val);
        if (simd_lane == 0u) {
            const float mean_sq = total_sq / float(params.dim);
            sg_partials[0] = 1.0f / sqrt(mean_sq + params.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_partials[0];
    if (fits_regs) {
        uint reg_i = 0u;
        for (uint d = tid; d < params.dim; d += tg_size, ++reg_i) {
            norm_row[d] = reg_vals[reg_i] * inv_rms * weight[d];
        }
    } else {
        for (uint d = tid; d < params.dim; d += tg_size) {
            norm_row[d] = sum_row[d] * inv_rms * weight[d];
        }
    }
}

// ---------------------------------------------------------------------------
// 31. Fused RMSNorm -> FP16 (for M5+ NAX W8A16 prefill)
// ---------------------------------------------------------------------------

kernel void rmsnorm_f32_to_f16(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device half* out_f16 [[buffer(2)]],
    constant RmsNormParams& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    if (tg_id >= params.rows) {
        return;
    }

    threadgroup float sg_partials[32];

    const size_t row_off = (size_t)tg_id * (size_t)params.dim;
    device const float* x_row = x + row_off;
    device half* out_row = out_f16 + row_off;

    float reg_vals[8];
    const bool fits_regs = (params.dim <= tg_size * 8u);

    float local_sq = 0.0f;
    if (fits_regs) {
        uint reg_i = 0u;
        for (uint d = tid; d < params.dim; d += tg_size, ++reg_i) {
            const float v = x_row[d];
            reg_vals[reg_i] = v;
            local_sq += v * v;
        }
    } else {
        for (uint d = tid; d < params.dim; d += tg_size) {
            const float v = x_row[d];
            local_sq += v * v;
        }
    }

    const float sg_sum = simd_sum(local_sq);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        const float total_sq = simd_sum(lane_val);
        if (simd_lane == 0u) {
            const float mean_sq = total_sq / float(params.dim);
            sg_partials[0] = 1.0f / sqrt(mean_sq + params.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_partials[0];
    if (fits_regs) {
        uint reg_i = 0u;
        for (uint d = tid; d < params.dim; d += tg_size, ++reg_i) {
            out_row[d] = half(reg_vals[reg_i] * inv_rms * weight[d]);
        }
    } else {
        for (uint d = tid; d < params.dim; d += tg_size) {
            out_row[d] = half(x_row[d] * inv_rms * weight[d]);
        }
    }
}

// ---------------------------------------------------------------------------
// 32. Fused Residual Add + RMSNorm -> FP32 sum + FP16 normed (for M5+ NAX W8A16 prefill)
// ---------------------------------------------------------------------------

kernel void residual_add_rmsnorm_f32_to_f16(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device float* out_sum [[buffer(3)]],
    device half* out_normed_f16 [[buffer(4)]],
    constant RmsNormParams& params [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    if (tg_id >= params.rows) {
        return;
    }

    threadgroup float sg_partials[32];

    const size_t row_off = (size_t)tg_id * (size_t)params.dim;
    device const float* a_row = a + row_off;
    device const float* b_row = b + row_off;
    device float* sum_row = out_sum + row_off;
    device half* norm_row = out_normed_f16 + row_off;

    float reg_vals[8];
    const bool fits_regs = (params.dim <= tg_size * 8u);

    float local_sq = 0.0f;
    if (fits_regs) {
        uint reg_i = 0u;
        for (uint d = tid; d < params.dim; d += tg_size, ++reg_i) {
            const float v = a_row[d] + b_row[d];
            reg_vals[reg_i] = v;
            sum_row[d] = v;
            local_sq += v * v;
        }
    } else {
        for (uint d = tid; d < params.dim; d += tg_size) {
            const float v = a_row[d] + b_row[d];
            sum_row[d] = v;
            local_sq += v * v;
        }
    }

    const float sg_sum = simd_sum(local_sq);
    if (simd_lane == 0u) {
        sg_partials[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float lane_val = (simd_lane < simd_groups) ? sg_partials[simd_lane] : 0.0f;
        const float total_sq = simd_sum(lane_val);
        if (simd_lane == 0u) {
            const float mean_sq = total_sq / float(params.dim);
            sg_partials[0] = 1.0f / sqrt(mean_sq + params.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_partials[0];
    if (fits_regs) {
        uint reg_i = 0u;
        for (uint d = tid; d < params.dim; d += tg_size, ++reg_i) {
            norm_row[d] = half(reg_vals[reg_i] * inv_rms * weight[d]);
        }
    } else {
        for (uint d = tid; d < params.dim; d += tg_size) {
            norm_row[d] = half(sum_row[d] * inv_rms * weight[d]);
        }
    }
}

// ---------------------------------------------------------------------------
// 33. Fused SwiGLU Gating -> FP16 (eliminates intermediate FP32 write+read before W_down NAX)
// ---------------------------------------------------------------------------

kernel void silu_mul_f32_to_f16(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device half* out_f16 [[buffer(2)]],
    constant ElementwiseParams& params [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < params.count) {
        const float g = gate[gid];
        const float silu_g = g / (1.0f + exp(-g));
        out_f16[gid] = half(silu_g * up[gid]);
    }
}

// ---------------------------------------------------------------------------
// 34. Fused Q/K RoPE + SWA Ring KV Append (eliminates 2 dispatches + 1 barrier per layer)
//     Grid: (half_dim, n_heads + n_kv_heads, seq_len)
//     - head_idx < n_heads: applies RoPE in-place to Q
//     - head_idx >= n_heads: rotates K and writes rotated K + V directly to ring slot
// ---------------------------------------------------------------------------

kernel void rope_qk_swa_ring_append_f32(
    device float* q [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device float* k_ring [[buffer(3)]],
    device float* v_ring [[buffer(4)]],
    constant RopeQkKvParams& params [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint half_dim = params.head_dim >> 1;
    const uint eff_rot = (params.rotary_dim == 0u || params.rotary_dim >= params.head_dim) ? params.head_dim : params.rotary_dim;
    const uint half_rot = eff_rot >> 1;
    const uint pair_idx = gid.x;
    const uint head_idx = gid.y;
    const uint seq_idx = gid.z;
    const uint total_heads = params.n_heads + params.n_kv_heads;

    if (pair_idx >= half_dim || head_idx >= total_heads || seq_idx >= params.seq_len) {
        return;
    }

    const bool in_rot = (pair_idx < half_rot);
    const bool do_rot = (params.rope_stride > 0.0f) && in_rot;
    const uint d0 = in_rot ? pair_idx : (eff_rot + (pair_idx - half_rot));
    const uint d1 = in_rot ? (pair_idx + half_rot) : (d0 + (half_dim - half_rot));

    float cos_a = 1.0f;
    float sin_a = 0.0f;
    if (do_rot) {
        const float pos = float(params.rope_pos_offset + seq_idx);
        const float exponent = float(2u * pair_idx) / float(eff_rot);
        const float base_inv_freq = 1.0f / pow(params.rope_theta, exponent);
        const float inv_freq = nyquist_stride_inv_freq(base_inv_freq, params.rope_stride);
        const float angle = pos * inv_freq;
        cos_a = cos(angle);
        sin_a = sin(angle);
    }

    if (head_idx < params.n_heads) {
        if (do_rot) {
            const size_t base = ((size_t)seq_idx * (size_t)params.n_heads + (size_t)head_idx) * (size_t)params.head_dim;
            const float x0 = q[base + d0];
            const float x1 = q[base + d1];
            q[base + d0] = x0 * cos_a - x1 * sin_a;
            q[base + d1] = x0 * sin_a + x1 * cos_a;
        }
    } else {
        const uint kv_h = head_idx - params.n_heads;
        const uint slot = (params.kv_pos_offset + seq_idx) % params.kv_cap;
        const size_t src_base = ((size_t)seq_idx * (size_t)params.n_kv_heads + (size_t)kv_h) * (size_t)params.head_dim;
        const size_t dst_base = ((size_t)slot * (size_t)params.n_kv_heads + (size_t)kv_h) * (size_t)params.head_dim;
        const float k0 = k_in[src_base + d0];
        const float k1 = k_in[src_base + d1];
        k_ring[dst_base + d0] = do_rot ? (k0 * cos_a - k1 * sin_a) : k0;
        k_ring[dst_base + d1] = do_rot ? (k0 * sin_a + k1 * cos_a) : k1;
        v_ring[dst_base + d0] = v_in[src_base + d0];
        v_ring[dst_base + d1] = v_in[src_base + d1];
    }
}

// ---------------------------------------------------------------------------
// 35. Fused Q/K RoPE + Linear FP32 KV Cache Append (enc[2], dec[2], vanilla FP32 KV)
// ---------------------------------------------------------------------------

kernel void rope_qk_kv_append_f32(
    device float* q [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device float* k_cache [[buffer(3)]],
    device float* v_cache [[buffer(4)]],
    constant RopeQkKvParams& params [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint half_dim = params.head_dim >> 1;
    const uint eff_rot = (params.rotary_dim == 0u || params.rotary_dim >= params.head_dim) ? params.head_dim : params.rotary_dim;
    const uint half_rot = eff_rot >> 1;
    const uint pair_idx = gid.x;
    const uint head_idx = gid.y;
    const uint seq_idx = gid.z;
    const uint total_heads = params.n_heads + params.n_kv_heads;

    if (pair_idx >= half_dim || head_idx >= total_heads || seq_idx >= params.seq_len) {
        return;
    }

    const bool in_rot = (pair_idx < half_rot);
    const bool do_rot = (params.rope_stride > 0.0f) && in_rot;
    const uint d0 = in_rot ? pair_idx : (eff_rot + (pair_idx - half_rot));
    const uint d1 = in_rot ? (pair_idx + half_rot) : (d0 + (half_dim - half_rot));

    float cos_a = 1.0f;
    float sin_a = 0.0f;
    if (do_rot) {
        const float pos = float(params.rope_pos_offset + seq_idx);
        const float exponent = float(2u * pair_idx) / float(eff_rot);
        const float base_inv_freq = 1.0f / pow(params.rope_theta, exponent);
        const float inv_freq = nyquist_stride_inv_freq(base_inv_freq, params.rope_stride);
        const float angle = pos * inv_freq;
        cos_a = cos(angle);
        sin_a = sin(angle);
    }

    if (head_idx < params.n_heads) {
        if (do_rot) {
            const size_t base = ((size_t)seq_idx * (size_t)params.n_heads + (size_t)head_idx) * (size_t)params.head_dim;
            const float x0 = q[base + d0];
            const float x1 = q[base + d1];
            q[base + d0] = x0 * cos_a - x1 * sin_a;
            q[base + d1] = x0 * sin_a + x1 * cos_a;
        }
    } else {
        const uint dst_pos = params.kv_pos_offset + seq_idx;
        if (dst_pos >= params.kv_cap) {
            return;
        }
        const uint kv_h = head_idx - params.n_heads;
        const size_t src_base = ((size_t)seq_idx * (size_t)params.n_kv_heads + (size_t)kv_h) * (size_t)params.head_dim;
        const size_t dst_base = ((size_t)dst_pos * (size_t)params.n_kv_heads + (size_t)kv_h) * (size_t)params.head_dim;
        const float k0 = k_in[src_base + d0];
        const float k1 = k_in[src_base + d1];
        k_cache[dst_base + d0] = do_rot ? (k0 * cos_a - k1 * sin_a) : k0;
        k_cache[dst_base + d1] = do_rot ? (k0 * sin_a + k1 * cos_a) : k1;
        v_cache[dst_base + d0] = v_in[src_base + d0];
        v_cache[dst_base + d1] = v_in[src_base + d1];
    }
}

// ---------------------------------------------------------------------------
// 36. Fused Q/K RoPE + Linear Symmetric INT8 KV Cache Append (enc[2], vanilla kv-i8)
//     Grid: (n_heads + n_kv_heads, seq_len, 1); TG: (32, 1, 1) = 1 SIMD-group per head.
//     Exact 0.0 ULP match to rope_f32(q) + rope_f32(k) + kv_cache_append_i8_f32(k, v).
// ---------------------------------------------------------------------------

kernel void rope_qk_kv_append_i8_f32(
    device float* q [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device char* k_cache_i8 [[buffer(3)]],
    device char* v_cache_i8 [[buffer(4)]],
    device float* k_scales [[buffer(5)]],
    device float* v_scales [[buffer(6)]],
    constant RopeQkKvParams& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    const uint head_idx = tg_id.x;
    const uint seq_idx = tg_id.y;
    const uint total_heads = params.n_heads + params.n_kv_heads;
    if (head_idx >= total_heads || seq_idx >= params.seq_len) {
        return;
    }

    const uint half_dim = params.head_dim >> 1;
    const uint eff_rot = (params.rotary_dim == 0u || params.rotary_dim >= params.head_dim) ? params.head_dim : params.rotary_dim;
    const uint half_rot = eff_rot >> 1;
    const float pos = float(params.rope_pos_offset + seq_idx);
    const bool use_rope = (params.rope_stride > 0.0f);

    if (head_idx < params.n_heads) {
        if (!use_rope) return;
        const size_t base = ((size_t)seq_idx * (size_t)params.n_heads + (size_t)head_idx) * (size_t)params.head_dim;
        for (uint pair_idx = simd_lane; pair_idx < half_rot; pair_idx += 32u) {
            const float exponent = float(2u * pair_idx) / float(eff_rot);
            const float base_inv_freq = 1.0f / pow(params.rope_theta, exponent);
            const float inv_freq = nyquist_stride_inv_freq(base_inv_freq, params.rope_stride);
            const float angle = pos * inv_freq;
            const float cos_a = cos(angle);
            const float sin_a = sin(angle);
            const float x0 = q[base + pair_idx];
            const float x1 = q[base + pair_idx + half_rot];
            q[base + pair_idx] = x0 * cos_a - x1 * sin_a;
            q[base + pair_idx + half_rot] = x0 * sin_a + x1 * cos_a;
        }
        return;
    }

    const uint dst_pos = params.kv_pos_offset + seq_idx;
    if (dst_pos >= params.kv_cap) {
        return;
    }
    const uint kv_h = head_idx - params.n_heads;
    const size_t src_base = ((size_t)seq_idx * (size_t)params.n_kv_heads + (size_t)kv_h) * (size_t)params.head_dim;
    const size_t dst_base = ((size_t)dst_pos * (size_t)params.n_kv_heads + (size_t)kv_h) * (size_t)params.head_dim;
    const size_t scale_idx = (size_t)dst_pos * (size_t)params.n_kv_heads + (size_t)kv_h;

    if (half_dim <= 128u) {
        float rk0[4];
        float rk1[4];
        float rv0[4];
        float rv1[4];
        float local_k_max = 0.0f;
        float local_v_max = 0.0f;
        uint ci = 0u;
        for (uint pair_idx = simd_lane; pair_idx < half_dim; pair_idx += 32u, ++ci) {
            const bool in_rot = (pair_idx < half_rot);
            const uint d0 = in_rot ? pair_idx : (eff_rot + (pair_idx - half_rot));
            const uint d1 = in_rot ? (pair_idx + half_rot) : (d0 + (half_dim - half_rot));
            const float k0 = k_in[src_base + d0];
            const float k1 = k_in[src_base + d1];
            float r0 = k0;
            float r1 = k1;
            if (use_rope && in_rot) {
                const float exponent = float(2u * pair_idx) / float(eff_rot);
                const float base_inv_freq = 1.0f / pow(params.rope_theta, exponent);
                const float inv_freq = nyquist_stride_inv_freq(base_inv_freq, params.rope_stride);
                const float angle = pos * inv_freq;
                const float cos_a = cos(angle);
                const float sin_a = sin(angle);
                r0 = k0 * cos_a - k1 * sin_a;
                r1 = k0 * sin_a + k1 * cos_a;
            }
            const float v0 = v_in[src_base + d0];
            const float v1 = v_in[src_base + d1];
            rk0[ci] = r0;
            rk1[ci] = r1;
            rv0[ci] = v0;
            rv1[ci] = v1;
            local_k_max = max(local_k_max, max(fabs(r0), fabs(r1)));
            local_v_max = max(local_v_max, max(fabs(v0), fabs(v1)));
        }

        const float k_absmax = simd_max(local_k_max);
        const float v_absmax = simd_max(local_v_max);
        const float k_scale = (k_absmax > 0.0f) ? (k_absmax / 127.0f) : 0.0f;
        const float v_scale = (v_absmax > 0.0f) ? (v_absmax / 127.0f) : 0.0f;
        const float k_inv_scale = refract_safe_inv_scale_i8(k_absmax);
        const float v_inv_scale = refract_safe_inv_scale_i8(v_absmax);

        if (simd_lane == 0u) {
            k_scales[scale_idx] = k_scale;
            v_scales[scale_idx] = v_scale;
        }

        ci = 0u;
        for (uint pair_idx = simd_lane; pair_idx < half_dim; pair_idx += 32u, ++ci) {
            const bool in_rot = (pair_idx < half_rot);
            const uint d0 = in_rot ? pair_idx : (eff_rot + (pair_idx - half_rot));
            const uint d1 = in_rot ? (pair_idx + half_rot) : (d0 + (half_dim - half_rot));
            k_cache_i8[dst_base + d0] = (char)clamp(int(round(rk0[ci] * k_inv_scale)), -127, 127);
            k_cache_i8[dst_base + d1] = (char)clamp(int(round(rk1[ci] * k_inv_scale)), -127, 127);
            v_cache_i8[dst_base + d0] = (char)clamp(int(round(rv0[ci] * v_inv_scale)), -127, 127);
            v_cache_i8[dst_base + d1] = (char)clamp(int(round(rv1[ci] * v_inv_scale)), -127, 127);
        }
    } else {
        float local_k_max = 0.0f;
        float local_v_max = 0.0f;
        for (uint pair_idx = simd_lane; pair_idx < half_dim; pair_idx += 32u) {
            const bool in_rot = (pair_idx < half_rot);
            const uint d0 = in_rot ? pair_idx : (eff_rot + (pair_idx - half_rot));
            const uint d1 = in_rot ? (pair_idx + half_rot) : (d0 + (half_dim - half_rot));
            const float k0 = k_in[src_base + d0];
            const float k1 = k_in[src_base + d1];
            float r0 = k0;
            float r1 = k1;
            if (use_rope && in_rot) {
                const float exponent = float(2u * pair_idx) / float(eff_rot);
                const float base_inv_freq = 1.0f / pow(params.rope_theta, exponent);
                const float inv_freq = nyquist_stride_inv_freq(base_inv_freq, params.rope_stride);
                const float angle = pos * inv_freq;
                const float cos_a = cos(angle);
                const float sin_a = sin(angle);
                r0 = k0 * cos_a - k1 * sin_a;
                r1 = k0 * sin_a + k1 * cos_a;
            }
            local_k_max = max(local_k_max, max(fabs(r0), fabs(r1)));
            local_v_max = max(local_v_max, max(fabs(v_in[src_base + d0]), fabs(v_in[src_base + d1])));
        }
        const float k_absmax = simd_max(local_k_max);
        const float v_absmax = simd_max(local_v_max);
        const float k_scale = (k_absmax > 0.0f) ? (k_absmax / 127.0f) : 0.0f;
        const float v_scale = (v_absmax > 0.0f) ? (v_absmax / 127.0f) : 0.0f;
        const float k_inv_scale = refract_safe_inv_scale_i8(k_absmax);
        const float v_inv_scale = refract_safe_inv_scale_i8(v_absmax);

        if (simd_lane == 0u) {
            k_scales[scale_idx] = k_scale;
            v_scales[scale_idx] = v_scale;
        }
        for (uint pair_idx = simd_lane; pair_idx < half_dim; pair_idx += 32u) {
            const bool in_rot = (pair_idx < half_rot);
            const uint d0 = in_rot ? pair_idx : (eff_rot + (pair_idx - half_rot));
            const uint d1 = in_rot ? (pair_idx + half_rot) : (d0 + (half_dim - half_rot));
            const float k0 = k_in[src_base + d0];
            const float k1 = k_in[src_base + d1];
            float r0 = k0;
            float r1 = k1;
            if (use_rope && in_rot) {
                const float exponent = float(2u * pair_idx) / float(eff_rot);
                const float base_inv_freq = 1.0f / pow(params.rope_theta, exponent);
                const float inv_freq = nyquist_stride_inv_freq(base_inv_freq, params.rope_stride);
                const float angle = pos * inv_freq;
                const float cos_a = cos(angle);
                const float sin_a = sin(angle);
                r0 = k0 * cos_a - k1 * sin_a;
                r1 = k0 * sin_a + k1 * cos_a;
            }
            k_cache_i8[dst_base + d0] = (char)clamp(int(round(r0 * k_inv_scale)), -127, 127);
            k_cache_i8[dst_base + d1] = (char)clamp(int(round(r1 * k_inv_scale)), -127, 127);
            v_cache_i8[dst_base + d0] = (char)clamp(int(round(v_in[src_base + d0] * v_inv_scale)), -127, 127);
            v_cache_i8[dst_base + d1] = (char)clamp(int(round(v_in[src_base + d1] * v_inv_scale)), -127, 127);
        }
    }
}

// ---------------------------------------------------------------------------
// 37. Batched Nyquist-Clamped Stride RoPE (forward dir=+1.0f, backward dir=-1.0f)
//     Grid: (half_dim, n_heads, batch_size * seq_len)
// ---------------------------------------------------------------------------

kernel void batched_rope_stride_f32(
    device float* data [[buffer(0)]],
    constant BatchedRopeStrideParams& params [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint half_dim = params.head_dim >> 1;
    const uint pair_idx = gid.x;
    const uint head_idx = gid.y;
    const uint row_idx = gid.z;
    const uint total_rows = params.batch_size * params.seq_len;

    if (pair_idx >= half_dim || head_idx >= params.n_heads || row_idx >= total_rows) {
        return;
    }
    if (params.rope_stride <= 0.0f) {
        return;
    }

    const uint seq_idx = row_idx % params.seq_len;
    const float pos = float(params.pos_offset + seq_idx);
    const float exponent = float(2u * pair_idx) / float(params.head_dim);
    const float base_inv_freq = 1.0f / pow(params.rope_theta, exponent);
    const float inv_freq = nyquist_stride_inv_freq(base_inv_freq, params.rope_stride);
    const float angle = pos * inv_freq * params.dir;
    const float cos_a = cos(angle);
    const float sin_a = sin(angle);

    const size_t base = ((size_t)row_idx * (size_t)params.n_heads + (size_t)head_idx) * (size_t)params.head_dim;
    const float x0 = data[base + pair_idx];
    const float x1 = data[base + pair_idx + half_dim];
    data[base + pair_idx] = x0 * cos_a - x1 * sin_a;
    data[base + pair_idx + half_dim] = x0 * sin_a + x1 * cos_a;
}

// ---------------------------------------------------------------------------
// 38. Scaled Vector Add (dst[i] += alpha * src[i]) for LoRA residual injection
// ---------------------------------------------------------------------------

kernel void axpy_f32(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant AxpyParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < params.count) {
        dst[gid] += params.alpha * src[gid];
    }
}

// ---------------------------------------------------------------------------
// 39. P2-G6: Post-RoPE KV Block Mean Summarizer (Contiguous Prefill or SWA Ring)
//     Grid: (n_kv_heads * head_dim, num_blocks, 1)
// ---------------------------------------------------------------------------

kernel void summarize_kv_blocks_f32(
    device const float* k_src [[buffer(0)]],
    device const float* v_src [[buffer(1)]],
    device float* k_bg [[buffer(2)]],
    device float* v_bg [[buffer(3)]],
    constant SummarizeKvBlocksParams& params [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint kv_stride = params.n_kv_heads * params.head_dim;
    const uint col = gid.x;
    const uint b = gid.y;
    if (col >= kv_stride || b >= params.num_blocks) {
        return;
    }

    const uint base_pos = params.start_tok_pos + b * params.block_size;
    const float inv_b = 1.0f / float(params.block_size);
    float sum_k = 0.0f;
    float sum_v = 0.0f;
    for (uint s = 0u; s < params.block_size; ++s) {
        const uint pos = base_pos + s;
        const uint slot = (params.ring_cap == 0u) ? pos : (pos % params.ring_cap);
        const size_t idx = (size_t)slot * (size_t)kv_stride + (size_t)col;
        sum_k += k_src[idx];
        sum_v += v_src[idx];
    }
    const size_t dst_idx = (size_t)(params.dst_block_offset + b) * (size_t)kv_stride + (size_t)col;
    k_bg[dst_idx] = sum_k * inv_b;
    v_bg[dst_idx] = sum_v * inv_b;
}

// ---------------------------------------------------------------------------
// 40. P2-G6: 4-Region One-Softmax Split-Attention SDPA (Opt-in Coarse Background)
//     Fuses [Region 1: k_pref | Region 2: k_recall | Region 3: k_ring | Region 4: k_bg]
//     in ONE numerically stable online log-sum-exp pass!
//     Background block `b` with `bg_log_w[b] < -1e19f` is skipped (already refined in recall_kv).
//     Grid: (n_heads, q_len, 1); TG: (256 or 128, 1, 1)
// ---------------------------------------------------------------------------

kernel void causal_sdpa_swa_recall_bg_f32(
    device const float* q [[buffer(0)]],
    device const float* k_pref [[buffer(1)]],
    device const float* v_pref [[buffer(2)]],
    device const float* k_recall [[buffer(3)]],
    device const float* v_recall [[buffer(4)]],
    device const float* k_ring [[buffer(5)]],
    device const float* v_ring [[buffer(6)]],
    device const float* k_bg [[buffer(7)]],
    device const float* v_bg [[buffer(8)]],
    device const float* bg_log_w [[buffer(9)]],
    device float* out [[buffer(10)]],
    constant CausalSdpaSwaRecallBgParams& params [[buffer(11)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (head >= params.n_heads || q_idx >= params.q_len) {
        return;
    }

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;

    const uint p = params.start_tok_pos + q_idx;
    const uint q_start = (p > params.swa_window) ? (p - params.swa_window) : 0u;
    const uint tok_keys = p - q_start + 1u;
    const uint pref_plus_recall = params.prefix_len + params.recall_len;
    const uint exact_keys = pref_plus_recall + tok_keys;
    const uint total_keys = exact_keys + params.bg_count;

    const size_t pref_chunk_row = (params.ring_cap == 0u && params.chunk_size > 0u)
        ? ((size_t)(p / params.chunk_size) * (size_t)params.prefix_len)
        : (size_t)0u;

    const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;

    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];
    threadgroup float tg_factor[8];
    threadgroup float tg_acc[8][32];

    const uint num_chunks = (params.head_dim + 31u) >> 5;
    float q_reg[8];
    float acc[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        q_reg[c] = (d < params.head_dim) ? q[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float sg_max = -FLT_MAX;
    float sg_sum = 0.0f;
    bool sg_active = false;

    for (uint key_idx = simd_id; key_idx < total_keys; key_idx += simd_groups) {
        device const float* k_src;
        device const float* v_src;
        float score_bias = 0.0f;

        if (key_idx < params.prefix_len) {
            const size_t kv_base = (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
            k_src = k_pref + kv_base;
            v_src = v_pref + kv_base;
        } else if (key_idx < pref_plus_recall) {
            const size_t kv_base = (size_t)(key_idx - params.prefix_len) * kv_stride + kv_head_off;
            k_src = k_recall + kv_base;
            v_src = v_recall + kv_base;
        } else if (key_idx < exact_keys) {
            const uint q_pos = q_start + (key_idx - pref_plus_recall);
            const uint slot = (params.ring_cap == 0u) ? q_pos : (q_pos % params.ring_cap);
            const size_t kv_base = (size_t)slot * kv_stride + kv_head_off;
            k_src = k_ring + kv_base;
            v_src = v_ring + kv_base;
        } else {
            const uint bg_idx = key_idx - exact_keys;
            const float lw = bg_log_w[bg_idx];
            if (lw < -1.0e19f) {
                continue;
            }
            score_bias = lw;
            const size_t kv_base = (size_t)bg_idx * kv_stride + kv_head_off;
            k_src = k_bg + kv_base;
            v_src = v_bg + kv_base;
        }

        float partial = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) {
                partial += q_reg[c] * k_src[d];
            }
        }
        const float score = simd_sum(partial) * params.scale + score_bias;

        if (!sg_active) {
            sg_max = score;
            sg_sum = 1.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    acc[c] = v_src[d];
                }
            }
            sg_active = true;
        } else {
            const float new_max = max(sg_max, score);
            const float rescale = exp(sg_max - new_max);
            const float weight = exp(score - new_max);
            sg_sum = sg_sum * rescale + weight;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    acc[c] = acc[c] * rescale + weight * v_src[d];
                }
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
                float f = exp(tg_max[s] - g_max);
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
            if (d < params.head_dim) {
                float total = 0.0f;
                for (uint s = 0u; s < simd_groups; ++s) total += tg_acc[s][simd_lane];
                out[q_base + d] = total * inv_g_sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 41. Phase III (P3-G2): Post-RoPE KV Block Mean + QUEST Coordinate Extrema
//     Computes k_mean, v_mean, k_min, k_max in ONE pass over `block_size` tokens.
//     Grid: (n_kv_heads * head_dim, num_blocks, 1)
// ---------------------------------------------------------------------------

kernel void summarize_kv_blocks_minmax_f32(
    device const float* k_src [[buffer(0)]],
    device const float* v_src [[buffer(1)]],
    device float* k_mean [[buffer(2)]],
    device float* v_mean [[buffer(3)]],
    device float* k_min [[buffer(4)]],
    device float* k_max [[buffer(5)]],
    constant SummarizeKvBlocksParams& params [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint kv_stride = params.n_kv_heads * params.head_dim;
    const uint col = gid.x;
    const uint b = gid.y;
    if (col >= kv_stride || b >= params.num_blocks) {
        return;
    }

    const uint base_pos = params.start_tok_pos + b * params.block_size;
    const float inv_b = 1.0f / float(params.block_size);
    float sum_k = 0.0f;
    float sum_v = 0.0f;
    float mn_k = FLT_MAX;
    float mx_k = -FLT_MAX;
    for (uint s = 0u; s < params.block_size; ++s) {
        const uint pos = base_pos + s;
        const uint slot = (params.ring_cap == 0u) ? pos : (pos % params.ring_cap);
        const size_t idx = (size_t)slot * (size_t)kv_stride + (size_t)col;
        const float kv = k_src[idx];
        sum_k += kv;
        sum_v += v_src[idx];
        mn_k = min(mn_k, kv);
        mx_k = max(mx_k, kv);
    }
    const size_t dst_idx = (size_t)(params.dst_block_offset + b) * (size_t)kv_stride + (size_t)col;
    k_mean[dst_idx] = sum_k * inv_b;
    v_mean[dst_idx] = sum_v * inv_b;
    k_min[dst_idx] = mn_k;
    k_max[dst_idx] = mx_k;
}

// ---------------------------------------------------------------------------
// 42. Phase III (P3-G1/G2): Query-Aware Block Scoring
//     Modes:
//       0 = mean-key dot product (q . k_a) * scale
//       1 = QUEST coordinate-extrema upper bound: sum_d max(q_d * k_a[d], q_d * k_b[d]) * scale
//       2 = QUEST hybrid: 0.5 * (mean_dot + ub) * scale (k_a=k_min, k_b=k_max, extra unused -> uses (min+max)/2)
//       3 = Exact Candidate-Mass Oracle: logsumexp_{s in [0..B-1]} (q . k_a[m*B + s]) * scale
//     Grid: (elig_blocks, n_heads, 1); TG: (32, 1, 1)
// ---------------------------------------------------------------------------

kernel void score_blocks_query_raw_f32(
    device const float* q [[buffer(0)]],
    device const float* k_a [[buffer(1)]],
    device const float* k_b [[buffer(2)]],
    device float* raw_scores [[buffer(3)]],
    constant ScoreBlocksQueryParams& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    const uint m = tg_id.x;
    const uint head = tg_id.y;
    if (m >= params.elig_blocks || head >= params.n_heads) {
        return;
    }

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;
    device const float* q_h = q + (size_t)head * (size_t)params.head_dim;

    float out_val = 0.0f;
    if (params.mode == 0u) {
        device const float* km = k_a + (size_t)m * kv_stride + kv_head_off;
        float partial = 0.0f;
        for (uint d = simd_lane; d < params.head_dim; d += 32u) {
            partial += q_h[d] * km[d];
        }
        out_val = simd_sum(partial) * params.scale;
    } else if (params.mode == 1u) {
        device const float* kmn = k_a + (size_t)m * kv_stride + kv_head_off;
        device const float* kmx = k_b + (size_t)m * kv_stride + kv_head_off;
        float partial = 0.0f;
        for (uint d = simd_lane; d < params.head_dim; d += 32u) {
            const float qv = q_h[d];
            partial += max(qv * kmn[d], qv * kmx[d]);
        }
        out_val = simd_sum(partial) * params.scale;
    } else if (params.mode == 2u) {
        // Hybrid: upper bound + center estimate (0.5*(k_min + k_max)) weighted by params.extra
        device const float* kmn = k_a + (size_t)m * kv_stride + kv_head_off;
        device const float* kmx = k_b + (size_t)m * kv_stride + kv_head_off;
        float part_ub = 0.0f;
        float part_mid = 0.0f;
        for (uint d = simd_lane; d < params.head_dim; d += 32u) {
            const float qv = q_h[d];
            const float p0 = qv * kmn[d];
            const float p1 = qv * kmx[d];
            part_ub += max(p0, p1);
            part_mid += 0.5f * (p0 + p1);
        }
        const float ub = simd_sum(part_ub) * params.scale;
        const float mid = simd_sum(part_mid) * params.scale;
        out_val = params.extra * ub + (1.0f - params.extra) * mid;
    } else {
        // Mode 3: Exact candidate-mass oracle logsumexp over all B tokens in block m
        const uint base_pos = m * params.block_size;
        float lse_max = -FLT_MAX;
        float lse_sum = 0.0f;
        for (uint s = 0u; s < params.block_size; ++s) {
            device const float* kt = k_a + (size_t)(base_pos + s) * kv_stride + kv_head_off;
            float partial = 0.0f;
            for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                partial += q_h[d] * kt[d];
            }
            const float sc = simd_sum(partial) * params.scale;
            if (s == 0u) {
                lse_max = sc;
                lse_sum = 1.0f;
            } else {
                const float nm = max(lse_max, sc);
                lse_sum = lse_sum * exp(lse_max - nm) + exp(sc - nm);
                lse_max = nm;
            }
        }
        out_val = lse_max + log(max(lse_sum, 1.0e-30f));
    }

    if (simd_lane == 0u) {
        raw_scores[(size_t)head * (size_t)params.elig_blocks + (size_t)m] = out_val;
    }
}

// ---------------------------------------------------------------------------
// 43. Phase III (P3-G1/G2): Per-Head Softmax + Deterministic Block Mass Accum
//     (a) softmax_head_block_scores_f32: Grid (n_heads, 1, 1), TG (256, 1, 1)
//     (b) accum_block_probs_f32: Grid (elig_blocks, 1, 1)
// ---------------------------------------------------------------------------

kernel void softmax_head_block_scores_f32(
    device float* raw_scores [[buffer(0)]],
    constant SoftmaxAccumBlocksParams& params [[buffer(1)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint head = tg_id;
    const uint n = params.elig_blocks;
    if (head >= params.n_heads || n == 0u) {
        return;
    }

    device float* row = raw_scores + (size_t)head * (size_t)n;
    threadgroup float sg_buf[32];

    float local_max = -FLT_MAX;
    for (uint m = tid; m < n; m += tg_size) {
        local_max = max(local_max, row[m]);
    }
    float sm = simd_max(local_max);
    if (simd_lane == 0u) sg_buf[simd_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float v = (simd_lane < simd_groups) ? sg_buf[simd_lane] : -FLT_MAX;
        float gm = simd_max(v);
        if (simd_lane == 0u) sg_buf[0] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = sg_buf[0];

    float local_sum = 0.0f;
    for (uint m = tid; m < n; m += tg_size) {
        const float w = exp((row[m] - row_max) * params.inv_temp);
        row[m] = w;
        local_sum += w;
    }
    float ss = simd_sum(local_sum);
    if (simd_lane == 0u) sg_buf[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float v = (simd_lane < simd_groups) ? sg_buf[simd_lane] : 0.0f;
        float gs = simd_sum(v);
        if (simd_lane == 0u) sg_buf[0] = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sum = sg_buf[0];

    for (uint m = tid; m < n; m += tg_size) {
        row[m] *= inv_sum;
    }
}

kernel void accum_block_probs_f32(
    device const float* head_probs [[buffer(0)]],
    device float* out_scores [[buffer(1)]],
    constant SoftmaxAccumBlocksParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint m = gid;
    if (m >= params.elig_blocks) {
        return;
    }
    const bool sq_sharp = (params.layer_weight < 0.0f);
    const float w_abs = sq_sharp ? -params.layer_weight : params.layer_weight;
    float acc = 0.0f;
    for (uint h = 0u; h < params.n_heads; ++h) {
        const size_t base = (size_t)h * (size_t)params.elig_blocks;
        const float p = head_probs[base + (size_t)m];
        if (sq_sharp) {
            // Suppress query-independent attention-sink heads whose mass collapses onto block 0,
            // while amplifying sharp content-retrieval heads: (1 - p0)^2 * p^2.
            const float p0 = head_probs[base];
            const float non_sink = 1.0f - p0;
            acc += (p * p) * (non_sink * non_sink);
        } else {
            acc += p;
        }
    }
    const float weighted = acc * (w_abs / float(params.n_heads));
    if (params.accumulate != 0u) {
        out_scores[m] += weighted;
    } else {
        out_scores[m] = weighted;
    }
}

// ---------------------------------------------------------------------------
// 44. Phase IV (P4-G4): Indexed 4-Region One-Softmax Split-Attention SDPA
//     Identical to `causal_sdpa_swa_recall_bg_f32` except background entries
//     index a compact disjoint hierarchical tree frontier via `bg_node_ids[f_idx]`!
//     Grid: (n_heads, q_len, 1); TG: (256 or 128, 1, 1)
// ---------------------------------------------------------------------------

kernel void causal_sdpa_swa_recall_bg_indexed_f32(
    device const float* q [[buffer(0)]],
    device const float* k_pref [[buffer(1)]],
    device const float* v_pref [[buffer(2)]],
    device const float* k_recall [[buffer(3)]],
    device const float* v_recall [[buffer(4)]],
    device const float* k_ring [[buffer(5)]],
    device const float* v_ring [[buffer(6)]],
    device const float* k_bg [[buffer(7)]],
    device const float* v_bg [[buffer(8)]],
    device const float* bg_log_w [[buffer(9)]],
    device const uint* bg_node_ids [[buffer(10)]],
    device float* out [[buffer(11)]],
    constant CausalSdpaSwaRecallBgParams& params [[buffer(12)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (head >= params.n_heads || q_idx >= params.q_len) {
        return;
    }

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;

    const uint p = params.start_tok_pos + q_idx;
    const uint q_start = (p > params.swa_window) ? (p - params.swa_window) : 0u;
    const uint tok_keys = p - q_start + 1u;
    const uint pref_plus_recall = params.prefix_len + params.recall_len;
    const uint exact_keys = pref_plus_recall + tok_keys;
    const uint total_keys = exact_keys + params.bg_count;

    const size_t pref_chunk_row = (params.ring_cap == 0u && params.chunk_size > 0u)
        ? ((size_t)(p / params.chunk_size) * (size_t)params.prefix_len)
        : (size_t)0u;

    const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;

    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];
    threadgroup float tg_factor[8];
    threadgroup float tg_acc[8][32];

    const uint num_chunks = (params.head_dim + 31u) >> 5;
    float q_reg[8];
    float acc[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        q_reg[c] = (d < params.head_dim) ? q[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float sg_max = -FLT_MAX;
    float sg_sum = 0.0f;
    bool sg_active = false;

    for (uint key_idx = simd_id; key_idx < total_keys; key_idx += simd_groups) {
        device const float* k_src;
        device const float* v_src;
        float score_bias = 0.0f;

        if (key_idx < params.prefix_len) {
            const size_t kv_base = (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
            k_src = k_pref + kv_base;
            v_src = v_pref + kv_base;
        } else if (key_idx < pref_plus_recall) {
            const size_t kv_base = (size_t)(key_idx - params.prefix_len) * kv_stride + kv_head_off;
            k_src = k_recall + kv_base;
            v_src = v_recall + kv_base;
        } else if (key_idx < exact_keys) {
            const uint q_pos = q_start + (key_idx - pref_plus_recall);
            const uint slot = (params.ring_cap == 0u) ? q_pos : (q_pos % params.ring_cap);
            const size_t kv_base = (size_t)slot * kv_stride + kv_head_off;
            k_src = k_ring + kv_base;
            v_src = v_ring + kv_base;
        } else {
            const uint f_idx = key_idx - exact_keys;
            const float lw = bg_log_w[f_idx];
            if (lw < -1.0e19f) {
                continue;
            }
            const uint node_id = bg_node_ids[f_idx];
            score_bias = lw;
            const size_t kv_base = (size_t)node_id * kv_stride + kv_head_off;
            k_src = k_bg + kv_base;
            v_src = v_bg + kv_base;
        }

        float partial = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) {
                partial += q_reg[c] * k_src[d];
            }
        }
        const float score = simd_sum(partial) * params.scale + score_bias;

        if (!sg_active) {
            sg_max = score;
            sg_sum = 1.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    acc[c] = v_src[d];
                }
            }
            sg_active = true;
        } else {
            const float new_max = max(sg_max, score);
            const float rescale = exp(sg_max - new_max);
            const float weight = exp(score - new_max);
            sg_sum = sg_sum * rescale + weight;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    acc[c] = acc[c] * rescale + weight * v_src[d];
                }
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
                float f = exp(tg_max[s] - g_max);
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
            if (d < params.head_dim) {
                float total = 0.0f;
                for (uint s = 0u; s < simd_groups; ++s) total += tg_acc[s][simd_lane];
                out[q_base + d] = total * inv_g_sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 45. Phase IV (P4-G3): Quantize Post-RoPE KV Blocks to Per-Head-Token INT8
//     Grid: (n_kv_heads, num_blocks * block_size, 1); TG: (32, 1, 1)
// ---------------------------------------------------------------------------

kernel void quantize_kv_blocks_i8_f32(
    device const float* k_src [[buffer(0)]],
    device const float* v_src [[buffer(1)]],
    device const uint* dst_slots [[buffer(2)]],
    device char* k_i8 [[buffer(3)]],
    device char* v_i8 [[buffer(4)]],
    device float* k_scales [[buffer(5)]],
    device float* v_scales [[buffer(6)]],
    constant QuantizeKvBlocksI8Params& params [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    const uint kh = tg_id.x;
    const uint row_idx = tg_id.y;
    const uint total_rows = params.num_blocks * params.block_size;
    if (kh >= params.n_kv_heads || row_idx >= total_rows) {
        return;
    }

    const uint blk = row_idx / params.block_size;
    const uint sub = row_idx - blk * params.block_size;
    const uint src_pos = params.start_tok_pos + row_idx;
    const uint src_slot = (params.ring_cap == 0u) ? src_pos : (src_pos % params.ring_cap);
    const uint dst_slot = dst_slots[blk];
    if (dst_slot == 0xFFFFFFFFu || (params.dst_slot_cap != 0u && dst_slot >= params.dst_slot_cap)) {
        return;
    }
    const uint dst_row = dst_slot * params.block_size + sub;

    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t src_base = (size_t)src_slot * kv_stride + (size_t)kh * (size_t)params.head_dim;
    const size_t dst_base = (size_t)dst_row * kv_stride + (size_t)kh * (size_t)params.head_dim;

    float max_k = 0.0f;
    float max_v = 0.0f;
    for (uint d = simd_lane; d < params.head_dim; d += 32u) {
        max_k = max(max_k, fabs(k_src[src_base + d]));
        max_v = max(max_v, fabs(v_src[src_base + d]));
    }
    max_k = simd_max(max_k);
    max_v = simd_max(max_v);

    const float sk = max(max_k / 127.0f, 1.0e-8f);
    const float sv = max(max_v / 127.0f, 1.0e-8f);
    const float inv_sk = 1.0f / sk;
    const float inv_sv = 1.0f / sv;

    if (simd_lane == 0u) {
        const size_t sc_idx = (size_t)dst_row * (size_t)params.n_kv_heads + (size_t)kh;
        k_scales[sc_idx] = sk;
        v_scales[sc_idx] = sv;
    }
    for (uint d = simd_lane; d < params.head_dim; d += 32u) {
        const int qk = clamp(int(rint(k_src[src_base + d] * inv_sk)), -127, 127);
        const int qv = clamp(int(rint(v_src[src_base + d] * inv_sv)), -127, 127);
        k_i8[dst_base + d] = char(qk);
        v_i8[dst_base + d] = char(qv);
    }
}

// ---------------------------------------------------------------------------
// 46. Phase IV (P4-G3): Dequantize Selected INT8 KV Blocks into Recall KV
//     Grid: (n_kv_heads * head_dim, num_blocks * block_size, 1)
// ---------------------------------------------------------------------------

kernel void dequantize_kv_blocks_i8_to_f32(
    device const char* k_i8 [[buffer(0)]],
    device const char* v_i8 [[buffer(1)]],
    device const float* k_scales [[buffer(2)]],
    device const float* v_scales [[buffer(3)]],
    device const uint* src_slots [[buffer(4)]],
    device const uint* dst_slots [[buffer(5)]],
    device float* k_dst [[buffer(6)]],
    device float* v_dst [[buffer(7)]],
    constant DequantizeKvBlocksI8Params& params [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint kv_stride = params.n_kv_heads * params.head_dim;
    const uint col = gid.x;
    const uint row_idx = gid.y;
    const uint total_rows = params.num_blocks * params.block_size;
    if (col >= kv_stride || row_idx >= total_rows) {
        return;
    }

    const uint blk = row_idx / params.block_size;
    const uint sub = row_idx - blk * params.block_size;
    const uint src_row = src_slots[blk] * params.block_size + sub;
    const uint dst_row = dst_slots[blk] * params.block_size + sub;
    const uint kh = col / params.head_dim;

    const size_t sc_idx = (size_t)src_row * (size_t)params.n_kv_heads + (size_t)kh;
    const float sk = k_scales[sc_idx];
    const float sv = v_scales[sc_idx];

    const size_t src_off = (size_t)src_row * (size_t)kv_stride + (size_t)col;
    const size_t dst_off = (size_t)dst_row * (size_t)kv_stride + (size_t)col;
    k_dst[dst_off] = float(k_i8[src_off]) * sk;
    v_dst[dst_off] = float(v_i8[src_off]) * sv;
}

// ---------------------------------------------------------------------------
// 47. Phase V (P5-G1): Memory-Bounded Online-Softmax Tiled Causal Dense SDPA
//     for dec[1] Candidate Full Causal Dense Prefill Oracle (DD / DS).
//     Attends over [ephemeral chunk prefix R_1 | all causal tokens 0..p] with
//     ZERO T x T logit materialization (16 KiB TG SRAM per block).
//     Grid: (n_heads, ceil(q_len / 8), 1); TG: (256, 1, 1) = 8 SIMD-groups.
// ---------------------------------------------------------------------------

kernel void causal_sdpa_dense_prefix_tiled_f32(
    device const float* q [[buffer(0)]],
    device const float* k_pref [[buffer(1)]],
    device const float* v_pref [[buffer(2)]],
    device const float* k_all [[buffer(3)]],
    device const float* v_all [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant CausalSdpaDensePrefixParams& params [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint head = tg_id.x;
    const uint q_tg_start = tg_id.y * 8u;
    if (head >= params.n_heads || q_tg_start >= params.q_len || params.head_dim == 0u || params.head_dim > 256u) {
        return;
    }

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;
    const uint num_chunks = (params.head_dim + 31u) >> 5;

    const uint q_idx = q_tg_start + simd_id;
    const bool valid_q = (q_idx < params.q_len);
    const uint p = params.start_tok_pos + q_idx;

    const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;

    float q_reg[8];
    float acc[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        q_reg[c] = (valid_q && d < params.head_dim) ? (q[q_base + d] * params.scale) : 0.0f;
        acc[c] = 0.0f;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    // Region 1: Ephemeral chunk prefix [0 .. prefix_len - 1] (counted once, exact global normalization)
    if (valid_q && params.prefix_len > 0u) {
        const uint pref_chunk = (p / params.chunk_size) - params.start_chunk_idx;
        const size_t pref_row_base = (size_t)pref_chunk * (size_t)params.prefix_len;
        for (uint r = 0u; r < params.prefix_len; ++r) {
            const size_t kv_base = (pref_row_base + (size_t)r) * kv_stride + kv_head_off;
            device const float* k_src = k_pref + kv_base;
            device const float* v_src = v_pref + kv_base;

            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    partial = fma(q_reg[c], k_src[d], partial);
                }
            }
            const float score = simd_sum(partial);

            if (l_i == 0.0f) {
                m_i = score;
                l_i = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = v_src[d];
                    }
                }
            } else {
                const float new_max = max(m_i, score);
                const float rescale = exp(m_i - new_max);
                const float weight = exp(score - new_max);
                l_i = l_i * rescale + weight;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = fma(weight, v_src[d], acc[c] * rescale);
                    }
                }
                m_i = new_max;
            }
        }
    }

    // Region 2: All causal candidate tokens [0 .. p] via 16-row KV tiling in 16 KiB TG SRAM
    const uint q_tg_end = min(params.q_len, q_tg_start + 8u);
    const uint max_kv_tg = params.start_tok_pos + q_tg_end;
    threadgroup float kv_tile[16][256];

    for (uint kv_start = 0u; kv_start < max_kv_tg; kv_start += 16u) {
        const uint tile_len = min(16u, max_kv_tg - kv_start);

        for (uint tk = simd_id; tk < tile_len; tk += 8u) {
            const size_t kv_base = (size_t)(kv_start + tk) * kv_stride + kv_head_off;
            device const float* k_src = k_all + kv_base;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    kv_tile[tk][d] = k_src[d];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float weights[16];
        uint valid_cnt = 0u;
        if (valid_q && kv_start <= p) {
            valid_cnt = min(tile_len, p - kv_start + 1u);
            float tile_max = -FLT_MAX;
            for (uint tk = 0u; tk < valid_cnt; ++tk) {
                float partial = 0.0f;
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        partial = fma(q_reg[c], kv_tile[tk][d], partial);
                    }
                }
                const float s = simd_sum(partial);
                weights[tk] = s;
                tile_max = max(tile_max, s);
            }

            const float new_max = (l_i > 0.0f) ? max(m_i, tile_max) : tile_max;
            const float rescale = (l_i > 0.0f) ? exp(m_i - new_max) : 0.0f;
            float tile_sum = 0.0f;
            for (uint tk = 0u; tk < valid_cnt; ++tk) {
                const float w = exp(weights[tk] - new_max);
                weights[tk] = w;
                tile_sum += w;
            }
            if (l_i > 0.0f) {
                for (uint c = 0u; c < num_chunks; ++c) {
                    acc[c] *= rescale;
                }
            }
            l_i = l_i * rescale + tile_sum;
            m_i = new_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tk = simd_id; tk < tile_len; tk += 8u) {
            const size_t kv_base = (size_t)(kv_start + tk) * kv_stride + kv_head_off;
            device const float* v_src = v_all + kv_base;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    kv_tile[tk][d] = v_src[d];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_cnt > 0u) {
            for (uint tk = 0u; tk < valid_cnt; ++tk) {
                const float w = weights[tk];
                for (uint c = 0u; c < num_chunks; ++c) {
                    const uint d = c * 32u + simd_lane;
                    if (d < params.head_dim) {
                        acc[c] = fma(w, kv_tile[tk][d], acc[c]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_q) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) {
                out[q_base + d] = acc[c] * inv_l;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 48. Phase V (P5-G2): Batched Causal Group-Frontier 4-Region One-Softmax SDPA
//     Computes ONE global FP32 online-softmax normalization for group g = [a, b)
//     over strictly disjoint regions:
//       1) Ephemeral chunk prefix [0 .. prefix_len) for chunk (p / chunk_size)
//       2) Exact historical recalls [0 .. recall_len) from [0, h)
//       3) Disjoint background summary frontier [0 .. bg_count) covering [0, h) \ recalls
//          with logit = (q . mu_k) * scale + bg_log_w[f_idx]
//       4) Bridge + in-group exact causal tokens [h, p] read from ring/contiguous KV
//     Handles empty tiles, -inf log weights, and huge logits without NaN/Inf.
//     Grid: (n_heads, q_len, 1); TG: (256 or 128, 1, 1)
// ---------------------------------------------------------------------------

kernel void causal_sdpa_group_frontier_f32(
    device const float* q [[buffer(0)]],
    device const float* k_pref [[buffer(1)]],
    device const float* v_pref [[buffer(2)]],
    device const float* k_recall [[buffer(3)]],
    device const float* v_recall [[buffer(4)]],
    device const float* k_ring [[buffer(5)]],
    device const float* v_ring [[buffer(6)]],
    device const float* k_bg [[buffer(7)]],
    device const float* v_bg [[buffer(8)]],
    device const float* bg_log_w [[buffer(9)]],
    device const uint* bg_node_ids [[buffer(10)]],
    device float* out [[buffer(11)]],
    constant CausalSdpaGroupFrontierParams& params [[buffer(12)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (head >= params.n_heads || q_idx >= params.q_len || params.head_dim == 0u || params.head_dim > 256u) {
        return;
    }

    const uint group_size = params.n_heads / params.n_kv_heads;
    const uint kv_head = head / group_size;

    const uint p = params.start_tok_pos + q_idx;
    const uint h = params.hist_boundary;
    const uint local_keys = (p >= h) ? (p - h + 1u) : 0u;
    const uint pref_plus_recall = params.prefix_len + params.recall_len;
    const uint exact_keys = pref_plus_recall + local_keys;
    const uint total_keys = exact_keys + params.bg_count;

    const size_t pref_chunk_row = (params.prefix_len > 0u && params.chunk_size > 0u)
        ? ((size_t)((p / params.chunk_size) - params.start_chunk_idx) * (size_t)params.prefix_len)
        : (size_t)0u;

    const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kv_head * (size_t)params.head_dim;

    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];
    threadgroup float tg_factor[8];
    threadgroup float tg_acc[8][32];

    const uint num_chunks = (params.head_dim + 31u) >> 5;
    float q_reg[8];
    float acc[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        q_reg[c] = (d < params.head_dim) ? q[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float sg_max = -INFINITY;
    float sg_sum = 0.0f;
    bool sg_active = false;

    for (uint key_idx = simd_id; key_idx < total_keys; key_idx += simd_groups) {
        device const float* k_src;
        device const float* v_src;
        float score_bias = 0.0f;

        if (key_idx < params.prefix_len) {
            const size_t kv_base = (pref_chunk_row + (size_t)key_idx) * kv_stride + kv_head_off;
            k_src = k_pref + kv_base;
            v_src = v_pref + kv_base;
        } else if (key_idx < pref_plus_recall) {
            const size_t kv_base = (size_t)(key_idx - params.prefix_len) * kv_stride + kv_head_off;
            k_src = k_recall + kv_base;
            v_src = v_recall + kv_base;
        } else if (key_idx < exact_keys) {
            const uint pos = h + (key_idx - pref_plus_recall);
            const uint slot = (params.ring_cap == 0u) ? pos : (pos % params.ring_cap);
            const size_t kv_base = (size_t)slot * kv_stride + kv_head_off;
            k_src = k_ring + kv_base;
            v_src = v_ring + kv_base;
        } else {
            const uint f_idx = key_idx - exact_keys;
            const float lw = bg_log_w[f_idx];
            if (!isfinite(lw) || lw < -1.0e19f) {
                continue;
            }
            const uint node_id = bg_node_ids[f_idx];
            score_bias = lw;
            const size_t kv_base = (size_t)node_id * kv_stride + kv_head_off;
            k_src = k_bg + kv_base;
            v_src = v_bg + kv_base;
        }

        float partial = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) {
                partial = fma(q_reg[c], k_src[d], partial);
            }
        }
        const float score = simd_sum(partial) * params.scale + score_bias;
        if (!isfinite(score)) {
            continue;
        }

        if (!sg_active) {
            sg_max = score;
            sg_sum = 1.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    acc[c] = v_src[d];
                }
            }
            sg_active = true;
        } else {
            const float new_max = max(sg_max, score);
            const float rescale = exp(sg_max - new_max);
            const float weight = exp(score - new_max);
            sg_sum = sg_sum * rescale + weight;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) {
                    acc[c] = fma(weight, v_src[d], acc[c] * rescale);
                }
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
        float g_max = -INFINITY;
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
        tg_sum[0] = (any && g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_g_sum = tg_sum[0];
    const float my_factor = tg_factor[simd_id];
    for (uint c = 0u; c < num_chunks; ++c) {
        tg_acc[simd_id][simd_lane] = acc[c] * my_factor;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) {
                float total = 0.0f;
                for (uint s = 0u; s < simd_groups; ++s) {
                    total += tg_acc[s][simd_lane];
                }
                out[q_base + d] = total * inv_g_sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 49. Phase VI (P6-G2): Certified Outward-Rounded INT8 KV Block/Sub-Block Extrema
//     Guarantees float(k_min_i8[d]) * scale <= k[j, d] <= float(k_max_i8[d]) * scale
//     for every token j in sub-block (blk, sb) and coordinate d.
//     Grid: (n_kv_heads, num_blocks * subblock_count, 1); TG: (32, 1, 1)
// ---------------------------------------------------------------------------

kernel void build_kv_extrema_i8_f32(
    device const float* k_src [[buffer(0)]],
    device char* k_min_i8 [[buffer(1)]],
    device char* k_max_i8 [[buffer(2)]],
    device float* extrema_scales [[buffer(3)]],
    constant BuildKvExtremaI8Params& params [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    const uint kh = tg_id.x;
    const uint local_entry = tg_id.y;
    const uint total_entries = params.num_blocks * params.subblock_count;
    if (kh >= params.n_kv_heads || local_entry >= total_entries ||
        params.subblock_count == 0u || params.head_dim == 0u || params.head_dim > 256u) {
        return;
    }

    const uint blk = local_entry / params.subblock_count;
    const uint sb = local_entry - blk * params.subblock_count;
    const uint b_sub = params.block_size / params.subblock_count;
    const uint num_chunks = (params.head_dim + 31u) / 32u;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kh_off = (size_t)kh * (size_t)params.head_dim;

    float mn_reg[8];
    float mx_reg[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        mn_reg[c] = INFINITY;
        mx_reg[c] = -INFINITY;
    }

    const uint tok_base = params.start_tok_pos + blk * params.block_size + sb * b_sub;
    for (uint s = 0u; s < b_sub; ++s) {
        const uint tok_pos = tok_base + s;
        const uint src_slot = (params.ring_cap == 0u) ? tok_pos : (tok_pos % params.ring_cap);
        const size_t src_base = (size_t)src_slot * kv_stride + kh_off;
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) {
                const float v = k_src[src_base + d];
                mn_reg[c] = min(mn_reg[c], v);
                mx_reg[c] = max(mx_reg[c], v);
            }
        }
    }

    float abs_max = 0.0f;
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        if (d < params.head_dim) {
            abs_max = max(abs_max, max(fabs(mn_reg[c]), fabs(mx_reg[c])));
        }
    }
    abs_max = simd_max(abs_max);

    const float scale = max(abs_max / 127.0f, 1.0e-8f) * 1.000001f;
    const size_t dst_entry = (size_t)params.dst_block_offset * (size_t)params.subblock_count + (size_t)local_entry;
    if (simd_lane == 0u) {
        extrema_scales[dst_entry * (size_t)params.n_kv_heads + (size_t)kh] = scale;
    }
    const size_t dst_base = dst_entry * kv_stride + kh_off;
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        if (d < params.head_dim) {
            const int qmn = clamp(int(floor(mn_reg[c] / scale)), -127, 127);
            const int qmx = clamp(int(ceil(mx_reg[c] / scale)), -127, 127);
            k_min_i8[dst_base + d] = char(qmn);
            k_max_i8[dst_base + d] = char(qmx);
        }
    }
}

// ---------------------------------------------------------------------------
// 50. Phase VI (P6-G2): Stage-1 Certified INT8 Extrema Log-Mass Upper Bound
//     GQA-grouped (loads k_min_i8/k_max_i8 ONCE per KV head via char4/float4,
//     scores all gsize query heads in registers).
//     Grid: (ceil(elig_blocks / 4), n_kv_heads, 1); TG: (128, 1, 1)
// ---------------------------------------------------------------------------

kernel void p6_stage1_score_extrema_i8_f32(
    device const float* q [[buffer(0)]],
    device const char* k_min_i8 [[buffer(1)]],
    device const char* k_max_i8 [[buffer(2)]],
    device const float* extrema_scales [[buffer(3)]],
    device float* out_stage1_scores [[buffer(4)]],
    constant P6Stage1ScoreExtremaParams& params [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    const uint blk = tg_id.x * 4u + simd_id;
    const uint kh = tg_id.y;
    if (blk >= params.elig_blocks || kh >= params.n_kv_heads || params.subblock_count == 0u) {
        return;
    }

    const uint gsize = params.n_heads / params.n_kv_heads;
    const uint h0 = kh * gsize;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kh_off = (size_t)kh * (size_t)params.head_dim;
    const uint b_sub = params.block_size / params.subblock_count;
    const float log_b_sub = log(float(b_sub));
    const bool vec4_ok = ((params.head_dim & 3u) == 0u);
    const uint hd4 = params.head_dim >> 2;

    for (uint g_base = 0u; g_base < gsize; g_base += 8u) {
        const uint g_cnt = min(8u, gsize - g_base);
        float lse_mass[8];
        for (uint gi = 0u; gi < g_cnt; ++gi) {
            lse_mass[gi] = -INFINITY;
        }

        for (uint sb = 0u; sb < params.subblock_count; ++sb) {
            const size_t entry = (size_t)blk * (size_t)params.subblock_count + (size_t)sb;
            const size_t e_base = entry * kv_stride + kh_off;
            const float sc_scale = extrema_scales[entry * (size_t)params.n_kv_heads + (size_t)kh] * params.scale;

            float partial[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            if (vec4_ok) {
                device const char4* kmin4 = (device const char4*)(k_min_i8 + e_base);
                device const char4* kmax4 = (device const char4*)(k_max_i8 + e_base);
                for (uint d4 = simd_lane; d4 < hd4; d4 += 32u) {
                    const float4 flo = float4(kmin4[d4]);
                    const float4 fhi = float4(kmax4[d4]);
                    for (uint gi = 0u; gi < g_cnt; ++gi) {
                        const size_t q_off = (size_t)(h0 + g_base + gi) * (size_t)params.head_dim;
                        const float4 qv = ((device const float4*)(q + q_off))[d4];
                        const float4 pr = max(qv * flo, qv * fhi);
                        partial[gi] += (pr.x + pr.y) + (pr.z + pr.w);
                    }
                }
            } else {
                for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                    const float flo = float(k_min_i8[e_base + d]);
                    const float fhi = float(k_max_i8[e_base + d]);
                    for (uint gi = 0u; gi < g_cnt; ++gi) {
                        const float qv = q[(size_t)(h0 + g_base + gi) * (size_t)params.head_dim + (size_t)d];
                        partial[gi] += max(qv * flo, qv * fhi);
                    }
                }
            }

            for (uint gi = 0u; gi < g_cnt; ++gi) {
                const float sum_ub = simd_sum(partial[gi]);
                if (simd_lane == 0u) {
                    const float val = log_b_sub + sum_ub * sc_scale;
                    if (sb == 0u) {
                        lse_mass[gi] = val;
                    } else if (isfinite(val)) {
                        const float mx = max(lse_mass[gi], val);
                        lse_mass[gi] = mx + log(exp(lse_mass[gi] - mx) + exp(val - mx));
                    }
                }
            }
        }

        if (simd_lane == 0u) {
            for (uint gi = 0u; gi < g_cnt; ++gi) {
                const uint h = h0 + g_base + gi;
                out_stage1_scores[(size_t)h * (size_t)params.elig_blocks + (size_t)blk] = lse_mass[gi];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 51. Phase VI (P6-G2): Stage-1 Head-Normalized Shortlist Selection
//     Parallel 8-SIMDgroup head softmax + exact 4-pass IEEE-754 order-preserving
//     uint radix Top-L threshold finder + exact smallest-blk_id tie-break.
//     scratch_prio remains write-once [0, 1] (zero cross-SIMDgroup hazard).
//     Grid: (1, 1, 1); TG: (256, 1, 1)
// ---------------------------------------------------------------------------

kernel void p6_stage1_select_shortlist_f32(
    device const float* stage1_head_scores [[buffer(0)]],
    device const uint* block_to_ckv_slot [[buffer(1)]],
    device const uint* block_mask [[buffer(2)]],
    device float* scratch_prio [[buffer(3)]],
    device uint* out_shortlist_blocks [[buffer(4)]],
    device uint* out_shortlist_slots [[buffer(5)]],
    device uint* out_shortlist_count [[buffer(6)]],
    device const float* sticky_scores [[buffer(7)]],
    device const float* xlayer_sticky_scores [[buffer(8)]],
    constant P6Stage1ShortlistParams& params [[buffer(9)]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_hmax[64];
    threadgroup float tg_hinv[64];
    threadgroup float tg_saved_prio[256];
    threadgroup atomic_uint tg_hist[256];
    threadgroup atomic_uint tg_out_cnt;
    threadgroup uint tg_sg_cnt[8];
    threadgroup uint tg_count;
    threadgroup uint tg_prefix;
    threadgroup uint tg_rem;
    threadgroup uint tg_valid_total;

    if (params.elig_blocks == 0u || params.shortlist_cap == 0u ||
        params.n_heads == 0u || params.n_heads > 64u) {
        if (tid == 0u) {
            out_shortlist_count[0] = 0u;
        }
        return;
    }

    // 1. Per-head max and softmax normalizer in parallel across 8 SIMDgroups (1 barrier total!).
    for (uint h = simd_id; h < params.n_heads; h += 8u) {
        const size_t h_off = (size_t)h * (size_t)params.elig_blocks;
        float mx = -INFINITY;
        for (uint m = simd_lane; m < params.elig_blocks; m += 32u) {
            if (params.has_block_mask != 0u && block_mask[m] == 0u) {
                continue;
            }
            const float s = stage1_head_scores[h_off + (size_t)m];
            if (!isfinite(s) || s < -1.0e19f) {
                continue;
            }
            mx = max(mx, s);
        }
        mx = simd_max(mx);

        float sm = 0.0f;
        if (isfinite(mx)) {
            for (uint m = simd_lane; m < params.elig_blocks; m += 32u) {
                if (params.has_block_mask != 0u && block_mask[m] == 0u) {
                    continue;
                }
                const float s = stage1_head_scores[h_off + (size_t)m];
                if (!isfinite(s) || s < -1.0e19f) {
                    continue;
                }
                sm += exp(s - mx);
            }
        }
        const float total = simd_sum(sm);
        if (simd_lane == 0u) {
            tg_hmax[h] = mx;
            tg_hinv[h] = (isfinite(mx) && total > 0.0f) ? (1.0f / total) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Compute write-once block priority max_h softmax_m(stage1[h, m]) (+ optional sticky boost).
    for (uint m = tid; m < params.elig_blocks; m += 256u) {
        if (params.has_block_mask != 0u && block_mask[m] == 0u) {
            scratch_prio[m] = -INFINITY;
            continue;
        }
        float max_p = -1.0f;
        for (uint h = 0u; h < params.n_heads; ++h) {
            const float inv_s = tg_hinv[h];
            if (inv_s <= 0.0f) {
                continue;
            }
            const float s = stage1_head_scores[(size_t)h * (size_t)params.elig_blocks + (size_t)m];
            if (!isfinite(s) || s < -1.0e19f) {
                continue;
            }
            const float p = exp(s - tg_hmax[h]) * inv_s;
            max_p = max(max_p, p);
        }
        float rank = (max_p >= 0.0f) ? max_p : -INFINITY;
        if (params.use_sticky != 0u && params.sticky_gamma > 0.0f) {
            const float su = sticky_scores[m];
            if (isfinite(su) && su > 0.0f) {
                const float boost = clamp(params.sticky_gamma * su, 0.0f, 1.0f);
                rank = isfinite(rank) ? max(rank, boost) : boost;
            }
        }
        if (params.use_xlayer != 0u && params.xlayer_alpha > 0.0f) {
            const float xu = xlayer_sticky_scores[m];
            if (isfinite(xu) && xu > 0.0f) {
                const float x_scale = (params.xlayer_pre_decayed != 0u) ? params.xlayer_alpha : (params.sticky_gamma * params.xlayer_alpha);
                if (x_scale > 0.0f) {
                    const float xboost = clamp(x_scale * xu, 0.0f, 1.0f);
                    rank = isfinite(rank) ? max(rank, xboost) : xboost;
                }
            }
        }
        if (rank == 0.0f) {
            rank = 0.0f; // canonicalize -0.0f -> +0.0f for order-preserving IEEE-754 uint ordering
        }
        scratch_prio[m] = rank;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // 3. Pin sink blocks [0..pin_lim) unconditionally (unless masked out).
    const uint eff_cap = min(params.elig_blocks, min(params.shortlist_cap, 256u));
    const uint pin_lim = min(params.pin_sink_blocks, min(params.elig_blocks, eff_cap));
    if (tid == 0u) {
        uint cnt = 0u;
        for (uint b = 0u; b < pin_lim; ++b) {
            if (params.has_block_mask != 0u && block_mask[b] == 0u) {
                continue;
            }
            out_shortlist_blocks[cnt] = b;
            out_shortlist_slots[cnt] = block_to_ckv_slot[b];
            cnt += 1u;
        }
        tg_count = cnt;
        tg_prefix = 0u;
        tg_rem = eff_cap - cnt;
        tg_valid_total = 0u;
        atomic_store_explicit(&tg_out_cnt, cnt, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint need = tg_rem;
    if (pin_lim >= params.elig_blocks || (need == 0u && params.shortlist_resident_backfill == 0u)) {
        if (tid == 0u) {
            out_shortlist_count[0] = tg_count;
        }
        return;
    }

    if (need > 0u) {
        // 4. Exact 4-pass 8-bit IEEE-754 order-preserving uint radix threshold finder on [pin_lim..elig_blocks).
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = 24u - pass * 8u;
            const uint mask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (32u - pass * 8u));
            const uint cur_prefix = tg_prefix;

            atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint m = pin_lim + tid; m < params.elig_blocks; m += 256u) {
                const float v = scratch_prio[m];
                if (!isfinite(v) || v < 0.0f) {
                    continue;
                }
                const uint u = as_type<uint>((v == 0.0f) ? 0.0f : v);
                if ((u & mask) == cur_prefix) {
                    atomic_fetch_add_explicit(&tg_hist[(u >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                if (pass == 0u) {
                    uint vtot = 0u;
                    for (uint b = 0u; b < 256u; ++b) {
                        vtot += atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
                    }
                    tg_valid_total = vtot;
                }
                if (tg_valid_total > need) {
                    const uint rem = tg_rem;
                    uint acc = 0u;
                    for (int b = 255; b >= 0; --b) {
                        const uint c = atomic_load_explicit(&tg_hist[(uint)b], memory_order_relaxed);
                        if (acc + c >= rem) {
                            tg_rem = rem - acc;
                            tg_prefix = cur_prefix | ((uint)b << shift);
                            break;
                        }
                        acc += c;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tg_valid_total <= need) {
                break;
            }
        }

        // 5. Collect exact shortlisted blocks (all valid if valid_total <= need; else all u > threshold +
        //    smallest tg_rem block IDs with u == threshold for exact deterministic tie-break).
        if (tg_valid_total <= need) {
            for (uint m = pin_lim + tid; m < params.elig_blocks; m += 256u) {
                const float v = scratch_prio[m];
                if (!isfinite(v) || v < 0.0f) {
                    continue;
                }
                const uint dst = atomic_fetch_add_explicit(&tg_out_cnt, 1u, memory_order_relaxed);
                out_shortlist_blocks[dst] = m;
                out_shortlist_slots[dst] = block_to_ckv_slot[m];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                out_shortlist_count[0] = atomic_load_explicit(&tg_out_cnt, memory_order_relaxed);
            }
            return;
        }

        const uint thresh_u = tg_prefix;
        for (uint m = pin_lim + tid; m < params.elig_blocks; m += 256u) {
            const float v = scratch_prio[m];
            if (!isfinite(v) || v < 0.0f) {
                continue;
            }
            const uint u = as_type<uint>((v == 0.0f) ? 0.0f : v);
            if (u > thresh_u) {
                const uint dst = atomic_fetch_add_explicit(&tg_out_cnt, 1u, memory_order_relaxed);
                out_shortlist_blocks[dst] = m;
                out_shortlist_slots[dst] = block_to_ckv_slot[m];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            tg_count = atomic_load_explicit(&tg_out_cnt, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint base = pin_lim; base < params.elig_blocks && tg_rem > 0u; base += 256u) {
            const uint m = base + tid;
            uint match = 0u;
            if (m < params.elig_blocks) {
                const float v = scratch_prio[m];
                if (isfinite(v) && v >= 0.0f && as_type<uint>((v == 0.0f) ? 0.0f : v) == thresh_u) {
                    match = 1u;
                }
            }
            const uint lane_off = simd_prefix_exclusive_sum(match);
            const uint sg_tot = simd_sum(match);
            if (simd_lane == 0u) {
                tg_sg_cnt[simd_id] = sg_tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint sg_base = 0u;
            for (uint s = 0u; s < simd_id; ++s) {
                sg_base += tg_sg_cnt[s];
            }
            const uint my_rank = sg_base + lane_off;
            const uint cur_rem = tg_rem;
            const uint cur_out = tg_count;
            if (match != 0u && my_rank < cur_rem) {
                out_shortlist_blocks[cur_out + my_rank] = m;
                out_shortlist_slots[cur_out + my_rank] = block_to_ckv_slot[m];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint strip_tot = 0u;
                for (uint s = 0u; s < 8u; ++s) {
                    strip_tot += tg_sg_cnt[s];
                }
                const uint took = min(strip_tot, tg_rem);
                tg_count += took;
                tg_rem -= took;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 6. Phase VII (G3 §5.1 Axis A): optional resident backfill. Retain original evicted entries
    //    in out_shortlist[0..orig_cnt) and append up to (eff_cap - orig_res) next highest-scoring
    //    eligible residents (deduplicated via scratch_prio[b] = -INFINITY), bounded by out_cap <= 256.
    if (params.shortlist_resident_backfill != 0u) {
        const uint out_cap = (params.max_out_cap > 0u)
            ? min(params.elig_blocks, min(params.max_out_cap, 256u))
            : eff_cap;
        const uint orig_cnt = tg_count;
        for (uint j = tid; j < orig_cnt; j += 256u) {
            const uint b = out_shortlist_blocks[j];
            tg_saved_prio[j] = (b < params.elig_blocks) ? scratch_prio[b] : -INFINITY;
            if (b < params.elig_blocks) {
                scratch_prio[b] = -INFINITY;
            }
        }
        if (tid == 0u) {
            uint orig_res = 0u;
            for (uint j = 0u; j < orig_cnt; ++j) {
                if (out_shortlist_slots[j] != 0xFFFFFFFFu) {
                    orig_res += 1u;
                }
            }
            const uint res_shortfall = (eff_cap > orig_res) ? (eff_cap - orig_res) : 0u;
            const uint room = (out_cap > orig_cnt) ? (out_cap - orig_cnt) : 0u;
            tg_rem = min(res_shortfall, room);
            tg_prefix = 0u;
            tg_valid_total = 0u;
            atomic_store_explicit(&tg_out_cnt, orig_cnt, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        const uint bf_need = tg_rem;
        if (bf_need > 0u) {
            for (uint pass = 0u; pass < 4u; ++pass) {
                const uint shift = 24u - pass * 8u;
                const uint mask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (32u - pass * 8u));
                const uint cur_prefix = tg_prefix;

                atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint m = tid; m < params.elig_blocks; m += 256u) {
                    if (block_to_ckv_slot[m] == 0xFFFFFFFFu) {
                        continue;
                    }
                    const float v = scratch_prio[m];
                    if (!isfinite(v) || v < 0.0f) {
                        continue;
                    }
                    const uint u = as_type<uint>((v == 0.0f) ? 0.0f : v);
                    if ((u & mask) == cur_prefix) {
                        atomic_fetch_add_explicit(&tg_hist[(u >> shift) & 0xFFu], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0u) {
                    if (pass == 0u) {
                        uint vtot = 0u;
                        for (uint b = 0u; b < 256u; ++b) {
                            vtot += atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
                        }
                        tg_valid_total = vtot;
                    }
                    if (tg_valid_total > bf_need) {
                        const uint rem = tg_rem;
                        uint acc = 0u;
                        for (int b = 255; b >= 0; --b) {
                            const uint c = atomic_load_explicit(&tg_hist[(uint)b], memory_order_relaxed);
                            if (acc + c >= rem) {
                                tg_rem = rem - acc;
                                tg_prefix = cur_prefix | ((uint)b << shift);
                                break;
                            }
                            acc += c;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tg_valid_total <= bf_need) {
                    break;
                }
            }

            if (tg_valid_total <= bf_need) {
                for (uint m = tid; m < params.elig_blocks; m += 256u) {
                    if (block_to_ckv_slot[m] == 0xFFFFFFFFu) {
                        continue;
                    }
                    const float v = scratch_prio[m];
                    if (!isfinite(v) || v < 0.0f) {
                        continue;
                    }
                    const uint dst = atomic_fetch_add_explicit(&tg_out_cnt, 1u, memory_order_relaxed);
                    out_shortlist_blocks[dst] = m;
                    out_shortlist_slots[dst] = block_to_ckv_slot[m];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    tg_count = atomic_load_explicit(&tg_out_cnt, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                const uint thresh_u2 = tg_prefix;
                for (uint m = tid; m < params.elig_blocks; m += 256u) {
                    if (block_to_ckv_slot[m] == 0xFFFFFFFFu) {
                        continue;
                    }
                    const float v = scratch_prio[m];
                    if (!isfinite(v) || v < 0.0f) {
                        continue;
                    }
                    const uint u = as_type<uint>((v == 0.0f) ? 0.0f : v);
                    if (u > thresh_u2) {
                        const uint dst = atomic_fetch_add_explicit(&tg_out_cnt, 1u, memory_order_relaxed);
                        out_shortlist_blocks[dst] = m;
                        out_shortlist_slots[dst] = block_to_ckv_slot[m];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    tg_count = atomic_load_explicit(&tg_out_cnt, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint base = 0u; base < params.elig_blocks && tg_rem > 0u; base += 256u) {
                    const uint m = base + tid;
                    uint match = 0u;
                    if (m < params.elig_blocks && block_to_ckv_slot[m] != 0xFFFFFFFFu) {
                        const float v = scratch_prio[m];
                        if (isfinite(v) && v >= 0.0f && as_type<uint>((v == 0.0f) ? 0.0f : v) == thresh_u2) {
                            match = 1u;
                        }
                    }
                    const uint lane_off = simd_prefix_exclusive_sum(match);
                    const uint sg_tot = simd_sum(match);
                    if (simd_lane == 0u) {
                        tg_sg_cnt[simd_id] = sg_tot;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    uint sg_base = 0u;
                    for (uint s = 0u; s < simd_id; ++s) {
                        sg_base += tg_sg_cnt[s];
                    }
                    const uint my_rank = sg_base + lane_off;
                    const uint cur_rem = tg_rem;
                    const uint cur_out = tg_count;
                    if (match != 0u && my_rank < cur_rem) {
                        out_shortlist_blocks[cur_out + my_rank] = m;
                        out_shortlist_slots[cur_out + my_rank] = block_to_ckv_slot[m];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        uint strip_tot = 0u;
                        for (uint s = 0u; s < 8u; ++s) {
                            strip_tot += tg_sg_cnt[s];
                        }
                        const uint took = min(strip_tot, tg_rem);
                        tg_count += took;
                        tg_rem -= took;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        // Restore original Stage-1 priorities in scratch_prio so downstream G4.1 bg expansion sees intact scores.
        for (uint j = tid; j < orig_cnt; j += 256u) {
            const uint b = out_shortlist_blocks[j];
            if (b < params.elig_blocks) {
                scratch_prio[b] = tg_saved_prio[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_shortlist_count[0] = tg_count;
    }
}

// ---------------------------------------------------------------------------
// 52. Phase VI (P6-G2): Stage-2 Exact Token-Level LogSumExp over Resident
//     compressed_kv_i8 Keys (GQA-grouped: loads k_i8 ONCE per KV head via char4)
//     Grid: (max_shortlist_stride, n_kv_heads, 1); TG: (32, 1, 1)
// ---------------------------------------------------------------------------

kernel void p6_stage2_score_shortlist_ckv_i8_f32(
    device const float* q [[buffer(0)]],
    device const char* k_i8 [[buffer(1)]],
    device const float* k_scales [[buffer(2)]],
    device const float* stage1_head_scores [[buffer(3)]],
    device const uint* shortlist_blocks [[buffer(4)]],
    device const uint* shortlist_slots [[buffer(5)]],
    device const uint* shortlist_count_buf [[buffer(6)]],
    device float* out_stage2_head_scores [[buffer(7)]],
    constant P6Stage2ScoreCkvI8Params& params [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    const uint j = tg_id.x;
    const uint kh = tg_id.y;
    if (j >= params.max_shortlist_stride || kh >= params.n_kv_heads || params.head_dim > 256u) {
        return;
    }

    const uint gsize = params.n_heads / params.n_kv_heads;
    const uint h0 = kh * gsize;
    const uint sl_cnt = min(shortlist_count_buf[0], params.max_shortlist_stride);
    if (j >= sl_cnt) {
        if (simd_lane == 0u) {
            for (uint g = 0u; g < gsize; ++g) {
                const size_t out_idx = (size_t)(h0 + g) * (size_t)params.max_shortlist_stride + (size_t)j;
                out_stage2_head_scores[out_idx] = -INFINITY;
            }
        }
        return;
    }

    const uint blk = shortlist_blocks[j];
    const uint slot = shortlist_slots[j];
    if (slot != 0xFFFFFFFFu) {
        const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
        const size_t kh_off = (size_t)kh * (size_t)params.head_dim;
        const bool vec4_ok = ((params.head_dim & 3u) == 0u);
        const uint hd4 = params.head_dim >> 2;

        for (uint g_base = 0u; g_base < gsize; g_base += 8u) {
            const uint g_cnt = min(8u, gsize - g_base);
            float lse_max[8];
            float lse_sum[8];
            for (uint gi = 0u; gi < g_cnt; ++gi) {
                lse_max[gi] = -INFINITY;
                lse_sum[gi] = 0.0f;
            }

            for (uint s = 0u; s < params.block_size; ++s) {
                const size_t row = (size_t)slot * (size_t)params.block_size + (size_t)s;
                const size_t k_base = row * kv_stride + kh_off;
                const float sk_scale = k_scales[row * (size_t)params.n_kv_heads + (size_t)kh] * params.scale;

                float partial[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                if (vec4_ok) {
                    device const char4* k4 = (device const char4*)(k_i8 + k_base);
                    for (uint d4 = simd_lane; d4 < hd4; d4 += 32u) {
                        const float4 fk = float4(k4[d4]);
                        for (uint gi = 0u; gi < g_cnt; ++gi) {
                            const size_t q_off = (size_t)(h0 + g_base + gi) * (size_t)params.head_dim;
                            const float4 qv = ((device const float4*)(q + q_off))[d4];
                            partial[gi] += dot(qv, fk);
                        }
                    }
                } else {
                    for (uint d = simd_lane; d < params.head_dim; d += 32u) {
                        const float fk = float(k_i8[k_base + d]);
                        for (uint gi = 0u; gi < g_cnt; ++gi) {
                            const float qv = q[(size_t)(h0 + g_base + gi) * (size_t)params.head_dim + (size_t)d];
                            partial[gi] = fma(qv, fk, partial[gi]);
                        }
                    }
                }

                for (uint gi = 0u; gi < g_cnt; ++gi) {
                    const float sc = simd_sum(partial[gi]) * sk_scale;
                    if (simd_lane == 0u) {
                        if (s == 0u) {
                            lse_max[gi] = sc;
                            lse_sum[gi] = 1.0f;
                        } else {
                            const float nm = max(lse_max[gi], sc);
                            lse_sum[gi] = lse_sum[gi] * exp(lse_max[gi] - nm) + exp(sc - nm);
                            lse_max[gi] = nm;
                        }
                    }
                }
            }

            if (simd_lane == 0u) {
                for (uint gi = 0u; gi < g_cnt; ++gi) {
                    const size_t out_idx = (size_t)(h0 + g_base + gi) * (size_t)params.max_shortlist_stride + (size_t)j;
                    out_stage2_head_scores[out_idx] = lse_max[gi] + log(max(lse_sum[gi], 1.0e-30f));
                }
            }
        }
    } else if (simd_lane == 0u) {
        for (uint g = 0u; g < gsize; ++g) {
            const uint h = h0 + g;
            const size_t out_idx = (size_t)h * (size_t)params.max_shortlist_stride + (size_t)j;
            float out_val = -INFINITY;
            if (blk < params.elig_blocks) {
                const float s1 = stage1_head_scores[(size_t)h * (size_t)params.elig_blocks + (size_t)blk];
                if (isfinite(s1) && s1 > -1.0e19f) {
                    out_val = s1 - params.evicted_slack_bias;
                }
            }
            out_stage2_head_scores[out_idx] = out_val;
        }
    }
}

inline bool p6_has_res_in_range(threadgroup const uint* res_blks, uint res_k, uint lo, uint hi) {
    for (uint i = 0u; i < res_k; ++i) {
        const uint b = res_blks[i];
        if (b >= hi) {
            return false;
        }
        if (b >= lo) {
            return true;
        }
    }
    return false;
}

inline uint p6_emit_disjoint_hier_bg(
    threadgroup const uint* res_blks,
    uint res_k,
    uint elig_blocks,
    uint l1_base,
    uint l2_base,
    uint l3_base,
    float log_l0,
    uint bg_out_cap,
    device uint* out_bg_node_ids,
    device float* out_bg_log_w,
    thread uint* out_overflow_drops
) {
    *out_overflow_drops = 0u;
    if (elig_blocks == 0u) {
        return 0u;
    }
    const float log_l1 = log_l0 + 2.7725887222f; // log(16)
    const float log_l2 = log_l0 + 5.5451774445f; // log(256)
    const float log_l3 = log_l0 + 8.3177661667f; // log(4096)

    // `res_blks[0..res_k)` is sorted strictly ascending, and the L3->L2->L1->L0
    // DFS visits disjoint [lo, hi) intervals in strictly ascending order.
    // A single advancing cursor `r_ptr` checks interval occupancy in O(1) amortized!
    uint r_ptr = 0u;
    uint bg_cnt = 0u;
    uint drops = 0u;
    const uint n_l3 = (elig_blocks + 4095u) >> 12;
    for (uint g3 = 0u; g3 < n_l3; ++g3) {
        const uint lo3 = g3 << 12;
        const uint hi3 = lo3 + 4096u;
        while (r_ptr < res_k && res_blks[r_ptr] < lo3) ++r_ptr;
        if (l3_base > 0u && hi3 <= elig_blocks && (r_ptr >= res_k || res_blks[r_ptr] >= hi3)) {
            if (bg_cnt < bg_out_cap) {
                out_bg_node_ids[bg_cnt] = l3_base + g3;
                out_bg_log_w[bg_cnt] = log_l3;
                bg_cnt += 1u;
            } else {
                drops += 1u;
            }
            continue;
        }
        for (uint s2 = 0u; s2 < 16u; ++s2) {
            const uint g2 = (g3 << 4) + s2;
            const uint lo2 = g2 << 8;
            if (lo2 >= elig_blocks) {
                break;
            }
            const uint hi2 = lo2 + 256u;
            while (r_ptr < res_k && res_blks[r_ptr] < lo2) ++r_ptr;
            if (l2_base > 0u && hi2 <= elig_blocks && (r_ptr >= res_k || res_blks[r_ptr] >= hi2)) {
                if (bg_cnt < bg_out_cap) {
                    out_bg_node_ids[bg_cnt] = l2_base + g2;
                    out_bg_log_w[bg_cnt] = log_l2;
                    bg_cnt += 1u;
                } else {
                    drops += 1u;
                }
                continue;
            }
            for (uint s1 = 0u; s1 < 16u; ++s1) {
                const uint g1 = (g2 << 4) + s1;
                const uint lo1 = g1 << 4;
                if (lo1 >= elig_blocks) {
                    break;
                }
                const uint hi1 = lo1 + 16u;
                while (r_ptr < res_k && res_blks[r_ptr] < lo1) ++r_ptr;
                if (l1_base > 0u && hi1 <= elig_blocks && (r_ptr >= res_k || res_blks[r_ptr] >= hi1)) {
                    if (bg_cnt < bg_out_cap) {
                        out_bg_node_ids[bg_cnt] = l1_base + g1;
                        out_bg_log_w[bg_cnt] = log_l1;
                        bg_cnt += 1u;
                    } else {
                        drops += 1u;
                    }
                    continue;
                }
                const uint b_end = min(hi1, elig_blocks);
                for (uint b = lo1; b < b_end; ++b) {
                    while (r_ptr < res_k && res_blks[r_ptr] < b) ++r_ptr;
                    if (r_ptr < res_k && res_blks[r_ptr] == b) {
                        ++r_ptr;
                        continue;
                    }
                    if (bg_cnt < bg_out_cap) {
                        out_bg_node_ids[bg_cnt] = b;
                        out_bg_log_w[bg_cnt] = log_l0;
                        bg_cnt += 1u;
                    } else {
                        drops += 1u;
                    }
                }
            }
        }
    }
    *out_overflow_drops = drops;
    return bg_cnt;
}

// ---------------------------------------------------------------------------
// 53. Phase VI (P6-G2): Head-Normalized Capped-Submodular Top-K Selection
//     Parallel 8-SIMDgroup softmax into TG-SRAM tg_probs[32][128] (device
//     fallback if n_heads>32 or sl_cnt>128), SIMD-reduced greedy F_tau^sticky(S),
//     single-writer sticky update, and optional GPU-native disjoint L3->L2->L1->L0
//     hierarchical bg frontier emission into router_meta[4] (0 extra dispatches).
//     Grid: (1, 1, 1); TG: (256, 1, 1)
// ---------------------------------------------------------------------------

union P6TgProbsUnion {
    float f32[32 * 128]; // 16 KiB: exact FP32 for n_heads <= 32, sl_cnt <= 128
    half f16[32 * 256];  // 16 KiB: TG-SRAM FP16 for n_heads <= 32, 128 < sl_cnt <= 256 (R11 backfill!)
};

kernel void p6_select_submodular_topk_f32(
    device float* stage2_head_scores [[buffer(0)]],
    device const uint* shortlist_blocks [[buffer(1)]],
    device const uint* shortlist_slots [[buffer(2)]],
    device const uint* shortlist_count_buf [[buffer(3)]],
    device const float* head_weights [[buffer(4)]],
    device uint* out_selected_blocks [[buffer(5)]],
    device uint* out_selected_slots [[buffer(6)]],
    device uint* out_router_meta [[buffer(7)]],
    device uint* out_selected_bitset [[buffer(8)]],
    device float* sticky_scores [[buffer(9)]],
    device uint* out_bg_node_ids [[buffer(10)]],
    device float* out_bg_log_w [[buffer(11)]],
    device float* xlayer_sticky_scores [[buffer(12)]],
    constant P6SubmodularTopKParams& params [[buffer(13)]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    threadgroup P6TgProbsUnion tg_probs;
    threadgroup float tg_cov[64];
    threadgroup float tg_w[64];
    threadgroup uchar tg_picked[256];
    threadgroup uchar tg_valid[256];
    threadgroup uint tg_sl_blk[256];
    threadgroup uint tg_sl_slot[256];
    threadgroup float tg_cand_u_layer[256];
    threadgroup float tg_cand_u_xlayer[256];
    threadgroup float tg_sg_gain[8];
    threadgroup uint tg_sg_j[8];
    threadgroup uint tg_sg_blk[8];
    threadgroup uint tg_sl_bits[512];
    threadgroup uint tg_res_blks[256];
    threadgroup float tg_all_hmax[64];
    threadgroup float tg_all_hinv[64];
    threadgroup float tg_sticky_max_p[256];
    threadgroup uint tg_chosen_k;
    threadgroup uint tg_adaptive_stopped;
    threadgroup uint tg_stop_greedy;
    threadgroup float tg_total_w;

    // 0. Always clear selected_bitset when requested.
    if (params.write_bitset != 0u && params.elig_blocks > 0u) {
        const uint n_words = (params.elig_blocks + 31u) >> 5;
        for (uint w = tid; w < n_words; w += 256u) {
            out_selected_bitset[w] = 0u;
        }
    }

    const uint sl_cnt = min(shortlist_count_buf[0], min(params.max_shortlist_stride, 256u));
    const uint k_cap = min(params.k_max, sl_cnt);
    if (sl_cnt == 0u || k_cap == 0u || params.n_heads == 0u || params.n_heads > 64u) {
        if (tid == 0u) {
            out_router_meta[0] = 0u;
            out_router_meta[1] = 0u;
            out_router_meta[2] = 0u;
            out_router_meta[3] = 0u;
            uint bg_drops = 0u;
            if (params.emit_hier_bg != 0u) {
                const uint bg_cnt = p6_emit_disjoint_hier_bg(
                    tg_res_blks,
                    0u,
                    params.elig_blocks,
                    params.bg_tree_l1_base,
                    params.bg_tree_l2_base,
                    params.bg_tree_l3_base,
                    params.bg_l0_log_w,
                    params.bg_out_cap,
                    out_bg_node_ids,
                    out_bg_log_w,
                    &bg_drops
                );
                out_router_meta[4] = bg_cnt;
                out_router_meta[5] += bg_cnt;
            }
            if (params.router_meta_words >= 16u) {
                uint sl_res = 0u;
                for (uint j = 0u; j < sl_cnt; ++j) {
                    if (shortlist_slots[j] != 0xFFFFFFFFu) {
                        sl_res += 1u;
                    }
                }
                out_router_meta[7] += params.elig_blocks;
                out_router_meta[8] += sl_cnt;
                out_router_meta[9] += sl_res;
                out_router_meta[13] += bg_drops;
            }
            if (params.record_layer_ord < 48u && params.router_meta_words >= 16u + params.record_layer_ord + 1u) {
                out_router_meta[16u + params.record_layer_ord] = 0u;
            }
        }
        return;
    }

    const bool use_tg_probs_f32 = (params.n_heads <= 32u && sl_cnt <= 128u);
    const bool use_tg_probs_f16 = (!use_tg_probs_f32 && params.n_heads <= 32u && sl_cnt <= 256u);
    const bool use_tg_probs = use_tg_probs_f32 || use_tg_probs_f16;

    if (tid < sl_cnt) {
        const uint blk = shortlist_blocks[tid];
        const uint slot = shortlist_slots[tid];
        tg_sl_blk[tid] = blk;
        tg_sl_slot[tid] = slot;
        tg_picked[tid] = 0u;
        tg_valid[tid] = (params.require_resident == 0u || slot != 0xFFFFFFFFu) ? 1u : 0u;
        float su_c = 0.0f;
        if (params.use_sticky != 0u && params.sticky_beta > 0.0f && blk < params.elig_blocks) {
            const float raw_su = sticky_scores[blk];
            if (isfinite(raw_su) && raw_su > 0.0f) {
                su_c = clamp(raw_su, 0.0f, 1.0f);
            }
        }
        tg_cand_u_layer[tid] = su_c;
        float xl_c = 0.0f;
        if (params.use_xlayer != 0u && params.xlayer_alpha > 0.0f && blk < params.elig_blocks) {
            const float raw_xl = xlayer_sticky_scores[blk];
            if (isfinite(raw_xl) && raw_xl > 0.0f) {
                xl_c = clamp(raw_xl, 0.0f, 1.0f);
            }
        }
        tg_cand_u_xlayer[tid] = xl_c;
    }
    if (tid < params.n_heads) {
        tg_cov[tid] = 0.0f;
        tg_w[tid] = (params.use_head_weights != 0u) ? head_weights[tid] : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tw = 0.0f;
        for (uint h = 0u; h < params.n_heads; ++h) {
            tw += tg_w[h];
        }
        tg_total_w = tw;
        tg_chosen_k = 0u;
        tg_adaptive_stopped = 0u;
        tg_stop_greedy = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool do_layer_sticky = (params.use_sticky != 0u && params.sticky_beta > 0.0f && params.elig_blocks > 0u);
    const bool do_xlayer_sticky = (params.use_xlayer != 0u && params.xlayer_alpha > 0.0f && params.elig_blocks > 0u);
    const bool need_orig_sticky_dist = (params.norm_resident_only != 0u && params.sticky_resident_only == 0u && (do_layer_sticky || do_xlayer_sticky));

    // 1a. When norm_resident_only=1 and sticky_resident_only=0, capture original all-entry
    //     softmax max_h p_all[h, j] BEFORE stage2_head_scores can be overwritten (primary 2x2).
    if (need_orig_sticky_dist) {
        for (uint h = simd_id; h < params.n_heads; h += 8u) {
            const size_t h_off = (size_t)h * (size_t)params.max_shortlist_stride;
            float hmax_a = -INFINITY;
            for (uint j = simd_lane; j < sl_cnt; j += 32u) {
                const float s = stage2_head_scores[h_off + (size_t)j];
                if (isfinite(s) && s >= -1.0e19f) {
                    hmax_a = max(hmax_a, s);
                }
            }
            hmax_a = simd_max(hmax_a);

            float hsum_a = 0.0f;
            if (isfinite(hmax_a)) {
                for (uint j = simd_lane; j < sl_cnt; j += 32u) {
                    const float s = stage2_head_scores[h_off + (size_t)j];
                    if (isfinite(s) && s >= -1.0e19f) {
                        hsum_a += exp((s - hmax_a) * params.inv_temp);
                    }
                }
            }
            hsum_a = simd_sum(hsum_a);
            if (simd_lane == 0u) {
                tg_all_hmax[h] = hmax_a;
                tg_all_hinv[h] = (isfinite(hmax_a) && hsum_a > 0.0f) ? (1.0f / hsum_a) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < sl_cnt) {
            float mp = 0.0f;
            for (uint h = 0u; h < params.n_heads; ++h) {
                const float inv_s = tg_all_hinv[h];
                if (inv_s <= 0.0f) {
                    continue;
                }
                const float s = stage2_head_scores[(size_t)h * (size_t)params.max_shortlist_stride + (size_t)tid];
                if (isfinite(s) && s >= -1.0e19f) {
                    mp = max(mp, exp((s - tg_all_hmax[h]) * params.inv_temp) * inv_s);
                }
            }
            tg_sticky_max_p[tid] = mp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 1b. Normalize stage2_head_scores[h, 0..sl_cnt) in parallel across 8 SIMDgroups (1 barrier total!).
    //     When norm_resident_only=1 (R01/R11), mask invalid/evicted slots BEFORE softmax max & sum.
    for (uint h = simd_id; h < params.n_heads; h += 8u) {
        const size_t h_off = (size_t)h * (size_t)params.max_shortlist_stride;
        float hmax = -INFINITY;
        for (uint j = simd_lane; j < sl_cnt; j += 32u) {
            if (params.norm_resident_only != 0u && tg_valid[j] == 0u) {
                continue;
            }
            const float s = stage2_head_scores[h_off + (size_t)j];
            if (isfinite(s) && s >= -1.0e19f) {
                hmax = max(hmax, s);
            }
        }
        hmax = simd_max(hmax);

        float hsum = 0.0f;
        if (isfinite(hmax)) {
            for (uint j = simd_lane; j < sl_cnt; j += 32u) {
                if (params.norm_resident_only != 0u && tg_valid[j] == 0u) {
                    continue;
                }
                const float s = stage2_head_scores[h_off + (size_t)j];
                if (isfinite(s) && s >= -1.0e19f) {
                    hsum += exp((s - hmax) * params.inv_temp);
                }
            }
        }
        hsum = simd_sum(hsum);
        const float inv_hsum = (hsum > 0.0f) ? (1.0f / hsum) : 0.0f;

        for (uint j = simd_lane; j < sl_cnt; j += 32u) {
            const bool res_ok = (params.norm_resident_only == 0u || tg_valid[j] != 0u);
            const float s = stage2_head_scores[h_off + (size_t)j];
            const bool ok = res_ok && isfinite(s) && s >= -1.0e19f && isfinite(hmax);
            const float p = ok ? (exp((s - hmax) * params.inv_temp) * inv_hsum) : 0.0f;
            if (use_tg_probs_f32) {
                tg_probs.f32[h * 128u + j] = p;
            } else if (use_tg_probs_f16) {
                tg_probs.f16[h * 256u + j] = half(p);
            } else {
                stage2_head_scores[h_off + (size_t)j] = p;
            }
        }
    }
    if (use_tg_probs) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // 2. Pin sink blocks [0..pin_sink_blocks) in ascending blk_id order.
    if (tid == 0u) {
        uint ck = 0u;
        for (uint pin_target = 0u; pin_target < params.pin_sink_blocks && ck < k_cap; ++pin_target) {
            for (uint j = 0u; j < sl_cnt; ++j) {
                if (tg_picked[j] == 0u && tg_valid[j] != 0u && tg_sl_blk[j] == pin_target) {
                    tg_picked[j] = 1u;
                    out_selected_blocks[ck] = tg_sl_blk[j];
                    out_selected_slots[ck] = tg_sl_slot[j];
                    for (uint h = 0u; h < params.n_heads; ++h) {
                        const float p = use_tg_probs_f32
                            ? tg_probs.f32[h * 128u + j]
                            : (use_tg_probs_f16
                                ? float(tg_probs.f16[h * 256u + j])
                                : stage2_head_scores[(size_t)h * (size_t)params.max_shortlist_stride + (size_t)j]);
                        tg_cov[h] = min(params.submodular_tau, tg_cov[h] + p);
                    }
                    ck += 1u;
                    break;
                }
            }
        }
        tg_chosen_k = ck;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Greedy capped-submodular selection F_tau^sticky(S) with SIMD-reduced argmax.
    while (tg_chosen_k < k_cap && tg_stop_greedy == 0u) {
        if (params.adaptive_thresh > 0.0f) {
            if (tid == 0u && tg_chosen_k >= params.k_min) {
                const float denom = max(tg_total_w * params.submodular_tau, 1.0e-12f);
                float cov_sum = 0.0f;
                for (uint h = 0u; h < params.n_heads; ++h) {
                    cov_sum += tg_w[h] * tg_cov[h];
                }
                if ((cov_sum / denom) >= params.adaptive_thresh) {
                    tg_adaptive_stopped = 1u;
                    tg_stop_greedy = 1u;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tg_stop_greedy != 0u) {
                break;
            }
        }

        float my_gain = -1.0f;
        uint my_j = 0xFFFFFFFFu;
        uint my_blk = 0xFFFFFFFFu;
        if (tid < sl_cnt && tg_picked[tid] == 0u && tg_valid[tid] != 0u) {
            float gain = 0.0f;
            if (params.sticky_beta > 0.0f && (params.use_sticky != 0u || params.use_xlayer != 0u)) {
                const float xl_eff = (params.use_xlayer != 0u) ? clamp(params.xlayer_alpha * tg_cand_u_xlayer[tid], 0.0f, 1.0f) : 0.0f;
                const float u_eff = max(tg_cand_u_layer[tid], xl_eff);
                gain = params.sticky_beta * u_eff;
            }
            if (use_tg_probs_f32) {
                for (uint h = 0u; h < params.n_heads; ++h) {
                    const float p = tg_probs.f32[h * 128u + tid];
                    const float next_c = min(params.submodular_tau, tg_cov[h] + p);
                    gain += tg_w[h] * (next_c - tg_cov[h]);
                }
            } else if (use_tg_probs_f16) {
                for (uint h = 0u; h < params.n_heads; ++h) {
                    const float p = float(tg_probs.f16[h * 256u + tid]);
                    const float next_c = min(params.submodular_tau, tg_cov[h] + p);
                    gain += tg_w[h] * (next_c - tg_cov[h]);
                }
            } else {
                for (uint h = 0u; h < params.n_heads; ++h) {
                    const float p = stage2_head_scores[(size_t)h * (size_t)params.max_shortlist_stride + (size_t)tid];
                    const float next_c = min(params.submodular_tau, tg_cov[h] + p);
                    gain += tg_w[h] * (next_c - tg_cov[h]);
                }
            }
            my_gain = gain;
            my_j = tid;
            my_blk = tg_sl_blk[tid];
        }

        // Intra-SIMDgroup deterministic argmax reduction (0 barriers!).
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float rg = simd_shuffle_down(my_gain, off);
            const uint rj = simd_shuffle_down(my_j, off);
            const uint rb = simd_shuffle_down(my_blk, off);
            if (rj != 0xFFFFFFFFu &&
                (my_j == 0xFFFFFFFFu || rg > my_gain || (rg == my_gain && rb < my_blk))) {
                my_gain = rg;
                my_j = rj;
                my_blk = rb;
            }
        }
        if (simd_lane == 0u) {
            tg_sg_gain[simd_id] = my_gain;
            tg_sg_j[simd_id] = my_j;
            tg_sg_blk[simd_id] = my_blk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float best_g = -1.0f;
            uint best_j = 0xFFFFFFFFu;
            uint best_b = 0xFFFFFFFFu;
            for (uint s = 0u; s < 8u; ++s) {
                const uint rj = tg_sg_j[s];
                const float rg = tg_sg_gain[s];
                const uint rb = tg_sg_blk[s];
                if (rj != 0xFFFFFFFFu &&
                    (best_j == 0xFFFFFFFFu || rg > best_g || (rg == best_g && rb < best_b))) {
                    best_g = rg;
                    best_j = rj;
                    best_b = rb;
                }
            }
            if (best_j != 0xFFFFFFFFu) {
                tg_picked[best_j] = 1u;
                const uint ck = tg_chosen_k;
                out_selected_blocks[ck] = tg_sl_blk[best_j];
                out_selected_slots[ck] = tg_sl_slot[best_j];
                for (uint h = 0u; h < params.n_heads; ++h) {
                    const float p = use_tg_probs_f32
                        ? tg_probs.f32[h * 128u + best_j]
                        : (use_tg_probs_f16
                            ? float(tg_probs.f16[h * 256u + best_j])
                            : stage2_head_scores[(size_t)h * (size_t)params.max_shortlist_stride + (size_t)best_j]);
                    tg_cov[h] = min(params.submodular_tau, tg_cov[h] + p);
                }
                tg_chosen_k = ck + 1u;
            } else {
                tg_stop_greedy = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3b. Strictly post-selection causal per-layer & forward cross-layer sticky updates.
    //     Each block < 16384 is written by strictly ONE thread (zero cross-SIMDgroup WAW/RAW hazard).
    if (do_layer_sticky || do_xlayer_sticky) {
        const bool need_full_decay = do_layer_sticky || (do_xlayer_sticky && params.decay_xlayer != 0u);
        if (need_full_decay) {
            const uint n_sl_words = min((params.elig_blocks + 31u) >> 5, 512u);
            for (uint w = tid; w < n_sl_words; w += 256u) {
                tg_sl_bits[w] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                for (uint j = 0u; j < sl_cnt; ++j) {
                    if (params.sticky_resident_only != 0u && tg_valid[j] == 0u) {
                        continue;
                    }
                    const uint b = tg_sl_blk[j];
                    if (b < params.elig_blocks && b < 16384u) {
                        tg_sl_bits[b >> 5] |= (1u << (b & 31u));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (do_layer_sticky) {
            for (uint m = tid; m < params.elig_blocks; m += 256u) {
                if (m < 16384u && ((tg_sl_bits[m >> 5] & (1u << (m & 31u))) != 0u)) {
                    continue;
                }
                const float u_prev = sticky_scores[m];
                const float clean = (isfinite(u_prev) && u_prev > 0.0f) ? u_prev : 0.0f;
                sticky_scores[m] = clamp(params.sticky_gamma * clean, 0.0f, 1.0f);
            }
        }
        if (do_xlayer_sticky && params.decay_xlayer != 0u) {
            for (uint m = tid; m < params.elig_blocks; m += 256u) {
                if (m < 16384u && ((tg_sl_bits[m >> 5] & (1u << (m & 31u))) != 0u)) {
                    continue;
                }
                const float x_prev = xlayer_sticky_scores[m];
                const float clean = (isfinite(x_prev) && x_prev > 0.0f) ? x_prev : 0.0f;
                xlayer_sticky_scores[m] = clamp(params.sticky_gamma * clean, 0.0f, 1.0f);
            }
        }
        if (need_full_decay) {
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
        if (tid < sl_cnt && (params.sticky_resident_only == 0u || tg_valid[tid] != 0u)) {
            const uint b = tg_sl_blk[tid];
            if (b < params.elig_blocks) {
                float max_p = 0.0f;
                if (need_orig_sticky_dist) {
                    max_p = tg_sticky_max_p[tid];
                } else {
                    for (uint h = 0u; h < params.n_heads; ++h) {
                        const float p = use_tg_probs_f32
                            ? tg_probs.f32[h * 128u + tid]
                            : (use_tg_probs_f16
                                ? float(tg_probs.f16[h * 256u + tid])
                                : stage2_head_scores[(size_t)h * (size_t)params.max_shortlist_stride + (size_t)tid]);
                        max_p = max(max_p, p);
                    }
                }
                const float cl_p = clamp(max_p, 0.0f, 1.0f);
                if (do_layer_sticky) {
                    const float decayed_u = clamp(params.sticky_gamma * tg_cand_u_layer[tid], 0.0f, 1.0f);
                    sticky_scores[b] = max(decayed_u, cl_p);
                }
                if (do_xlayer_sticky) {
                    const float base_x = (params.decay_xlayer != 0u)
                        ? clamp(params.sticky_gamma * tg_cand_u_xlayer[tid], 0.0f, 1.0f)
                        : tg_cand_u_xlayer[tid];
                    xlayer_sticky_scores[b] = max(base_x, cl_p);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // 4. Insertion sort ascending by blk_id, emit selected_bitset, optional disjoint hierarchical bg
    //    frontier into router_meta[4], and write metadata.
    if (tid == 0u) {
        const uint ck = tg_chosen_k;
        for (uint i = 1u; i < ck; ++i) {
            const uint kb = out_selected_blocks[i];
            const uint ks = out_selected_slots[i];
            uint j = i;
            while (j > 0u && out_selected_blocks[j - 1u] > kb) {
                out_selected_blocks[j] = out_selected_blocks[j - 1u];
                out_selected_slots[j] = out_selected_slots[j - 1u];
                j -= 1u;
            }
            out_selected_blocks[j] = kb;
            out_selected_slots[j] = ks;
        }

        uint res_k = 0u;
        const uint n_words = (params.elig_blocks + 31u) >> 5;
        for (uint ci = 0u; ci < ck; ++ci) {
            if (out_selected_slots[ci] != 0xFFFFFFFFu) {
                const uint b = out_selected_blocks[ci];
                tg_res_blks[res_k] = b;
                res_k += 1u;
                if (params.write_bitset != 0u) {
                    const uint word = b >> 5;
                    if (word < n_words) {
                        out_selected_bitset[word] |= (1u << (b & 31u));
                    }
                }
            }
        }
        out_router_meta[0] = ck;
        out_router_meta[1] = res_k;
        out_router_meta[2] = tg_adaptive_stopped;
        out_router_meta[3] = (ck >= k_cap && tg_adaptive_stopped == 0u) ? 1u : 0u;
        uint bg_drops = 0u;
        if (params.emit_hier_bg != 0u) {
            const uint bg_cnt = p6_emit_disjoint_hier_bg(
                tg_res_blks,
                res_k,
                params.elig_blocks,
                params.bg_tree_l1_base,
                params.bg_tree_l2_base,
                params.bg_tree_l3_base,
                params.bg_l0_log_w,
                params.bg_out_cap,
                out_bg_node_ids,
                out_bg_log_w,
                &bg_drops
            );
            out_router_meta[4] = bg_cnt;
            out_router_meta[5] += bg_cnt;
        }
        out_router_meta[6] += res_k;
        if (params.router_meta_words >= 16u) {
            uint sl_res = 0u;
            for (uint j = 0u; j < sl_cnt; ++j) {
                if (tg_sl_slot[j] != 0xFFFFFFFFu) {
                    sl_res += 1u;
                }
            }
            out_router_meta[7] += params.elig_blocks;
            out_router_meta[8] += sl_cnt;
            out_router_meta[9] += sl_res;
            out_router_meta[10] += ck;
            out_router_meta[11] += res_k;
            out_router_meta[12] += (ck - res_k);
            out_router_meta[13] += bg_drops;
        }
        if (params.record_layer_ord < 48u && params.router_meta_words >= 16u + params.record_layer_ord + 1u) {
            out_router_meta[16u + params.record_layer_ord] = ck;
        }
        if (params.router_meta_words == 64u && params.record_layer_ord < 16u) {
            out_router_meta[14] = params.record_layer_ord;
        }
    }
}

// ---------------------------------------------------------------------------
// 54. Phase VI (P6-G2): Lag-0 Slot-Indirect INT8 Recall + Disjoint Hierarchical
//     or L0-Bitset Background 4-Region One-Softmax Decode SDPA
//     Branchless 4-region split loops + float4/char4 vectorized loads.
//     Grid: (n_heads, 1, 1); TG: (256, 1, 1)
// ---------------------------------------------------------------------------

kernel void causal_sdpa_swa_ckv_i8_bg_indirect_f32(
    device const float* q [[buffer(0)]],
    device const float* k_pref [[buffer(1)]],
    device const float* v_pref [[buffer(2)]],
    device const char* k_ckv_i8 [[buffer(3)]],
    device const char* v_ckv_i8 [[buffer(4)]],
    device const float* k_ckv_scales [[buffer(5)]],
    device const float* v_ckv_scales [[buffer(6)]],
    device const uint* selected_slots [[buffer(7)]],
    device const uint* router_meta [[buffer(8)]],
    device const float* k_ring [[buffer(9)]],
    device const float* v_ring [[buffer(10)]],
    device const float* k_bg [[buffer(11)]],
    device const float* v_bg [[buffer(12)]],
    device const float* bg_log_w [[buffer(13)]],
    device const uint* bg_node_ids [[buffer(14)]],
    device const uint* selected_bitset [[buffer(15)]],
    device float* out [[buffer(16)]],
    constant CausalSdpaSwaCkvI8BgIndirectParams& params [[buffer(17)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint h = tg_id.x;
    if (h >= params.n_heads || params.head_dim == 0u || params.head_dim > 256u) {
        return;
    }

    const uint gsize = params.n_heads / params.n_kv_heads;
    const uint kh = h / gsize;
    const size_t q_base = (size_t)h * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kh * (size_t)params.head_dim;

    const uint chosen_k = router_meta[0];
    const uint q_start = (params.start_tok_pos > params.swa_window) ? (params.start_tok_pos - params.swa_window) : 0u;
    const uint tok_keys = params.start_tok_pos - q_start + 1u;
    const uint bg_keys = (params.bg_use_l0_bitset != 0u)
        ? params.elig_blocks
        : ((params.bg_count_from_meta != 0u) ? router_meta[4] : params.bg_count);

    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];
    threadgroup float tg_factor[8];
    threadgroup float4 tg_acc4[8][32];

    float sg_max = -INFINITY;
    float sg_sum = 0.0f;
    bool sg_active = false;

    if ((params.head_dim & 3u) == 0u) {
        const uint hd4 = params.head_dim >> 2;
        const uint num_chunks4 = (hd4 + 31u) >> 5; // <= 2 for head_dim <= 256
        float4 q_reg4[2];
        float4 acc4[2];
        device const float4* q4 = (device const float4*)(q + q_base);
        for (uint c = 0u; c < num_chunks4; ++c) {
            const uint d4 = c * 32u + simd_lane;
            q_reg4[c] = (d4 < hd4) ? q4[d4] : float4(0.0f);
            acc4[c] = float4(0.0f);
        }

        // Region 1: Prefix FP32
        for (uint ki = simd_id; ki < params.prefix_len; ki += simd_groups) {
            const size_t kv_base = (size_t)ki * kv_stride + kv_head_off;
            device const float4* k4 = (device const float4*)(k_pref + kv_base);
            device const float4* v4 = (device const float4*)(v_pref + kv_base);
            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks4; ++c) {
                const uint d4 = c * 32u + simd_lane;
                if (d4 < hd4) {
                    partial += dot(q_reg4[c], k4[d4]);
                }
            }
            const float score = simd_sum(partial) * params.scale;
            if (!isfinite(score)) continue;
            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) acc4[c] = v4[d4];
                }
                sg_active = true;
            } else {
                const float nm = max(sg_max, score);
                const float rs = exp(sg_max - nm);
                const float wt = exp(score - nm);
                sg_sum = sg_sum * rs + wt;
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) acc4[c] = fma(wt, v4[d4], acc4[c] * rs);
                }
                sg_max = nm;
            }
        }

        // Region 2: Exact INT8 Recall (slot loaded ONCE per block, char4 vectorized!)
        for (uint bi = 0u; bi < chosen_k; ++bi) {
            const uint slot = selected_slots[bi];
            if (slot == 0xFFFFFFFFu) {
                continue;
            }
            const size_t slot_row_base = (size_t)slot * (size_t)params.block_size;
            for (uint s = simd_id; s < params.block_size; s += simd_groups) {
                const size_t row = slot_row_base + (size_t)s;
                const size_t kv_base = row * kv_stride + kv_head_off;
                const float sk_scale = k_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh] * params.scale;
                const float sv_i8 = v_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh];
                device const char4* k4 = (device const char4*)(k_ckv_i8 + kv_base);
                device const char4* v4 = (device const char4*)(v_ckv_i8 + kv_base);
                float partial = 0.0f;
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) {
                        partial += dot(q_reg4[c], float4(k4[d4]));
                    }
                }
                const float score = simd_sum(partial) * sk_scale;
                if (!isfinite(score)) continue;
                if (!sg_active) {
                    sg_max = score;
                    sg_sum = 1.0f;
                    for (uint c = 0u; c < num_chunks4; ++c) {
                        const uint d4 = c * 32u + simd_lane;
                        if (d4 < hd4) acc4[c] = float4(v4[d4]) * sv_i8;
                    }
                    sg_active = true;
                } else {
                    const float nm = max(sg_max, score);
                    const float rs = exp(sg_max - nm);
                    const float wt = exp(score - nm);
                    const float wv = wt * sv_i8;
                    sg_sum = sg_sum * rs + wt;
                    for (uint c = 0u; c < num_chunks4; ++c) {
                        const uint d4 = c * 32u + simd_lane;
                        if (d4 < hd4) acc4[c] = fma(wv, float4(v4[d4]), acc4[c] * rs);
                    }
                    sg_max = nm;
                }
            }
        }

        // Region 3: SWA Ring FP32
        for (uint ti = simd_id; ti < tok_keys; ti += simd_groups) {
            const uint pos = q_start + ti;
            const uint ring_slot = (params.ring_cap == 0u) ? pos : (pos % params.ring_cap);
            const size_t kv_base = (size_t)ring_slot * kv_stride + kv_head_off;
            device const float4* k4 = (device const float4*)(k_ring + kv_base);
            device const float4* v4 = (device const float4*)(v_ring + kv_base);
            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks4; ++c) {
                const uint d4 = c * 32u + simd_lane;
                if (d4 < hd4) {
                    partial += dot(q_reg4[c], k4[d4]);
                }
            }
            const float score = simd_sum(partial) * params.scale;
            if (!isfinite(score)) continue;
            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) acc4[c] = v4[d4];
                }
                sg_active = true;
            } else {
                const float nm = max(sg_max, score);
                const float rs = exp(sg_max - nm);
                const float wt = exp(score - nm);
                sg_sum = sg_sum * rs + wt;
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) acc4[c] = fma(wt, v4[d4], acc4[c] * rs);
                }
                sg_max = nm;
            }
        }

        // Region 4: Disjoint Background Summary FP32 (hierarchical indexed or L0 bitset)
        if (params.bg_use_l0_bitset != 0u) {
            for (uint bi = simd_id; bi < bg_keys; bi += simd_groups) {
                if ((selected_bitset[bi >> 5] & (1u << (bi & 31u))) != 0u) {
                    continue;
                }
                const size_t kv_base = (size_t)bi * kv_stride + kv_head_off;
                device const float4* k4 = (device const float4*)(k_bg + kv_base);
                device const float4* v4 = (device const float4*)(v_bg + kv_base);
                float partial = 0.0f;
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) {
                        partial += dot(q_reg4[c], k4[d4]);
                    }
                }
                const float score = simd_sum(partial) * params.scale + params.bg_l0_log_w;
                if (!isfinite(score)) continue;
                if (!sg_active) {
                    sg_max = score;
                    sg_sum = 1.0f;
                    for (uint c = 0u; c < num_chunks4; ++c) {
                        const uint d4 = c * 32u + simd_lane;
                        if (d4 < hd4) acc4[c] = v4[d4];
                    }
                    sg_active = true;
                } else {
                    const float nm = max(sg_max, score);
                    const float rs = exp(sg_max - nm);
                    const float wt = exp(score - nm);
                    sg_sum = sg_sum * rs + wt;
                    for (uint c = 0u; c < num_chunks4; ++c) {
                        const uint d4 = c * 32u + simd_lane;
                        if (d4 < hd4) acc4[c] = fma(wt, v4[d4], acc4[c] * rs);
                    }
                    sg_max = nm;
                }
            }
        } else {
            for (uint bi = simd_id; bi < bg_keys; bi += simd_groups) {
                const float lw = bg_log_w[bi];
                if (!isfinite(lw) || lw < -1.0e19f) {
                    continue;
                }
                const uint nid = bg_node_ids[bi];
                const size_t kv_base = (size_t)nid * kv_stride + kv_head_off;
                device const float4* k4 = (device const float4*)(k_bg + kv_base);
                device const float4* v4 = (device const float4*)(v_bg + kv_base);
                float partial = 0.0f;
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) {
                        partial += dot(q_reg4[c], k4[d4]);
                    }
                }
                const float score = simd_sum(partial) * params.scale + lw;
                if (!isfinite(score)) continue;
                if (!sg_active) {
                    sg_max = score;
                    sg_sum = 1.0f;
                    for (uint c = 0u; c < num_chunks4; ++c) {
                        const uint d4 = c * 32u + simd_lane;
                        if (d4 < hd4) acc4[c] = v4[d4];
                    }
                    sg_active = true;
                } else {
                    const float nm = max(sg_max, score);
                    const float rs = exp(sg_max - nm);
                    const float wt = exp(score - nm);
                    sg_sum = sg_sum * rs + wt;
                    for (uint c = 0u; c < num_chunks4; ++c) {
                        const uint d4 = c * 32u + simd_lane;
                        if (d4 < hd4) acc4[c] = fma(wt, v4[d4], acc4[c] * rs);
                    }
                    sg_max = nm;
                }
            }
        }

        if (simd_lane == 0u) {
            tg_max[simd_id] = sg_max;
            tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float g_max = -INFINITY;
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
            tg_sum[0] = (any && g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_g_sum = tg_sum[0];
        const float my_factor = tg_factor[simd_id];
        device float4* out4 = (device float4*)(out + q_base);
        for (uint c = 0u; c < num_chunks4; ++c) {
            tg_acc4[simd_id][simd_lane] = acc4[c] * my_factor;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                const uint d4 = c * 32u + simd_lane;
                if (d4 < hd4) {
                    float4 total = float4(0.0f);
                    for (uint s = 0u; s < simd_groups; ++s) {
                        total += tg_acc4[s][simd_lane];
                    }
                    out4[d4] = total * inv_g_sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // Scalar fallback for head_dim not divisible by 4.
    const uint num_chunks = (params.head_dim + 31u) / 32u;
    float q_reg[8];
    float acc[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        q_reg[c] = (d < params.head_dim) ? q[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    for (uint ki = simd_id; ki < params.prefix_len; ki += simd_groups) {
        const size_t kv_base = (size_t)ki * kv_stride + kv_head_off;
        float partial = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) partial = fma(q_reg[c], k_pref[kv_base + d], partial);
        }
        const float score = simd_sum(partial) * params.scale;
        if (!isfinite(score)) continue;
        if (!sg_active) {
            sg_max = score; sg_sum = 1.0f;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = v_pref[kv_base + d]; }
            sg_active = true;
        } else {
            const float nm = max(sg_max, score); const float rs = exp(sg_max - nm); const float wt = exp(score - nm);
            sg_sum = sg_sum * rs + wt;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = fma(wt, v_pref[kv_base + d], acc[c] * rs); }
            sg_max = nm;
        }
    }

    for (uint bi = 0u; bi < chosen_k; ++bi) {
        const uint slot = selected_slots[bi];
        if (slot == 0xFFFFFFFFu) continue;
        const size_t slot_row_base = (size_t)slot * (size_t)params.block_size;
        for (uint s = simd_id; s < params.block_size; s += simd_groups) {
            const size_t row = slot_row_base + (size_t)s;
            const size_t kv_base = row * kv_stride + kv_head_off;
            const float sk_scale = k_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh] * params.scale;
            const float sv_i8 = v_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh];
            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) partial = fma(q_reg[c], float(k_ckv_i8[kv_base + d]), partial);
            }
            const float score = simd_sum(partial) * sk_scale;
            if (!isfinite(score)) continue;
            if (!sg_active) {
                sg_max = score; sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = float(v_ckv_i8[kv_base + d]) * sv_i8; }
                sg_active = true;
            } else {
                const float nm = max(sg_max, score); const float rs = exp(sg_max - nm); const float wt = exp(score - nm); const float wv = wt * sv_i8;
                sg_sum = sg_sum * rs + wt;
                for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = fma(wv, float(v_ckv_i8[kv_base + d]), acc[c] * rs); }
                sg_max = nm;
            }
        }
    }

    for (uint ti = simd_id; ti < tok_keys; ti += simd_groups) {
        const uint pos = q_start + ti;
        const uint ring_slot = (params.ring_cap == 0u) ? pos : (pos % params.ring_cap);
        const size_t kv_base = (size_t)ring_slot * kv_stride + kv_head_off;
        float partial = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) partial = fma(q_reg[c], k_ring[kv_base + d], partial);
        }
        const float score = simd_sum(partial) * params.scale;
        if (!isfinite(score)) continue;
        if (!sg_active) {
            sg_max = score; sg_sum = 1.0f;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = v_ring[kv_base + d]; }
            sg_active = true;
        } else {
            const float nm = max(sg_max, score); const float rs = exp(sg_max - nm); const float wt = exp(score - nm);
            sg_sum = sg_sum * rs + wt;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = fma(wt, v_ring[kv_base + d], acc[c] * rs); }
            sg_max = nm;
        }
    }

    for (uint bi = simd_id; bi < bg_keys; bi += simd_groups) {
        float score_bias = params.bg_l0_log_w;
        uint nid = bi;
        if (params.bg_use_l0_bitset != 0u) {
            if ((selected_bitset[bi >> 5] & (1u << (bi & 31u))) != 0u) continue;
        } else {
            const float lw = bg_log_w[bi];
            if (!isfinite(lw) || lw < -1.0e19f) continue;
            score_bias = lw;
            nid = bg_node_ids[bi];
        }
        const size_t kv_base = (size_t)nid * kv_stride + kv_head_off;
        float partial = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) partial = fma(q_reg[c], k_bg[kv_base + d], partial);
        }
        const float score = simd_sum(partial) * params.scale + score_bias;
        if (!isfinite(score)) continue;
        if (!sg_active) {
            sg_max = score; sg_sum = 1.0f;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = v_bg[kv_base + d]; }
            sg_active = true;
        } else {
            const float nm = max(sg_max, score); const float rs = exp(sg_max - nm); const float wt = exp(score - nm);
            sg_sum = sg_sum * rs + wt;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = fma(wt, v_bg[kv_base + d], acc[c] * rs); }
            sg_max = nm;
        }
    }

    if (simd_lane == 0u) {
        tg_max[simd_id] = sg_max;
        tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        float g_max = -INFINITY;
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
        tg_sum[0] = (any && g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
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
                for (uint s = 0u; s < simd_groups; ++s) {
                    total += tg_acc4[s][simd_lane].x;
                }
                out[q_base + d] = total * inv_g_sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 55. Phase VI (P6-G2 Wave 10): Zero-Sync Batched Group-Frontier Prefill SDPA
//     Directly reads INT8 compressed_kv_i8 via selected_slots (0 recall_kv
//     dequant copies, 0 host syncs) + local causal exact ring [hist_boundary..p]
//     + chunked prefix + GPU-emitted disjoint hierarchical/L0 bg (router_meta[4]).
//     Grid: (n_heads, q_len, 1); TG: (128, 1, 1) [or (256, 1, 1) for q_len == 1]
// ---------------------------------------------------------------------------

kernel void causal_sdpa_group_frontier_ckv_i8_indirect_f32(
    device const float* q [[buffer(0)]],
    device const float* k_pref [[buffer(1)]],
    device const float* v_pref [[buffer(2)]],
    device const char* k_ckv_i8 [[buffer(3)]],
    device const char* v_ckv_i8 [[buffer(4)]],
    device const float* k_ckv_scales [[buffer(5)]],
    device const float* v_ckv_scales [[buffer(6)]],
    device const uint* selected_slots [[buffer(7)]],
    device const uint* router_meta [[buffer(8)]],
    device const float* k_ring [[buffer(9)]],
    device const float* v_ring [[buffer(10)]],
    device const float* k_bg [[buffer(11)]],
    device const float* v_bg [[buffer(12)]],
    device const float* bg_log_w [[buffer(13)]],
    device const uint* bg_node_ids [[buffer(14)]],
    device const uint* selected_bitset [[buffer(15)]],
    device float* out [[buffer(16)]],
    constant CausalSdpaGroupFrontierCkvI8IndirectParams& params [[buffer(17)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (head >= params.n_heads || q_idx >= params.q_len || params.head_dim == 0u || params.head_dim > 256u) {
        return;
    }

    const uint gsize = params.n_heads / params.n_kv_heads;
    const uint kh = head / gsize;
    const uint p = params.start_tok_pos + q_idx;
    const uint h = params.hist_boundary;
    const uint local_keys = (p >= h) ? (p - h + 1u) : 0u;
    const uint chosen_k = (params.elig_blocks > 0u) ? router_meta[0] : 0u;
    const uint bg_keys = (params.elig_blocks == 0u)
        ? 0u
        : ((params.bg_use_l0_bitset != 0u)
            ? params.elig_blocks
            : ((params.bg_count_from_meta != 0u) ? router_meta[4] : params.bg_count));

    const size_t pref_chunk_row = (params.prefix_len > 0u && params.chunk_size > 0u)
        ? ((size_t)((p / params.chunk_size) - params.start_chunk_idx) * (size_t)params.prefix_len)
        : (size_t)0u;

    const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kh * (size_t)params.head_dim;

    threadgroup float tg_max[8];
    threadgroup float tg_sum[8];
    threadgroup float tg_factor[8];
    threadgroup float4 tg_acc4[8][32];

    float sg_max = -INFINITY;
    float sg_sum = 0.0f;
    bool sg_active = false;

    if ((params.head_dim & 3u) == 0u) {
        const uint hd4 = params.head_dim >> 2;
        const uint num_chunks4 = (hd4 + 31u) >> 5;
        float4 q_reg4[2];
        float4 acc4[2];
        device const float4* q4 = (device const float4*)(q + q_base);
        for (uint c = 0u; c < num_chunks4; ++c) {
            const uint d4 = c * 32u + simd_lane;
            q_reg4[c] = (d4 < hd4) ? q4[d4] : float4(0.0f);
            acc4[c] = float4(0.0f);
        }

        // Region 1: Chunked Prefix FP32
        for (uint ki = simd_id; ki < params.prefix_len; ki += simd_groups) {
            const size_t kv_base = (pref_chunk_row + (size_t)ki) * kv_stride + kv_head_off;
            device const float4* k4 = (device const float4*)(k_pref + kv_base);
            device const float4* v4 = (device const float4*)(v_pref + kv_base);
            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks4; ++c) {
                const uint d4 = c * 32u + simd_lane;
                if (d4 < hd4) partial += dot(q_reg4[c], k4[d4]);
            }
            const float score = simd_sum(partial) * params.scale;
            if (!isfinite(score)) continue;
            if (!sg_active) {
                sg_max = score; sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) acc4[c] = v4[d4];
                }
                sg_active = true;
            } else {
                const float nm = max(sg_max, score);
                const float rs = exp(sg_max - nm);
                const float wt = exp(score - nm);
                sg_sum = sg_sum * rs + wt;
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) acc4[c] = fma(wt, v4[d4], acc4[c] * rs);
                }
                sg_max = nm;
            }
        }

        // Region 2: Exact INT8 Recall via selected_slots (slot loaded ONCE per block, char4 vectorized!)
        for (uint bi = 0u; bi < chosen_k; ++bi) {
            const uint slot = selected_slots[bi];
            if (slot == 0xFFFFFFFFu) continue;
            const size_t slot_row_base = (size_t)slot * (size_t)params.block_size;
            for (uint s = simd_id; s < params.block_size; s += simd_groups) {
                const size_t row = slot_row_base + (size_t)s;
                const size_t kv_base = row * kv_stride + kv_head_off;
                const float sk_scale = k_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh] * params.scale;
                const float sv_i8 = v_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh];
                device const char4* k4 = (device const char4*)(k_ckv_i8 + kv_base);
                device const char4* v4 = (device const char4*)(v_ckv_i8 + kv_base);
                float partial = 0.0f;
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) partial += dot(q_reg4[c], float4(k4[d4]));
                }
                const float score = simd_sum(partial) * sk_scale;
                if (!isfinite(score)) continue;
                if (!sg_active) {
                    sg_max = score; sg_sum = 1.0f;
                    for (uint c = 0u; c < num_chunks4; ++c) {
                        const uint d4 = c * 32u + simd_lane;
                        if (d4 < hd4) acc4[c] = float4(v4[d4]) * sv_i8;
                    }
                    sg_active = true;
                } else {
                    const float nm = max(sg_max, score);
                    const float rs = exp(sg_max - nm);
                    const float wt = exp(score - nm);
                    const float wv = wt * sv_i8;
                    sg_sum = sg_sum * rs + wt;
                    for (uint c = 0u; c < num_chunks4; ++c) {
                        const uint d4 = c * 32u + simd_lane;
                        if (d4 < hd4) acc4[c] = fma(wv, float4(v4[d4]), acc4[c] * rs);
                    }
                    sg_max = nm;
                }
            }
        }

        // Region 3: Local Causal Exact Ring FP32 [h .. p]
        for (uint ti = simd_id; ti < local_keys; ti += simd_groups) {
            const uint pos = h + ti;
            const uint ring_slot = (params.ring_cap == 0u) ? pos : (pos % params.ring_cap);
            const size_t kv_base = (size_t)ring_slot * kv_stride + kv_head_off;
            device const float4* k4 = (device const float4*)(k_ring + kv_base);
            device const float4* v4 = (device const float4*)(v_ring + kv_base);
            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks4; ++c) {
                const uint d4 = c * 32u + simd_lane;
                if (d4 < hd4) partial += dot(q_reg4[c], k4[d4]);
            }
            const float score = simd_sum(partial) * params.scale;
            if (!isfinite(score)) continue;
            if (!sg_active) {
                sg_max = score; sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) acc4[c] = v4[d4];
                }
                sg_active = true;
            } else {
                const float nm = max(sg_max, score);
                const float rs = exp(sg_max - nm);
                const float wt = exp(score - nm);
                sg_sum = sg_sum * rs + wt;
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) acc4[c] = fma(wt, v4[d4], acc4[c] * rs);
                }
                sg_max = nm;
            }
        }

        // Region 4: Disjoint Background Summary FP32 (hierarchical indexed or L0 bitset)
        if (params.bg_use_l0_bitset != 0u) {
            for (uint bi = simd_id; bi < bg_keys; bi += simd_groups) {
                if ((selected_bitset[bi >> 5] & (1u << (bi & 31u))) != 0u) continue;
                const size_t kv_base = (size_t)bi * kv_stride + kv_head_off;
                device const float4* k4 = (device const float4*)(k_bg + kv_base);
                device const float4* v4 = (device const float4*)(v_bg + kv_base);
                float partial = 0.0f;
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) partial += dot(q_reg4[c], k4[d4]);
                }
                const float score = simd_sum(partial) * params.scale + params.bg_l0_log_w;
                if (!isfinite(score)) continue;
                if (!sg_active) {
                    sg_max = score; sg_sum = 1.0f;
                    for (uint c = 0u; c < num_chunks4; ++c) {
                        const uint d4 = c * 32u + simd_lane;
                        if (d4 < hd4) acc4[c] = v4[d4];
                    }
                    sg_active = true;
                } else {
                    const float nm = max(sg_max, score);
                    const float rs = exp(sg_max - nm);
                    const float wt = exp(score - nm);
                    sg_sum = sg_sum * rs + wt;
                    for (uint c = 0u; c < num_chunks4; ++c) {
                        const uint d4 = c * 32u + simd_lane;
                        if (d4 < hd4) acc4[c] = fma(wt, v4[d4], acc4[c] * rs);
                    }
                    sg_max = nm;
                }
            }
        } else {
            for (uint bi = simd_id; bi < bg_keys; bi += simd_groups) {
                const float lw = bg_log_w[bi];
                if (!isfinite(lw) || lw < -1.0e19f) continue;
                const uint nid = bg_node_ids[bi];
                const size_t kv_base = (size_t)nid * kv_stride + kv_head_off;
                device const float4* k4 = (device const float4*)(k_bg + kv_base);
                device const float4* v4 = (device const float4*)(v_bg + kv_base);
                float partial = 0.0f;
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) partial += dot(q_reg4[c], k4[d4]);
                }
                const float score = simd_sum(partial) * params.scale + lw;
                if (!isfinite(score)) continue;
                if (!sg_active) {
                    sg_max = score; sg_sum = 1.0f;
                    for (uint c = 0u; c < num_chunks4; ++c) {
                        const uint d4 = c * 32u + simd_lane;
                        if (d4 < hd4) acc4[c] = v4[d4];
                    }
                    sg_active = true;
                } else {
                    const float nm = max(sg_max, score);
                    const float rs = exp(sg_max - nm);
                    const float wt = exp(score - nm);
                    sg_sum = sg_sum * rs + wt;
                    for (uint c = 0u; c < num_chunks4; ++c) {
                        const uint d4 = c * 32u + simd_lane;
                        if (d4 < hd4) acc4[c] = fma(wt, v4[d4], acc4[c] * rs);
                    }
                    sg_max = nm;
                }
            }
        }

        if (simd_lane == 0u) {
            tg_max[simd_id] = sg_max;
            tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float g_max = -INFINITY;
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
            tg_sum[0] = (any && g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_g_sum = tg_sum[0];
        const float my_factor = tg_factor[simd_id];
        device float4* out4 = (device float4*)(out + q_base);
        for (uint c = 0u; c < num_chunks4; ++c) {
            tg_acc4[simd_id][simd_lane] = acc4[c] * my_factor;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                const uint d4 = c * 32u + simd_lane;
                if (d4 < hd4) {
                    float4 total = float4(0.0f);
                    for (uint s = 0u; s < simd_groups; ++s) {
                        total += tg_acc4[s][simd_lane];
                    }
                    out4[d4] = total * inv_g_sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // Scalar fallback for head_dim not divisible by 4.
    const uint num_chunks = (params.head_dim + 31u) / 32u;
    float q_reg[8];
    float acc[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        q_reg[c] = (d < params.head_dim) ? q[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    for (uint ki = simd_id; ki < params.prefix_len; ki += simd_groups) {
        const size_t kv_base = (pref_chunk_row + (size_t)ki) * kv_stride + kv_head_off;
        float partial = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) partial = fma(q_reg[c], k_pref[kv_base + d], partial);
        }
        const float score = simd_sum(partial) * params.scale;
        if (!isfinite(score)) continue;
        if (!sg_active) {
            sg_max = score; sg_sum = 1.0f;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = v_pref[kv_base + d]; }
            sg_active = true;
        } else {
            const float nm = max(sg_max, score); const float rs = exp(sg_max - nm); const float wt = exp(score - nm);
            sg_sum = sg_sum * rs + wt;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = fma(wt, v_pref[kv_base + d], acc[c] * rs); }
            sg_max = nm;
        }
    }

    for (uint bi = 0u; bi < chosen_k; ++bi) {
        const uint slot = selected_slots[bi];
        if (slot == 0xFFFFFFFFu) continue;
        const size_t slot_row_base = (size_t)slot * (size_t)params.block_size;
        for (uint s = simd_id; s < params.block_size; s += simd_groups) {
            const size_t row = slot_row_base + (size_t)s;
            const size_t kv_base = row * kv_stride + kv_head_off;
            const float sk_scale = k_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh] * params.scale;
            const float sv_i8 = v_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh];
            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) partial = fma(q_reg[c], float(k_ckv_i8[kv_base + d]), partial);
            }
            const float score = simd_sum(partial) * sk_scale;
            if (!isfinite(score)) continue;
            if (!sg_active) {
                sg_max = score; sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = float(v_ckv_i8[kv_base + d]) * sv_i8; }
                sg_active = true;
            } else {
                const float nm = max(sg_max, score); const float rs = exp(sg_max - nm); const float wt = exp(score - nm); const float wv = wt * sv_i8;
                sg_sum = sg_sum * rs + wt;
                for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = fma(wv, float(v_ckv_i8[kv_base + d]), acc[c] * rs); }
                sg_max = nm;
            }
        }
    }

    for (uint ti = simd_id; ti < local_keys; ti += simd_groups) {
        const uint pos = h + ti;
        const uint ring_slot = (params.ring_cap == 0u) ? pos : (pos % params.ring_cap);
        const size_t kv_base = (size_t)ring_slot * kv_stride + kv_head_off;
        float partial = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) partial = fma(q_reg[c], k_ring[kv_base + d], partial);
        }
        const float score = simd_sum(partial) * params.scale;
        if (!isfinite(score)) continue;
        if (!sg_active) {
            sg_max = score; sg_sum = 1.0f;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = v_ring[kv_base + d]; }
            sg_active = true;
        } else {
            const float nm = max(sg_max, score); const float rs = exp(sg_max - nm); const float wt = exp(score - nm);
            sg_sum = sg_sum * rs + wt;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = fma(wt, v_ring[kv_base + d], acc[c] * rs); }
            sg_max = nm;
        }
    }

    for (uint bi = simd_id; bi < bg_keys; bi += simd_groups) {
        float score_bias = params.bg_l0_log_w;
        uint nid = bi;
        if (params.bg_use_l0_bitset != 0u) {
            if ((selected_bitset[bi >> 5] & (1u << (bi & 31u))) != 0u) continue;
        } else {
            const float lw = bg_log_w[bi];
            if (!isfinite(lw) || lw < -1.0e19f) continue;
            score_bias = lw;
            nid = bg_node_ids[bi];
        }
        const size_t kv_base = (size_t)nid * kv_stride + kv_head_off;
        float partial = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) partial = fma(q_reg[c], k_bg[kv_base + d], partial);
        }
        const float score = simd_sum(partial) * params.scale + score_bias;
        if (!isfinite(score)) continue;
        if (!sg_active) {
            sg_max = score; sg_sum = 1.0f;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = v_bg[kv_base + d]; }
            sg_active = true;
        } else {
            const float nm = max(sg_max, score); const float rs = exp(sg_max - nm); const float wt = exp(score - nm);
            sg_sum = sg_sum * rs + wt;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = fma(wt, v_bg[kv_base + d], acc[c] * rs); }
            sg_max = nm;
        }
    }

    if (simd_lane == 0u) {
        tg_max[simd_id] = sg_max;
        tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        float g_max = -INFINITY;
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
        tg_sum[0] = (any && g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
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
                for (uint s = 0u; s < simd_groups; ++s) {
                    total += tg_acc4[s][simd_lane].x;
                }
                out[q_base + d] = total * inv_g_sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}


// ---------------------------------------------------------------------------
// 56. Phase VII (G4 §6.1): Variance-Ranked Selective 16-Child Background
//     Frontier Expansion (`p6_expand_bg_frontier_f32`)
//     Reuses Stage-1 `router_block_scores` (0 extra KV bytes). Strictly
//     preserves disjoint cover & exact token weight: only expands when
//     `bg_cnt + 15 <= bg_out_cap`; otherwise leaves coarse parent intact.
//     Grid: (1, 1, 1); TG: (256, 1, 1)
// ---------------------------------------------------------------------------

kernel void p6_expand_bg_frontier_f32(
    device const float* block_scores [[buffer(0)]],
    device uint* bg_node_ids [[buffer(1)]],
    device float* bg_log_w [[buffer(2)]],
    device uint* router_meta [[buffer(3)]],
    constant P6ExpandBgFrontierParams& params [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sg_var[8];
    threadgroup uint tg_sg_nid[8];
    threadgroup uint tg_sg_idx[8];
    threadgroup uint tg_bg_cnt;
    threadgroup uint tg_stop;

    if (params.l1_base == 0u || params.expand_budget < 15u || params.elig_blocks == 0u || params.bg_out_cap == 0u) {
        return;
    }

    const uint bg_base_cnt = min(router_meta[4], params.bg_out_cap);
    if (bg_base_cnt == 0u || bg_base_cnt + 15u > params.bg_out_cap) {
        return;
    }
    const uint max_exp = min(params.expand_budget / 15u, (params.bg_out_cap - bg_base_cnt) / 15u);
    if (max_exp == 0u) {
        return;
    }

    if (tid == 0u) {
        tg_bg_cnt = bg_base_cnt;
        tg_stop = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float LOG16 = 2.7725887222f;

    for (uint iter = 0u; iter < max_exp; ++iter) {
        const uint cur_cnt = tg_bg_cnt;
        if (tg_stop != 0u || cur_cnt + 15u > params.bg_out_cap) {
            break;
        }

        float my_var = -1.0f;
        uint my_nid = 0xFFFFFFFFu;
        uint my_idx = 0xFFFFFFFFu;

        for (uint idx = tid; idx < cur_cnt; idx += 256u) {
            const uint nid = bg_node_ids[idx];
            if (nid < params.l1_base) {
                continue; // L0 leaf cannot expand
            }
            uint l0_base = 0u;
            uint child_span = 1u;
            if (params.l3_base > 0u && nid >= params.l3_base) {
                const uint g3 = nid - params.l3_base;
                l0_base = g3 << 12;
                child_span = 256u;
            } else if (params.l2_base > 0u && nid >= params.l2_base) {
                const uint g2 = nid - params.l2_base;
                l0_base = g2 << 8;
                child_span = 16u;
            } else {
                const uint g1 = nid - params.l1_base;
                l0_base = g1 << 4;
                child_span = 1u;
            }

            float sum_x = 0.0f;
            float sum_x2 = 0.0f;
            for (uint c = 0u; c < 16u; ++c) {
                const uint b_lo = l0_base + c * child_span;
                const uint b_hi = min(b_lo + child_span, params.elig_blocks);
                float xc = 0.0f;
                for (uint b = b_lo; b < b_hi; ++b) {
                    const float s = block_scores[b];
                    if (isfinite(s) && s > xc) {
                        xc = s;
                    }
                }
                sum_x += xc;
                sum_x2 = fma(xc, xc, sum_x2);
            }
            const float mean_x = sum_x * 0.0625f;
            const float var_x = max(0.0f, sum_x2 * 0.0625f - mean_x * mean_x);
            if (var_x > 0.0f) {
                if (my_idx == 0xFFFFFFFFu || var_x > my_var ||
                    (var_x == my_var && (nid < my_nid || (nid == my_nid && idx < my_idx)))) {
                    my_var = var_x;
                    my_nid = nid;
                    my_idx = idx;
                }
            }
        }

        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float rv = simd_shuffle_down(my_var, off);
            const uint rn = simd_shuffle_down(my_nid, off);
            const uint ri = simd_shuffle_down(my_idx, off);
            if (ri != 0xFFFFFFFFu &&
                (my_idx == 0xFFFFFFFFu || rv > my_var ||
                 (rv == my_var && (rn < my_nid || (rn == my_nid && ri < my_idx))))) {
                my_var = rv;
                my_nid = rn;
                my_idx = ri;
            }
        }
        if (simd_lane == 0u) {
            tg_sg_var[simd_id] = my_var;
            tg_sg_nid[simd_id] = my_nid;
            tg_sg_idx[simd_id] = my_idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float best_v = -1.0f;
            uint best_n = 0xFFFFFFFFu;
            uint best_i = 0xFFFFFFFFu;
            for (uint s = 0u; s < 8u; ++s) {
                const uint ri = tg_sg_idx[s];
                const float rv = tg_sg_var[s];
                const uint rn = tg_sg_nid[s];
                if (ri != 0xFFFFFFFFu &&
                    (best_i == 0xFFFFFFFFu || rv > best_v ||
                     (rv == best_v && (rn < best_n || (rn == best_n && ri < best_i))))) {
                    best_v = rv;
                    best_n = rn;
                    best_i = ri;
                }
            }
            if (best_i == 0xFFFFFFFFu || best_v <= 0.0f) {
                tg_stop = 1u;
            } else {
                uint child_base = 0u;
                if (params.l3_base > 0u && best_n >= params.l3_base) {
                    const uint g3 = best_n - params.l3_base;
                    child_base = params.l2_base + (g3 << 4);
                } else if (params.l2_base > 0u && best_n >= params.l2_base) {
                    const uint g2 = best_n - params.l2_base;
                    child_base = params.l1_base + (g2 << 4);
                } else {
                    const uint g1 = best_n - params.l1_base;
                    child_base = g1 << 4;
                }
                const float child_lw = bg_log_w[best_i] - LOG16;
                bg_node_ids[best_i] = child_base;
                bg_log_w[best_i] = child_lw;
                for (uint c = 1u; c < 16u; ++c) {
                    bg_node_ids[cur_cnt + c - 1u] = child_base + c;
                    bg_log_w[cur_cnt + c - 1u] = child_lw;
                }
                tg_bg_cnt = cur_cnt + 15u;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const uint final_cnt = tg_bg_cnt;
        router_meta[4] = final_cnt;
        if (final_cnt > bg_base_cnt) {
            router_meta[5] += (final_cnt - bg_base_cnt);
        }
    }
}

// ---------------------------------------------------------------------------
// 57. Phase VII (G5 §7.1): Staged SDPA Kernel Optimization (Stages 1, 2, 3)
//     - Stage 1: Single base-2 `exp2(-fabs(diff))` online softmax across all
//       4 regions + consistent base-2 inter-SIMDgroup merge.
//     - Stage 2: Stage 1 + K/V load overlap (preload V before simd_sum).
//     - Stage 3: GQA-6 KV reuse (6x KV bandwidth reduction on 27B) + Stage 2,
//       mirroring `qwen38_dense_sdpa_decode_gqa_splitk_i8_impl<MAX_GQA>`.
// ---------------------------------------------------------------------------

struct P7SdpaOptShared {
    float tg_max[8];
    float tg_sum[8];
    float tg_factor[8];
    float4 tg_acc4[8][32];
};

template <bool OVERLAP_KV>
static inline void causal_sdpa_swa_ckv_i8_bg_indirect_opt_impl(
    device const float* q,
    device const float* k_pref,
    device const float* v_pref,
    device const char* k_ckv_i8,
    device const char* v_ckv_i8,
    device const float* k_ckv_scales,
    device const float* v_ckv_scales,
    device const uint* selected_slots,
    device const uint* router_meta,
    device const float* k_ring,
    device const float* v_ring,
    device const float* k_bg,
    device const float* v_bg,
    device const float* bg_log_w,
    device const uint* bg_node_ids,
    device const uint* selected_bitset,
    device float* out,
    constant CausalSdpaSwaCkvI8BgIndirectParams& params,
    threadgroup P7SdpaOptShared& sh,
    uint3 tg_id,
    uint simd_id,
    uint simd_lane,
    uint simd_groups
) {
    const uint h = tg_id.x;
    if (h >= params.n_heads || params.head_dim == 0u || params.head_dim > 256u) {
        return;
    }

    const uint gsize = params.n_heads / params.n_kv_heads;
    const uint kh = h / gsize;
    const size_t q_base = (size_t)h * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kh * (size_t)params.head_dim;

    const uint chosen_k = router_meta[0];
    const uint q_start = (params.start_tok_pos > params.swa_window) ? (params.start_tok_pos - params.swa_window) : 0u;
    const uint tok_keys = params.start_tok_pos - q_start + 1u;
    const uint bg_keys = (params.bg_use_l0_bitset != 0u)
        ? params.elig_blocks
        : ((params.bg_count_from_meta != 0u) ? router_meta[4] : params.bg_count);

    const float q_scale_log2 = params.scale * M_LOG2E_F;
    const float bg_l0_lw_log2 = params.bg_l0_log_w * M_LOG2E_F;

    threadgroup float (&tg_max)[8] = sh.tg_max;
    threadgroup float (&tg_sum)[8] = sh.tg_sum;
    threadgroup float (&tg_factor)[8] = sh.tg_factor;
    threadgroup float4 (&tg_acc4)[8][32] = sh.tg_acc4;

    float sg_max = -INFINITY;
    float sg_sum = 0.0f;
    bool sg_active = false;

    if ((params.head_dim & 3u) == 0u) {
        const uint hd4 = params.head_dim >> 2;
        const uint num_chunks4 = (hd4 + 31u) >> 5;
        float4 q_reg4[2];
        float4 acc4[2];
        device const float4* q4 = (device const float4*)(q + q_base);
        for (uint c = 0u; c < num_chunks4; ++c) {
            const uint d4 = c * 32u + simd_lane;
            q_reg4[c] = (d4 < hd4) ? (q4[d4] * q_scale_log2) : float4(0.0f);
            acc4[c] = float4(0.0f);
        }

        // Region 1: Prefix FP32
        for (uint ki = simd_id; ki < params.prefix_len; ki += simd_groups) {
            const size_t kv_base = (size_t)ki * kv_stride + kv_head_off;
            device const float4* k4 = (device const float4*)(k_pref + kv_base);
            device const float4* v4 = (device const float4*)(v_pref + kv_base);
            float4 v_reg[2];
            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks4; ++c) {
                const uint d4 = c * 32u + simd_lane;
                if (d4 < hd4) {
                    partial += dot(q_reg4[c], k4[d4]);
                    if (OVERLAP_KV) v_reg[c] = v4[d4];
                }
            }
            const float score = simd_sum(partial);
            if (!isfinite(score)) continue;
            if (!OVERLAP_KV) {
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) v_reg[c] = v4[d4];
                }
            }
            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks4; ++c) acc4[c] = v_reg[c];
                sg_active = true;
            } else {
                const float diff = score - sg_max;
                const float e = exp2(-fabs(diff));
                const bool gt = (diff > 0.0f);
                const float rs = gt ? e : 1.0f;
                const float wt = gt ? 1.0f : e;
                sg_sum = fma(sg_sum, rs, wt);
                for (uint c = 0u; c < num_chunks4; ++c) acc4[c] = fma(wt, v_reg[c], acc4[c] * rs);
                sg_max = gt ? score : sg_max;
            }
        }

        // Region 2: Exact INT8 Recall
        for (uint bi = 0u; bi < chosen_k; ++bi) {
            const uint slot = selected_slots[bi];
            if (slot == 0xFFFFFFFFu) continue;
            const size_t slot_row_base = (size_t)slot * (size_t)params.block_size;
            for (uint s = simd_id; s < params.block_size; s += simd_groups) {
                const size_t row = slot_row_base + (size_t)s;
                const size_t kv_base = row * kv_stride + kv_head_off;
                const float ks = k_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh];
                const float sv = v_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh];
                device const char4* k4 = (device const char4*)(k_ckv_i8 + kv_base);
                device const char4* v4 = (device const char4*)(v_ckv_i8 + kv_base);
                float4 v_reg[2];
                float partial = 0.0f;
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) {
                        partial += dot(q_reg4[c], float4(k4[d4]));
                        if (OVERLAP_KV) v_reg[c] = float4(v4[d4]);
                    }
                }
                const float score = simd_sum(partial) * ks;
                if (!isfinite(score)) continue;
                if (!OVERLAP_KV) {
                    for (uint c = 0u; c < num_chunks4; ++c) {
                        const uint d4 = c * 32u + simd_lane;
                        if (d4 < hd4) v_reg[c] = float4(v4[d4]);
                    }
                }
                if (!sg_active) {
                    sg_max = score;
                    sg_sum = 1.0f;
                    for (uint c = 0u; c < num_chunks4; ++c) acc4[c] = v_reg[c] * sv;
                    sg_active = true;
                } else {
                    const float diff = score - sg_max;
                    const float e = exp2(-fabs(diff));
                    const bool gt = (diff > 0.0f);
                    const float rs = gt ? e : 1.0f;
                    const float wt = gt ? 1.0f : e;
                    const float wv = wt * sv;
                    sg_sum = fma(sg_sum, rs, wt);
                    for (uint c = 0u; c < num_chunks4; ++c) acc4[c] = fma(wv, v_reg[c], acc4[c] * rs);
                    sg_max = gt ? score : sg_max;
                }
            }
        }

        // Region 3: SWA Ring FP32
        for (uint ti = simd_id; ti < tok_keys; ti += simd_groups) {
            const uint pos = q_start + ti;
            const uint ring_slot = (params.ring_cap == 0u) ? pos : (pos % params.ring_cap);
            const size_t kv_base = (size_t)ring_slot * kv_stride + kv_head_off;
            device const float4* k4 = (device const float4*)(k_ring + kv_base);
            device const float4* v4 = (device const float4*)(v_ring + kv_base);
            float4 v_reg[2];
            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks4; ++c) {
                const uint d4 = c * 32u + simd_lane;
                if (d4 < hd4) {
                    partial += dot(q_reg4[c], k4[d4]);
                    if (OVERLAP_KV) v_reg[c] = v4[d4];
                }
            }
            const float score = simd_sum(partial);
            if (!isfinite(score)) continue;
            if (!OVERLAP_KV) {
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) v_reg[c] = v4[d4];
                }
            }
            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks4; ++c) acc4[c] = v_reg[c];
                sg_active = true;
            } else {
                const float diff = score - sg_max;
                const float e = exp2(-fabs(diff));
                const bool gt = (diff > 0.0f);
                const float rs = gt ? e : 1.0f;
                const float wt = gt ? 1.0f : e;
                sg_sum = fma(sg_sum, rs, wt);
                for (uint c = 0u; c < num_chunks4; ++c) acc4[c] = fma(wt, v_reg[c], acc4[c] * rs);
                sg_max = gt ? score : sg_max;
            }
        }

        // Region 4: Disjoint Background Summary FP32
        for (uint bi = simd_id; bi < bg_keys; bi += simd_groups) {
            float bias_log2 = bg_l0_lw_log2;
            uint nid = bi;
            if (params.bg_use_l0_bitset != 0u) {
                if ((selected_bitset[bi >> 5] & (1u << (bi & 31u))) != 0u) continue;
            } else {
                const float lw = bg_log_w[bi];
                if (!isfinite(lw) || lw < -1.0e19f) continue;
                bias_log2 = lw * M_LOG2E_F;
                nid = bg_node_ids[bi];
            }
            const size_t kv_base = (size_t)nid * kv_stride + kv_head_off;
            device const float4* k4 = (device const float4*)(k_bg + kv_base);
            device const float4* v4 = (device const float4*)(v_bg + kv_base);
            float4 v_reg[2];
            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks4; ++c) {
                const uint d4 = c * 32u + simd_lane;
                if (d4 < hd4) {
                    partial += dot(q_reg4[c], k4[d4]);
                    if (OVERLAP_KV) v_reg[c] = v4[d4];
                }
            }
            const float score = simd_sum(partial) + bias_log2;
            if (!isfinite(score)) continue;
            if (!OVERLAP_KV) {
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) v_reg[c] = v4[d4];
                }
            }
            if (!sg_active) {
                sg_max = score;
                sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks4; ++c) acc4[c] = v_reg[c];
                sg_active = true;
            } else {
                const float diff = score - sg_max;
                const float e = exp2(-fabs(diff));
                const bool gt = (diff > 0.0f);
                const float rs = gt ? e : 1.0f;
                const float wt = gt ? 1.0f : e;
                sg_sum = fma(sg_sum, rs, wt);
                for (uint c = 0u; c < num_chunks4; ++c) acc4[c] = fma(wt, v_reg[c], acc4[c] * rs);
                sg_max = gt ? score : sg_max;
            }
        }

        if (simd_lane == 0u) {
            tg_max[simd_id] = sg_max;
            tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float g_max = -INFINITY;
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
                    const float f = exp2(tg_max[s] - g_max);
                    tg_factor[s] = f;
                    g_sum += tg_sum[s] * f;
                } else {
                    tg_factor[s] = 0.0f;
                }
            }
            tg_sum[0] = (any && g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_g_sum = tg_sum[0];
        const float my_factor = tg_factor[simd_id];
        device float4* out4 = (device float4*)(out + q_base);
        for (uint c = 0u; c < num_chunks4; ++c) {
            tg_acc4[simd_id][simd_lane] = acc4[c] * my_factor;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                const uint d4 = c * 32u + simd_lane;
                if (d4 < hd4) {
                    float4 total = float4(0.0f);
                    for (uint s = 0u; s < simd_groups; ++s) {
                        total += tg_acc4[s][simd_lane];
                    }
                    out4[d4] = total * inv_g_sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // Scalar fallback for head_dim not divisible by 4 (consistent base-2 exp2).
    const uint num_chunks = (params.head_dim + 31u) / 32u;
    float q_reg[8];
    float acc[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        q_reg[c] = (d < params.head_dim) ? (q[q_base + d] * q_scale_log2) : 0.0f;
        acc[c] = 0.0f;
    }

    for (uint ki = simd_id; ki < params.prefix_len; ki += simd_groups) {
        const size_t kv_base = (size_t)ki * kv_stride + kv_head_off;
        float partial = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) partial = fma(q_reg[c], k_pref[kv_base + d], partial);
        }
        const float score = simd_sum(partial);
        if (!isfinite(score)) continue;
        if (!sg_active) {
            sg_max = score; sg_sum = 1.0f;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = v_pref[kv_base + d]; }
            sg_active = true;
        } else {
            const float diff = score - sg_max; const float e = exp2(-fabs(diff)); const bool gt = (diff > 0.0f);
            const float rs = gt ? e : 1.0f; const float wt = gt ? 1.0f : e;
            sg_sum = fma(sg_sum, rs, wt);
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = fma(wt, v_pref[kv_base + d], acc[c] * rs); }
            sg_max = gt ? score : sg_max;
        }
    }

    for (uint bi = 0u; bi < chosen_k; ++bi) {
        const uint slot = selected_slots[bi];
        if (slot == 0xFFFFFFFFu) continue;
        const size_t slot_row_base = (size_t)slot * (size_t)params.block_size;
        for (uint s = simd_id; s < params.block_size; s += simd_groups) {
            const size_t row = slot_row_base + (size_t)s;
            const size_t kv_base = row * kv_stride + kv_head_off;
            const float ks = k_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh];
            const float sv = v_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh];
            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks; ++c) {
                const uint d = c * 32u + simd_lane;
                if (d < params.head_dim) partial = fma(q_reg[c], float(k_ckv_i8[kv_base + d]), partial);
            }
            const float score = simd_sum(partial) * ks;
            if (!isfinite(score)) continue;
            if (!sg_active) {
                sg_max = score; sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = float(v_ckv_i8[kv_base + d]) * sv; }
                sg_active = true;
            } else {
                const float diff = score - sg_max; const float e = exp2(-fabs(diff)); const bool gt = (diff > 0.0f);
                const float rs = gt ? e : 1.0f; const float wt = gt ? 1.0f : e; const float wv = wt * sv;
                sg_sum = fma(sg_sum, rs, wt);
                for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = fma(wv, float(v_ckv_i8[kv_base + d]), acc[c] * rs); }
                sg_max = gt ? score : sg_max;
            }
        }
    }

    for (uint ti = simd_id; ti < tok_keys; ti += simd_groups) {
        const uint pos = q_start + ti;
        const uint ring_slot = (params.ring_cap == 0u) ? pos : (pos % params.ring_cap);
        const size_t kv_base = (size_t)ring_slot * kv_stride + kv_head_off;
        float partial = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) partial = fma(q_reg[c], k_ring[kv_base + d], partial);
        }
        const float score = simd_sum(partial);
        if (!isfinite(score)) continue;
        if (!sg_active) {
            sg_max = score; sg_sum = 1.0f;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = v_ring[kv_base + d]; }
            sg_active = true;
        } else {
            const float diff = score - sg_max; const float e = exp2(-fabs(diff)); const bool gt = (diff > 0.0f);
            const float rs = gt ? e : 1.0f; const float wt = gt ? 1.0f : e;
            sg_sum = fma(sg_sum, rs, wt);
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = fma(wt, v_ring[kv_base + d], acc[c] * rs); }
            sg_max = gt ? score : sg_max;
        }
    }

    for (uint bi = simd_id; bi < bg_keys; bi += simd_groups) {
        float bias_log2 = bg_l0_lw_log2;
        uint nid = bi;
        if (params.bg_use_l0_bitset != 0u) {
            if ((selected_bitset[bi >> 5] & (1u << (bi & 31u))) != 0u) continue;
        } else {
            const float lw = bg_log_w[bi];
            if (!isfinite(lw) || lw < -1.0e19f) continue;
            bias_log2 = lw * M_LOG2E_F;
            nid = bg_node_ids[bi];
        }
        const size_t kv_base = (size_t)nid * kv_stride + kv_head_off;
        float partial = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) {
            const uint d = c * 32u + simd_lane;
            if (d < params.head_dim) partial = fma(q_reg[c], k_bg[kv_base + d], partial);
        }
        const float score = simd_sum(partial) + bias_log2;
        if (!isfinite(score)) continue;
        if (!sg_active) {
            sg_max = score; sg_sum = 1.0f;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = v_bg[kv_base + d]; }
            sg_active = true;
        } else {
            const float diff = score - sg_max; const float e = exp2(-fabs(diff)); const bool gt = (diff > 0.0f);
            const float rs = gt ? e : 1.0f; const float wt = gt ? 1.0f : e;
            sg_sum = fma(sg_sum, rs, wt);
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = fma(wt, v_bg[kv_base + d], acc[c] * rs); }
            sg_max = gt ? score : sg_max;
        }
    }

    if (simd_lane == 0u) {
        tg_max[simd_id] = sg_max;
        tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        float g_max = -INFINITY;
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
                const float f = exp2(tg_max[s] - g_max);
                tg_factor[s] = f;
                g_sum += tg_sum[s] * f;
            } else {
                tg_factor[s] = 0.0f;
            }
        }
        tg_sum[0] = (any && g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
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

kernel void causal_sdpa_swa_ckv_i8_bg_indirect_s1_f32(
    device const float* q [[buffer(0)]],
    device const float* k_pref [[buffer(1)]],
    device const float* v_pref [[buffer(2)]],
    device const char* k_ckv_i8 [[buffer(3)]],
    device const char* v_ckv_i8 [[buffer(4)]],
    device const float* k_ckv_scales [[buffer(5)]],
    device const float* v_ckv_scales [[buffer(6)]],
    device const uint* selected_slots [[buffer(7)]],
    device const uint* router_meta [[buffer(8)]],
    device const float* k_ring [[buffer(9)]],
    device const float* v_ring [[buffer(10)]],
    device const float* k_bg [[buffer(11)]],
    device const float* v_bg [[buffer(12)]],
    device const float* bg_log_w [[buffer(13)]],
    device const uint* bg_node_ids [[buffer(14)]],
    device const uint* selected_bitset [[buffer(15)]],
    device float* out [[buffer(16)]],
    constant CausalSdpaSwaCkvI8BgIndirectParams& params [[buffer(17)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    threadgroup P7SdpaOptShared sh;
    causal_sdpa_swa_ckv_i8_bg_indirect_opt_impl<false>(
        q, k_pref, v_pref, k_ckv_i8, v_ckv_i8, k_ckv_scales, v_ckv_scales,
        selected_slots, router_meta, k_ring, v_ring, k_bg, v_bg, bg_log_w,
        bg_node_ids, selected_bitset, out, params, sh, tg_id, simd_id, simd_lane, simd_groups);
}

kernel void causal_sdpa_swa_ckv_i8_bg_indirect_s2_f32(
    device const float* q [[buffer(0)]],
    device const float* k_pref [[buffer(1)]],
    device const float* v_pref [[buffer(2)]],
    device const char* k_ckv_i8 [[buffer(3)]],
    device const char* v_ckv_i8 [[buffer(4)]],
    device const float* k_ckv_scales [[buffer(5)]],
    device const float* v_ckv_scales [[buffer(6)]],
    device const uint* selected_slots [[buffer(7)]],
    device const uint* router_meta [[buffer(8)]],
    device const float* k_ring [[buffer(9)]],
    device const float* v_ring [[buffer(10)]],
    device const float* k_bg [[buffer(11)]],
    device const float* v_bg [[buffer(12)]],
    device const float* bg_log_w [[buffer(13)]],
    device const uint* bg_node_ids [[buffer(14)]],
    device const uint* selected_bitset [[buffer(15)]],
    device float* out [[buffer(16)]],
    constant CausalSdpaSwaCkvI8BgIndirectParams& params [[buffer(17)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    threadgroup P7SdpaOptShared sh;
    causal_sdpa_swa_ckv_i8_bg_indirect_opt_impl<true>(
        q, k_pref, v_pref, k_ckv_i8, v_ckv_i8, k_ckv_scales, v_ckv_scales,
        selected_slots, router_meta, k_ring, v_ring, k_bg, v_bg, bg_log_w,
        bg_node_ids, selected_bitset, out, params, sh, tg_id, simd_id, simd_lane, simd_groups);
}

template <bool OVERLAP_KV>
static inline void causal_sdpa_group_frontier_ckv_i8_indirect_opt_impl(
    device const float* q,
    device const float* k_pref,
    device const float* v_pref,
    device const char* k_ckv_i8,
    device const char* v_ckv_i8,
    device const float* k_ckv_scales,
    device const float* v_ckv_scales,
    device const uint* selected_slots,
    device const uint* router_meta,
    device const float* k_ring,
    device const float* v_ring,
    device const float* k_bg,
    device const float* v_bg,
    device const float* bg_log_w,
    device const uint* bg_node_ids,
    device const uint* selected_bitset,
    device float* out,
    constant CausalSdpaGroupFrontierCkvI8IndirectParams& params,
    threadgroup P7SdpaOptShared& sh,
    uint2 tg_id,
    uint simd_id,
    uint simd_lane,
    uint simd_groups
) {
    const uint head = tg_id.x;
    const uint q_idx = tg_id.y;
    if (head >= params.n_heads || q_idx >= params.q_len || params.head_dim == 0u || params.head_dim > 256u) {
        return;
    }

    const uint gsize = params.n_heads / params.n_kv_heads;
    const uint kh = head / gsize;
    const uint p = params.start_tok_pos + q_idx;
    const uint h = params.hist_boundary;
    const uint local_keys = (p >= h) ? (p - h + 1u) : 0u;
    const uint chosen_k = (params.elig_blocks > 0u) ? router_meta[0] : 0u;
    const uint bg_keys = (params.elig_blocks == 0u)
        ? 0u
        : ((params.bg_use_l0_bitset != 0u)
            ? params.elig_blocks
            : ((params.bg_count_from_meta != 0u) ? router_meta[4] : params.bg_count));

    const size_t pref_chunk_row = (params.prefix_len > 0u && params.chunk_size > 0u)
        ? ((size_t)((p / params.chunk_size) - params.start_chunk_idx) * (size_t)params.prefix_len)
        : (size_t)0u;

    const size_t q_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)head) * (size_t)params.head_dim;
    const size_t kv_stride = (size_t)params.n_kv_heads * (size_t)params.head_dim;
    const size_t kv_head_off = (size_t)kh * (size_t)params.head_dim;

    const float q_scale_log2 = params.scale * M_LOG2E_F;
    const float bg_l0_lw_log2 = params.bg_l0_log_w * M_LOG2E_F;

    threadgroup float (&tg_max)[8] = sh.tg_max;
    threadgroup float (&tg_sum)[8] = sh.tg_sum;
    threadgroup float (&tg_factor)[8] = sh.tg_factor;
    threadgroup float4 (&tg_acc4)[8][32] = sh.tg_acc4;

    float sg_max = -INFINITY;
    float sg_sum = 0.0f;
    bool sg_active = false;

    if ((params.head_dim & 3u) == 0u) {
        const uint hd4 = params.head_dim >> 2;
        const uint num_chunks4 = (hd4 + 31u) >> 5;
        float4 q_reg4[2];
        float4 acc4[2];
        device const float4* q4 = (device const float4*)(q + q_base);
        for (uint c = 0u; c < num_chunks4; ++c) {
            const uint d4 = c * 32u + simd_lane;
            q_reg4[c] = (d4 < hd4) ? (q4[d4] * q_scale_log2) : float4(0.0f);
            acc4[c] = float4(0.0f);
        }

        for (uint ki = simd_id; ki < params.prefix_len; ki += simd_groups) {
            const size_t kv_base = (pref_chunk_row + (size_t)ki) * kv_stride + kv_head_off;
            device const float4* k4 = (device const float4*)(k_pref + kv_base);
            device const float4* v4 = (device const float4*)(v_pref + kv_base);
            float4 v_reg[2];
            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks4; ++c) {
                const uint d4 = c * 32u + simd_lane;
                if (d4 < hd4) {
                    partial += dot(q_reg4[c], k4[d4]);
                    if (OVERLAP_KV) v_reg[c] = v4[d4];
                }
            }
            const float score = simd_sum(partial);
            if (!isfinite(score)) continue;
            if (!OVERLAP_KV) {
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) v_reg[c] = v4[d4];
                }
            }
            if (!sg_active) {
                sg_max = score; sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks4; ++c) acc4[c] = v_reg[c];
                sg_active = true;
            } else {
                const float diff = score - sg_max; const float e = exp2(-fabs(diff)); const bool gt = (diff > 0.0f);
                const float rs = gt ? e : 1.0f; const float wt = gt ? 1.0f : e;
                sg_sum = fma(sg_sum, rs, wt);
                for (uint c = 0u; c < num_chunks4; ++c) acc4[c] = fma(wt, v_reg[c], acc4[c] * rs);
                sg_max = gt ? score : sg_max;
            }
        }

        for (uint bi = 0u; bi < chosen_k; ++bi) {
            const uint slot = selected_slots[bi];
            if (slot == 0xFFFFFFFFu) continue;
            const size_t slot_row_base = (size_t)slot * (size_t)params.block_size;
            for (uint s = simd_id; s < params.block_size; s += simd_groups) {
                const size_t row = slot_row_base + (size_t)s;
                const size_t kv_base = row * kv_stride + kv_head_off;
                const float ks = k_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh];
                const float sv = v_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh];
                device const char4* k4 = (device const char4*)(k_ckv_i8 + kv_base);
                device const char4* v4 = (device const char4*)(v_ckv_i8 + kv_base);
                float4 v_reg[2];
                float partial = 0.0f;
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) {
                        partial += dot(q_reg4[c], float4(k4[d4]));
                        if (OVERLAP_KV) v_reg[c] = float4(v4[d4]);
                    }
                }
                const float score = simd_sum(partial) * ks;
                if (!isfinite(score)) continue;
                if (!OVERLAP_KV) {
                    for (uint c = 0u; c < num_chunks4; ++c) {
                        const uint d4 = c * 32u + simd_lane;
                        if (d4 < hd4) v_reg[c] = float4(v4[d4]);
                    }
                }
                if (!sg_active) {
                    sg_max = score; sg_sum = 1.0f;
                    for (uint c = 0u; c < num_chunks4; ++c) acc4[c] = v_reg[c] * sv;
                    sg_active = true;
                } else {
                    const float diff = score - sg_max; const float e = exp2(-fabs(diff)); const bool gt = (diff > 0.0f);
                    const float rs = gt ? e : 1.0f; const float wt = gt ? 1.0f : e; const float wv = wt * sv;
                    sg_sum = fma(sg_sum, rs, wt);
                    for (uint c = 0u; c < num_chunks4; ++c) acc4[c] = fma(wv, v_reg[c], acc4[c] * rs);
                    sg_max = gt ? score : sg_max;
                }
            }
        }

        for (uint ti = simd_id; ti < local_keys; ti += simd_groups) {
            const uint pos = h + ti;
            const uint ring_slot = (params.ring_cap == 0u) ? pos : (pos % params.ring_cap);
            const size_t kv_base = (size_t)ring_slot * kv_stride + kv_head_off;
            device const float4* k4 = (device const float4*)(k_ring + kv_base);
            device const float4* v4 = (device const float4*)(v_ring + kv_base);
            float4 v_reg[2];
            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks4; ++c) {
                const uint d4 = c * 32u + simd_lane;
                if (d4 < hd4) {
                    partial += dot(q_reg4[c], k4[d4]);
                    if (OVERLAP_KV) v_reg[c] = v4[d4];
                }
            }
            const float score = simd_sum(partial);
            if (!isfinite(score)) continue;
            if (!OVERLAP_KV) {
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) v_reg[c] = v4[d4];
                }
            }
            if (!sg_active) {
                sg_max = score; sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks4; ++c) acc4[c] = v_reg[c];
                sg_active = true;
            } else {
                const float diff = score - sg_max; const float e = exp2(-fabs(diff)); const bool gt = (diff > 0.0f);
                const float rs = gt ? e : 1.0f; const float wt = gt ? 1.0f : e;
                sg_sum = fma(sg_sum, rs, wt);
                for (uint c = 0u; c < num_chunks4; ++c) acc4[c] = fma(wt, v_reg[c], acc4[c] * rs);
                sg_max = gt ? score : sg_max;
            }
        }

        for (uint bi = simd_id; bi < bg_keys; bi += simd_groups) {
            float bias_log2 = bg_l0_lw_log2;
            uint nid = bi;
            if (params.bg_use_l0_bitset != 0u) {
                if ((selected_bitset[bi >> 5] & (1u << (bi & 31u))) != 0u) continue;
            } else {
                const float lw = bg_log_w[bi];
                if (!isfinite(lw) || lw < -1.0e19f) continue;
                bias_log2 = lw * M_LOG2E_F;
                nid = bg_node_ids[bi];
            }
            const size_t kv_base = (size_t)nid * kv_stride + kv_head_off;
            device const float4* k4 = (device const float4*)(k_bg + kv_base);
            device const float4* v4 = (device const float4*)(v_bg + kv_base);
            float4 v_reg[2];
            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks4; ++c) {
                const uint d4 = c * 32u + simd_lane;
                if (d4 < hd4) {
                    partial += dot(q_reg4[c], k4[d4]);
                    if (OVERLAP_KV) v_reg[c] = v4[d4];
                }
            }
            const float score = simd_sum(partial) + bias_log2;
            if (!isfinite(score)) continue;
            if (!OVERLAP_KV) {
                for (uint c = 0u; c < num_chunks4; ++c) {
                    const uint d4 = c * 32u + simd_lane;
                    if (d4 < hd4) v_reg[c] = v4[d4];
                }
            }
            if (!sg_active) {
                sg_max = score; sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks4; ++c) acc4[c] = v_reg[c];
                sg_active = true;
            } else {
                const float diff = score - sg_max; const float e = exp2(-fabs(diff)); const bool gt = (diff > 0.0f);
                const float rs = gt ? e : 1.0f; const float wt = gt ? 1.0f : e;
                sg_sum = fma(sg_sum, rs, wt);
                for (uint c = 0u; c < num_chunks4; ++c) acc4[c] = fma(wt, v_reg[c], acc4[c] * rs);
                sg_max = gt ? score : sg_max;
            }
        }

        if (simd_lane == 0u) {
            tg_max[simd_id] = sg_max;
            tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u && simd_lane == 0u) {
            float g_max = -INFINITY;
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
                    const float f = exp2(tg_max[s] - g_max);
                    tg_factor[s] = f;
                    g_sum += tg_sum[s] * f;
                } else {
                    tg_factor[s] = 0.0f;
                }
            }
            tg_sum[0] = (any && g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_g_sum = tg_sum[0];
        const float my_factor = tg_factor[simd_id];
        device float4* out4 = (device float4*)(out + q_base);
        for (uint c = 0u; c < num_chunks4; ++c) {
            tg_acc4[simd_id][simd_lane] = acc4[c] * my_factor;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                const uint d4 = c * 32u + simd_lane;
                if (d4 < hd4) {
                    float4 total = float4(0.0f);
                    for (uint s = 0u; s < simd_groups; ++s) total += tg_acc4[s][simd_lane];
                    out4[d4] = total * inv_g_sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // Scalar fallback for head_dim not divisible by 4.
    const uint num_chunks = (params.head_dim + 31u) / 32u;
    float q_reg[8];
    float acc[8];
    for (uint c = 0u; c < num_chunks; ++c) {
        const uint d = c * 32u + simd_lane;
        q_reg[c] = (d < params.head_dim) ? (q[q_base + d] * q_scale_log2) : 0.0f;
        acc[c] = 0.0f;
    }

    for (uint ki = simd_id; ki < params.prefix_len; ki += simd_groups) {
        const size_t kv_base = (pref_chunk_row + (size_t)ki) * kv_stride + kv_head_off;
        float partial = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) partial = fma(q_reg[c], k_pref[kv_base + d], partial); }
        const float score = simd_sum(partial);
        if (!isfinite(score)) continue;
        if (!sg_active) {
            sg_max = score; sg_sum = 1.0f;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = v_pref[kv_base + d]; }
            sg_active = true;
        } else {
            const float diff = score - sg_max; const float e = exp2(-fabs(diff)); const bool gt = (diff > 0.0f);
            const float rs = gt ? e : 1.0f; const float wt = gt ? 1.0f : e;
            sg_sum = fma(sg_sum, rs, wt);
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = fma(wt, v_pref[kv_base + d], acc[c] * rs); }
            sg_max = gt ? score : sg_max;
        }
    }
    for (uint bi = 0u; bi < chosen_k; ++bi) {
        const uint slot = selected_slots[bi];
        if (slot == 0xFFFFFFFFu) continue;
        const size_t slot_row_base = (size_t)slot * (size_t)params.block_size;
        for (uint s = simd_id; s < params.block_size; s += simd_groups) {
            const size_t row = slot_row_base + (size_t)s;
            const size_t kv_base = row * kv_stride + kv_head_off;
            const float ks = k_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh];
            const float sv = v_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh];
            float partial = 0.0f;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) partial = fma(q_reg[c], float(k_ckv_i8[kv_base + d]), partial); }
            const float score = simd_sum(partial) * ks;
            if (!isfinite(score)) continue;
            if (!sg_active) {
                sg_max = score; sg_sum = 1.0f;
                for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = float(v_ckv_i8[kv_base + d]) * sv; }
                sg_active = true;
            } else {
                const float diff = score - sg_max; const float e = exp2(-fabs(diff)); const bool gt = (diff > 0.0f);
                const float rs = gt ? e : 1.0f; const float wt = gt ? 1.0f : e; const float wv = wt * sv;
                sg_sum = fma(sg_sum, rs, wt);
                for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = fma(wv, float(v_ckv_i8[kv_base + d]), acc[c] * rs); }
                sg_max = gt ? score : sg_max;
            }
        }
    }
    for (uint ti = simd_id; ti < local_keys; ti += simd_groups) {
        const uint pos = h + ti;
        const uint ring_slot = (params.ring_cap == 0u) ? pos : (pos % params.ring_cap);
        const size_t kv_base = (size_t)ring_slot * kv_stride + kv_head_off;
        float partial = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) partial = fma(q_reg[c], k_ring[kv_base + d], partial); }
        const float score = simd_sum(partial);
        if (!isfinite(score)) continue;
        if (!sg_active) {
            sg_max = score; sg_sum = 1.0f;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = v_ring[kv_base + d]; }
            sg_active = true;
        } else {
            const float diff = score - sg_max; const float e = exp2(-fabs(diff)); const bool gt = (diff > 0.0f);
            const float rs = gt ? e : 1.0f; const float wt = gt ? 1.0f : e;
            sg_sum = fma(sg_sum, rs, wt);
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = fma(wt, v_ring[kv_base + d], acc[c] * rs); }
            sg_max = gt ? score : sg_max;
        }
    }
    for (uint bi = simd_id; bi < bg_keys; bi += simd_groups) {
        float bias_log2 = bg_l0_lw_log2;
        uint nid = bi;
        if (params.bg_use_l0_bitset != 0u) {
            if ((selected_bitset[bi >> 5] & (1u << (bi & 31u))) != 0u) continue;
        } else {
            const float lw = bg_log_w[bi];
            if (!isfinite(lw) || lw < -1.0e19f) continue;
            bias_log2 = lw * M_LOG2E_F;
            nid = bg_node_ids[bi];
        }
        const size_t kv_base = (size_t)nid * kv_stride + kv_head_off;
        float partial = 0.0f;
        for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) partial = fma(q_reg[c], k_bg[kv_base + d], partial); }
        const float score = simd_sum(partial) + bias_log2;
        if (!isfinite(score)) continue;
        if (!sg_active) {
            sg_max = score; sg_sum = 1.0f;
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = v_bg[kv_base + d]; }
            sg_active = true;
        } else {
            const float diff = score - sg_max; const float e = exp2(-fabs(diff)); const bool gt = (diff > 0.0f);
            const float rs = gt ? e : 1.0f; const float wt = gt ? 1.0f : e;
            sg_sum = fma(sg_sum, rs, wt);
            for (uint c = 0u; c < num_chunks; ++c) { const uint d = c * 32u + simd_lane; if (d < params.head_dim) acc[c] = fma(wt, v_bg[kv_base + d], acc[c] * rs); }
            sg_max = gt ? score : sg_max;
        }
    }

    if (simd_lane == 0u) {
        tg_max[simd_id] = sg_max;
        tg_sum[simd_id] = sg_active ? sg_sum : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane == 0u) {
        float g_max = -INFINITY;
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
                const float f = exp2(tg_max[s] - g_max);
                tg_factor[s] = f;
                g_sum += tg_sum[s] * f;
            } else {
                tg_factor[s] = 0.0f;
            }
        }
        tg_sum[0] = (any && g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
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

kernel void causal_sdpa_group_frontier_ckv_i8_indirect_s1_f32(
    device const float* q [[buffer(0)]],
    device const float* k_pref [[buffer(1)]],
    device const float* v_pref [[buffer(2)]],
    device const char* k_ckv_i8 [[buffer(3)]],
    device const char* v_ckv_i8 [[buffer(4)]],
    device const float* k_ckv_scales [[buffer(5)]],
    device const float* v_ckv_scales [[buffer(6)]],
    device const uint* selected_slots [[buffer(7)]],
    device const uint* router_meta [[buffer(8)]],
    device const float* k_ring [[buffer(9)]],
    device const float* v_ring [[buffer(10)]],
    device const float* k_bg [[buffer(11)]],
    device const float* v_bg [[buffer(12)]],
    device const float* bg_log_w [[buffer(13)]],
    device const uint* bg_node_ids [[buffer(14)]],
    device const uint* selected_bitset [[buffer(15)]],
    device float* out [[buffer(16)]],
    constant CausalSdpaGroupFrontierCkvI8IndirectParams& params [[buffer(17)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    threadgroup P7SdpaOptShared sh;
    causal_sdpa_group_frontier_ckv_i8_indirect_opt_impl<false>(
        q, k_pref, v_pref, k_ckv_i8, v_ckv_i8, k_ckv_scales, v_ckv_scales,
        selected_slots, router_meta, k_ring, v_ring, k_bg, v_bg, bg_log_w,
        bg_node_ids, selected_bitset, out, params, sh, tg_id, simd_id, simd_lane, simd_groups);
}

kernel void causal_sdpa_group_frontier_ckv_i8_indirect_s2_f32(
    device const float* q [[buffer(0)]],
    device const float* k_pref [[buffer(1)]],
    device const float* v_pref [[buffer(2)]],
    device const char* k_ckv_i8 [[buffer(3)]],
    device const char* v_ckv_i8 [[buffer(4)]],
    device const float* k_ckv_scales [[buffer(5)]],
    device const float* v_ckv_scales [[buffer(6)]],
    device const uint* selected_slots [[buffer(7)]],
    device const uint* router_meta [[buffer(8)]],
    device const float* k_ring [[buffer(9)]],
    device const float* v_ring [[buffer(10)]],
    device const float* k_bg [[buffer(11)]],
    device const float* v_bg [[buffer(12)]],
    device const float* bg_log_w [[buffer(13)]],
    device const uint* bg_node_ids [[buffer(14)]],
    device const uint* selected_bitset [[buffer(15)]],
    device float* out [[buffer(16)]],
    constant CausalSdpaGroupFrontierCkvI8IndirectParams& params [[buffer(17)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    threadgroup P7SdpaOptShared sh;
    causal_sdpa_group_frontier_ckv_i8_indirect_opt_impl<true>(
        q, k_pref, v_pref, k_ckv_i8, v_ckv_i8, k_ckv_scales, v_ckv_scales,
        selected_slots, router_meta, k_ring, v_ring, k_bg, v_bg, bg_log_w,
        bg_node_ids, selected_bitset, out, params, sh, tg_id, simd_id, simd_lane, simd_groups);
}

// Stage 3: GQA-6/<=8 KV-sharing shared memory (9,248 B < 32 KiB)
struct P7SdpaGqaShared {
    alignas(16) float q_tg[8][256]; // 8 KiB — reused as tg_acc[sg][256] in epilogue
    float tg_max[8][8];             // [gh][sg]
    float tg_sum[8][8];    // [gh][sg]
    float tg_factor[8][8]; // [gh][sg]
    float tg_inv_gsum[8];  // [gh]
};

template <uint MAX_GQA>
static inline void p7_sdpa_gqa_update_row_f32(
    threadgroup const P7SdpaGqaShared& sh,
    uint gqa,
    uint simd_lane,
    float4 ka,
    float4 kb,
    float4 va,
    float4 vb,
    float k_scale,
    float v_scale,
    float bias_log2,
    thread float4 (&acc_a)[MAX_GQA],
    thread float4 (&acc_b)[MAX_GQA],
    thread float (&sg_max)[MAX_GQA],
    thread float (&sg_sum)[MAX_GQA],
    thread bool (&sg_active)[MAX_GQA]
) {
    #pragma clang loop unroll(full)
    for (uint gh = 0u; gh < MAX_GQA; ++gh) {
        if (gh < gqa) {
            const float4 qa = *reinterpret_cast<threadgroup const float4*>(&sh.q_tg[gh][simd_lane * 4u]);
            const float4 qb = *reinterpret_cast<threadgroup const float4*>(&sh.q_tg[gh][128u + simd_lane * 4u]);
            const float score = simd_sum(dot(qa, ka) + dot(qb, kb)) * k_scale + bias_log2;
            if (!isfinite(score)) continue;
            if (!sg_active[gh]) {
                sg_max[gh] = score;
                sg_sum[gh] = 1.0f;
                acc_a[gh] = va * v_scale;
                acc_b[gh] = vb * v_scale;
                sg_active[gh] = true;
            } else {
                const float diff = score - sg_max[gh];
                const float e = exp2(-fabs(diff));
                const bool gt = (diff > 0.0f);
                const float rs = gt ? e : 1.0f;
                const float wt = gt ? 1.0f : e;
                const float wv = wt * v_scale;
                sg_sum[gh] = fma(sg_sum[gh], rs, wt);
                acc_a[gh] = fma(wv, va, acc_a[gh] * rs);
                acc_b[gh] = fma(wv, vb, acc_b[gh] * rs);
                sg_max[gh] = gt ? score : sg_max[gh];
            }
        }
    }
}

template <uint MAX_GQA>
static inline void p7_sdpa_gqa_epilogue(
    threadgroup P7SdpaGqaShared& sh,
    device float* out,
    size_t out_row_base,
    uint gqa,
    uint simd_id,
    uint simd_lane,
    uint simd_groups,
    thread const float4 (&acc_a)[MAX_GQA],
    thread const float4 (&acc_b)[MAX_GQA],
    thread const float (&sg_max)[MAX_GQA],
    thread const float (&sg_sum)[MAX_GQA],
    thread const bool (&sg_active)[MAX_GQA]
) {
    const uint lid = simd_id * 32u + simd_lane;
    const uint tg_size = simd_groups * 32u;

    if (simd_lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint gh = 0u; gh < MAX_GQA; ++gh) {
            if (gh < gqa) {
                sh.tg_max[gh][simd_id] = sg_max[gh];
                sh.tg_sum[gh][simd_id] = sg_active[gh] ? sg_sum[gh] : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && simd_lane < gqa) {
        const uint gh = simd_lane;
        float g_max = -INFINITY;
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
        sh.tg_inv_gsum[gh] = (any && g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint gh = 0u; gh < gqa; ++gh) {
        const float f = sh.tg_factor[gh][simd_id];
        *reinterpret_cast<threadgroup float4*>(&sh.q_tg[simd_id][simd_lane * 4u]) = acc_a[gh] * f;
        *reinterpret_cast<threadgroup float4*>(&sh.q_tg[simd_id][128u + simd_lane * 4u]) = acc_b[gh] * f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_gs = sh.tg_inv_gsum[gh];
        const size_t dst_off = out_row_base + (size_t)gh * 256ul;
        for (uint d = lid; d < 256u; d += tg_size) {
            float total = 0.0f;
            for (uint s = 0u; s < simd_groups; ++s) {
                total += sh.q_tg[s][d];
            }
            out[dst_off + (size_t)d] = total * inv_gs;
        }
        if (gh + 1u < gqa) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <uint MAX_GQA>
static inline void causal_sdpa_swa_ckv_i8_bg_indirect_gqa_impl(
    device const float* q,
    device const float* k_pref,
    device const float* v_pref,
    device const char* k_ckv_i8,
    device const char* v_ckv_i8,
    device const float* k_ckv_scales,
    device const float* v_ckv_scales,
    device const uint* selected_slots,
    device uint* router_meta,
    device const float* k_ring,
    device const float* v_ring,
    device const float* k_bg,
    device const float* v_bg,
    device const float* bg_log_w,
    device const uint* bg_node_ids,
    device const uint* selected_bitset,
    device float* out,
    constant CausalSdpaSwaCkvI8BgIndirectParams& params,
    threadgroup P7SdpaGqaShared& sh,
    uint3 tg_id,
    uint simd_id,
    uint simd_lane,
    uint simd_groups,
    uint gqa
) {
    const uint kh = tg_id.x;
    if (kh >= params.n_kv_heads || params.head_dim != 256u) return;

    const uint h_base = kh * gqa;
    const uint lid = simd_id * 32u + simd_lane;
    const uint tg_size = simd_groups * 32u;
    const size_t kv_stride = (size_t)params.n_kv_heads * 256ul;
    const size_t kv_head_off = (size_t)kh * 256ul;

    const float q_scale_log2 = params.scale * M_LOG2E_F;
    const float bg_l0_lw_log2 = params.bg_l0_log_w * M_LOG2E_F;
    for (uint gh = 0u; gh < gqa; ++gh) {
        const size_t q_base = (size_t)(h_base + gh) * 256ul;
        for (uint d = lid; d < 256u; d += tg_size) {
            sh.q_tg[gh][d] = q[q_base + (size_t)d] * q_scale_log2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 acc_a[MAX_GQA];
    float4 acc_b[MAX_GQA];
    float sg_max[MAX_GQA];
    float sg_sum[MAX_GQA];
    bool sg_active[MAX_GQA];
    #pragma clang loop unroll(full)
    for (uint gh = 0u; gh < MAX_GQA; ++gh) {
        acc_a[gh] = float4(0.0f);
        acc_b[gh] = float4(0.0f);
        sg_max[gh] = -INFINITY;
        sg_sum[gh] = 0.0f;
        sg_active[gh] = false;
    }

    const uint chosen_k = router_meta[0];
    const uint q_start = (params.start_tok_pos > params.swa_window) ? (params.start_tok_pos - params.swa_window) : 0u;
    const uint tok_keys = params.start_tok_pos - q_start + 1u;
    const uint bg_keys = (params.bg_use_l0_bitset != 0u)
        ? params.elig_blocks
        : ((params.bg_count_from_meta != 0u) ? router_meta[4] : params.bg_count);

    // Region 1: Prefix FP32 (each KV row read ONCE for all gqa query heads)
    for (uint ki = simd_id; ki < params.prefix_len; ki += simd_groups) {
        const size_t kv_base = (size_t)ki * kv_stride + kv_head_off;
        device const float4* k4 = (device const float4*)(k_pref + kv_base);
        device const float4* v4 = (device const float4*)(v_pref + kv_base);
        p7_sdpa_gqa_update_row_f32<MAX_GQA>(
            sh, gqa, simd_lane, k4[simd_lane], k4[32u + simd_lane], v4[simd_lane], v4[32u + simd_lane],
            1.0f, 1.0f, 0.0f, acc_a, acc_b, sg_max, sg_sum, sg_active);
    }

    // Region 2: Exact INT8 Recall (each KV row read ONCE for all gqa query heads)
    uint consumed = 0u;
    for (uint bi = 0u; bi < chosen_k; ++bi) {
        const uint slot = selected_slots[bi];
        if (slot == 0xFFFFFFFFu) continue;
        const size_t slot_row_base = (size_t)slot * (size_t)params.block_size;
        for (uint s = simd_id; s < params.block_size; s += simd_groups) {
            const size_t row = slot_row_base + (size_t)s;
            const size_t kv_base = row * kv_stride + kv_head_off;
            const float ks = k_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh];
            const float sv = v_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh];
            device const char4* k4 = (device const char4*)(k_ckv_i8 + kv_base);
            device const char4* v4 = (device const char4*)(v_ckv_i8 + kv_base);
            p7_sdpa_gqa_update_row_f32<MAX_GQA>(
                sh, gqa, simd_lane, float4(k4[simd_lane]), float4(k4[32u + simd_lane]),
                float4(v4[simd_lane]), float4(v4[32u + simd_lane]),
                ks, sv, 0.0f, acc_a, acc_b, sg_max, sg_sum, sg_active);
        }
        if (params.p8_probe) consumed |= 1u << (bi & 31u);
    }
    if (params.p8_probe && kh == 0u && lid == 0u) {
        router_meta[32u + (router_meta[14] & 15u)] = consumed;
        router_meta[48u + (router_meta[14] & 15u)] = params.start_tok_pos + 1u;
    }

    // Region 3: SWA Ring FP32 (each KV row read ONCE for all gqa query heads)
    for (uint ti = simd_id; ti < tok_keys; ti += simd_groups) {
        const uint pos = q_start + ti;
        const uint ring_slot = (params.ring_cap == 0u) ? pos : (pos % params.ring_cap);
        const size_t kv_base = (size_t)ring_slot * kv_stride + kv_head_off;
        device const float4* k4 = (device const float4*)(k_ring + kv_base);
        device const float4* v4 = (device const float4*)(v_ring + kv_base);
        p7_sdpa_gqa_update_row_f32<MAX_GQA>(
            sh, gqa, simd_lane, k4[simd_lane], k4[32u + simd_lane], v4[simd_lane], v4[32u + simd_lane],
            1.0f, 1.0f, 0.0f, acc_a, acc_b, sg_max, sg_sum, sg_active);
    }

    // Region 4: Disjoint Background Summary FP32 (each KV row read ONCE for all gqa query heads)
    for (uint bi = simd_id; bi < bg_keys; bi += simd_groups) {
        float bias_log2 = bg_l0_lw_log2;
        uint nid = bi;
        if (params.bg_use_l0_bitset != 0u) {
            if ((selected_bitset[bi >> 5] & (1u << (bi & 31u))) != 0u) continue;
        } else {
            const float lw = bg_log_w[bi];
            if (!isfinite(lw) || lw < -1.0e19f) continue;
            bias_log2 = lw * M_LOG2E_F;
            nid = bg_node_ids[bi];
        }
        const size_t kv_base = (size_t)nid * kv_stride + kv_head_off;
        device const float4* k4 = (device const float4*)(k_bg + kv_base);
        device const float4* v4 = (device const float4*)(v_bg + kv_base);
        p7_sdpa_gqa_update_row_f32<MAX_GQA>(
            sh, gqa, simd_lane, k4[simd_lane], k4[32u + simd_lane], v4[simd_lane], v4[32u + simd_lane],
            1.0f, 1.0f, bias_log2, acc_a, acc_b, sg_max, sg_sum, sg_active);
    }

    p7_sdpa_gqa_epilogue<MAX_GQA>(
        sh, out, (size_t)h_base * 256ul, gqa, simd_id, simd_lane, simd_groups,
        acc_a, acc_b, sg_max, sg_sum, sg_active);
}

kernel void causal_sdpa_swa_ckv_i8_bg_indirect_gqa_f32(
    device const float* q [[buffer(0)]],
    device const float* k_pref [[buffer(1)]],
    device const float* v_pref [[buffer(2)]],
    device const char* k_ckv_i8 [[buffer(3)]],
    device const char* v_ckv_i8 [[buffer(4)]],
    device const float* k_ckv_scales [[buffer(5)]],
    device const float* v_ckv_scales [[buffer(6)]],
    device const uint* selected_slots [[buffer(7)]],
    device uint* router_meta [[buffer(8)]],
    device const float* k_ring [[buffer(9)]],
    device const float* v_ring [[buffer(10)]],
    device const float* k_bg [[buffer(11)]],
    device const float* v_bg [[buffer(12)]],
    device const float* bg_log_w [[buffer(13)]],
    device const uint* bg_node_ids [[buffer(14)]],
    device const uint* selected_bitset [[buffer(15)]],
    device float* out [[buffer(16)]],
    constant CausalSdpaSwaCkvI8BgIndirectParams& params [[buffer(17)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    threadgroup P7SdpaGqaShared sh;
    const uint gqa = (params.n_kv_heads > 0u) ? (params.n_heads / params.n_kv_heads) : 0u;
    if (gqa == 6u) {
        causal_sdpa_swa_ckv_i8_bg_indirect_gqa_impl<6u>(
            q, k_pref, v_pref, k_ckv_i8, v_ckv_i8, k_ckv_scales, v_ckv_scales,
            selected_slots, router_meta, k_ring, v_ring, k_bg, v_bg, bg_log_w,
            bg_node_ids, selected_bitset, out, params, sh, tg_id, simd_id, simd_lane, simd_groups, 6u);
    } else if (gqa > 0u && gqa <= 8u) {
        causal_sdpa_swa_ckv_i8_bg_indirect_gqa_impl<8u>(
            q, k_pref, v_pref, k_ckv_i8, v_ckv_i8, k_ckv_scales, v_ckv_scales,
            selected_slots, router_meta, k_ring, v_ring, k_bg, v_bg, bg_log_w,
            bg_node_ids, selected_bitset, out, params, sh, tg_id, simd_id, simd_lane, simd_groups, gqa);
    }
}

template <uint MAX_GQA>
static inline void causal_sdpa_group_frontier_ckv_i8_indirect_gqa_impl(
    device const float* q,
    device const float* k_pref,
    device const float* v_pref,
    device const char* k_ckv_i8,
    device const char* v_ckv_i8,
    device const float* k_ckv_scales,
    device const float* v_ckv_scales,
    device const uint* selected_slots,
    device uint* router_meta,
    device const float* k_ring,
    device const float* v_ring,
    device const float* k_bg,
    device const float* v_bg,
    device const float* bg_log_w,
    device const uint* bg_node_ids,
    device const uint* selected_bitset,
    device float* out,
    constant CausalSdpaGroupFrontierCkvI8IndirectParams& params,
    threadgroup P7SdpaGqaShared& sh,
    uint2 tg_id,
    uint simd_id,
    uint simd_lane,
    uint simd_groups,
    uint gqa
) {
    const uint kh = tg_id.x;
    const uint q_idx = tg_id.y;
    if (kh >= params.n_kv_heads || q_idx >= params.q_len || params.head_dim != 256u) return;

    const uint h_base = kh * gqa;
    const uint lid = simd_id * 32u + simd_lane;
    const uint tg_size = simd_groups * 32u;
    const size_t kv_stride = (size_t)params.n_kv_heads * 256ul;
    const size_t kv_head_off = (size_t)kh * 256ul;
    const size_t q_row_head_base = ((size_t)q_idx * (size_t)params.n_heads + (size_t)h_base) * 256ul;

    const float q_scale_log2 = params.scale * M_LOG2E_F;
    const float bg_l0_lw_log2 = params.bg_l0_log_w * M_LOG2E_F;
    for (uint gh = 0u; gh < gqa; ++gh) {
        const size_t q_base = q_row_head_base + (size_t)gh * 256ul;
        for (uint d = lid; d < 256u; d += tg_size) {
            sh.q_tg[gh][d] = q[q_base + (size_t)d] * q_scale_log2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 acc_a[MAX_GQA];
    float4 acc_b[MAX_GQA];
    float sg_max[MAX_GQA];
    float sg_sum[MAX_GQA];
    bool sg_active[MAX_GQA];
    #pragma clang loop unroll(full)
    for (uint gh = 0u; gh < MAX_GQA; ++gh) {
        acc_a[gh] = float4(0.0f);
        acc_b[gh] = float4(0.0f);
        sg_max[gh] = -INFINITY;
        sg_sum[gh] = 0.0f;
        sg_active[gh] = false;
    }

    const uint p = params.start_tok_pos + q_idx;
    const uint h = params.hist_boundary;
    const uint local_keys = (p >= h) ? (p - h + 1u) : 0u;
    const uint chosen_k = (params.elig_blocks > 0u) ? router_meta[0] : 0u;
    const uint bg_keys = (params.elig_blocks == 0u)
        ? 0u
        : ((params.bg_use_l0_bitset != 0u)
            ? params.elig_blocks
            : ((params.bg_count_from_meta != 0u) ? router_meta[4] : params.bg_count));
    const size_t pref_chunk_row = (params.prefix_len > 0u && params.chunk_size > 0u)
        ? ((size_t)((p / params.chunk_size) - params.start_chunk_idx) * (size_t)params.prefix_len)
        : (size_t)0u;

    for (uint ki = simd_id; ki < params.prefix_len; ki += simd_groups) {
        const size_t kv_base = (pref_chunk_row + (size_t)ki) * kv_stride + kv_head_off;
        device const float4* k4 = (device const float4*)(k_pref + kv_base);
        device const float4* v4 = (device const float4*)(v_pref + kv_base);
        p7_sdpa_gqa_update_row_f32<MAX_GQA>(
            sh, gqa, simd_lane, k4[simd_lane], k4[32u + simd_lane], v4[simd_lane], v4[32u + simd_lane],
            1.0f, 1.0f, 0.0f, acc_a, acc_b, sg_max, sg_sum, sg_active);
    }

    uint consumed = 0u;
    for (uint bi = 0u; bi < chosen_k; ++bi) {
        const uint slot = selected_slots[bi];
        if (slot == 0xFFFFFFFFu) continue;
        const size_t slot_row_base = (size_t)slot * (size_t)params.block_size;
        for (uint s = simd_id; s < params.block_size; s += simd_groups) {
            const size_t row = slot_row_base + (size_t)s;
            const size_t kv_base = row * kv_stride + kv_head_off;
            const float ks = k_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh];
            const float sv = v_ckv_scales[row * (size_t)params.n_kv_heads + (size_t)kh];
            device const char4* k4 = (device const char4*)(k_ckv_i8 + kv_base);
            device const char4* v4 = (device const char4*)(v_ckv_i8 + kv_base);
            p7_sdpa_gqa_update_row_f32<MAX_GQA>(
                sh, gqa, simd_lane, float4(k4[simd_lane]), float4(k4[32u + simd_lane]),
                float4(v4[simd_lane]), float4(v4[32u + simd_lane]),
                ks, sv, 0.0f, acc_a, acc_b, sg_max, sg_sum, sg_active);
        }
        if (params.p8_probe) consumed |= 1u << (bi & 31u);
    }
    if (params.p8_probe && kh == 0u && lid == 0u && q_idx + 1u == params.q_len) {
        router_meta[32u + (router_meta[14] & 15u)] = consumed;
        router_meta[48u + (router_meta[14] & 15u)] = p + 1u;
    }

    for (uint ti = simd_id; ti < local_keys; ti += simd_groups) {
        const uint pos = h + ti;
        const uint ring_slot = (params.ring_cap == 0u) ? pos : (pos % params.ring_cap);
        const size_t kv_base = (size_t)ring_slot * kv_stride + kv_head_off;
        device const float4* k4 = (device const float4*)(k_ring + kv_base);
        device const float4* v4 = (device const float4*)(v_ring + kv_base);
        p7_sdpa_gqa_update_row_f32<MAX_GQA>(
            sh, gqa, simd_lane, k4[simd_lane], k4[32u + simd_lane], v4[simd_lane], v4[32u + simd_lane],
            1.0f, 1.0f, 0.0f, acc_a, acc_b, sg_max, sg_sum, sg_active);
    }

    for (uint bi = simd_id; bi < bg_keys; bi += simd_groups) {
        float bias_log2 = bg_l0_lw_log2;
        uint nid = bi;
        if (params.bg_use_l0_bitset != 0u) {
            if ((selected_bitset[bi >> 5] & (1u << (bi & 31u))) != 0u) continue;
        } else {
            const float lw = bg_log_w[bi];
            if (!isfinite(lw) || lw < -1.0e19f) continue;
            bias_log2 = lw * M_LOG2E_F;
            nid = bg_node_ids[bi];
        }
        const size_t kv_base = (size_t)nid * kv_stride + kv_head_off;
        device const float4* k4 = (device const float4*)(k_bg + kv_base);
        device const float4* v4 = (device const float4*)(v_bg + kv_base);
        p7_sdpa_gqa_update_row_f32<MAX_GQA>(
            sh, gqa, simd_lane, k4[simd_lane], k4[32u + simd_lane], v4[simd_lane], v4[32u + simd_lane],
            1.0f, 1.0f, bias_log2, acc_a, acc_b, sg_max, sg_sum, sg_active);
    }

    p7_sdpa_gqa_epilogue<MAX_GQA>(
        sh, out, q_row_head_base, gqa, simd_id, simd_lane, simd_groups,
        acc_a, acc_b, sg_max, sg_sum, sg_active);
}

kernel void causal_sdpa_group_frontier_ckv_i8_indirect_gqa_f32(
    device const float* q [[buffer(0)]],
    device const float* k_pref [[buffer(1)]],
    device const float* v_pref [[buffer(2)]],
    device const char* k_ckv_i8 [[buffer(3)]],
    device const char* v_ckv_i8 [[buffer(4)]],
    device const float* k_ckv_scales [[buffer(5)]],
    device const float* v_ckv_scales [[buffer(6)]],
    device const uint* selected_slots [[buffer(7)]],
    device uint* router_meta [[buffer(8)]],
    device const float* k_ring [[buffer(9)]],
    device const float* v_ring [[buffer(10)]],
    device const float* k_bg [[buffer(11)]],
    device const float* v_bg [[buffer(12)]],
    device const float* bg_log_w [[buffer(13)]],
    device const uint* bg_node_ids [[buffer(14)]],
    device const uint* selected_bitset [[buffer(15)]],
    device float* out [[buffer(16)]],
    constant CausalSdpaGroupFrontierCkvI8IndirectParams& params [[buffer(17)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]
) {
    threadgroup P7SdpaGqaShared sh;
    const uint gqa = (params.n_kv_heads > 0u) ? (params.n_heads / params.n_kv_heads) : 0u;
    if (gqa == 6u) {
        causal_sdpa_group_frontier_ckv_i8_indirect_gqa_impl<6u>(
            q, k_pref, v_pref, k_ckv_i8, v_ckv_i8, k_ckv_scales, v_ckv_scales,
            selected_slots, router_meta, k_ring, v_ring, k_bg, v_bg, bg_log_w,
            bg_node_ids, selected_bitset, out, params, sh, tg_id, simd_id, simd_lane, simd_groups, 6u);
    } else if (gqa > 0u && gqa <= 8u) {
        causal_sdpa_group_frontier_ckv_i8_indirect_gqa_impl<8u>(
            q, k_pref, v_pref, k_ckv_i8, v_ckv_i8, k_ckv_scales, v_ckv_scales,
            selected_slots, router_meta, k_ring, v_ring, k_bg, v_bg, bg_log_w,
            bg_node_ids, selected_bitset, out, params, sh, tg_id, simd_id, simd_lane, simd_groups, gqa);
    }
}
