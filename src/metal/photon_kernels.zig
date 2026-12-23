const std = @import("std");
const core = @import("../core/mod.zig");
const photon = @import("../photon/mod.zig");
const Device = @import("device.zig").Device;
const Buffer = @import("buffer.zig").Buffer;
const pipeline_mod = @import("pipeline.zig");
const profiler_mod = @import("profiler.zig");

const MetalError = core.MetalError;
const Library = pipeline_mod.Library;
const Pipeline = pipeline_mod.Pipeline;
const CommandBuffer = pipeline_mod.CommandBuffer;
const ComputeEncoder = pipeline_mod.ComputeEncoder;
const BufferBinding = pipeline_mod.BufferBinding;
const BytesBinding = pipeline_mod.BytesBinding;
const Profiler = profiler_mod.Profiler;
const TimingSample = profiler_mod.TimingSample;

/// Precompiled Metal library bytes for `kernels/photon_ops.metal`, built by `build.zig`.
pub const photon_ops_metallib_bytes: []const u8 = @embedFile("photon_ops_metallib");

/// Non-owning view into a Metal `Buffer` at a byte offset.
pub const BufferSlice = struct {
    buffer: *const Buffer,
    offset: u64 = 0,

    pub fn whole(buf: *const Buffer) BufferSlice {
        return .{ .buffer = buf, .offset = 0 };
    }

    pub fn at(buf: *const Buffer, byte_offset: u64) BufferSlice {
        return .{ .buffer = buf, .offset = byte_offset };
    }

    pub fn binding(self: BufferSlice, index: u32) BufferBinding {
        return .{
            .buffer = self.buffer,
            .offset = self.offset,
            .index = index,
        };
    }
};

// ---------------------------------------------------------------------------
// Extern parameter structs matching kernels/photon_ops.metal ABI exactly
// ---------------------------------------------------------------------------

pub const RmsNormParams = extern struct {
    rows: u32,
    dim: u32,
    eps: f32,
    _pad: u32 = 0,
};

pub const RopeParams = extern struct {
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    rope_theta: f32,
    rotary_dim: u32 = 0,
};

pub const RopeScaledParams = extern struct {
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    rope_theta: f32,
    rope_type: u32,
    factor: f32,
    param_a: f32,
    param_b: f32,
    orig_max_pos: f32,
    attention_factor: f32,
    rotary_dim: u32 = 0,
};

pub const BatchedRopeStrideParams = extern struct {
    batch_size: u32,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    rope_theta: f32,
    rope_stride: f32,
    dir: f32,
};

pub const AxpyParams = extern struct {
    count: u32,
    alpha: f32,
};

pub const ElementwiseParams = extern struct {
    count: u32,
    _pad: u32 = 0,
};

pub const RowBroadcastParams = extern struct {
    rows: u32,
    dim: u32,
};

pub const EmbedParams = extern struct {
    seq_len: u32,
    vocab_size: u32,
    dim: u32,
    _pad: u32 = 0,
};

pub const LinearParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
    has_bias: u32,
};

pub const ConverterParams = extern struct {
    num_chunks: u32,
    d_in: u32,
    prefix_len: u32,
    d_out: u32,
};

pub const ChunkConcatParams = extern struct {
    num_chunks: u32,
    chunk_size: u32,
    d_in: u32,
    src_row_offset: u32,
};

pub const KvCacheAppendParams = extern struct {
    seq_len: u32,
    n_kv_heads: u32,
    head_dim: u32,
    cache_offset: u32,
    max_seq: u32,
    _pad: u32 = 0,
};

pub const KvCacheAppendTailParams = extern struct {
    num_blocks: u32,
    span_len: u32,
    keep_tail: u32,
    n_kv_heads: u32,
    head_dim: u32,
    cache_offset: u32,
    max_seq: u32,
    _pad: u32 = 0,
};

pub const CausalSdpaParams = extern struct {
    q_len: u32,
    kv_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    q_pos_offset: u32,
    scale: f32,
    _pad: u32 = 0,
};

pub const CausalSdpaSplitKParams = extern struct {
    kv_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    q_pos_offset: u32,
    num_splits: u32,
    scale: f32,
    _pad: u32 = 0,
};

pub const KvRingAppendParams = extern struct {
    seq_len: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_tok_pos: u32,
    ring_cap: u32,
    _pad: u32 = 0,
};

pub const RopeChunkedPrefixParams = extern struct {
    num_chunks: u32,
    prefix_len: u32,
    chunk_size: u32,
    n_heads: u32,
    head_dim: u32,
    rope_theta: f32,
    start_chunk_idx: u32 = 0,
    rotary_dim: u32 = 0,
};

pub const CausalSdpaChunkedPrefixParams = extern struct {
    num_chunks: u32,
    prefix_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
};

pub const CausalSdpaSwaParams = extern struct {
    q_len: u32,
    prefix_len: u32,
    chunk_size: u32,
    swa_window: u32,
    start_tok_pos: u32,
    ring_cap: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    halo_len: u32 = 0,
    _pad1: u32 = 0,
};

pub const RopeBlocksIndexedParams = extern struct {
    num_blocks: u32,
    block_len: u32,
    n_heads: u32,
    head_dim: u32,
    rope_theta: f32,
    rotary_dim: u32 = 0,
};

pub const CausalSdpaSwaRecallParams = extern struct {
    q_len: u32,
    prefix_len: u32,
    recall_len: u32,
    chunk_size: u32,
    swa_window: u32,
    start_tok_pos: u32,
    ring_cap: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    _pad: u32 = 0,
};

pub const CausalSdpaSwaRecallPrefillParams = extern struct {
    q_len: u32,
    prefix_len: u32,
    chunk_size: u32,
    meta_stride: u32,
    max_k: u32,
    swa_window: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    tile_tok_off: u32 = 0,
    halo_len: u32 = 0,
};

pub const LightningIndexerParams = extern struct {
    q_len: u32,
    k_len: u32,
    q_pos_offset: u32,
    n_heads: u32,
    head_dim: u32,
    scale: f32,
    out_stride: u32,
    _pad: u32 = 0,
};

pub const ArgmaxParams = extern struct {
    count: u32,
    num_blocks: u32,
};

pub const RopeQkKvParams = extern struct {
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rope_pos_offset: u32,
    kv_pos_offset: u32,
    kv_cap: u32,
    rope_theta: f32,
    rope_stride: f32 = 1.0,
    rotary_dim: u32 = 0,
};

pub const SummarizeKvBlocksParams = extern struct {
    start_tok_pos: u32,
    dst_block_offset: u32,
    num_blocks: u32,
    block_size: u32,
    ring_cap: u32,
    n_kv_heads: u32,
    head_dim: u32,
    _pad: u32 = 0,
};

pub const CausalSdpaSwaRecallBgParams = extern struct {
    q_len: u32,
    prefix_len: u32,
    recall_len: u32,
    bg_count: u32,
    chunk_size: u32,
    swa_window: u32,
    start_tok_pos: u32,
    ring_cap: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
};

pub const ScoreBlocksQueryParams = extern struct {
    elig_blocks: u32,
    block_size: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    mode: u32,
    scale: f32,
    extra: f32,
};

pub const SoftmaxAccumBlocksParams = extern struct {
    elig_blocks: u32,
    n_heads: u32,
    accumulate: u32,
    _pad0: u32 = 0,
    inv_temp: f32,
    layer_weight: f32,
    _pad1: f32 = 0.0,
    _pad2: f32 = 0.0,
};

pub const QuantizeKvBlocksI8Params = extern struct {
    start_tok_pos: u32,
    num_blocks: u32,
    block_size: u32,
    ring_cap: u32,
    n_kv_heads: u32,
    head_dim: u32,
    dst_slot_cap: u32 = 0,
    _pad1: u32 = 0,
};

pub const DequantizeKvBlocksI8Params = extern struct {
    num_blocks: u32,
    block_size: u32,
    n_kv_heads: u32,
    head_dim: u32,
};

pub const CausalSdpaDensePrefixParams = extern struct {
    q_len: u32,
    prefix_len: u32,
    chunk_size: u32,
    start_tok_pos: u32,
    start_chunk_idx: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    _pad0: u32 = 0,
};

pub const CausalSdpaGroupFrontierParams = extern struct {
    q_len: u32,
    prefix_len: u32,
    recall_len: u32,
    bg_count: u32,
    chunk_size: u32,
    start_chunk_idx: u32,
    start_tok_pos: u32,
    hist_boundary: u32,
    ring_cap: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const BuildKvExtremaI8Params = extern struct {
    start_tok_pos: u32,
    dst_block_offset: u32,
    num_blocks: u32,
    block_size: u32,
    subblock_count: u32,
    ring_cap: u32,
    n_kv_heads: u32,
    head_dim: u32,
};

pub const P6Stage1ScoreExtremaParams = extern struct {
    elig_blocks: u32,
    block_size: u32,
    subblock_count: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    _pad0: u32 = 0,
};

pub const P6Stage1ShortlistParams = extern struct {
    elig_blocks: u32,
    n_heads: u32,
    shortlist_cap: u32,
    pin_sink_blocks: u32,
    has_block_mask: u32,
    use_sticky: u32 = 0,
    sticky_gamma: f32 = 0.0,
    use_xlayer: u32 = 0,
    xlayer_pre_decayed: u32 = 0,
    xlayer_alpha: f32 = 0.0,
    shortlist_resident_backfill: u32 = 0,
    max_out_cap: u32 = 0,
};

pub const P6Stage2ScoreCkvI8Params = extern struct {
    elig_blocks: u32,
    max_shortlist_stride: u32,
    block_size: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    evicted_slack_bias: f32,
};

pub const P6SubmodularTopKParams = extern struct {
    elig_blocks: u32,
    max_shortlist_stride: u32,
    n_heads: u32,
    k_min: u32,
    k_max: u32,
    pin_sink_blocks: u32,
    use_head_weights: u32,
    require_resident: u32,
    write_bitset: u32,
    use_sticky: u32 = 0,
    inv_temp: f32,
    submodular_tau: f32,
    adaptive_thresh: f32,
    sticky_gamma: f32 = 0.0,
    sticky_beta: f32 = 0.0,
    emit_hier_bg: u32 = 0,
    bg_tree_l1_base: u32 = 0,
    bg_tree_l2_base: u32 = 0,
    bg_tree_l3_base: u32 = 0,
    bg_l0_log_w: f32 = 0.0,
    bg_out_cap: u32 = 0,
    use_xlayer: u32 = 0,
    decay_xlayer: u32 = 0,
    xlayer_alpha: f32 = 0.0,
    router_meta_words: u32 = 8,
    record_layer_ord: u32 = 0xFFFFFFFF,
    norm_resident_only: u32 = 0,
    sticky_resident_only: u32 = 0,
};

pub const CausalSdpaSwaCkvI8BgIndirectParams = extern struct {
    prefix_len: u32,
    elig_blocks: u32,
    bg_count: u32,
    bg_use_l0_bitset: u32,
    block_size: u32,
    swa_window: u32,
    start_tok_pos: u32,
    ring_cap: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    bg_count_from_meta: u32 = 0,
    scale: f32,
    bg_l0_log_w: f32,
    p8_probe: u32 = 0,
    _pad2: u32 = 0,
};

pub const CausalSdpaGroupFrontierCkvI8IndirectParams = extern struct {
    q_len: u32,
    prefix_len: u32,
    elig_blocks: u32,
    bg_count: u32,
    bg_use_l0_bitset: u32,
    bg_count_from_meta: u32,
    block_size: u32,
    chunk_size: u32,
    start_chunk_idx: u32,
    start_tok_pos: u32,
    hist_boundary: u32,
    ring_cap: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    bg_l0_log_w: f32,
    _pad0: u32 = 0,
    p8_probe: u32 = 0,
    _pad2: u32 = 0,
};

pub const P6ExpandBgFrontierParams = extern struct {
    elig_blocks: u32,
    l1_base: u32,
    l2_base: u32,
    l3_base: u32,
    bg_out_cap: u32,
    expand_budget: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const ARGMAX_MAX_BLOCKS: usize = 64;
pub const ARGMAX_NON_FINITE_SENTINEL: u32 = 0xFFFFFFFF;

comptime {
    std.debug.assert(@sizeOf(RmsNormParams) == 16);
    std.debug.assert(@sizeOf(RopeParams) == 24);
    std.debug.assert(@sizeOf(RopeScaledParams) == 48);
    std.debug.assert(@sizeOf(ElementwiseParams) == 8);
    std.debug.assert(@sizeOf(RowBroadcastParams) == 8);
    std.debug.assert(@sizeOf(EmbedParams) == 16);
    std.debug.assert(@sizeOf(LinearParams) == 16);
    std.debug.assert(@sizeOf(ConverterParams) == 16);
    std.debug.assert(@sizeOf(ChunkConcatParams) == 16);
    std.debug.assert(@sizeOf(KvCacheAppendParams) == 24);
    std.debug.assert(@sizeOf(CausalSdpaParams) == 32);
    std.debug.assert(@sizeOf(CausalSdpaSplitKParams) == 32);
    std.debug.assert(@sizeOf(KvRingAppendParams) == 24);
    std.debug.assert(@sizeOf(RopeChunkedPrefixParams) == 32);
    std.debug.assert(@sizeOf(CausalSdpaChunkedPrefixParams) == 24);
    std.debug.assert(@sizeOf(CausalSdpaSwaParams) == 48);
    std.debug.assert(@sizeOf(RopeBlocksIndexedParams) == 24);
    std.debug.assert(@sizeOf(CausalSdpaSwaRecallParams) == 48);
    std.debug.assert(@sizeOf(CausalSdpaSwaRecallPrefillParams) == 48);
    std.debug.assert(@sizeOf(LightningIndexerParams) == 32);
    std.debug.assert(@sizeOf(ArgmaxParams) == 8);
    std.debug.assert(@sizeOf(RopeQkKvParams) == 40);
    std.debug.assert(@sizeOf(BatchedRopeStrideParams) == 32);
    std.debug.assert(@sizeOf(AxpyParams) == 8);
    std.debug.assert(@sizeOf(SummarizeKvBlocksParams) == 32);
    std.debug.assert(@sizeOf(CausalSdpaSwaRecallBgParams) == 48);
    std.debug.assert(@sizeOf(ScoreBlocksQueryParams) == 32);
    std.debug.assert(@sizeOf(SoftmaxAccumBlocksParams) == 32);
    std.debug.assert(@sizeOf(CausalSdpaDensePrefixParams) == 40);
    std.debug.assert(@sizeOf(CausalSdpaGroupFrontierParams) == 64);
    std.debug.assert(@sizeOf(BuildKvExtremaI8Params) == 32);
    std.debug.assert(@sizeOf(P6Stage1ScoreExtremaParams) == 32);
    std.debug.assert(@sizeOf(P6Stage1ShortlistParams) == 48);
    std.debug.assert(@sizeOf(P6Stage2ScoreCkvI8Params) == 32);
    std.debug.assert(@sizeOf(P6SubmodularTopKParams) == 112);
    std.debug.assert(@sizeOf(CausalSdpaSwaCkvI8BgIndirectParams) == 64);
    std.debug.assert(@sizeOf(CausalSdpaGroupFrontierCkvI8IndirectParams) == 80);
    std.debug.assert(@sizeOf(P6ExpandBgFrontierParams) == 32);
}

// ---------------------------------------------------------------------------
// Batched Transformer layer descriptors
// ---------------------------------------------------------------------------

pub const TransformerLayerConfig = struct {
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    norm_eps: f32,
    rope_theta: f32,
    rope_scaling: photon.RopeScaling = .{},
    use_rope: bool = true,
    rotary_dim: usize = 0, // 0 => full head_dim
};

pub const TransformerLayerBuffers = struct {
    attn_norm: BufferSlice, // [d_model]
    w_q: BufferSlice, // [n_heads * head_dim, d_model]
    w_k: BufferSlice, // [n_kv_heads * head_dim, d_model]
    w_v: BufferSlice, // [n_kv_heads * head_dim, d_model]
    w_o: BufferSlice, // [d_model, n_heads * head_dim]
    q_bias: ?BufferSlice = null, // [n_heads * head_dim]
    k_bias: ?BufferSlice = null, // [n_kv_heads * head_dim]
    v_bias: ?BufferSlice = null, // [n_kv_heads * head_dim]
    q_norm: ?BufferSlice = null, // [head_dim]
    k_norm: ?BufferSlice = null, // [head_dim]
    ffn_norm: BufferSlice, // [d_model]
    w_gate: BufferSlice, // [d_ff, d_model]
    w_up: BufferSlice, // [d_ff, d_model]
    w_down: BufferSlice, // [d_model, d_ff]
};

pub const SPLITK_MIN_KV_LEN: usize = 512;
pub const SPLITK_MAX_SPLITS: usize = 64;
pub const SPLITK_TARGET_CHUNK: usize = 256;

/// Pre-allocated scratch slices for two-pass Split-K FlashDecoding (`q_len == 1`).
pub const SplitKScratchBuffers = struct {
    partial_max: BufferSlice, // [n_heads, max_splits] f32
    partial_sum: BufferSlice, // [n_heads, max_splits] f32
    partial_out: BufferSlice, // [n_heads, max_splits, head_dim] f32
    max_splits: usize = SPLITK_MAX_SPLITS,
};

pub const TransformerScratchBuffers = struct {
    normed: BufferSlice, // [seq_len, d_model]
    q: BufferSlice, // [seq_len, n_heads * head_dim]
    k: BufferSlice, // [seq_len, n_kv_heads * head_dim]
    v: BufferSlice, // [seq_len, n_kv_heads * head_dim]
    attn_ctx: BufferSlice, // [seq_len, n_heads * head_dim]
    sub_out: BufferSlice, // [seq_len, d_model]
    mid: BufferSlice, // [seq_len, d_model]
    ffn_gate: BufferSlice, // [seq_len, d_ff]
    ffn_up: BufferSlice, // [seq_len, d_ff]
    splitk: ?SplitKScratchBuffers = null,
};

pub const KvPrecision = enum {
    f32,
    i8,

    pub fn name(self: KvPrecision) []const u8 {
        return switch (self) {
            .f32 => "f32",
            .i8 => "i8",
        };
    }
};

pub const KvCacheBuffers = struct {
    k_cache: BufferSlice, // [max_seq, n_kv_heads, head_dim] (f32 or i8)
    v_cache: BufferSlice, // [max_seq, n_kv_heads, head_dim] (f32 or i8)
    max_seq: usize,
    k_scales: ?BufferSlice = null, // [max_seq, n_kv_heads] f32 when precision == .i8
    v_scales: ?BufferSlice = null, // [max_seq, n_kv_heads] f32 when precision == .i8
    precision: KvPrecision = .f32,
};

fn checkedU32(val: usize) MetalError!u32 {
    return std.math.cast(u32, val) orelse error.InvalidThreadgroupSize;
}

fn divCeilU64(num: u64, den: u64) u64 {
    return (num + den - 1) / den;
}

/// Cached Metal compute pipeline library for all PHOTON FP32 primitives.
/// Compiles and caches every `MTLComputePipelineState` once at `init`, enabling
/// zero-overhead multi-op encoding into a single `CommandBuffer` / `ComputeEncoder`.
pub const PhotonKernelLib = struct {
    p8_probe: bool = false,
    library: Library,
    rmsnorm_f32: Pipeline,
    rope_f32: Pipeline,
    rope_scaled_f32: Pipeline,
    silu_mul_f32: Pipeline,
    residual_add_f32: Pipeline,
    add_row_broadcast_f32: Pipeline,
    embed_lookup_f32: Pipeline,
    embed_lookup_bf16: Pipeline,
    embed_lookup_batched_bf16: Pipeline,
    zero_f32: Pipeline,
    matvec_f32: Pipeline,
    matvec_small_m_f32: Pipeline,
    matmul_f32: Pipeline,
    causal_sdpa_f32: Pipeline,
    causal_sdpa_prefill_mma_f32: Pipeline,
    chunk_concat_f32: Pipeline,
    converter_proj_f32: Pipeline,
    kv_cache_append_f32: Pipeline,
    kv_cache_append_strided_tail_f32: Pipeline,
    kv_cache_append_strided_tail_indexed_f32: Pipeline,
    kv_cache_append_i8_f32: Pipeline,
    causal_sdpa_kv_i8_f32: Pipeline,
    causal_sdpa_kv_i8_prefill_f32: Pipeline,
    causal_sdpa_kv_i8_prefill_mma_f32: Pipeline,
    kv_ring_append_f32: Pipeline,
    kv_ring_unpack_halo_f32: Pipeline,
    rope_chunked_prefix_f32: Pipeline,
    causal_sdpa_chunked_prefix_f32: Pipeline,
    causal_sdpa_swa_f32: Pipeline,
    rope_blocks_indexed_f32: Pipeline,
    causal_sdpa_swa_recall_f32: Pipeline,
    causal_sdpa_swa_recall_prefill_f32: Pipeline,
    lightning_indexer_scores_f32: Pipeline,
    causal_sdpa_splitk_part_f32: Pipeline,
    causal_sdpa_splitk_kv_i8_part_f32: Pipeline,
    causal_sdpa_splitk_reduce_f32: Pipeline,
    argmax_stage1_f32: Pipeline,
    argmax_stage2_f32: Pipeline,
    residual_add_rmsnorm_f32: Pipeline,
    rmsnorm_f32_to_f16: Pipeline,
    residual_add_rmsnorm_f32_to_f16: Pipeline,
    silu_mul_f32_to_f16: Pipeline,
    rope_qk_swa_ring_append_f32: Pipeline,
    rope_qk_kv_append_f32: Pipeline,
    rope_qk_kv_append_i8_f32: Pipeline,
    batched_rope_stride_f32: Pipeline,
    axpy_f32: Pipeline,
    summarize_kv_blocks_f32: Pipeline,
    causal_sdpa_swa_recall_bg_f32: Pipeline,
    summarize_kv_blocks_minmax_f32: Pipeline,
    score_blocks_query_raw_f32: Pipeline,
    softmax_head_block_scores_f32: Pipeline,
    accum_block_probs_f32: Pipeline,
    causal_sdpa_swa_recall_bg_indexed_f32: Pipeline,
    quantize_kv_blocks_i8_f32: Pipeline,
    dequantize_kv_blocks_i8_to_f32: Pipeline,
    causal_sdpa_dense_prefix_tiled_f32: Pipeline,
    causal_sdpa_group_frontier_f32: Pipeline,
    build_kv_extrema_i8_f32: Pipeline,
    p6_stage1_score_extrema_i8_f32: Pipeline,
    p6_stage1_select_shortlist_f32: Pipeline,
    p6_stage2_score_shortlist_ckv_i8_f32: Pipeline,
    p6_select_submodular_topk_f32: Pipeline,
    causal_sdpa_swa_ckv_i8_bg_indirect_f32: Pipeline,
    causal_sdpa_group_frontier_ckv_i8_indirect_f32: Pipeline,
    p6_expand_bg_frontier_f32: Pipeline,
    causal_sdpa_swa_ckv_i8_bg_indirect_s1_f32: Pipeline,
    causal_sdpa_swa_ckv_i8_bg_indirect_s2_f32: Pipeline,
    causal_sdpa_swa_ckv_i8_bg_indirect_gqa_f32: Pipeline,
    causal_sdpa_group_frontier_ckv_i8_indirect_s1_f32: Pipeline,
    causal_sdpa_group_frontier_ckv_i8_indirect_s2_f32: Pipeline,
    causal_sdpa_group_frontier_ckv_i8_indirect_gqa_f32: Pipeline,

    pub fn init(device: *Device) MetalError!PhotonKernelLib {
        return initFromData(device, photon_ops_metallib_bytes);
    }

    pub fn initFromData(device: *Device, metallib_bytes: []const u8) MetalError!PhotonKernelLib {
        var library = try device.loadLibraryFromData(metallib_bytes);
        errdefer library.deinit();

        var rmsnorm_f32 = try library.createPipeline("rmsnorm_f32");
        errdefer rmsnorm_f32.deinit();

        var rope_f32 = try library.createPipeline("rope_f32");
        errdefer rope_f32.deinit();

        var rope_scaled_f32 = try library.createPipeline("rope_scaled_f32");
        errdefer rope_scaled_f32.deinit();

        var silu_mul_f32 = try library.createPipeline("silu_mul_f32");
        errdefer silu_mul_f32.deinit();

        var residual_add_f32 = try library.createPipeline("residual_add_f32");
        errdefer residual_add_f32.deinit();

        var add_row_broadcast_f32 = try library.createPipeline("add_row_broadcast_f32");
        errdefer add_row_broadcast_f32.deinit();

        var embed_lookup_f32 = try library.createPipeline("embed_lookup_f32");
        errdefer embed_lookup_f32.deinit();

        var embed_lookup_bf16 = try library.createPipeline("embed_lookup_bf16");
        errdefer embed_lookup_bf16.deinit();

        var embed_lookup_batched_bf16 = try library.createPipeline("embed_lookup_batched_bf16");
        errdefer embed_lookup_batched_bf16.deinit();

        var zero_f32 = try library.createPipeline("zero_f32");
        errdefer zero_f32.deinit();

        var matvec_f32 = try library.createPipeline("matvec_f32");
        errdefer matvec_f32.deinit();

        var matvec_small_m_f32 = try library.createPipeline("matvec_small_m_f32");
        errdefer matvec_small_m_f32.deinit();

        var matmul_f32 = try library.createPipeline("matmul_f32");
        errdefer matmul_f32.deinit();

        var causal_sdpa_f32 = try library.createPipeline("causal_sdpa_f32");
        errdefer causal_sdpa_f32.deinit();

        var chunk_concat_f32 = try library.createPipeline("chunk_concat_f32");
        errdefer chunk_concat_f32.deinit();

        var converter_proj_f32 = try library.createPipeline("converter_proj_f32");
        errdefer converter_proj_f32.deinit();

        var kv_cache_append_f32 = try library.createPipeline("kv_cache_append_f32");
        errdefer kv_cache_append_f32.deinit();
        var kv_cache_append_strided_tail_f32 = try library.createPipeline("kv_cache_append_strided_tail_f32");
        errdefer kv_cache_append_strided_tail_f32.deinit();
        var kv_cache_append_strided_tail_indexed_f32 = try library.createPipeline("kv_cache_append_strided_tail_indexed_f32");
        errdefer kv_cache_append_strided_tail_indexed_f32.deinit();

        var kv_cache_append_i8_f32 = try library.createPipeline("kv_cache_append_i8_f32");
        errdefer kv_cache_append_i8_f32.deinit();

        var causal_sdpa_kv_i8_f32 = try library.createPipeline("causal_sdpa_kv_i8_f32");
        errdefer causal_sdpa_kv_i8_f32.deinit();
        var causal_sdpa_kv_i8_prefill_f32 = try library.createPipeline("causal_sdpa_kv_i8_prefill_f32");
        errdefer causal_sdpa_kv_i8_prefill_f32.deinit();
        var causal_sdpa_kv_i8_prefill_mma_f32 = try library.createPipeline("causal_sdpa_kv_i8_prefill_mma_f32");
        errdefer causal_sdpa_kv_i8_prefill_mma_f32.deinit();
        var causal_sdpa_prefill_mma_f32 = try library.createPipeline("causal_sdpa_prefill_mma_f32");
        errdefer causal_sdpa_prefill_mma_f32.deinit();

        var kv_ring_append_f32 = try library.createPipeline("kv_ring_append_f32");
        errdefer kv_ring_append_f32.deinit();

        var kv_ring_unpack_halo_f32 = try library.createPipeline("kv_ring_unpack_halo_f32");
        errdefer kv_ring_unpack_halo_f32.deinit();

        var rope_chunked_prefix_f32 = try library.createPipeline("rope_chunked_prefix_f32");
        errdefer rope_chunked_prefix_f32.deinit();

        var causal_sdpa_chunked_prefix_f32 = try library.createPipeline("causal_sdpa_chunked_prefix_f32");
        errdefer causal_sdpa_chunked_prefix_f32.deinit();

        var causal_sdpa_swa_f32 = try library.createPipeline("causal_sdpa_swa_f32");
        errdefer causal_sdpa_swa_f32.deinit();

        var rope_blocks_indexed_f32 = try library.createPipeline("rope_blocks_indexed_f32");
        errdefer rope_blocks_indexed_f32.deinit();

        var causal_sdpa_swa_recall_f32 = try library.createPipeline("causal_sdpa_swa_recall_f32");
        errdefer causal_sdpa_swa_recall_f32.deinit();

        var causal_sdpa_swa_recall_prefill_f32 = try library.createPipeline("causal_sdpa_swa_recall_prefill_f32");
        errdefer causal_sdpa_swa_recall_prefill_f32.deinit();

        var lightning_indexer_scores_f32 = try library.createPipeline("lightning_indexer_scores_f32");
        errdefer lightning_indexer_scores_f32.deinit();

        var causal_sdpa_splitk_part_f32 = try library.createPipeline("causal_sdpa_splitk_part_f32");
        errdefer causal_sdpa_splitk_part_f32.deinit();

        var causal_sdpa_splitk_kv_i8_part_f32 = try library.createPipeline("causal_sdpa_splitk_kv_i8_part_f32");
        errdefer causal_sdpa_splitk_kv_i8_part_f32.deinit();

        var causal_sdpa_splitk_reduce_f32 = try library.createPipeline("causal_sdpa_splitk_reduce_f32");
        errdefer causal_sdpa_splitk_reduce_f32.deinit();

        var argmax_stage1_f32 = try library.createPipeline("argmax_stage1_f32");
        errdefer argmax_stage1_f32.deinit();

        var argmax_stage2_f32 = try library.createPipeline("argmax_stage2_f32");
        errdefer argmax_stage2_f32.deinit();

        var residual_add_rmsnorm_f32 = try library.createPipeline("residual_add_rmsnorm_f32");
        errdefer residual_add_rmsnorm_f32.deinit();

        var rmsnorm_f32_to_f16 = try library.createPipeline("rmsnorm_f32_to_f16");
        errdefer rmsnorm_f32_to_f16.deinit();

        var residual_add_rmsnorm_f32_to_f16 = try library.createPipeline("residual_add_rmsnorm_f32_to_f16");
        errdefer residual_add_rmsnorm_f32_to_f16.deinit();

        var silu_mul_f32_to_f16 = try library.createPipeline("silu_mul_f32_to_f16");
        errdefer silu_mul_f32_to_f16.deinit();

        var rope_qk_swa_ring_append_f32 = try library.createPipeline("rope_qk_swa_ring_append_f32");
        errdefer rope_qk_swa_ring_append_f32.deinit();

        var rope_qk_kv_append_f32 = try library.createPipeline("rope_qk_kv_append_f32");
        errdefer rope_qk_kv_append_f32.deinit();

        var rope_qk_kv_append_i8_f32 = try library.createPipeline("rope_qk_kv_append_i8_f32");
        errdefer rope_qk_kv_append_i8_f32.deinit();

        var batched_rope_stride_f32 = try library.createPipeline("batched_rope_stride_f32");
        errdefer batched_rope_stride_f32.deinit();

        var axpy_f32 = try library.createPipeline("axpy_f32");
        errdefer axpy_f32.deinit();

        var summarize_kv_blocks_f32 = try library.createPipeline("summarize_kv_blocks_f32");
        errdefer summarize_kv_blocks_f32.deinit();

        var causal_sdpa_swa_recall_bg_f32 = try library.createPipeline("causal_sdpa_swa_recall_bg_f32");
        errdefer causal_sdpa_swa_recall_bg_f32.deinit();

        var summarize_kv_blocks_minmax_f32 = try library.createPipeline("summarize_kv_blocks_minmax_f32");
        errdefer summarize_kv_blocks_minmax_f32.deinit();

        var score_blocks_query_raw_f32 = try library.createPipeline("score_blocks_query_raw_f32");
        errdefer score_blocks_query_raw_f32.deinit();

        var softmax_head_block_scores_f32 = try library.createPipeline("softmax_head_block_scores_f32");
        errdefer softmax_head_block_scores_f32.deinit();

        var accum_block_probs_f32 = try library.createPipeline("accum_block_probs_f32");
        errdefer accum_block_probs_f32.deinit();

        var causal_sdpa_swa_recall_bg_indexed_f32 = try library.createPipeline("causal_sdpa_swa_recall_bg_indexed_f32");
        errdefer causal_sdpa_swa_recall_bg_indexed_f32.deinit();

        var quantize_kv_blocks_i8_f32 = try library.createPipeline("quantize_kv_blocks_i8_f32");
        errdefer quantize_kv_blocks_i8_f32.deinit();

        var dequantize_kv_blocks_i8_to_f32 = try library.createPipeline("dequantize_kv_blocks_i8_to_f32");
        errdefer dequantize_kv_blocks_i8_to_f32.deinit();

        var causal_sdpa_dense_prefix_tiled_f32 = try library.createPipeline("causal_sdpa_dense_prefix_tiled_f32");
        errdefer causal_sdpa_dense_prefix_tiled_f32.deinit();

        var causal_sdpa_group_frontier_f32 = try library.createPipeline("causal_sdpa_group_frontier_f32");
        errdefer causal_sdpa_group_frontier_f32.deinit();

        var build_kv_extrema_i8_f32 = try library.createPipeline("build_kv_extrema_i8_f32");
        errdefer build_kv_extrema_i8_f32.deinit();

        var p6_stage1_score_extrema_i8_f32 = try library.createPipeline("p6_stage1_score_extrema_i8_f32");
        errdefer p6_stage1_score_extrema_i8_f32.deinit();

        var p6_stage1_select_shortlist_f32 = try library.createPipeline("p6_stage1_select_shortlist_f32");
        errdefer p6_stage1_select_shortlist_f32.deinit();

        var p6_stage2_score_shortlist_ckv_i8_f32 = try library.createPipeline("p6_stage2_score_shortlist_ckv_i8_f32");
        errdefer p6_stage2_score_shortlist_ckv_i8_f32.deinit();

        var p6_select_submodular_topk_f32 = try library.createPipeline("p6_select_submodular_topk_f32");
        errdefer p6_select_submodular_topk_f32.deinit();

        var causal_sdpa_swa_ckv_i8_bg_indirect_f32 = try library.createPipeline("causal_sdpa_swa_ckv_i8_bg_indirect_f32");
        errdefer causal_sdpa_swa_ckv_i8_bg_indirect_f32.deinit();

        var causal_sdpa_group_frontier_ckv_i8_indirect_f32 = try library.createPipeline("causal_sdpa_group_frontier_ckv_i8_indirect_f32");
        errdefer causal_sdpa_group_frontier_ckv_i8_indirect_f32.deinit();

        var p6_expand_bg_frontier_f32 = try library.createPipeline("p6_expand_bg_frontier_f32");
        errdefer p6_expand_bg_frontier_f32.deinit();

        var causal_sdpa_swa_ckv_i8_bg_indirect_s1_f32 = try library.createPipeline("causal_sdpa_swa_ckv_i8_bg_indirect_s1_f32");
        errdefer causal_sdpa_swa_ckv_i8_bg_indirect_s1_f32.deinit();

        var causal_sdpa_swa_ckv_i8_bg_indirect_s2_f32 = try library.createPipeline("causal_sdpa_swa_ckv_i8_bg_indirect_s2_f32");
        errdefer causal_sdpa_swa_ckv_i8_bg_indirect_s2_f32.deinit();

        var causal_sdpa_swa_ckv_i8_bg_indirect_gqa_f32 = try library.createPipeline("causal_sdpa_swa_ckv_i8_bg_indirect_gqa_f32");
        errdefer causal_sdpa_swa_ckv_i8_bg_indirect_gqa_f32.deinit();

        var causal_sdpa_group_frontier_ckv_i8_indirect_s1_f32 = try library.createPipeline("causal_sdpa_group_frontier_ckv_i8_indirect_s1_f32");
        errdefer causal_sdpa_group_frontier_ckv_i8_indirect_s1_f32.deinit();

        var causal_sdpa_group_frontier_ckv_i8_indirect_s2_f32 = try library.createPipeline("causal_sdpa_group_frontier_ckv_i8_indirect_s2_f32");
        errdefer causal_sdpa_group_frontier_ckv_i8_indirect_s2_f32.deinit();

        var causal_sdpa_group_frontier_ckv_i8_indirect_gqa_f32 = try library.createPipeline("causal_sdpa_group_frontier_ckv_i8_indirect_gqa_f32");
        errdefer causal_sdpa_group_frontier_ckv_i8_indirect_gqa_f32.deinit();

        return .{
            .library = library,
            .rmsnorm_f32 = rmsnorm_f32,
            .rope_f32 = rope_f32,
            .rope_scaled_f32 = rope_scaled_f32,
            .silu_mul_f32 = silu_mul_f32,
            .residual_add_f32 = residual_add_f32,
            .add_row_broadcast_f32 = add_row_broadcast_f32,
            .embed_lookup_f32 = embed_lookup_f32,
            .embed_lookup_bf16 = embed_lookup_bf16,
            .embed_lookup_batched_bf16 = embed_lookup_batched_bf16,
            .zero_f32 = zero_f32,
            .matvec_f32 = matvec_f32,
            .matvec_small_m_f32 = matvec_small_m_f32,
            .matmul_f32 = matmul_f32,
            .causal_sdpa_f32 = causal_sdpa_f32,
            .causal_sdpa_prefill_mma_f32 = causal_sdpa_prefill_mma_f32,
            .chunk_concat_f32 = chunk_concat_f32,
            .converter_proj_f32 = converter_proj_f32,
            .kv_cache_append_f32 = kv_cache_append_f32,
            .kv_cache_append_strided_tail_f32 = kv_cache_append_strided_tail_f32,
            .kv_cache_append_strided_tail_indexed_f32 = kv_cache_append_strided_tail_indexed_f32,
            .kv_cache_append_i8_f32 = kv_cache_append_i8_f32,
            .causal_sdpa_kv_i8_f32 = causal_sdpa_kv_i8_f32,
            .causal_sdpa_kv_i8_prefill_f32 = causal_sdpa_kv_i8_prefill_f32,
            .causal_sdpa_kv_i8_prefill_mma_f32 = causal_sdpa_kv_i8_prefill_mma_f32,
            .kv_ring_append_f32 = kv_ring_append_f32,
            .kv_ring_unpack_halo_f32 = kv_ring_unpack_halo_f32,
            .rope_chunked_prefix_f32 = rope_chunked_prefix_f32,
            .causal_sdpa_chunked_prefix_f32 = causal_sdpa_chunked_prefix_f32,
            .causal_sdpa_swa_f32 = causal_sdpa_swa_f32,
            .rope_blocks_indexed_f32 = rope_blocks_indexed_f32,
            .causal_sdpa_swa_recall_f32 = causal_sdpa_swa_recall_f32,
            .causal_sdpa_swa_recall_prefill_f32 = causal_sdpa_swa_recall_prefill_f32,
            .lightning_indexer_scores_f32 = lightning_indexer_scores_f32,
            .causal_sdpa_splitk_part_f32 = causal_sdpa_splitk_part_f32,
            .causal_sdpa_splitk_kv_i8_part_f32 = causal_sdpa_splitk_kv_i8_part_f32,
            .causal_sdpa_splitk_reduce_f32 = causal_sdpa_splitk_reduce_f32,
            .argmax_stage1_f32 = argmax_stage1_f32,
            .argmax_stage2_f32 = argmax_stage2_f32,
            .residual_add_rmsnorm_f32 = residual_add_rmsnorm_f32,
            .rmsnorm_f32_to_f16 = rmsnorm_f32_to_f16,
            .residual_add_rmsnorm_f32_to_f16 = residual_add_rmsnorm_f32_to_f16,
            .silu_mul_f32_to_f16 = silu_mul_f32_to_f16,
            .rope_qk_swa_ring_append_f32 = rope_qk_swa_ring_append_f32,
            .rope_qk_kv_append_f32 = rope_qk_kv_append_f32,
            .rope_qk_kv_append_i8_f32 = rope_qk_kv_append_i8_f32,
            .batched_rope_stride_f32 = batched_rope_stride_f32,
            .axpy_f32 = axpy_f32,
            .summarize_kv_blocks_f32 = summarize_kv_blocks_f32,
            .causal_sdpa_swa_recall_bg_f32 = causal_sdpa_swa_recall_bg_f32,
            .summarize_kv_blocks_minmax_f32 = summarize_kv_blocks_minmax_f32,
            .score_blocks_query_raw_f32 = score_blocks_query_raw_f32,
            .softmax_head_block_scores_f32 = softmax_head_block_scores_f32,
            .accum_block_probs_f32 = accum_block_probs_f32,
            .causal_sdpa_swa_recall_bg_indexed_f32 = causal_sdpa_swa_recall_bg_indexed_f32,
            .quantize_kv_blocks_i8_f32 = quantize_kv_blocks_i8_f32,
            .dequantize_kv_blocks_i8_to_f32 = dequantize_kv_blocks_i8_to_f32,
            .causal_sdpa_dense_prefix_tiled_f32 = causal_sdpa_dense_prefix_tiled_f32,
            .causal_sdpa_group_frontier_f32 = causal_sdpa_group_frontier_f32,
            .build_kv_extrema_i8_f32 = build_kv_extrema_i8_f32,
            .p6_stage1_score_extrema_i8_f32 = p6_stage1_score_extrema_i8_f32,
            .p6_stage1_select_shortlist_f32 = p6_stage1_select_shortlist_f32,
            .p6_stage2_score_shortlist_ckv_i8_f32 = p6_stage2_score_shortlist_ckv_i8_f32,
            .p6_select_submodular_topk_f32 = p6_select_submodular_topk_f32,
            .causal_sdpa_swa_ckv_i8_bg_indirect_f32 = causal_sdpa_swa_ckv_i8_bg_indirect_f32,
            .causal_sdpa_group_frontier_ckv_i8_indirect_f32 = causal_sdpa_group_frontier_ckv_i8_indirect_f32,
            .p6_expand_bg_frontier_f32 = p6_expand_bg_frontier_f32,
            .causal_sdpa_swa_ckv_i8_bg_indirect_s1_f32 = causal_sdpa_swa_ckv_i8_bg_indirect_s1_f32,
            .causal_sdpa_swa_ckv_i8_bg_indirect_s2_f32 = causal_sdpa_swa_ckv_i8_bg_indirect_s2_f32,
            .causal_sdpa_swa_ckv_i8_bg_indirect_gqa_f32 = causal_sdpa_swa_ckv_i8_bg_indirect_gqa_f32,
            .causal_sdpa_group_frontier_ckv_i8_indirect_s1_f32 = causal_sdpa_group_frontier_ckv_i8_indirect_s1_f32,
            .causal_sdpa_group_frontier_ckv_i8_indirect_s2_f32 = causal_sdpa_group_frontier_ckv_i8_indirect_s2_f32,
            .causal_sdpa_group_frontier_ckv_i8_indirect_gqa_f32 = causal_sdpa_group_frontier_ckv_i8_indirect_gqa_f32,
        };
    }

    pub fn deinit(self: *PhotonKernelLib) void {
        self.causal_sdpa_group_frontier_ckv_i8_indirect_gqa_f32.deinit();
        self.causal_sdpa_group_frontier_ckv_i8_indirect_s2_f32.deinit();
        self.causal_sdpa_group_frontier_ckv_i8_indirect_s1_f32.deinit();
        self.causal_sdpa_swa_ckv_i8_bg_indirect_gqa_f32.deinit();
        self.causal_sdpa_swa_ckv_i8_bg_indirect_s2_f32.deinit();
        self.causal_sdpa_swa_ckv_i8_bg_indirect_s1_f32.deinit();
        self.p6_expand_bg_frontier_f32.deinit();
        self.causal_sdpa_group_frontier_ckv_i8_indirect_f32.deinit();
        self.causal_sdpa_swa_ckv_i8_bg_indirect_f32.deinit();
        self.p6_select_submodular_topk_f32.deinit();
        self.p6_stage2_score_shortlist_ckv_i8_f32.deinit();
        self.p6_stage1_select_shortlist_f32.deinit();
        self.p6_stage1_score_extrema_i8_f32.deinit();
        self.build_kv_extrema_i8_f32.deinit();
        self.causal_sdpa_group_frontier_f32.deinit();
        self.causal_sdpa_dense_prefix_tiled_f32.deinit();
        self.dequantize_kv_blocks_i8_to_f32.deinit();
        self.quantize_kv_blocks_i8_f32.deinit();
        self.causal_sdpa_swa_recall_bg_indexed_f32.deinit();
        self.accum_block_probs_f32.deinit();
        self.softmax_head_block_scores_f32.deinit();
        self.score_blocks_query_raw_f32.deinit();
        self.summarize_kv_blocks_minmax_f32.deinit();
        self.causal_sdpa_swa_recall_bg_f32.deinit();
        self.summarize_kv_blocks_f32.deinit();
        self.axpy_f32.deinit();
        self.batched_rope_stride_f32.deinit();
        self.rope_qk_kv_append_i8_f32.deinit();
        self.rope_qk_kv_append_f32.deinit();
        self.rope_qk_swa_ring_append_f32.deinit();
        self.silu_mul_f32_to_f16.deinit();
        self.residual_add_rmsnorm_f32_to_f16.deinit();
        self.rmsnorm_f32_to_f16.deinit();
        self.residual_add_rmsnorm_f32.deinit();
        self.argmax_stage2_f32.deinit();
        self.argmax_stage1_f32.deinit();
        self.causal_sdpa_splitk_reduce_f32.deinit();
        self.causal_sdpa_splitk_kv_i8_part_f32.deinit();
        self.causal_sdpa_splitk_part_f32.deinit();
        self.lightning_indexer_scores_f32.deinit();
        self.causal_sdpa_swa_recall_prefill_f32.deinit();
        self.causal_sdpa_swa_recall_f32.deinit();
        self.rope_blocks_indexed_f32.deinit();
        self.causal_sdpa_swa_f32.deinit();
        self.causal_sdpa_chunked_prefix_f32.deinit();
        self.rope_chunked_prefix_f32.deinit();
        self.kv_ring_unpack_halo_f32.deinit();
        self.kv_ring_append_f32.deinit();
        self.causal_sdpa_kv_i8_f32.deinit();
        self.causal_sdpa_kv_i8_prefill_f32.deinit();
        self.causal_sdpa_kv_i8_prefill_mma_f32.deinit();
        self.kv_cache_append_i8_f32.deinit();
        self.kv_cache_append_strided_tail_indexed_f32.deinit();
        self.kv_cache_append_strided_tail_f32.deinit();
        self.kv_cache_append_f32.deinit();
        self.converter_proj_f32.deinit();
        self.chunk_concat_f32.deinit();
        self.causal_sdpa_prefill_mma_f32.deinit();
        self.causal_sdpa_f32.deinit();
        self.matmul_f32.deinit();
        self.matvec_small_m_f32.deinit();
        self.matvec_f32.deinit();
        self.zero_f32.deinit();
        self.embed_lookup_batched_bf16.deinit();
        self.embed_lookup_bf16.deinit();
        self.embed_lookup_f32.deinit();
        self.add_row_broadcast_f32.deinit();
        self.residual_add_f32.deinit();
        self.silu_mul_f32.deinit();
        self.rope_scaled_f32.deinit();
        self.rope_f32.deinit();
        self.rmsnorm_f32.deinit();
        self.library.deinit();
    }

    /// Commits a batched `CommandBuffer`, waits for completion, and records timing in `profiler`.
    pub fn submitAndProfile(
        cmd: *CommandBuffer,
        profiler: ?*Profiler,
        label: []const u8,
    ) MetalError!TimingSample {
        return cmd.commitAndWait(profiler, label);
    }

    /// Encodes row-wise FP32 RMSNorm over `[rows, dim]`.
    pub fn encodeRmsNorm(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        weight: BufferSlice,
        out: BufferSlice,
        rows: usize,
        dim: usize,
        eps: f32,
    ) MetalError!void {
        if (rows == 0) return;
        if (dim == 0) return error.InvalidThreadgroupSize;

        const params = RmsNormParams{
            .rows = try checkedU32(rows),
            .dim = try checkedU32(dim),
            .eps = eps,
        };

        const simd_w: u64 = @max(@as(u64, 1), self.rmsnorm_f32.thread_execution_width);
        const max_tg: u64 = @min(@as(u64, 256), self.rmsnorm_f32.max_total_threads_per_threadgroup);
        const aligned_dim = divCeilU64(@intCast(dim), simd_w) * simd_w;
        const tg_x: u64 = @min(max_tg, @max(simd_w, aligned_dim));

        try enc.dispatchThreadgroups(
            &self.rmsnorm_f32,
            .{ @intCast(rows), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), weight.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(RmsNormParams, &params, 3)},
        );
    }

    /// Encodes in-place canonical half-split LLaMA RoPE on `[seq_len, n_heads, head_dim]`.
    pub fn encodeRopeInPlace(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
    ) MetalError!void {
        return self.encodePartialRopeInPlace(enc, data, seq_len, n_heads, head_dim, head_dim, pos_offset, rope_theta);
    }

    /// Encodes in-place partial half-split RoPE on `[0..rotary_dim)` inside `[seq_len, n_heads, head_dim]`.
    /// When `rotary_dim == 0` or `rotary_dim >= head_dim`, rotates the full `head_dim`.
    pub fn encodePartialRopeInPlace(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const eff_rot: usize = if (rotary_dim == 0 or rotary_dim >= head_dim) head_dim else rotary_dim;
        if (n_heads == 0 or head_dim == 0 or eff_rot == 0 or (eff_rot % 2) != 0) {
            return error.InvalidThreadgroupSize;
        }

        const params = RopeParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .pos_offset = try checkedU32(pos_offset),
            .rope_theta = rope_theta,
            .rotary_dim = try checkedU32(eff_rot),
        };

        const half_rot: u64 = @intCast(eff_rot / 2);
        const tg_x: u64 = @min(half_rot, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));

        try enc.dispatchThreads(
            &self.rope_f32,
            .{ half_rot, @intCast(n_heads), @intCast(seq_len) },
            .{ tg_x, tg_y, 1 },
            &.{data.binding(0)},
            &.{BytesBinding.fromValue(RopeParams, &params, 1)},
        );
    }

    /// Encodes in-place half-split RoPE with optional `RopeScaling` (`none`, `linear`, `llama3`, `yarn`).
    pub fn encodeRopeScaledInPlace(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
        scaling: photon.RopeScaling,
    ) MetalError!void {
        return self.encodePartialRopeScaledInPlace(enc, data, seq_len, n_heads, head_dim, head_dim, pos_offset, rope_theta, scaling);
    }

    /// Encodes in-place partial half-split RoPE (`[0..rotary_dim)`) with optional `RopeScaling`.
    pub fn encodePartialRopeScaledInPlace(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
        scaling: photon.RopeScaling,
    ) MetalError!void {
        if (!scaling.isScaled()) {
            return self.encodePartialRopeInPlace(enc, data, seq_len, n_heads, head_dim, rotary_dim, pos_offset, rope_theta);
        }
        if (seq_len == 0) return;
        const eff_rot: usize = if (rotary_dim == 0 or rotary_dim >= head_dim) head_dim else rotary_dim;
        if (n_heads == 0 or head_dim == 0 or eff_rot == 0 or (eff_rot % 2) != 0) {
            return error.InvalidThreadgroupSize;
        }

        const param_ab = switch (scaling.kind) {
            .yarn => blk: {
                const b = scaling.yarnCorrectionBounds(eff_rot, rope_theta);
                break :blk .{ b.low, b.high };
            },
            else => .{ scaling.low_freq_factor, scaling.high_freq_factor },
        };
        const params = RopeScaledParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .pos_offset = try checkedU32(pos_offset),
            .rope_theta = rope_theta,
            .rope_type = @backingInt(scaling.kind),
            .factor = scaling.factor,
            .param_a = param_ab[0],
            .param_b = param_ab[1],
            .orig_max_pos = @floatFromInt(scaling.original_max_position_embeddings),
            .attention_factor = if (scaling.kind == .yarn) scaling.attention_factor else 1.0,
            .rotary_dim = try checkedU32(eff_rot),
        };

        const half_rot: u64 = @intCast(eff_rot / 2);
        const tg_x: u64 = @min(half_rot, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));

        try enc.dispatchThreads(
            &self.rope_scaled_f32,
            .{ half_rot, @intCast(n_heads), @intCast(seq_len) },
            .{ tg_x, tg_y, 1 },
            &.{data.binding(0)},
            &.{BytesBinding.fromValue(RopeScaledParams, &params, 1)},
        );
    }

    /// Encodes elementwise SwiGLU gating: `out[i] = silu(gate[i]) * up[i]`.
    pub fn encodeSiluMul(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        gate: BufferSlice,
        up: BufferSlice,
        out: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = ElementwiseParams{ .count = try checkedU32(count) };
        const tg_x: u64 = @min(@as(u64, @intCast(count)), @min(@as(u64, 256), self.silu_mul_f32.max_total_threads_per_threadgroup));
        try enc.dispatchThreads(
            &self.silu_mul_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ gate.binding(0), up.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(ElementwiseParams, &params, 3)},
        );
    }

    /// Encodes elementwise residual addition: `out[i] = a[i] + b[i]`.
    pub fn encodeResidualAdd(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        a: BufferSlice,
        b: BufferSlice,
        out: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = ElementwiseParams{ .count = try checkedU32(count) };
        const tg_x: u64 = @min(@as(u64, @intCast(count)), @min(@as(u64, 256), self.residual_add_f32.max_total_threads_per_threadgroup));
        try enc.dispatchThreads(
            &self.residual_add_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ a.binding(0), b.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(ElementwiseParams, &params, 3)},
        );
    }

    /// Encodes row-broadcast addition: `out[r, d] = x[r, d] + row_vec[d]`.
    pub fn encodeAddRowBroadcast(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        row_vec: BufferSlice,
        out: BufferSlice,
        rows: usize,
        dim: usize,
    ) MetalError!void {
        if (rows == 0 or dim == 0) return;
        const params = RowBroadcastParams{
            .rows = try checkedU32(rows),
            .dim = try checkedU32(dim),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(dim)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.add_row_broadcast_f32,
            .{ @intCast(dim), @intCast(rows), 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), row_vec.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(RowBroadcastParams, &params, 3)},
        );
    }

    /// Encodes GPU token embedding lookup `[seq_len] -> [seq_len, dim]` from FP32 table.
    pub fn encodeEmbedLookup(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        tokens: BufferSlice,
        table: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        vocab_size: usize,
        dim: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        if (vocab_size == 0 or dim == 0) return error.InvalidThreadgroupSize;

        const params = EmbedParams{
            .seq_len = try checkedU32(seq_len),
            .vocab_size = try checkedU32(vocab_size),
            .dim = try checkedU32(dim),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(dim)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.embed_lookup_f32,
            .{ @intCast(dim), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ tokens.binding(0), table.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(EmbedParams, &params, 3)},
        );
    }

    /// Encodes 0-ULP lossless BF16 (`u16` upper bits) embedding lookup `[seq_len] -> [seq_len, dim]` FP32.
    pub fn encodeEmbedLookupBf16(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        tokens: BufferSlice,
        table: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        vocab_size: usize,
        dim: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        if (vocab_size == 0 or dim == 0) return error.InvalidThreadgroupSize;

        const params = EmbedParams{
            .seq_len = try checkedU32(seq_len),
            .vocab_size = try checkedU32(vocab_size),
            .dim = try checkedU32(dim),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(dim)), @as(u64, 256));
        const pipe = if (seq_len > 1) &self.embed_lookup_batched_bf16 else &self.embed_lookup_bf16;
        try enc.dispatchThreads(
            pipe,
            .{ @intCast(dim), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ tokens.binding(0), table.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(EmbedParams, &params, 3)},
        );
    }

    /// Encodes batched 0-ULP lossless BF16 embedding lookup explicitly via `embed_lookup_batched_bf16`.
    pub fn encodeEmbedLookupBatchedBf16(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        tokens: BufferSlice,
        table: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        vocab_size: usize,
        dim: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        if (vocab_size == 0 or dim == 0) return error.InvalidThreadgroupSize;

        const params = EmbedParams{
            .seq_len = try checkedU32(seq_len),
            .vocab_size = try checkedU32(vocab_size),
            .dim = try checkedU32(dim),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(dim)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.embed_lookup_batched_bf16,
            .{ @intCast(dim), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ tokens.binding(0), table.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(EmbedParams, &params, 3)},
        );
    }

    /// Dispatches FP32 or 0-ULP BF16 embedding lookup according to `is_bf16`.
    pub fn encodeEmbedLookupTyped(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        tokens: BufferSlice,
        table: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        vocab_size: usize,
        dim: usize,
        is_bf16: bool,
    ) MetalError!void {
        if (is_bf16) {
            return self.encodeEmbedLookupBf16(enc, tokens, table, out, seq_len, vocab_size, dim);
        }
        return self.encodeEmbedLookup(enc, tokens, table, out, seq_len, vocab_size, dim);
    }

    /// Zero-fills `count` FP32 elements in `dst` directly on GPU (`zero_f32`).
    pub fn encodeZeroF32(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        dst: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = ElementwiseParams{ .count = try checkedU32(count) };
        const tg_x: u64 = @min(@as(u64, @intCast(count)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.zero_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{dst.binding(0)},
            &.{BytesBinding.fromValue(ElementwiseParams, &params, 1)},
        );
    }

    /// Encodes SIMD-group matvec: `Y[m, n] = X[m, k] @ W[n, k]^T + optional bias[n]`.
    pub fn encodeMatvec(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0) return error.InvalidThreadgroupSize;

        const params = LinearParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .has_bias = if (bias != null) 1 else 0,
        };
        if (self.matmul_f32.thread_execution_width != 32) return error.InvalidThreadgroupSize;

        const simd_w: u64 = self.matvec_f32.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const simd_groups: u64 = 4;
        const tg_x: u64 = simd_w * simd_groups;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), simd_groups);
        // When no bias is supplied, bind `x` as an unread placeholder at slot 2 (`has_bias == 0`).
        const bias_slice = bias orelse x;

        try enc.dispatchThreadgroups(
            &self.matvec_f32,
            .{ tg_grid_x, @intCast(m), 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), w.binding(1), bias_slice.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(LinearParams, &params, 4)},
        );
    }

    /// Encodes tiled `simdgroup_float8x8` GEMM: `Y[m, n] = X[m, k] @ W[n, k]^T + optional bias[n]`.
    pub fn encodeMatmul(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0) return error.InvalidThreadgroupSize;

        const params = LinearParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .has_bias = if (bias != null) 1 else 0,
        };
        if (self.matmul_f32.thread_execution_width != 32) return error.InvalidThreadgroupSize;

        const tg_grid_x: u64 = divCeilU64(@intCast(n), 32);
        const tg_grid_y: u64 = divCeilU64(@intCast(m), 32);
        const bias_slice = bias orelse x;

        try enc.dispatchThreadgroups(
            &self.matmul_f32,
            .{ tg_grid_x, tg_grid_y, 1 },
            .{ 128, 1, 1 },
            &.{ x.binding(0), w.binding(1), bias_slice.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(LinearParams, &params, 4)},
        );
    }

    /// Encodes bandwidth-optimal small-M (`2 <= m <= 4`) FP32 matvec (ADR-0005).
    /// Reads each `W` row once across all `m` rows in exact `matvec_f32` K-order.
    pub fn encodeMatvecSmallM(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or m > 4) return error.InvalidThreadgroupSize;

        const params = LinearParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .has_bias = if (bias != null) 1 else 0,
        };
        const simd_w: u64 = self.matvec_small_m_f32.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const simd_groups: u64 = 4;
        const tg_grid_x: u64 = divCeilU64(@intCast(n), simd_groups);
        const bias_slice = bias orelse x;

        try enc.dispatchThreadgroups(
            &self.matvec_small_m_f32,
            .{ tg_grid_x, 1, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x.binding(0), w.binding(1), bias_slice.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(LinearParams, &params, 4)},
        );
    }

    /// Encodes linear projection `Y[m, n] = X[m, k] @ W[n, k]^T + optional bias[n]`,
    /// routing `m == 1` -> `matvec_f32`, `2 <= m <= 4` -> `matvec_small_m_f32`, `m > 4` -> `matmul_f32`.
    pub fn encodeLinear(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: BufferSlice,
        bias: ?BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 1) {
            return self.encodeMatvec(enc, x, w, bias, out, m, n, k);
        }
        if (m <= 4) {
            return self.encodeMatvecSmallM(enc, x, w, bias, out, m, n, k);
        }
        return self.encodeMatmul(enc, x, w, bias, out, m, n, k);
    }

    /// Encodes causal multi-head / GQA scaled dot-product attention (`scale = 1 / sqrt(head_dim)`).
    pub fn encodeCausalSdpa(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        if (kv_len == 0 or n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        if (self.causal_sdpa_f32.thread_execution_width != 32) {
            return error.InvalidThreadgroupSize;
        }

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = CausalSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .scale = scale,
        };

        if (q_len >= 16 and kv_len >= 128 and head_dim <= 64) {
            const q_blocks = (q_len + 31) / 32;
            try enc.dispatchThreadgroups(
                &self.causal_sdpa_prefill_mma_f32,
                .{ @intCast(n_heads), @intCast(q_blocks), 1 },
                .{ 128, 1, 1 },
                &.{ q.binding(0), k_cache.binding(1), v_cache.binding(2), out.binding(3) },
                &.{BytesBinding.fromValue(CausalSdpaParams, &params, 4)},
            );
            return;
        }

        try enc.dispatchThreadgroups(
            &self.causal_sdpa_f32,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_cache.binding(1), v_cache.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(CausalSdpaParams, &params, 4)},
        );
    }

    /// Encodes level-1 concat chunk aggregation (`[num_chunks, chunk_size, d_in] -> [num_chunks, chunk_size * d_in]`).
    pub fn encodeChunkConcat(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        input: BufferSlice,
        out: BufferSlice,
        num_chunks: usize,
        chunk_size: usize,
        d_in: usize,
        src_row_offset: usize,
    ) MetalError!void {
        if (num_chunks == 0) return;
        if (chunk_size == 0 or d_in == 0) return error.InvalidThreadgroupSize;

        const total = std.math.mul(usize, std.math.mul(usize, num_chunks, chunk_size) catch return error.InvalidThreadgroupSize, d_in) catch return error.InvalidThreadgroupSize;
        const params = ChunkConcatParams{
            .num_chunks = try checkedU32(num_chunks),
            .chunk_size = try checkedU32(chunk_size),
            .d_in = try checkedU32(d_in),
            .src_row_offset = try checkedU32(src_row_offset),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(total)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.chunk_concat_f32,
            .{ @intCast(total), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ input.binding(0), out.binding(1) },
            &.{BytesBinding.fromValue(ChunkConcatParams, &params, 2)},
        );
    }

    /// Encodes `rmsnorm_linear` Context Chunker (PHOTON_SPEC §3.3):
    /// `RMSNorm(flatten(X), norm_weight, norm_eps)` followed by `Linear(proj_weight, proj_bias)`
    /// inside the same active `ComputeEncoder`.
    pub fn encodeChunkRmsNormProj(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        input: BufferSlice,
        norm_weight: BufferSlice,
        proj_weight: BufferSlice,
        proj_bias: BufferSlice,
        scratch_normed: BufferSlice,
        out: BufferSlice,
        num_chunks: usize,
        chunk_size: usize,
        d_in: usize,
        d_out: usize,
        norm_eps: f32,
    ) MetalError!void {
        if (num_chunks == 0) return;
        const flat_in = std.math.mul(usize, chunk_size, d_in) catch return error.InvalidThreadgroupSize;
        try self.encodeRmsNorm(enc, input, norm_weight, scratch_normed, num_chunks, flat_in, norm_eps);
        enc.memoryBarrier();
        try self.encodeLinear(enc, scratch_normed, proj_weight, proj_bias, out, num_chunks, d_out, flat_in);
    }

    /// Encodes Context Converter `U^(l)`: `[num_chunks, d_in] -> [num_chunks, prefix_len, d_out]` with bias.
    pub fn encodeConverterProj(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        latents: BufferSlice,
        weight: BufferSlice,
        bias: BufferSlice,
        out: BufferSlice,
        num_chunks: usize,
        d_in: usize,
        prefix_len: usize,
        d_out: usize,
    ) MetalError!void {
        if (num_chunks == 0) return;
        if (d_in == 0 or prefix_len == 0 or d_out == 0) return error.InvalidThreadgroupSize;

        const expanded = std.math.mul(usize, prefix_len, d_out) catch return error.InvalidThreadgroupSize;
        if (num_chunks > 8) {
            return self.encodeMatmul(enc, latents, weight, bias, out, num_chunks, expanded, d_in);
        }
        return self.encodeConverterProjDirect(enc, latents, weight, bias, out, num_chunks, d_in, prefix_len, d_out);
    }

    /// Encodes `converter_proj_f32` directly (used for small `num_chunks` and direct kernel verification).
    pub fn encodeConverterProjDirect(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        latents: BufferSlice,
        weight: BufferSlice,
        bias: BufferSlice,
        out: BufferSlice,
        num_chunks: usize,
        d_in: usize,
        prefix_len: usize,
        d_out: usize,
    ) MetalError!void {
        if (num_chunks == 0) return;
        if (d_in == 0 or prefix_len == 0 or d_out == 0) return error.InvalidThreadgroupSize;

        const expanded = std.math.mul(usize, prefix_len, d_out) catch return error.InvalidThreadgroupSize;
        const params = ConverterParams{
            .num_chunks = try checkedU32(num_chunks),
            .d_in = try checkedU32(d_in),
            .prefix_len = try checkedU32(prefix_len),
            .d_out = try checkedU32(d_out),
        };
        const simd_w: u64 = self.converter_proj_f32.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const simd_groups: u64 = 4;
        const tg_x: u64 = simd_w * simd_groups;
        const tg_grid_x: u64 = divCeilU64(@intCast(expanded), simd_groups);

        try enc.dispatchThreadgroups(
            &self.converter_proj_f32,
            .{ tg_grid_x, @intCast(num_chunks), 1 },
            .{ tg_x, 1, 1 },
            &.{ latents.binding(0), weight.binding(1), bias.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(ConverterParams, &params, 4)},
        );
    }

    /// Encodes GPU-side KV cache append of K and V rows into `[max_seq, n_kv_heads, head_dim]`.
    pub fn encodeKvCacheAppend(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        cache_offset: usize,
        max_seq: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        if (n_kv_heads == 0 or head_dim == 0) return error.InvalidThreadgroupSize;
        const end_pos = std.math.add(usize, cache_offset, seq_len) catch return error.InvalidTransferRange;
        if (end_pos > max_seq) return error.InvalidTransferRange;

        const kv_row_dim = std.math.mul(usize, n_kv_heads, head_dim) catch return error.InvalidThreadgroupSize;
        const params = KvCacheAppendParams{
            .seq_len = try checkedU32(seq_len),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .cache_offset = try checkedU32(cache_offset),
            .max_seq = try checkedU32(max_seq),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(kv_row_dim)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.kv_cache_append_f32,
            .{ @intCast(kv_row_dim), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ k_in.binding(0), v_in.binding(1), k_cache.binding(2), v_cache.binding(3) },
            &.{BytesBinding.fromValue(KvCacheAppendParams, &params, 4)},
        );
    }

    /// Writes ONLY the trailing `keep_tail` rows of each `span_len`-row recall block into `k_cache`/`v_cache`.
    pub fn encodeKvCacheAppendStridedTail(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        num_blocks: usize,
        span_len: usize,
        keep_tail: usize,
        n_kv_heads: usize,
        head_dim: usize,
        cache_offset: usize,
        max_seq: usize,
    ) MetalError!void {
        if (num_blocks == 0 or keep_tail == 0) return;
        if (keep_tail > span_len or n_kv_heads == 0 or head_dim == 0) return error.InvalidThreadgroupSize;
        const total_out = std.math.mul(usize, num_blocks, keep_tail) catch return error.InvalidTransferRange;
        const end_pos = std.math.add(usize, cache_offset, total_out) catch return error.InvalidTransferRange;
        if (end_pos > max_seq) return error.InvalidTransferRange;

        const kv_row_dim = std.math.mul(usize, n_kv_heads, head_dim) catch return error.InvalidThreadgroupSize;
        const params = KvCacheAppendTailParams{
            .num_blocks = try checkedU32(num_blocks),
            .span_len = try checkedU32(span_len),
            .keep_tail = try checkedU32(keep_tail),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .cache_offset = try checkedU32(cache_offset),
            .max_seq = try checkedU32(max_seq),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(kv_row_dim)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.kv_cache_append_strided_tail_f32,
            .{ @intCast(kv_row_dim), @intCast(total_out), 1 },
            .{ tg_x, 1, 1 },
            &.{ k_in.binding(0), v_in.binding(1), k_cache.binding(2), v_cache.binding(3) },
            &.{BytesBinding.fromValue(KvCacheAppendTailParams, &params, 4)},
        );
    }

    /// Writes trailing `keep_tail` rows of each `span_len`-row recall block into arbitrary
    /// target block slots `dst_slots[bi] * keep_tail` inside `k_cache`/`v_cache`.
    pub fn encodeKvCacheAppendStridedTailIndexed(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        dst_slots: BufferSlice,
        num_blocks: usize,
        span_len: usize,
        keep_tail: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
    ) MetalError!void {
        if (num_blocks == 0 or keep_tail == 0) return;
        if (keep_tail > span_len or n_kv_heads == 0 or head_dim == 0) return error.InvalidThreadgroupSize;
        const total_out = std.math.mul(usize, num_blocks, keep_tail) catch return error.InvalidTransferRange;
        if (total_out > max_seq) return error.InvalidTransferRange;

        const kv_row_dim = std.math.mul(usize, n_kv_heads, head_dim) catch return error.InvalidThreadgroupSize;
        const params = KvCacheAppendTailParams{
            .num_blocks = try checkedU32(num_blocks),
            .span_len = try checkedU32(span_len),
            .keep_tail = try checkedU32(keep_tail),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .cache_offset = 0,
            .max_seq = try checkedU32(max_seq),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(kv_row_dim)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.kv_cache_append_strided_tail_indexed_f32,
            .{ @intCast(kv_row_dim), @intCast(total_out), 1 },
            .{ tg_x, 1, 1 },
            &.{ k_in.binding(0), v_in.binding(1), k_cache.binding(2), v_cache.binding(3), dst_slots.binding(4) },
            &.{BytesBinding.fromValue(KvCacheAppendTailParams, &params, 5)},
        );
    }

    /// Encodes GPU-side symmetric per-token-per-head INT8 KV cache append (ADR-0003).
    pub fn encodeKvCacheAppendI8(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_cache_i8: BufferSlice,
        v_cache_i8: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        cache_offset: usize,
        max_seq: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        if (n_kv_heads == 0 or head_dim == 0) return error.InvalidThreadgroupSize;
        if (self.kv_cache_append_i8_f32.thread_execution_width != 32) {
            return error.InvalidThreadgroupSize;
        }
        const end_pos = std.math.add(usize, cache_offset, seq_len) catch return error.InvalidTransferRange;
        if (end_pos > max_seq) return error.InvalidTransferRange;

        const params = KvCacheAppendParams{
            .seq_len = try checkedU32(seq_len),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .cache_offset = try checkedU32(cache_offset),
            .max_seq = try checkedU32(max_seq),
        };
        try enc.dispatchThreadgroups(
            &self.kv_cache_append_i8_f32,
            .{ @intCast(n_kv_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{
                k_in.binding(0),
                v_in.binding(1),
                k_cache_i8.binding(2),
                v_cache_i8.binding(3),
                k_scales.binding(4),
                v_scales.binding(5),
            },
            &.{BytesBinding.fromValue(KvCacheAppendParams, &params, 6)},
        );
    }

    /// Encodes causal multi-head / GQA SDPA with fused on-the-fly INT8 KV dequantization (ADR-0003).
    pub fn encodeCausalSdpaKvI8(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache_i8: BufferSlice,
        v_cache_i8: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        if (kv_len == 0 or n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        if (self.causal_sdpa_kv_i8_f32.thread_execution_width != 32) {
            return error.InvalidThreadgroupSize;
        }

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = CausalSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .scale = scale,
        };

        if (q_len >= 16 and head_dim <= 64) {
            const q_blocks = (q_len + 31) / 32;
            try enc.dispatchThreadgroups(
                &self.causal_sdpa_kv_i8_prefill_mma_f32,
                .{ @intCast(n_heads), @intCast(q_blocks), 1 },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache_i8.binding(1),
                    v_cache_i8.binding(2),
                    k_scales.binding(3),
                    v_scales.binding(4),
                    out.binding(5),
                },
                &.{BytesBinding.fromValue(CausalSdpaParams, &params, 6)},
            );
            return;
        }
        if (q_len >= 8 and head_dim <= 256 and self.causal_sdpa_kv_i8_prefill_f32.max_total_threads_per_threadgroup >= 256) {
            const q_blocks = (q_len + 7) / 8;
            try enc.dispatchThreadgroups(
                &self.causal_sdpa_kv_i8_prefill_f32,
                .{ @intCast(n_heads), @intCast(q_blocks), 1 },
                .{ 256, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache_i8.binding(1),
                    v_cache_i8.binding(2),
                    k_scales.binding(3),
                    v_scales.binding(4),
                    out.binding(5),
                },
                &.{BytesBinding.fromValue(CausalSdpaParams, &params, 6)},
            );
            return;
        }

        try enc.dispatchThreadgroups(
            &self.causal_sdpa_kv_i8_f32,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_cache_i8.binding(1),
                v_cache_i8.binding(2),
                k_scales.binding(3),
                v_scales.binding(4),
                out.binding(5),
            },
            &.{BytesBinding.fromValue(CausalSdpaParams, &params, 6)},
        );
    }

    /// Computes dynamic Split-K partition count for `q_len == 1` decode SDPA.
    /// Returns `1` when `valid_kv < SPLITK_MIN_KV_LEN` (single-pass SDPA), otherwise returns
    /// `2..=max_splits` so `n_heads * num_splits` saturates Apple Silicon GPU cores (40+ TGs).
    pub fn splitKNumSplits(valid_kv: usize, n_heads: usize, max_splits: usize) usize {
        if (valid_kv < SPLITK_MIN_KV_LEN or max_splits <= 1) return 1;
        const by_chunk = (valid_kv + SPLITK_TARGET_CHUNK - 1) / SPLITK_TARGET_CHUNK;
        const min_for_cores = if (n_heads > 0)
            @min((valid_kv + 63) / 64, (40 + n_heads - 1) / n_heads)
        else
            1;
        return @min(max_splits, @max(@as(usize, 2), @max(by_chunk, min_for_cores)));
    }

    /// Encodes exact two-pass Split-K FlashDecoding (`q_len == 1`, FP32 KV cache).
    pub fn encodeCausalSdpaSplitK(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        splitk: SplitKScratchBuffers,
        out: BufferSlice,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        num_splits: usize,
    ) MetalError!void {
        if (kv_len == 0 or n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0 or num_splits == 0 or num_splits > splitk.max_splits) {
            return error.InvalidThreadgroupSize;
        }
        if (self.causal_sdpa_splitk_part_f32.thread_execution_width != 32) {
            return error.InvalidThreadgroupSize;
        }

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = CausalSdpaSplitKParams{
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .num_splits = try checkedU32(num_splits),
            .scale = scale,
        };

        try enc.dispatchThreadgroups(
            &self.causal_sdpa_splitk_part_f32,
            .{ @intCast(n_heads), @intCast(num_splits), 1 },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_cache.binding(1),
                v_cache.binding(2),
                splitk.partial_max.binding(3),
                splitk.partial_sum.binding(4),
                splitk.partial_out.binding(5),
            },
            &.{BytesBinding.fromValue(CausalSdpaSplitKParams, &params, 6)},
        );
        enc.memoryBarrier();

        const reduce_tg_x: u64 = @min(@as(u64, 128), self.causal_sdpa_splitk_reduce_f32.max_total_threads_per_threadgroup);
        try enc.dispatchThreadgroups(
            &self.causal_sdpa_splitk_reduce_f32,
            .{ @intCast(n_heads), 1, 1 },
            .{ reduce_tg_x, 1, 1 },
            &.{
                splitk.partial_max.binding(0),
                splitk.partial_sum.binding(1),
                splitk.partial_out.binding(2),
                out.binding(3),
            },
            &.{BytesBinding.fromValue(CausalSdpaSplitKParams, &params, 4)},
        );
    }

    /// Encodes exact two-pass Split-K FlashDecoding (`q_len == 1`, symmetric per-token-per-head INT8 KV cache).
    pub fn encodeCausalSdpaSplitKKvI8(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache_i8: BufferSlice,
        v_cache_i8: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        splitk: SplitKScratchBuffers,
        out: BufferSlice,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        num_splits: usize,
    ) MetalError!void {
        if (kv_len == 0 or n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0 or num_splits == 0 or num_splits > splitk.max_splits) {
            return error.InvalidThreadgroupSize;
        }
        if (self.causal_sdpa_splitk_kv_i8_part_f32.thread_execution_width != 32) {
            return error.InvalidThreadgroupSize;
        }

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = CausalSdpaSplitKParams{
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .num_splits = try checkedU32(num_splits),
            .scale = scale,
        };

        try enc.dispatchThreadgroups(
            &self.causal_sdpa_splitk_kv_i8_part_f32,
            .{ @intCast(n_heads), @intCast(num_splits), 1 },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_cache_i8.binding(1),
                v_cache_i8.binding(2),
                k_scales.binding(3),
                v_scales.binding(4),
                splitk.partial_max.binding(5),
                splitk.partial_sum.binding(6),
                splitk.partial_out.binding(7),
            },
            &.{BytesBinding.fromValue(CausalSdpaSplitKParams, &params, 8)},
        );
        enc.memoryBarrier();

        const reduce_tg_x: u64 = @min(@as(u64, 128), self.causal_sdpa_splitk_reduce_f32.max_total_threads_per_threadgroup);
        try enc.dispatchThreadgroups(
            &self.causal_sdpa_splitk_reduce_f32,
            .{ @intCast(n_heads), 1, 1 },
            .{ reduce_tg_x, 1, 1 },
            &.{
                splitk.partial_max.binding(0),
                splitk.partial_sum.binding(1),
                splitk.partial_out.binding(2),
                out.binding(3),
            },
            &.{BytesBinding.fromValue(CausalSdpaSplitKParams, &params, 4)},
        );
    }

    /// Encodes a complete pre-norm LLaMA Transformer layer (attention + KV cache append +
    /// causal SDPA + SwiGLU FFN + residual connections) into ONE active `ComputeEncoder`
    /// with zero intermediate CPU/GPU synchronization (16 compute dispatches).
    ///
    /// - `pos_offset`: RoPE & causal query position offset (for local decoder chunks reset to `0`).
    /// - `cache_offset`: write position inside `kv_cache`; total valid cache length becomes `cache_offset + seq_len`.
    pub fn encodeTransformerLayer(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        cfg: TransformerLayerConfig,
        weights: TransformerLayerBuffers,
        scratch: TransformerScratchBuffers,
        kv_cache: KvCacheBuffers,
        input: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        pos_offset: usize,
        cache_offset: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const kv_len = std.math.add(usize, cache_offset, seq_len) catch return error.InvalidTransferRange;
        if (kv_len > kv_cache.max_seq) return error.InvalidTransferRange;

        // 1. Attention RMSNorm
        try self.encodeRmsNorm(enc, input, weights.attn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();

        // 2-4. Q, K, V linear projections (independent; execute in parallel under concurrent encoder)
        try self.encodeLinear(enc, scratch.normed, weights.w_q, weights.q_bias, scratch.q, seq_len, q_dim, cfg.d_model);
        try self.encodeLinear(enc, scratch.normed, weights.w_k, weights.k_bias, scratch.k, seq_len, kv_dim, cfg.d_model);
        try self.encodeLinear(enc, scratch.normed, weights.w_v, weights.v_bias, scratch.v, seq_len, kv_dim, cfg.d_model);
        enc.memoryBarrier();

        // Optional per-head QK-RMSNorm (Qwen3) applied right before RoPE
        if (weights.q_norm != null or weights.k_norm != null) {
            if (weights.q_norm) |qn| try self.encodeRmsNorm(enc, scratch.q, qn, scratch.q, seq_len * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
            if (weights.k_norm) |kn| try self.encodeRmsNorm(enc, scratch.k, kn, scratch.k, seq_len * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
            enc.memoryBarrier();
        }

        // 5-6. In-place RoPE on Q and K (skipped cleanly on NoPE layers; supports partial RoPE & Nyquist-clamped stride RoPE)
        if (cfg.use_rope) {
            try self.encodePartialRopeScaledInPlace(enc, scratch.q, seq_len, cfg.n_heads, cfg.head_dim, cfg.rotary_dim, pos_offset, cfg.rope_theta, cfg.rope_scaling);
            try self.encodePartialRopeScaledInPlace(enc, scratch.k, seq_len, cfg.n_kv_heads, cfg.head_dim, cfg.rotary_dim, pos_offset, cfg.rope_theta, cfg.rope_scaling);
            enc.memoryBarrier();
        }

        // 7-8. GPU-side KV cache append + causal multi-head / GQA SDPA (automatic Split-K for q_len == 1, kv_len >= 512)
        const splitk_splits: usize = if (seq_len == 1)
            if (scratch.splitk) |sk| splitKNumSplits(@min(kv_len, cache_offset + 1), cfg.n_heads, sk.max_splits) else 1
        else
            1;

        if (kv_cache.precision == .i8) {
            const ks = kv_cache.k_scales orelse return error.InvalidTransferRange;
            const vs = kv_cache.v_scales orelse return error.InvalidTransferRange;
            try self.encodeKvCacheAppendI8(
                enc,
                scratch.k,
                scratch.v,
                kv_cache.k_cache,
                kv_cache.v_cache,
                ks,
                vs,
                seq_len,
                cfg.n_kv_heads,
                cfg.head_dim,
                cache_offset,
                kv_cache.max_seq,
            );
            enc.memoryBarrier();

            if (splitk_splits > 1) {
                try self.encodeCausalSdpaSplitKKvI8(
                    enc,
                    scratch.q,
                    kv_cache.k_cache,
                    kv_cache.v_cache,
                    ks,
                    vs,
                    scratch.splitk.?,
                    scratch.attn_ctx,
                    kv_len,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    cache_offset,
                    splitk_splits,
                );
            } else {
                try self.encodeCausalSdpaKvI8(
                    enc,
                    scratch.q,
                    kv_cache.k_cache,
                    kv_cache.v_cache,
                    ks,
                    vs,
                    scratch.attn_ctx,
                    seq_len,
                    kv_len,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    cache_offset,
                );
            }
            enc.memoryBarrier();
        } else {
            try self.encodeKvCacheAppend(
                enc,
                scratch.k,
                scratch.v,
                kv_cache.k_cache,
                kv_cache.v_cache,
                seq_len,
                cfg.n_kv_heads,
                cfg.head_dim,
                cache_offset,
                kv_cache.max_seq,
            );
            enc.memoryBarrier();

            // 8. Causal multi-head / GQA SDPA (`q_pos_offset = cache_offset` so RoPE `pos_offset` may differ for chunk-k prefixes)
            if (splitk_splits > 1) {
                try self.encodeCausalSdpaSplitK(
                    enc,
                    scratch.q,
                    kv_cache.k_cache,
                    kv_cache.v_cache,
                    scratch.splitk.?,
                    scratch.attn_ctx,
                    kv_len,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    cache_offset,
                    splitk_splits,
                );
            } else {
                try self.encodeCausalSdpa(
                    enc,
                    scratch.q,
                    kv_cache.k_cache,
                    kv_cache.v_cache,
                    scratch.attn_ctx,
                    seq_len,
                    kv_len,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    cache_offset,
                );
            }
            enc.memoryBarrier();
        }

        // 9. Output projection W_o
        try self.encodeLinear(enc, scratch.attn_ctx, weights.w_o, null, scratch.sub_out, seq_len, cfg.d_model, q_dim);
        enc.memoryBarrier();

        // 10. Attention residual add: mid = input + sub_out
        try self.encodeResidualAdd(enc, input, scratch.sub_out, scratch.mid, seq_len * cfg.d_model);
        enc.memoryBarrier();

        // 11. FFN RMSNorm
        try self.encodeRmsNorm(enc, scratch.mid, weights.ffn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();

        // 12-13. SwiGLU Gate and Up projections (independent; execute in parallel under concurrent encoder)
        try self.encodeLinear(enc, scratch.normed, weights.w_gate, null, scratch.ffn_gate, seq_len, cfg.d_ff, cfg.d_model);
        try self.encodeLinear(enc, scratch.normed, weights.w_up, null, scratch.ffn_up, seq_len, cfg.d_ff, cfg.d_model);
        enc.memoryBarrier();

        // 14. SwiGLU gating: ffn_gate = silu(ffn_gate) * ffn_up
        try self.encodeSiluMul(enc, scratch.ffn_gate, scratch.ffn_up, scratch.ffn_gate, seq_len * cfg.d_ff);
        enc.memoryBarrier();

        // 15. Down projection W_down
        try self.encodeLinear(enc, scratch.ffn_gate, weights.w_down, null, scratch.sub_out, seq_len, cfg.d_model, cfg.d_ff);
        enc.memoryBarrier();

        // 16. FFN residual add: out = mid + sub_out
        try self.encodeResidualAdd(enc, scratch.mid, scratch.sub_out, out, seq_len * cfg.d_model);
        enc.memoryBarrier();
    }

    /// Encodes GPU-side ring buffer KV append for split-region SWA (`slot = (start_tok_pos + s) % ring_cap`).
    pub fn encodeKvRingAppend(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_tok_pos: usize,
        ring_cap: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        if (n_kv_heads == 0 or head_dim == 0 or ring_cap == 0) return error.InvalidThreadgroupSize;

        const kv_row_dim = std.math.mul(usize, n_kv_heads, head_dim) catch return error.InvalidThreadgroupSize;
        const params = KvRingAppendParams{
            .seq_len = try checkedU32(seq_len),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .start_tok_pos = try checkedU32(start_tok_pos),
            .ring_cap = try checkedU32(ring_cap),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(kv_row_dim)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.kv_ring_append_f32,
            .{ @intCast(kv_row_dim), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ k_in.binding(0), v_in.binding(1), k_ring.binding(2), v_ring.binding(3) },
            &.{BytesBinding.fromValue(KvRingAppendParams, &params, 4)},
        );
    }

    /// Unpacks `halo_len` prior post-RoPE K/V rows starting at `start_tok_pos` from `k_ring`/`v_ring`
    /// into contiguous `k_out[0..halo_len-1]`/`v_out[0..halo_len-1]` for tiled SWA prefill.
    pub fn encodeKvRingUnpackHalo(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_out: BufferSlice,
        v_out: BufferSlice,
        halo_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_tok_pos: usize,
        ring_cap: usize,
    ) MetalError!void {
        if (halo_len == 0) return;
        if (n_kv_heads == 0 or head_dim == 0 or ring_cap == 0) return error.InvalidThreadgroupSize;

        const kv_row_dim = std.math.mul(usize, n_kv_heads, head_dim) catch return error.InvalidThreadgroupSize;
        const params = KvRingAppendParams{
            .seq_len = try checkedU32(halo_len),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .start_tok_pos = try checkedU32(start_tok_pos),
            .ring_cap = try checkedU32(ring_cap),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(kv_row_dim)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.kv_ring_unpack_halo_f32,
            .{ @intCast(kv_row_dim), @intCast(halo_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ k_ring.binding(0), v_ring.binding(1), k_out.binding(2), v_out.binding(3) },
            &.{BytesBinding.fromValue(KvRingAppendParams, &params, 4)},
        );
    }

    /// Encodes chunked ephemeral prefix RoPE (`pos = (start_chunk_idx + k) * chunk_size + r`)
    /// in-place over `[num_chunks * prefix_len, n_heads, head_dim]`.
    pub fn encodeRopeChunkedPrefixInPlace(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        num_chunks: usize,
        prefix_len: usize,
        chunk_size: usize,
        n_heads: usize,
        head_dim: usize,
        rope_theta: f32,
    ) MetalError!void {
        return self.encodeRopeChunkedPrefixInPlaceAtChunk(
            enc,
            data,
            num_chunks,
            prefix_len,
            chunk_size,
            n_heads,
            head_dim,
            rope_theta,
            0,
        );
    }

    pub fn encodeRopeChunkedPrefixInPlaceAtChunk(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        num_chunks: usize,
        prefix_len: usize,
        chunk_size: usize,
        n_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        start_chunk_idx: usize,
    ) MetalError!void {
        return self.encodeRopeChunkedPrefixPartialInPlace(
            enc,
            data,
            num_chunks,
            prefix_len,
            chunk_size,
            n_heads,
            head_dim,
            head_dim,
            rope_theta,
            start_chunk_idx,
        );
    }

    /// Encodes chunked ephemeral prefix partial RoPE (`[0..rotary_dim)` inside `head_dim`,
    /// `pos = (start_chunk_idx + k) * chunk_size + r`).
    pub fn encodeRopeChunkedPrefixPartialInPlace(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        num_chunks: usize,
        prefix_len: usize,
        chunk_size: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_theta: f32,
        start_chunk_idx: usize,
    ) MetalError!void {
        if (num_chunks == 0 or prefix_len == 0) return;
        const eff_rot: usize = if (rotary_dim == 0 or rotary_dim >= head_dim) head_dim else rotary_dim;
        if (n_heads == 0 or head_dim == 0 or eff_rot == 0 or (eff_rot % 2) != 0) return error.InvalidThreadgroupSize;

        const params = RopeChunkedPrefixParams{
            .num_chunks = try checkedU32(num_chunks),
            .prefix_len = try checkedU32(prefix_len),
            .chunk_size = try checkedU32(chunk_size),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rope_theta = rope_theta,
            .start_chunk_idx = try checkedU32(start_chunk_idx),
            .rotary_dim = try checkedU32(eff_rot),
        };
        const half_rot: u64 = @intCast(eff_rot / 2);
        const total_rows: u64 = @intCast(num_chunks * prefix_len);
        const tg_x: u64 = @min(half_rot, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.rope_chunked_prefix_f32,
            .{ half_rot, @intCast(n_heads), total_rows },
            .{ tg_x, tg_y, 1 },
            &.{data.binding(0)},
            &.{BytesBinding.fromValue(RopeChunkedPrefixParams, &params, 1)},
        );
    }

    /// Encodes batched causal SDPA within each chunk's ephemeral prefix `0..prefix_len-1`.
    pub fn encodeCausalSdpaChunkedPrefix(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k: BufferSlice,
        v: BufferSlice,
        out: BufferSlice,
        num_chunks: usize,
        prefix_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (num_chunks == 0 or prefix_len == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = CausalSdpaChunkedPrefixParams{
            .num_chunks = try checkedU32(num_chunks),
            .prefix_len = try checkedU32(prefix_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = scale,
        };
        try enc.dispatchThreadgroups(
            &self.causal_sdpa_chunked_prefix_f32,
            .{ @intCast(n_heads), @intCast(prefix_len), @intCast(num_chunks) },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k.binding(1), v.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(CausalSdpaChunkedPrefixParams, &params, 4)},
        );
    }

    /// Encodes split-region SWA causal SDPA (`causal_sdpa_swa_f32`) over `[k_pref, k_ring]`.
    /// - `ring_cap == 0`: multi-token linear prefill (`k_pref` has `N_pref` chunks, `k_ring` is linear `[T_p]`).
    /// - `ring_cap == W + 1`: single-token cached ring decode (`k_pref` is active chunk `U_k`, `k_ring` is ring `[W + 1]`).
    pub fn encodeCausalSdpaSwa(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_pref: BufferSlice,
        v_pref: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        prefix_len: usize,
        chunk_size: usize,
        swa_window: usize,
        start_tok_pos: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        return self.encodeCausalSdpaSwaWithHalo(
            enc,
            q,
            k_pref,
            v_pref,
            k_ring,
            v_ring,
            out,
            q_len,
            prefix_len,
            chunk_size,
            swa_window,
            start_tok_pos,
            ring_cap,
            0,
            n_heads,
            n_kv_heads,
            head_dim,
        );
    }

    pub fn encodeCausalSdpaSwaWithHalo(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_pref: BufferSlice,
        v_pref: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        prefix_len: usize,
        chunk_size: usize,
        swa_window: usize,
        start_tok_pos: usize,
        ring_cap: usize,
        halo_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        if (prefix_len == 0 or chunk_size == 0 or swa_window == 0 or n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = CausalSdpaSwaParams{
            .q_len = try checkedU32(q_len),
            .prefix_len = try checkedU32(prefix_len),
            .chunk_size = try checkedU32(chunk_size),
            .swa_window = try checkedU32(swa_window),
            .start_tok_pos = try checkedU32(start_tok_pos),
            .ring_cap = try checkedU32(ring_cap),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = scale,
            .halo_len = try checkedU32(halo_len),
        };
        const tg_x: u64 = if (q_len == 1) 256 else 128;
        try enc.dispatchThreadgroups(
            &self.causal_sdpa_swa_f32,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ q.binding(0), k_pref.binding(1), v_pref.binding(2), k_ring.binding(3), v_ring.binding(4), out.binding(5) },
            &.{BytesBinding.fromValue(CausalSdpaSwaParams, &params, 6)},
        );
    }

    /// Encodes a single-token FP32 split-region SWA Transformer layer in `dec[1]`.
    pub fn encodeTransformerLayerSwa(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        cfg: TransformerLayerConfig,
        weights: TransformerLayerBuffers,
        scratch: TransformerScratchBuffers,
        pref_kv: KvCacheBuffers,
        ring_kv: KvCacheBuffers,
        input: BufferSlice,
        out: BufferSlice,
        prefix_len: usize,
        chunk_size: usize,
        swa_window: usize,
        tok_pos: usize,
    ) MetalError!void {
        return self.encodeTransformerLayerSwaBatch(
            enc,
            cfg,
            weights,
            scratch,
            pref_kv,
            ring_kv,
            input,
            out,
            1,
            prefix_len,
            chunk_size,
            swa_window,
            tok_pos,
        );
    }

    pub fn encodeTransformerLayerSwaBatch(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        cfg: TransformerLayerConfig,
        weights: TransformerLayerBuffers,
        scratch: TransformerScratchBuffers,
        pref_kv: KvCacheBuffers,
        ring_kv: KvCacheBuffers,
        input: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        prefix_len: usize,
        chunk_size: usize,
        swa_window: usize,
        tok_pos: usize,
    ) MetalError!void {
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const ring_cap = ring_kv.max_seq;

        try self.encodeRmsNorm(enc, input, weights.attn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();

        try self.encodeLinear(enc, scratch.normed, weights.w_q, weights.q_bias, scratch.q, seq_len, q_dim, cfg.d_model);
        try self.encodeLinear(enc, scratch.normed, weights.w_k, weights.k_bias, scratch.k, seq_len, kv_dim, cfg.d_model);
        try self.encodeLinear(enc, scratch.normed, weights.w_v, weights.v_bias, scratch.v, seq_len, kv_dim, cfg.d_model);
        enc.memoryBarrier();

        if (weights.q_norm != null or weights.k_norm != null) {
            if (weights.q_norm) |qn| try self.encodeRmsNorm(enc, scratch.q, qn, scratch.q, seq_len * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
            if (weights.k_norm) |kn| try self.encodeRmsNorm(enc, scratch.k, kn, scratch.k, seq_len * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
            enc.memoryBarrier();
        }

        if (cfg.use_rope) {
            try self.encodePartialRopeScaledInPlace(enc, scratch.q, seq_len, cfg.n_heads, cfg.head_dim, cfg.rotary_dim, tok_pos + prefix_len, cfg.rope_theta, cfg.rope_scaling);
            try self.encodePartialRopeScaledInPlace(enc, scratch.k, seq_len, cfg.n_kv_heads, cfg.head_dim, cfg.rotary_dim, tok_pos + prefix_len, cfg.rope_theta, cfg.rope_scaling);
            enc.memoryBarrier();
        }

        try self.encodeKvRingAppend(enc, scratch.k, scratch.v, ring_kv.k_cache, ring_kv.v_cache, seq_len, cfg.n_kv_heads, cfg.head_dim, tok_pos, ring_cap);
        enc.memoryBarrier();

        try self.encodeCausalSdpaSwa(
            enc,
            scratch.q,
            pref_kv.k_cache,
            pref_kv.v_cache,
            ring_kv.k_cache,
            ring_kv.v_cache,
            scratch.attn_ctx,
            seq_len,
            prefix_len,
            chunk_size,
            swa_window,
            tok_pos,
            ring_cap,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
        );
        enc.memoryBarrier();

        try self.encodeLinear(enc, scratch.attn_ctx, weights.w_o, null, scratch.sub_out, seq_len, cfg.d_model, q_dim);
        enc.memoryBarrier();

        try self.encodeResidualAdd(enc, input, scratch.sub_out, scratch.mid, seq_len * cfg.d_model);
        enc.memoryBarrier();

        try self.encodeRmsNorm(enc, scratch.mid, weights.ffn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();

        try self.encodeLinear(enc, scratch.normed, weights.w_gate, null, scratch.ffn_gate, seq_len, cfg.d_ff, cfg.d_model);
        try self.encodeLinear(enc, scratch.normed, weights.w_up, null, scratch.ffn_up, seq_len, cfg.d_ff, cfg.d_model);
        enc.memoryBarrier();

        try self.encodeSiluMul(enc, scratch.ffn_gate, scratch.ffn_up, scratch.ffn_gate, seq_len * cfg.d_ff);
        enc.memoryBarrier();

        try self.encodeLinear(enc, scratch.ffn_gate, weights.w_down, null, scratch.sub_out, seq_len, cfg.d_model, cfg.d_ff);
        enc.memoryBarrier();

        try self.encodeResidualAdd(enc, scratch.mid, scratch.sub_out, out, seq_len * cfg.d_model);
        enc.memoryBarrier();
    }

    /// Encodes indexed per-block RoPE (`pos = block_rope_starts[bi] + b`) in-place over `[num_blocks * block_len, n_heads, head_dim]`.
    pub fn encodeRopeBlocksIndexedInPlace(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        block_rope_starts: BufferSlice,
        num_blocks: usize,
        block_len: usize,
        n_heads: usize,
        head_dim: usize,
        rope_theta: f32,
    ) MetalError!void {
        return self.encodeRopeBlocksIndexedPartialInPlace(
            enc,
            data,
            block_rope_starts,
            num_blocks,
            block_len,
            n_heads,
            head_dim,
            head_dim,
            rope_theta,
        );
    }

    /// Encodes indexed per-block partial RoPE (`[0..rotary_dim)` inside `head_dim`,
    /// `pos = block_rope_starts[bi] + b`) for sparse recall block materialization.
    pub fn encodeRopeBlocksIndexedPartialInPlace(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        block_rope_starts: BufferSlice,
        num_blocks: usize,
        block_len: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_theta: f32,
    ) MetalError!void {
        if (num_blocks == 0 or block_len == 0) return;
        const eff_rot: usize = if (rotary_dim == 0 or rotary_dim >= head_dim) head_dim else rotary_dim;
        if (n_heads == 0 or head_dim == 0 or eff_rot == 0 or (eff_rot % 2) != 0) return error.InvalidThreadgroupSize;

        const params = RopeBlocksIndexedParams{
            .num_blocks = try checkedU32(num_blocks),
            .block_len = try checkedU32(block_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rope_theta = rope_theta,
            .rotary_dim = try checkedU32(eff_rot),
        };
        const half_rot: u64 = @intCast(eff_rot / 2);
        const total_rows: u64 = @intCast(num_blocks * block_len);
        const tg_x: u64 = @min(half_rot, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.rope_blocks_indexed_f32,
            .{ half_rot, @intCast(n_heads), total_rows },
            .{ tg_x, tg_y, 1 },
            &.{ data.binding(0), block_rope_starts.binding(1) },
            &.{BytesBinding.fromValue(RopeBlocksIndexedParams, &params, 2)},
        );
    }

    /// Encodes 3-region split-attention SDPA (`causal_sdpa_swa_recall_f32`) over `[k_pref, k_recall, k_ring]`.
    pub fn encodeCausalSdpaSwaRecall(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_pref: BufferSlice,
        v_pref: BufferSlice,
        k_recall: BufferSlice,
        v_recall: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        prefix_len: usize,
        recall_len: usize,
        chunk_size: usize,
        swa_window: usize,
        start_tok_pos: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        if (recall_len == 0) {
            return self.encodeCausalSdpaSwa(
                enc,
                q,
                k_pref,
                v_pref,
                k_ring,
                v_ring,
                out,
                q_len,
                prefix_len,
                chunk_size,
                swa_window,
                start_tok_pos,
                ring_cap,
                n_heads,
                n_kv_heads,
                head_dim,
            );
        }
        if (prefix_len == 0 or chunk_size == 0 or swa_window == 0 or n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = CausalSdpaSwaRecallParams{
            .q_len = try checkedU32(q_len),
            .prefix_len = try checkedU32(prefix_len),
            .recall_len = try checkedU32(recall_len),
            .chunk_size = try checkedU32(chunk_size),
            .swa_window = try checkedU32(swa_window),
            .start_tok_pos = try checkedU32(start_tok_pos),
            .ring_cap = try checkedU32(ring_cap),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = scale,
        };
        const tg_x: u64 = if (q_len == 1) 256 else 128;
        try enc.dispatchThreadgroups(
            &self.causal_sdpa_swa_recall_f32,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ tg_x, 1, 1 },
            &.{
                q.binding(0),
                k_pref.binding(1),
                v_pref.binding(2),
                k_recall.binding(3),
                v_recall.binding(4),
                k_ring.binding(5),
                v_ring.binding(6),
                out.binding(7),
            },
            &.{BytesBinding.fromValue(CausalSdpaSwaRecallParams, &params, 8)},
        );
    }

    /// P2-G6: Computes post-RoPE KV block mean summaries into `k_bg, v_bg`.
    pub fn encodeSummarizeKvBlocks(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        k_src: BufferSlice,
        v_src: BufferSlice,
        k_bg: BufferSlice,
        v_bg: BufferSlice,
        start_tok_pos: usize,
        dst_block_offset: usize,
        num_blocks: usize,
        block_size: usize,
        ring_cap: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (num_blocks == 0 or block_size == 0) return;
        const kv_stride = n_kv_heads * head_dim;
        const params = SummarizeKvBlocksParams{
            .start_tok_pos = try checkedU32(start_tok_pos),
            .dst_block_offset = try checkedU32(dst_block_offset),
            .num_blocks = try checkedU32(num_blocks),
            .block_size = try checkedU32(block_size),
            .ring_cap = try checkedU32(ring_cap),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(kv_stride)), 256);
        try enc.dispatchThreads(
            &self.summarize_kv_blocks_f32,
            .{ @intCast(kv_stride), @intCast(num_blocks), 1 },
            .{ tg_x, 1, 1 },
            &.{ k_src.binding(0), v_src.binding(1), k_bg.binding(2), v_bg.binding(3) },
            &.{BytesBinding.fromValue(SummarizeKvBlocksParams, &params, 4)},
        );
    }

    /// P2-G6: Encodes 4-region One-Softmax split-attention SDPA (`causal_sdpa_swa_recall_bg_f32`)
    /// fusing `[k_pref | k_recall | k_ring | k_bg]` with per-block `bg_log_w` (skipping refined blocks).
    pub fn encodeCausalSdpaSwaRecallBg(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_pref: BufferSlice,
        v_pref: BufferSlice,
        k_recall: BufferSlice,
        v_recall: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_bg: BufferSlice,
        v_bg: BufferSlice,
        bg_log_w: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        prefix_len: usize,
        recall_len: usize,
        bg_count: usize,
        chunk_size: usize,
        swa_window: usize,
        start_tok_pos: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = CausalSdpaSwaRecallBgParams{
            .q_len = try checkedU32(q_len),
            .prefix_len = try checkedU32(prefix_len),
            .recall_len = try checkedU32(recall_len),
            .bg_count = try checkedU32(bg_count),
            .chunk_size = try checkedU32(chunk_size),
            .swa_window = try checkedU32(swa_window),
            .start_tok_pos = try checkedU32(start_tok_pos),
            .ring_cap = try checkedU32(ring_cap),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = scale,
        };
        const tg_x: u64 = if (q_len == 1) 256 else 128;
        try enc.dispatchThreadgroups(
            &self.causal_sdpa_swa_recall_bg_f32,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ tg_x, 1, 1 },
            &.{
                q.binding(0),
                k_pref.binding(1),
                v_pref.binding(2),
                k_recall.binding(3),
                v_recall.binding(4),
                k_ring.binding(5),
                v_ring.binding(6),
                k_bg.binding(7),
                v_bg.binding(8),
                bg_log_w.binding(9),
                out.binding(10),
            },
            &.{BytesBinding.fromValue(CausalSdpaSwaRecallBgParams, &params, 11)},
        );
    }

    /// Encodes 3-region split-attention prefill/trace SDPA (`causal_sdpa_swa_recall_prefill_f32`).
    pub fn encodeCausalSdpaSwaRecallPrefill(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_pref: BufferSlice,
        v_pref: BufferSlice,
        k_recall_all: BufferSlice,
        v_recall_all: BufferSlice,
        k_tok: BufferSlice,
        v_tok: BufferSlice,
        meta_sel_counts: BufferSlice,
        meta_sel_blocks: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        prefix_len: usize,
        chunk_size: usize,
        meta_stride: usize,
        max_k: usize,
        swa_window: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        return self.encodeCausalSdpaSwaRecallPrefillWithHalo(
            enc,
            q,
            k_pref,
            v_pref,
            k_recall_all,
            v_recall_all,
            k_tok,
            v_tok,
            meta_sel_counts,
            meta_sel_blocks,
            out,
            q_len,
            prefix_len,
            chunk_size,
            meta_stride,
            max_k,
            swa_window,
            0,
            0,
            n_heads,
            n_kv_heads,
            head_dim,
        );
    }

    pub fn encodeCausalSdpaSwaRecallPrefillWithHalo(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_pref: BufferSlice,
        v_pref: BufferSlice,
        k_recall_all: BufferSlice,
        v_recall_all: BufferSlice,
        k_tok: BufferSlice,
        v_tok: BufferSlice,
        meta_sel_counts: BufferSlice,
        meta_sel_blocks: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        prefix_len: usize,
        chunk_size: usize,
        meta_stride: usize,
        max_k: usize,
        swa_window: usize,
        tile_tok_off: usize,
        halo_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        if (prefix_len == 0 or chunk_size == 0 or meta_stride == 0 or max_k == 0 or swa_window == 0 or n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = CausalSdpaSwaRecallPrefillParams{
            .q_len = try checkedU32(q_len),
            .prefix_len = try checkedU32(prefix_len),
            .chunk_size = try checkedU32(chunk_size),
            .meta_stride = try checkedU32(meta_stride),
            .max_k = try checkedU32(max_k),
            .swa_window = try checkedU32(swa_window),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = scale,
            .tile_tok_off = try checkedU32(tile_tok_off),
            .halo_len = try checkedU32(halo_len),
        };
        try enc.dispatchThreadgroups(
            &self.causal_sdpa_swa_recall_prefill_f32,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_pref.binding(1),
                v_pref.binding(2),
                k_recall_all.binding(3),
                v_recall_all.binding(4),
                k_tok.binding(5),
                v_tok.binding(6),
                meta_sel_counts.binding(7),
                meta_sel_blocks.binding(8),
                out.binding(9),
            },
            &.{BytesBinding.fromValue(CausalSdpaSwaRecallPrefillParams, &params, 10)},
        );
    }

    /// Encodes a batched FP32 3-region SWA + sparse recall Transformer layer in `dec[1]`.
    pub fn encodeTransformerLayerSwaRecallBatch(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        cfg: TransformerLayerConfig,
        weights: TransformerLayerBuffers,
        scratch: TransformerScratchBuffers,
        pref_kv: KvCacheBuffers,
        recall_kv: ?KvCacheBuffers,
        recall_len: usize,
        ring_kv: KvCacheBuffers,
        input: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        prefix_len: usize,
        chunk_size: usize,
        swa_window: usize,
        tok_pos: usize,
    ) MetalError!void {
        if (recall_len == 0 or recall_kv == null) {
            return self.encodeTransformerLayerSwaBatch(
                enc,
                cfg,
                weights,
                scratch,
                pref_kv,
                ring_kv,
                input,
                out,
                seq_len,
                prefix_len,
                chunk_size,
                swa_window,
                tok_pos,
            );
        }
        const rkv = recall_kv.?;
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const ring_cap = ring_kv.max_seq;

        try self.encodeRmsNorm(enc, input, weights.attn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();

        try self.encodeLinear(enc, scratch.normed, weights.w_q, weights.q_bias, scratch.q, seq_len, q_dim, cfg.d_model);
        try self.encodeLinear(enc, scratch.normed, weights.w_k, weights.k_bias, scratch.k, seq_len, kv_dim, cfg.d_model);
        try self.encodeLinear(enc, scratch.normed, weights.w_v, weights.v_bias, scratch.v, seq_len, kv_dim, cfg.d_model);
        enc.memoryBarrier();

        if (weights.q_norm != null or weights.k_norm != null) {
            if (weights.q_norm) |qn| try self.encodeRmsNorm(enc, scratch.q, qn, scratch.q, seq_len * cfg.n_heads, cfg.head_dim, cfg.norm_eps);
            if (weights.k_norm) |kn| try self.encodeRmsNorm(enc, scratch.k, kn, scratch.k, seq_len * cfg.n_kv_heads, cfg.head_dim, cfg.norm_eps);
            enc.memoryBarrier();
        }

        if (cfg.use_rope) {
            try self.encodePartialRopeScaledInPlace(enc, scratch.q, seq_len, cfg.n_heads, cfg.head_dim, cfg.rotary_dim, tok_pos + prefix_len, cfg.rope_theta, cfg.rope_scaling);
            try self.encodePartialRopeScaledInPlace(enc, scratch.k, seq_len, cfg.n_kv_heads, cfg.head_dim, cfg.rotary_dim, tok_pos + prefix_len, cfg.rope_theta, cfg.rope_scaling);
            enc.memoryBarrier();
        }

        try self.encodeKvRingAppend(enc, scratch.k, scratch.v, ring_kv.k_cache, ring_kv.v_cache, seq_len, cfg.n_kv_heads, cfg.head_dim, tok_pos, ring_cap);
        enc.memoryBarrier();

        try self.encodeCausalSdpaSwaRecall(
            enc,
            scratch.q,
            pref_kv.k_cache,
            pref_kv.v_cache,
            rkv.k_cache,
            rkv.v_cache,
            ring_kv.k_cache,
            ring_kv.v_cache,
            scratch.attn_ctx,
            seq_len,
            prefix_len,
            recall_len,
            chunk_size,
            swa_window,
            tok_pos,
            ring_cap,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
        );
        enc.memoryBarrier();

        try self.encodeLinear(enc, scratch.attn_ctx, weights.w_o, null, scratch.sub_out, seq_len, cfg.d_model, q_dim);
        enc.memoryBarrier();

        try self.encodeResidualAdd(enc, input, scratch.sub_out, scratch.mid, seq_len * cfg.d_model);
        enc.memoryBarrier();

        try self.encodeRmsNorm(enc, scratch.mid, weights.ffn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();

        try self.encodeLinear(enc, scratch.normed, weights.w_gate, null, scratch.ffn_gate, seq_len, cfg.d_ff, cfg.d_model);
        try self.encodeLinear(enc, scratch.normed, weights.w_up, null, scratch.ffn_up, seq_len, cfg.d_ff, cfg.d_model);
        enc.memoryBarrier();

        try self.encodeSiluMul(enc, scratch.ffn_gate, scratch.ffn_up, scratch.ffn_gate, seq_len * cfg.d_ff);
        enc.memoryBarrier();

        try self.encodeLinear(enc, scratch.ffn_gate, weights.w_down, null, scratch.sub_out, seq_len, cfg.d_model, cfg.d_ff);
        enc.memoryBarrier();

        try self.encodeResidualAdd(enc, scratch.mid, scratch.sub_out, out, seq_len * cfg.d_model);
        enc.memoryBarrier();
    }

    /// Encodes causal Lightning Indexer ReLU-dot routing scores (`lightning_indexer_scores_f32`, ADR-0007).
    pub fn encodeLightningIndexerScores(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k: BufferSlice,
        w_head: BufferSlice,
        out_scores: BufferSlice,
        q_len: usize,
        k_len: usize,
        q_pos_offset: usize,
        n_heads: usize,
        head_dim: usize,
        out_stride: usize,
    ) MetalError!void {
        if (q_len == 0 or k_len == 0) return;
        if (n_heads == 0 or head_dim == 0 or out_stride < k_len) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = LightningIndexerParams{
            .q_len = try checkedU32(q_len),
            .k_len = try checkedU32(k_len),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = scale,
            .out_stride = try checkedU32(out_stride),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(k_len)), 16);
        const tg_y: u64 = @min(@as(u64, @intCast(q_len)), 16);
        try enc.dispatchThreads(
            &self.lightning_indexer_scores_f32,
            .{ @intCast(k_len), @intCast(q_len), 1 },
            .{ tg_x, tg_y, 1 },
            &.{
                q.binding(0),
                k.binding(1),
                w_head.binding(2),
                out_scores.binding(3),
            },
            &.{BytesBinding.fromValue(LightningIndexerParams, &params, 4)},
        );
    }

    /// Encodes 2-stage GPU greedy argmax (`logits[0..count] -> out_tok[0]`) with exact lowest-ID
    /// tie-breaking and non-finite detection (`0xFFFFFFFF` sentinel).
    /// Inserts the required memory barrier between stage 1 and stage 2.
    pub fn encodeArgmax(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        block_vals: BufferSlice,
        block_idxs: BufferSlice,
        out_tok: BufferSlice,
        count: usize,
    ) MetalError!void {
        return self.encodeArgmaxBatched(enc, logits, block_vals, block_idxs, out_tok, 1, count);
    }

    /// Encodes batched 2-stage GPU greedy argmax (`logits[rows, count] -> out_tok[rows]`) in 2
    /// total dispatches with exact lowest-ID tie-breaking and non-finite detection (`0xFFFFFFFF`).
    /// `block_vals` and `block_idxs` must hold at least `rows * ARGMAX_MAX_BLOCKS` elements.
    pub fn encodeArgmaxBatched(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        block_vals: BufferSlice,
        block_idxs: BufferSlice,
        out_tok: BufferSlice,
        rows: usize,
        count: usize,
    ) MetalError!void {
        if (rows == 0) return;
        if (count == 0) return error.InvalidThreadgroupSize;
        const num_blocks: usize = @min(ARGMAX_MAX_BLOCKS, @max(@as(usize, 1), (count + 255) / 256));
        const params = ArgmaxParams{
            .count = try checkedU32(count),
            .num_blocks = try checkedU32(num_blocks),
        };

        try enc.dispatchThreadgroups(
            &self.argmax_stage1_f32,
            .{ @intCast(num_blocks), @intCast(rows), 1 },
            .{ 256, 1, 1 },
            &.{ logits.binding(0), block_vals.binding(1), block_idxs.binding(2) },
            &.{BytesBinding.fromValue(ArgmaxParams, &params, 3)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.argmax_stage2_f32,
            .{ 1, @intCast(rows), 1 },
            .{ 64, 1, 1 },
            &.{ block_vals.binding(0), block_idxs.binding(1), out_tok.binding(2) },
            &.{BytesBinding.fromValue(ArgmaxParams, &params, 3)},
        );
    }

    /// Encodes fused residual add + RMSNorm (`out_sum = a + b`, `out_normed = rmsnorm(out_sum)`).
    pub fn encodeResidualAddRmsNorm(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        a: BufferSlice,
        b: BufferSlice,
        weight: BufferSlice,
        out_sum: BufferSlice,
        out_normed: BufferSlice,
        rows: usize,
        dim: usize,
        eps: f32,
    ) MetalError!void {
        if (rows == 0) return;
        if (dim == 0) return error.InvalidThreadgroupSize;
        const params = RmsNormParams{
            .rows = try checkedU32(rows),
            .dim = try checkedU32(dim),
            .eps = eps,
        };
        const simd_w: u64 = @max(@as(u64, 1), self.residual_add_rmsnorm_f32.thread_execution_width);
        const max_tg: u64 = @min(@as(u64, 256), self.residual_add_rmsnorm_f32.max_total_threads_per_threadgroup);
        const aligned_dim = divCeilU64(@intCast(dim), simd_w) * simd_w;
        const tg_x: u64 = @min(max_tg, @max(simd_w, aligned_dim));
        try enc.dispatchThreadgroups(
            &self.residual_add_rmsnorm_f32,
            .{ @intCast(rows), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ a.binding(0), b.binding(1), weight.binding(2), out_sum.binding(3), out_normed.binding(4) },
            &.{BytesBinding.fromValue(RmsNormParams, &params, 5)},
        );
    }

    /// Encodes fused RMSNorm + FP16 cast for W8A16 NAX prefill.
    pub fn encodeRmsNormToF16(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        weight: BufferSlice,
        out_f16: BufferSlice,
        rows: usize,
        dim: usize,
        eps: f32,
    ) MetalError!void {
        if (rows == 0) return;
        if (dim == 0) return error.InvalidThreadgroupSize;
        const params = RmsNormParams{
            .rows = try checkedU32(rows),
            .dim = try checkedU32(dim),
            .eps = eps,
        };
        const simd_w: u64 = @max(@as(u64, 1), self.rmsnorm_f32_to_f16.thread_execution_width);
        const max_tg: u64 = @min(@as(u64, 256), self.rmsnorm_f32_to_f16.max_total_threads_per_threadgroup);
        const aligned_dim = divCeilU64(@intCast(dim), simd_w) * simd_w;
        const tg_x: u64 = @min(max_tg, @max(simd_w, aligned_dim));
        try enc.dispatchThreadgroups(
            &self.rmsnorm_f32_to_f16,
            .{ @intCast(rows), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), weight.binding(1), out_f16.binding(2) },
            &.{BytesBinding.fromValue(RmsNormParams, &params, 3)},
        );
    }

    /// Encodes fused residual add (FP32) + RMSNorm + FP16 cast for W8A16 NAX prefill.
    pub fn encodeResidualAddRmsNormToF16(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        a: BufferSlice,
        b: BufferSlice,
        weight: BufferSlice,
        out_sum: BufferSlice,
        out_normed_f16: BufferSlice,
        rows: usize,
        dim: usize,
        eps: f32,
    ) MetalError!void {
        if (rows == 0) return;
        if (dim == 0) return error.InvalidThreadgroupSize;
        const params = RmsNormParams{
            .rows = try checkedU32(rows),
            .dim = try checkedU32(dim),
            .eps = eps,
        };
        const simd_w: u64 = @max(@as(u64, 1), self.residual_add_rmsnorm_f32_to_f16.thread_execution_width);
        const max_tg: u64 = @min(@as(u64, 256), self.residual_add_rmsnorm_f32_to_f16.max_total_threads_per_threadgroup);
        const aligned_dim = divCeilU64(@intCast(dim), simd_w) * simd_w;
        const tg_x: u64 = @min(max_tg, @max(simd_w, aligned_dim));
        try enc.dispatchThreadgroups(
            &self.residual_add_rmsnorm_f32_to_f16,
            .{ @intCast(rows), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ a.binding(0), b.binding(1), weight.binding(2), out_sum.binding(3), out_normed_f16.binding(4) },
            &.{BytesBinding.fromValue(RmsNormParams, &params, 5)},
        );
    }

    /// Encodes fused SwiGLU gating + FP16 cast (`out_f16 = half(silu(gate) * up)`).
    pub fn encodeSiluMulToF16(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        gate: BufferSlice,
        up: BufferSlice,
        out_f16: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = ElementwiseParams{ .count = try checkedU32(count) };
        const tg_x: u64 = @min(@as(u64, @intCast(count)), @min(@as(u64, 256), self.silu_mul_f32_to_f16.max_total_threads_per_threadgroup));
        try enc.dispatchThreads(
            &self.silu_mul_f32_to_f16,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ gate.binding(0), up.binding(1), out_f16.binding(2) },
            &.{BytesBinding.fromValue(ElementwiseParams, &params, 3)},
        );
    }

    /// Encodes fused Q/K RoPE + SWA ring KV append in ONE dispatch.
    pub fn encodeRopeQkSwaRingAppend(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_pos_offset: usize,
        start_tok_pos: usize,
        ring_cap: usize,
        rope_theta: f32,
    ) MetalError!void {
        return self.encodeRopeQkSwaRingAppendWithStride(
            enc,
            q,
            k_in,
            v_in,
            k_ring,
            v_ring,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_pos_offset,
            start_tok_pos,
            ring_cap,
            rope_theta,
            1.0,
        );
    }

    pub fn encodeRopeQkSwaRingAppendWithStride(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_pos_offset: usize,
        start_tok_pos: usize,
        ring_cap: usize,
        rope_theta: f32,
        rope_stride: f32,
    ) MetalError!void {
        return self.encodeRopeQkSwaRingAppendPartial(
            enc,
            q,
            k_in,
            v_in,
            k_ring,
            v_ring,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            head_dim,
            rope_pos_offset,
            start_tok_pos,
            ring_cap,
            rope_theta,
            rope_stride,
        );
    }

    /// Encodes fused Q/K partial RoPE (`[0..rotary_dim)`) + SWA ring KV append in ONE dispatch.
    pub fn encodeRopeQkSwaRingAppendPartial(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_pos_offset: usize,
        start_tok_pos: usize,
        ring_cap: usize,
        rope_theta: f32,
        rope_stride: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const eff_rot: usize = if (rotary_dim == 0 or rotary_dim >= head_dim) head_dim else rotary_dim;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (head_dim % 2) != 0 or (eff_rot % 2) != 0 or ring_cap == 0) {
            return error.InvalidThreadgroupSize;
        }
        const params = RopeQkKvParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .rope_pos_offset = try checkedU32(rope_pos_offset),
            .kv_pos_offset = try checkedU32(start_tok_pos),
            .kv_cap = try checkedU32(ring_cap),
            .rope_theta = rope_theta,
            .rope_stride = rope_stride,
            .rotary_dim = try checkedU32(eff_rot),
        };
        const half_dim: u64 = @intCast(head_dim / 2);
        const total_heads: u64 = @intCast(n_heads + n_kv_heads);
        const tg_x: u64 = @min(half_dim, @as(u64, 64));
        const tg_y: u64 = @min(total_heads, @as(u64, 4));
        try enc.dispatchThreads(
            &self.rope_qk_swa_ring_append_f32,
            .{ half_dim, total_heads, @intCast(seq_len) },
            .{ tg_x, tg_y, 1 },
            &.{ q.binding(0), k_in.binding(1), v_in.binding(2), k_ring.binding(3), v_ring.binding(4) },
            &.{BytesBinding.fromValue(RopeQkKvParams, &params, 5)},
        );
    }

    /// Encodes fused Q/K RoPE + linear FP32 KV cache append in ONE dispatch.
    pub fn encodeRopeQkKvAppend(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_pos_offset: usize,
        cache_offset: usize,
        max_seq: usize,
        rope_theta: f32,
    ) MetalError!void {
        return self.encodeRopeQkKvAppendWithStride(
            enc,
            q,
            k_in,
            v_in,
            k_cache,
            v_cache,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_pos_offset,
            cache_offset,
            max_seq,
            rope_theta,
            1.0,
        );
    }

    pub fn encodeRopeQkKvAppendWithStride(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_pos_offset: usize,
        cache_offset: usize,
        max_seq: usize,
        rope_theta: f32,
        rope_stride: f32,
    ) MetalError!void {
        return self.encodeRopeQkKvAppendPartial(
            enc,
            q,
            k_in,
            v_in,
            k_cache,
            v_cache,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            head_dim,
            rope_pos_offset,
            cache_offset,
            max_seq,
            rope_theta,
            rope_stride,
        );
    }

    /// Encodes fused Q/K partial RoPE (`[0..rotary_dim)`) + linear token-major FP32 KV cache append in ONE dispatch.
    pub fn encodeRopeQkKvAppendPartial(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_pos_offset: usize,
        cache_offset: usize,
        max_seq: usize,
        rope_theta: f32,
        rope_stride: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const eff_rot: usize = if (rotary_dim == 0 or rotary_dim >= head_dim) head_dim else rotary_dim;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (head_dim % 2) != 0 or (eff_rot % 2) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const params = RopeQkKvParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .rope_pos_offset = try checkedU32(rope_pos_offset),
            .kv_pos_offset = try checkedU32(cache_offset),
            .kv_cap = try checkedU32(max_seq),
            .rope_theta = rope_theta,
            .rope_stride = rope_stride,
            .rotary_dim = try checkedU32(eff_rot),
        };
        const half_dim: u64 = @intCast(head_dim / 2);
        const total_heads: u64 = @intCast(n_heads + n_kv_heads);
        const tg_x: u64 = @min(half_dim, @as(u64, 64));
        const tg_y: u64 = @min(total_heads, @as(u64, 4));
        try enc.dispatchThreads(
            &self.rope_qk_kv_append_f32,
            .{ half_dim, total_heads, @intCast(seq_len) },
            .{ tg_x, tg_y, 1 },
            &.{ q.binding(0), k_in.binding(1), v_in.binding(2), k_cache.binding(3), v_cache.binding(4) },
            &.{BytesBinding.fromValue(RopeQkKvParams, &params, 5)},
        );
    }

    /// Encodes fused Q/K RoPE + linear symmetric INT8 KV cache append in ONE dispatch.
    pub fn encodeRopeQkKvAppendI8(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_cache_i8: BufferSlice,
        v_cache_i8: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_pos_offset: usize,
        cache_offset: usize,
        max_seq: usize,
        rope_theta: f32,
    ) MetalError!void {
        return self.encodeRopeQkKvAppendI8WithStride(
            enc,
            q,
            k_in,
            v_in,
            k_cache_i8,
            v_cache_i8,
            k_scales,
            v_scales,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_pos_offset,
            cache_offset,
            max_seq,
            rope_theta,
            1.0,
        );
    }

    pub fn encodeRopeQkKvAppendI8WithStride(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_cache_i8: BufferSlice,
        v_cache_i8: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_pos_offset: usize,
        cache_offset: usize,
        max_seq: usize,
        rope_theta: f32,
        rope_stride: f32,
    ) MetalError!void {
        return self.encodeRopeQkKvAppendI8Partial(
            enc,
            q,
            k_in,
            v_in,
            k_cache_i8,
            v_cache_i8,
            k_scales,
            v_scales,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            head_dim,
            rope_pos_offset,
            cache_offset,
            max_seq,
            rope_theta,
            rope_stride,
        );
    }

    /// Encodes fused Q/K partial RoPE (`[0..rotary_dim)`) + linear token-major symmetric INT8 KV cache append in ONE dispatch.
    pub fn encodeRopeQkKvAppendI8Partial(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_cache_i8: BufferSlice,
        v_cache_i8: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_pos_offset: usize,
        cache_offset: usize,
        max_seq: usize,
        rope_theta: f32,
        rope_stride: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const eff_rot: usize = if (rotary_dim == 0 or rotary_dim >= head_dim) head_dim else rotary_dim;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (head_dim % 2) != 0 or (eff_rot % 2) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const simd_w: u64 = self.rope_qk_kv_append_i8_f32.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const params = RopeQkKvParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .rope_pos_offset = try checkedU32(rope_pos_offset),
            .kv_pos_offset = try checkedU32(cache_offset),
            .kv_cap = try checkedU32(max_seq),
            .rope_theta = rope_theta,
            .rope_stride = rope_stride,
            .rotary_dim = try checkedU32(eff_rot),
        };
        const total_heads: u64 = @intCast(n_heads + n_kv_heads);
        try enc.dispatchThreadgroups(
            &self.rope_qk_kv_append_i8_f32,
            .{ total_heads, @intCast(seq_len), 1 },
            .{ simd_w, 1, 1 },
            &.{
                q.binding(0),
                k_in.binding(1),
                v_in.binding(2),
                k_cache_i8.binding(3),
                v_cache_i8.binding(4),
                k_scales.binding(5),
                v_scales.binding(6),
            },
            &.{BytesBinding.fromValue(RopeQkKvParams, &params, 7)},
        );
    }

    /// Batched in-place Nyquist-clamped stride RoPE (`dir = +1.0` forward, `-1.0` backward).
    pub fn encodeBatchedRopeStride(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        batch_size: usize,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
        rope_stride: f32,
        dir: f32,
    ) MetalError!void {
        if (batch_size == 0 or seq_len == 0 or rope_stride <= 0.0) return;
        if (n_heads == 0 or head_dim == 0 or (head_dim % 2) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const params = BatchedRopeStrideParams{
            .batch_size = try checkedU32(batch_size),
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .pos_offset = try checkedU32(pos_offset),
            .rope_theta = rope_theta,
            .rope_stride = rope_stride,
            .dir = dir,
        };
        const half_dim: u64 = @intCast(head_dim / 2);
        const total_rows: u64 = @intCast(batch_size * seq_len);
        const tg_x: u64 = @min(half_dim, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.batched_rope_stride_f32,
            .{ half_dim, @intCast(n_heads), total_rows },
            .{ tg_x, tg_y, 1 },
            &.{data.binding(0)},
            &.{BytesBinding.fromValue(BatchedRopeStrideParams, &params, 1)},
        );
    }

    /// Encodes `dst[i] += alpha * src[i]` over `count` FP32 elements.
    pub fn encodeAxpy(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        dst: BufferSlice,
        src: BufferSlice,
        count: usize,
        alpha: f32,
    ) MetalError!void {
        if (count == 0) return;
        const params = AxpyParams{
            .count = try checkedU32(count),
            .alpha = alpha,
        };
        const tg: u64 = @min(@as(u64, @intCast(count)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.axpy_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg, 1, 1 },
            &.{ dst.binding(0), src.binding(1) },
            &.{BytesBinding.fromValue(AxpyParams, &params, 2)},
        );
    }

    /// Phase III (P3-G2): Summarizes `num_blocks` post-RoPE KV blocks into `(k_mean, v_mean, k_min, k_max)`.
    pub fn encodeSummarizeKvBlocksMinMax(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        k_src: BufferSlice,
        v_src: BufferSlice,
        k_mean: BufferSlice,
        v_mean: BufferSlice,
        k_min: BufferSlice,
        k_max: BufferSlice,
        start_tok_pos: usize,
        dst_block_offset: usize,
        num_blocks: usize,
        block_size: usize,
        ring_cap: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (num_blocks == 0 or block_size == 0) return;
        const kv_stride = n_kv_heads * head_dim;
        if (kv_stride == 0) return error.InvalidThreadgroupSize;
        const params = SummarizeKvBlocksParams{
            .start_tok_pos = try checkedU32(start_tok_pos),
            .dst_block_offset = try checkedU32(dst_block_offset),
            .num_blocks = try checkedU32(num_blocks),
            .block_size = try checkedU32(block_size),
            .ring_cap = try checkedU32(ring_cap),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(kv_stride)), @as(u64, 128));
        const tg_y: u64 = @min(@as(u64, @intCast(num_blocks)), @as(u64, 2));
        try enc.dispatchThreads(
            &self.summarize_kv_blocks_minmax_f32,
            .{ @intCast(kv_stride), @intCast(num_blocks), 1 },
            .{ tg_x, tg_y, 1 },
            &.{
                k_src.binding(0),
                v_src.binding(1),
                k_mean.binding(2),
                v_mean.binding(3),
                k_min.binding(4),
                k_max.binding(5),
            },
            &.{BytesBinding.fromValue(SummarizeKvBlocksParams, &params, 6)},
        );
    }

    /// Phase III (P3-G1/G2): Query-aware block scoring + per-head softmax + layer mass accumulation.
    /// `mode`: 0 = mean_key dot, 1 = QUEST minmax upper bound, 2 = QUEST hybrid, 3 = exact logsumexp mass oracle.
    pub fn encodeScoreBlocksQueryAware(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_a: BufferSlice,
        k_b: BufferSlice,
        raw_scores_scratch: BufferSlice,
        out_block_scores: BufferSlice,
        elig_blocks: usize,
        block_size: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        mode: u32,
        extra: f32,
        inv_temp: f32,
        layer_weight: f32,
        accumulate: bool,
    ) MetalError!void {
        if (elig_blocks == 0 or n_heads == 0 or n_kv_heads == 0 or head_dim == 0) return;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const raw_params = ScoreBlocksQueryParams{
            .elig_blocks = try checkedU32(elig_blocks),
            .block_size = try checkedU32(block_size),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .mode = mode,
            .scale = scale,
            .extra = extra,
        };
        try enc.dispatchThreadgroups(
            &self.score_blocks_query_raw_f32,
            .{ @intCast(elig_blocks), @intCast(n_heads), 1 },
            .{ 32, 1, 1 },
            &.{ q.binding(0), k_a.binding(1), k_b.binding(2), raw_scores_scratch.binding(3) },
            &.{BytesBinding.fromValue(ScoreBlocksQueryParams, &raw_params, 4)},
        );
        enc.memoryBarrier();

        const sm_params = SoftmaxAccumBlocksParams{
            .elig_blocks = try checkedU32(elig_blocks),
            .n_heads = try checkedU32(n_heads),
            .accumulate = if (accumulate) 1 else 0,
            .inv_temp = inv_temp,
            .layer_weight = layer_weight,
        };
        const tg_sm: u64 = @min(@as(u64, 256), self.softmax_head_block_scores_f32.max_total_threads_per_threadgroup);
        try enc.dispatchThreadgroups(
            &self.softmax_head_block_scores_f32,
            .{ @intCast(n_heads), 1, 1 },
            .{ tg_sm, 1, 1 },
            &.{raw_scores_scratch.binding(0)},
            &.{BytesBinding.fromValue(SoftmaxAccumBlocksParams, &sm_params, 1)},
        );
        enc.memoryBarrier();

        const tg_acc: u64 = @min(@as(u64, @intCast(elig_blocks)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.accum_block_probs_f32,
            .{ @intCast(elig_blocks), 1, 1 },
            .{ tg_acc, 1, 1 },
            &.{ raw_scores_scratch.binding(0), out_block_scores.binding(1) },
            &.{BytesBinding.fromValue(SoftmaxAccumBlocksParams, &sm_params, 2)},
        );
        enc.memoryBarrier();
    }

    /// Phase IV (P4-G4): Indexed 4-region One-Softmax Split-Attention SDPA over a disjoint hierarchical tree frontier.
    pub fn encodeCausalSdpaSwaRecallBgIndexed(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_pref: BufferSlice,
        v_pref: BufferSlice,
        k_recall: BufferSlice,
        v_recall: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_bg: BufferSlice,
        v_bg: BufferSlice,
        bg_log_w: BufferSlice,
        bg_node_ids: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        prefix_len: usize,
        recall_len: usize,
        bg_count: usize,
        chunk_size: usize,
        swa_window: usize,
        start_tok_pos: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = CausalSdpaSwaRecallBgParams{
            .q_len = try checkedU32(q_len),
            .prefix_len = try checkedU32(prefix_len),
            .recall_len = try checkedU32(recall_len),
            .bg_count = try checkedU32(bg_count),
            .chunk_size = try checkedU32(chunk_size),
            .swa_window = try checkedU32(swa_window),
            .start_tok_pos = try checkedU32(start_tok_pos),
            .ring_cap = try checkedU32(ring_cap),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = scale,
        };
        const tg_x: u64 = if (q_len == 1) 256 else 128;
        try enc.dispatchThreadgroups(
            &self.causal_sdpa_swa_recall_bg_indexed_f32,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ tg_x, 1, 1 },
            &.{
                q.binding(0),
                k_pref.binding(1),
                v_pref.binding(2),
                k_recall.binding(3),
                v_recall.binding(4),
                k_ring.binding(5),
                v_ring.binding(6),
                k_bg.binding(7),
                v_bg.binding(8),
                bg_log_w.binding(9),
                bg_node_ids.binding(10),
                out.binding(11),
            },
            &.{BytesBinding.fromValue(CausalSdpaSwaRecallBgParams, &params, 12)},
        );
    }

    /// Phase IV (P4-G3): Quantize `num_blocks` post-RoPE KV blocks to per-head-token INT8 at `dst_slots[b]`.
    pub fn encodeQuantizeKvBlocksI8(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        k_src: BufferSlice,
        v_src: BufferSlice,
        dst_slots: BufferSlice,
        k_i8: BufferSlice,
        v_i8: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        start_tok_pos: usize,
        num_blocks: usize,
        block_size: usize,
        ring_cap: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        return self.encodeQuantizeKvBlocksI8Checked(
            enc,
            k_src,
            v_src,
            dst_slots,
            k_i8,
            v_i8,
            k_scales,
            v_scales,
            start_tok_pos,
            num_blocks,
            block_size,
            ring_cap,
            n_kv_heads,
            head_dim,
            0,
        );
    }

    /// Bounds-checked variant: skips sentinel `0xFFFFFFFF` entries and any `dst_slot >= dst_slot_cap` when `dst_slot_cap > 0`.
    pub fn encodeQuantizeKvBlocksI8Checked(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        k_src: BufferSlice,
        v_src: BufferSlice,
        dst_slots: BufferSlice,
        k_i8: BufferSlice,
        v_i8: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        start_tok_pos: usize,
        num_blocks: usize,
        block_size: usize,
        ring_cap: usize,
        n_kv_heads: usize,
        head_dim: usize,
        dst_slot_cap: usize,
    ) MetalError!void {
        if (num_blocks == 0 or block_size == 0) return;
        const params = QuantizeKvBlocksI8Params{
            .start_tok_pos = try checkedU32(start_tok_pos),
            .num_blocks = try checkedU32(num_blocks),
            .block_size = try checkedU32(block_size),
            .ring_cap = try checkedU32(ring_cap),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .dst_slot_cap = try checkedU32(dst_slot_cap),
        };
        try enc.dispatchThreadgroups(
            &self.quantize_kv_blocks_i8_f32,
            .{ @intCast(n_kv_heads), @intCast(num_blocks * block_size), 1 },
            .{ 32, 1, 1 },
            &.{
                k_src.binding(0),
                v_src.binding(1),
                dst_slots.binding(2),
                k_i8.binding(3),
                v_i8.binding(4),
                k_scales.binding(5),
                v_scales.binding(6),
            },
            &.{BytesBinding.fromValue(QuantizeKvBlocksI8Params, &params, 7)},
        );
    }

    /// Phase IV (P4-G3): Dequantize `num_blocks` selected INT8 KV blocks from `src_slots` to `dst_slots` in FP32 `recall_kv`.
    pub fn encodeDequantizeKvBlocksI8ToF32(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        k_i8: BufferSlice,
        v_i8: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        src_slots: BufferSlice,
        dst_slots: BufferSlice,
        k_dst: BufferSlice,
        v_dst: BufferSlice,
        num_blocks: usize,
        block_size: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (num_blocks == 0 or block_size == 0) return;
        const kv_stride = n_kv_heads * head_dim;
        const total_rows = num_blocks * block_size;
        const params = DequantizeKvBlocksI8Params{
            .num_blocks = try checkedU32(num_blocks),
            .block_size = try checkedU32(block_size),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(kv_stride)), 128);
        const tg_y: u64 = @min(@as(u64, @intCast(total_rows)), 2);
        try enc.dispatchThreads(
            &self.dequantize_kv_blocks_i8_to_f32,
            .{ @intCast(kv_stride), @intCast(total_rows), 1 },
            .{ tg_x, tg_y, 1 },
            &.{
                k_i8.binding(0),
                v_i8.binding(1),
                k_scales.binding(2),
                v_scales.binding(3),
                src_slots.binding(4),
                dst_slots.binding(5),
                k_dst.binding(6),
                v_dst.binding(7),
            },
            &.{BytesBinding.fromValue(DequantizeKvBlocksI8Params, &params, 8)},
        );
    }

    /// Phase V (P5-G1): Memory-bounded online-softmax tiled causal dense SDPA over
    /// `[ephemeral chunk prefix R_1 | all causal candidate tokens 0..p]`.
    /// Never materializes a `T x T` logits matrix (uses 16 KiB TG SRAM per 8-query block).
    pub fn encodeCausalSdpaDensePrefixTiled(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_pref: BufferSlice,
        v_pref: BufferSlice,
        k_all: BufferSlice,
        v_all: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        prefix_len: usize,
        chunk_size: usize,
        start_tok_pos: usize,
        start_chunk_idx: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        if (prefix_len > 0 and chunk_size == 0) return error.InvalidThreadgroupSize;
        if (self.causal_sdpa_dense_prefix_tiled_f32.max_total_threads_per_threadgroup < 256) {
            return error.InvalidThreadgroupSize;
        }

        const params = CausalSdpaDensePrefixParams{
            .q_len = try checkedU32(q_len),
            .prefix_len = try checkedU32(prefix_len),
            .chunk_size = try checkedU32(@max(chunk_size, 1)),
            .start_tok_pos = try checkedU32(start_tok_pos),
            .start_chunk_idx = try checkedU32(start_chunk_idx),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };

        const q_blocks = divCeilU64(@intCast(q_len), 8);
        try enc.dispatchThreadgroups(
            &self.causal_sdpa_dense_prefix_tiled_f32,
            .{ @intCast(n_heads), q_blocks, 1 },
            .{ 256, 1, 1 },
            &.{
                q.binding(0),
                k_pref.binding(1),
                v_pref.binding(2),
                k_all.binding(3),
                v_all.binding(4),
                out.binding(5),
            },
            &.{BytesBinding.fromValue(CausalSdpaDensePrefixParams, &params, 6)},
        );
    }

    /// Phase V (P5-G2): Batched causal group-frontier 4-region one-softmax SDPA.
    /// Attends with ONE global FP32 online-softmax normalization over:
    /// `[ephemeral prefix | exact historical recalls | disjoint bg summaries | bridge + in-group causal tokens [h, t]]`.
    pub fn encodeCausalSdpaGroupFrontier(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_pref: BufferSlice,
        v_pref: BufferSlice,
        k_recall: BufferSlice,
        v_recall: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_bg: BufferSlice,
        v_bg: BufferSlice,
        bg_log_w: BufferSlice,
        bg_node_ids: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        prefix_len: usize,
        recall_len: usize,
        bg_count: usize,
        chunk_size: usize,
        start_chunk_idx: usize,
        start_tok_pos: usize,
        hist_boundary: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        if (prefix_len > 0 and chunk_size == 0) return error.InvalidThreadgroupSize;
        const params = CausalSdpaGroupFrontierParams{
            .q_len = try checkedU32(q_len),
            .prefix_len = try checkedU32(prefix_len),
            .recall_len = try checkedU32(recall_len),
            .bg_count = try checkedU32(bg_count),
            .chunk_size = try checkedU32(@max(chunk_size, 1)),
            .start_chunk_idx = try checkedU32(start_chunk_idx),
            .start_tok_pos = try checkedU32(start_tok_pos),
            .hist_boundary = try checkedU32(hist_boundary),
            .ring_cap = try checkedU32(ring_cap),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        const tg_x: u64 = if (q_len == 1) 256 else 128;
        try enc.dispatchThreadgroups(
            &self.causal_sdpa_group_frontier_f32,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ tg_x, 1, 1 },
            &.{
                q.binding(0),
                k_pref.binding(1),
                v_pref.binding(2),
                k_recall.binding(3),
                v_recall.binding(4),
                k_ring.binding(5),
                v_ring.binding(6),
                k_bg.binding(7),
                v_bg.binding(8),
                bg_log_w.binding(9),
                bg_node_ids.binding(10),
                out.binding(11),
            },
            &.{BytesBinding.fromValue(CausalSdpaGroupFrontierParams, &params, 12)},
        );
    }

    /// Phase VI (P6-G2): Builds certified outward-rounded INT8 block or sub-block key extrema.
    pub fn encodeBuildKvExtremaI8(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        k_src: BufferSlice,
        k_min_i8: BufferSlice,
        k_max_i8: BufferSlice,
        extrema_scales: BufferSlice,
        start_tok_pos: usize,
        dst_block_offset: usize,
        num_blocks: usize,
        block_size: usize,
        subblock_count: usize,
        ring_cap: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (num_blocks == 0) return;
        if (n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or block_size == 0 or
            (subblock_count != 1 and subblock_count != 2) or (block_size % subblock_count) != 0)
        {
            return error.InvalidThreadgroupSize;
        }
        const params = BuildKvExtremaI8Params{
            .start_tok_pos = try checkedU32(start_tok_pos),
            .dst_block_offset = try checkedU32(dst_block_offset),
            .num_blocks = try checkedU32(num_blocks),
            .block_size = try checkedU32(block_size),
            .subblock_count = try checkedU32(subblock_count),
            .ring_cap = try checkedU32(ring_cap),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
        };
        try enc.dispatchThreadgroups(
            &self.build_kv_extrema_i8_f32,
            .{ @intCast(n_kv_heads), @intCast(num_blocks * subblock_count), 1 },
            .{ 32, 1, 1 },
            &.{
                k_src.binding(0),
                k_min_i8.binding(1),
                k_max_i8.binding(2),
                extrema_scales.binding(3),
            },
            &.{BytesBinding.fromValue(BuildKvExtremaI8Params, &params, 4)},
        );
    }

    /// Phase VI (P6-G2): Stage-1 per-head certified INT8 extrema log-mass upper bound scoring.
    pub fn encodeP6Stage1ScoreExtremaI8(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_min_i8: BufferSlice,
        k_max_i8: BufferSlice,
        extrema_scales: BufferSlice,
        out_stage1_scores: BufferSlice,
        elig_blocks: usize,
        block_size: usize,
        subblock_count: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (elig_blocks == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or
            (n_heads % n_kv_heads) != 0 or block_size == 0 or
            (subblock_count != 1 and subblock_count != 2) or (block_size % subblock_count) != 0)
        {
            return error.InvalidThreadgroupSize;
        }
        if (self.p6_stage1_score_extrema_i8_f32.max_total_threads_per_threadgroup < 128) {
            return error.InvalidThreadgroupSize;
        }
        const params = P6Stage1ScoreExtremaParams{
            .elig_blocks = try checkedU32(elig_blocks),
            .block_size = try checkedU32(block_size),
            .subblock_count = try checkedU32(subblock_count),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        try enc.dispatchThreadgroups(
            &self.p6_stage1_score_extrema_i8_f32,
            .{ divCeilU64(@intCast(elig_blocks), 4), @intCast(n_kv_heads), 1 },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_min_i8.binding(1),
                k_max_i8.binding(2),
                extrema_scales.binding(3),
                out_stage1_scores.binding(4),
            },
            &.{BytesBinding.fromValue(P6Stage1ScoreExtremaParams, &params, 5)},
        );
    }

    /// Phase VI (P6-G2): Stage-1 head-normalized shortlist selection (top-L, sink pinning, optional block mask).
    pub fn encodeP6Stage1SelectShortlist(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        stage1_head_scores: BufferSlice,
        block_to_ckv_slot: BufferSlice,
        block_mask: BufferSlice,
        scratch_prio: BufferSlice,
        out_shortlist_blocks: BufferSlice,
        out_shortlist_slots: BufferSlice,
        out_shortlist_count: BufferSlice,
        elig_blocks: usize,
        n_heads: usize,
        shortlist_cap: usize,
        pin_sink_blocks: usize,
        has_block_mask: bool,
    ) MetalError!void {
        return self.encodeP6Stage1SelectShortlistSticky(
            enc,
            stage1_head_scores,
            block_to_ckv_slot,
            block_mask,
            scratch_prio,
            out_shortlist_blocks,
            out_shortlist_slots,
            out_shortlist_count,
            block_mask,
            elig_blocks,
            n_heads,
            shortlist_cap,
            pin_sink_blocks,
            has_block_mask,
            false,
            0.0,
        );
    }

    /// Phase VI (P6-G2 Wave 7C): Stage-1 head-normalized shortlist selection with optional sticky score boost.
    pub fn encodeP6Stage1SelectShortlistSticky(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        stage1_head_scores: BufferSlice,
        block_to_ckv_slot: BufferSlice,
        block_mask: BufferSlice,
        scratch_prio: BufferSlice,
        out_shortlist_blocks: BufferSlice,
        out_shortlist_slots: BufferSlice,
        out_shortlist_count: BufferSlice,
        sticky_scores: BufferSlice,
        elig_blocks: usize,
        n_heads: usize,
        shortlist_cap: usize,
        pin_sink_blocks: usize,
        has_block_mask: bool,
        use_sticky: bool,
        sticky_gamma: f32,
    ) MetalError!void {
        return self.encodeP6Stage1SelectShortlistStickyXlayer(
            enc,
            stage1_head_scores,
            block_to_ckv_slot,
            block_mask,
            scratch_prio,
            out_shortlist_blocks,
            out_shortlist_slots,
            out_shortlist_count,
            sticky_scores,
            sticky_scores,
            elig_blocks,
            n_heads,
            shortlist_cap,
            pin_sink_blocks,
            has_block_mask,
            use_sticky,
            sticky_gamma,
            false,
            false,
            0.0,
        );
    }

    /// Phase VI (P6-G2 Wave 8C-H1): Stage-1 head-normalized shortlist selection with optional
    /// per-layer sticky boost AND strictly causal forward cross-layer sticky boost.
    pub fn encodeP6Stage1SelectShortlistStickyXlayer(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        stage1_head_scores: BufferSlice,
        block_to_ckv_slot: BufferSlice,
        block_mask: BufferSlice,
        scratch_prio: BufferSlice,
        out_shortlist_blocks: BufferSlice,
        out_shortlist_slots: BufferSlice,
        out_shortlist_count: BufferSlice,
        sticky_scores: BufferSlice,
        xlayer_sticky_scores: BufferSlice,
        elig_blocks: usize,
        n_heads: usize,
        shortlist_cap: usize,
        pin_sink_blocks: usize,
        has_block_mask: bool,
        use_sticky: bool,
        sticky_gamma: f32,
        use_xlayer: bool,
        xlayer_pre_decayed: bool,
        xlayer_alpha: f32,
    ) MetalError!void {
        return self.encodeP6Stage1SelectShortlistStickyXlayerOpts(
            enc,
            stage1_head_scores,
            block_to_ckv_slot,
            block_mask,
            scratch_prio,
            out_shortlist_blocks,
            out_shortlist_slots,
            out_shortlist_count,
            sticky_scores,
            xlayer_sticky_scores,
            elig_blocks,
            n_heads,
            shortlist_cap,
            pin_sink_blocks,
            has_block_mask,
            use_sticky,
            sticky_gamma,
            use_xlayer,
            xlayer_pre_decayed,
            xlayer_alpha,
            false,
            shortlist_cap,
        );
    }

    /// Phase VII (G3 §5.1 Axis A): Stage-1 shortlist selection with optional resident backfill
    /// up to `shortlist_cap` residents while retaining original evicted shortlist entries in `0..max_out_cap`.
    pub fn encodeP6Stage1SelectShortlistStickyXlayerOpts(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        stage1_head_scores: BufferSlice,
        block_to_ckv_slot: BufferSlice,
        block_mask: BufferSlice,
        scratch_prio: BufferSlice,
        out_shortlist_blocks: BufferSlice,
        out_shortlist_slots: BufferSlice,
        out_shortlist_count: BufferSlice,
        sticky_scores: BufferSlice,
        xlayer_sticky_scores: BufferSlice,
        elig_blocks: usize,
        n_heads: usize,
        shortlist_cap: usize,
        pin_sink_blocks: usize,
        has_block_mask: bool,
        use_sticky: bool,
        sticky_gamma: f32,
        use_xlayer: bool,
        xlayer_pre_decayed: bool,
        xlayer_alpha: f32,
        shortlist_resident_backfill: bool,
        max_out_cap: usize,
    ) MetalError!void {
        if (n_heads == 0 or n_heads > 64 or shortlist_cap > 256 or max_out_cap > 256) {
            return error.InvalidThreadgroupSize;
        }
        if (self.p6_stage1_select_shortlist_f32.max_total_threads_per_threadgroup < 256) {
            return error.InvalidThreadgroupSize;
        }
        const params = P6Stage1ShortlistParams{
            .elig_blocks = try checkedU32(elig_blocks),
            .n_heads = try checkedU32(n_heads),
            .shortlist_cap = try checkedU32(shortlist_cap),
            .pin_sink_blocks = try checkedU32(pin_sink_blocks),
            .has_block_mask = if (has_block_mask) 1 else 0,
            .use_sticky = if (use_sticky) 1 else 0,
            .sticky_gamma = sticky_gamma,
            .use_xlayer = if (use_xlayer) 1 else 0,
            .xlayer_pre_decayed = if (xlayer_pre_decayed) 1 else 0,
            .xlayer_alpha = xlayer_alpha,
            .shortlist_resident_backfill = if (shortlist_resident_backfill) 1 else 0,
            .max_out_cap = try checkedU32(max_out_cap),
        };
        try enc.dispatchThreadgroups(
            &self.p6_stage1_select_shortlist_f32,
            .{ 1, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                stage1_head_scores.binding(0),
                block_to_ckv_slot.binding(1),
                block_mask.binding(2),
                scratch_prio.binding(3),
                out_shortlist_blocks.binding(4),
                out_shortlist_slots.binding(5),
                out_shortlist_count.binding(6),
                sticky_scores.binding(7),
                xlayer_sticky_scores.binding(8),
            },
            &.{BytesBinding.fromValue(P6Stage1ShortlistParams, &params, 9)},
        );
    }

    /// Phase VI (P6-G2): Stage-2 exact token-level post-RoPE logsumexp directly over resident `compressed_kv_i8`.
    pub fn encodeP6Stage2ScoreShortlistCkvI8(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_i8: BufferSlice,
        k_scales: BufferSlice,
        stage1_head_scores: BufferSlice,
        shortlist_blocks: BufferSlice,
        shortlist_slots: BufferSlice,
        shortlist_count_buf: BufferSlice,
        out_stage2_head_scores: BufferSlice,
        elig_blocks: usize,
        max_shortlist_stride: usize,
        block_size: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        evicted_slack_bias: f32,
    ) MetalError!void {
        if (max_shortlist_stride == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or
            (n_heads % n_kv_heads) != 0 or block_size == 0)
        {
            return error.InvalidThreadgroupSize;
        }
        const params = P6Stage2ScoreCkvI8Params{
            .elig_blocks = try checkedU32(elig_blocks),
            .max_shortlist_stride = try checkedU32(max_shortlist_stride),
            .block_size = try checkedU32(block_size),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .evicted_slack_bias = evicted_slack_bias,
        };
        try enc.dispatchThreadgroups(
            &self.p6_stage2_score_shortlist_ckv_i8_f32,
            .{ @intCast(max_shortlist_stride), @intCast(n_kv_heads), 1 },
            .{ 32, 1, 1 },
            &.{
                q.binding(0),
                k_i8.binding(1),
                k_scales.binding(2),
                stage1_head_scores.binding(3),
                shortlist_blocks.binding(4),
                shortlist_slots.binding(5),
                shortlist_count_buf.binding(6),
                out_stage2_head_scores.binding(7),
            },
            &.{BytesBinding.fromValue(P6Stage2ScoreCkvI8Params, &params, 8)},
        );
    }

    /// Phase VI (P6-G2): Head-normalized capped-submodular top-K selection with sink pinning,
    /// optional budgeted adaptive-K, ascending sort, and selected-block bitset emission.
    pub fn encodeP6SelectSubmodularTopK(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        stage2_head_scores: BufferSlice,
        shortlist_blocks: BufferSlice,
        shortlist_slots: BufferSlice,
        shortlist_count_buf: BufferSlice,
        head_weights: BufferSlice,
        out_selected_blocks: BufferSlice,
        out_selected_slots: BufferSlice,
        out_router_meta: BufferSlice,
        out_selected_bitset: BufferSlice,
        elig_blocks: usize,
        max_shortlist_stride: usize,
        n_heads: usize,
        k_min: usize,
        k_max: usize,
        pin_sink_blocks: usize,
        use_head_weights: bool,
        require_resident: bool,
        write_bitset: bool,
        inv_temp: f32,
        submodular_tau: f32,
        adaptive_thresh: f32,
    ) MetalError!void {
        return self.encodeP6SelectSubmodularTopKSticky(
            enc,
            stage2_head_scores,
            shortlist_blocks,
            shortlist_slots,
            shortlist_count_buf,
            head_weights,
            out_selected_blocks,
            out_selected_slots,
            out_router_meta,
            out_selected_bitset,
            head_weights,
            elig_blocks,
            max_shortlist_stride,
            n_heads,
            k_min,
            k_max,
            pin_sink_blocks,
            use_head_weights,
            require_resident,
            write_bitset,
            false,
            inv_temp,
            submodular_tau,
            adaptive_thresh,
            0.0,
            0.0,
        );
    }

    /// Phase VI (P6-G2 Wave 7C): Head-normalized capped-submodular top-K selection with optional
    /// strictly causal sticky score persistence (`F_tau^sticky(S)` + post-loop decay/max update).
    pub fn encodeP6SelectSubmodularTopKSticky(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        stage2_head_scores: BufferSlice,
        shortlist_blocks: BufferSlice,
        shortlist_slots: BufferSlice,
        shortlist_count_buf: BufferSlice,
        head_weights: BufferSlice,
        out_selected_blocks: BufferSlice,
        out_selected_slots: BufferSlice,
        out_router_meta: BufferSlice,
        out_selected_bitset: BufferSlice,
        sticky_scores: BufferSlice,
        elig_blocks: usize,
        max_shortlist_stride: usize,
        n_heads: usize,
        k_min: usize,
        k_max: usize,
        pin_sink_blocks: usize,
        use_head_weights: bool,
        require_resident: bool,
        write_bitset: bool,
        use_sticky: bool,
        inv_temp: f32,
        submodular_tau: f32,
        adaptive_thresh: f32,
        sticky_gamma: f32,
        sticky_beta: f32,
    ) MetalError!void {
        return self.encodeP6SelectSubmodularTopKFull(
            enc,
            stage2_head_scores,
            shortlist_blocks,
            shortlist_slots,
            shortlist_count_buf,
            head_weights,
            out_selected_blocks,
            out_selected_slots,
            out_router_meta,
            out_selected_bitset,
            sticky_scores,
            head_weights,
            head_weights,
            elig_blocks,
            max_shortlist_stride,
            n_heads,
            k_min,
            k_max,
            pin_sink_blocks,
            use_head_weights,
            require_resident,
            write_bitset,
            use_sticky,
            false,
            0,
            0,
            0,
            0.0,
            0,
            inv_temp,
            submodular_tau,
            adaptive_thresh,
            sticky_gamma,
            sticky_beta,
        );
    }

    /// Phase VI (P6-G2 Wave 8C): Full submodular Top-K with optional sticky persistence AND
    /// GPU-native disjoint hierarchical background frontier emission (`L3->L2->L1->L0`) into
    /// `out_bg_node_ids`/`out_bg_log_w` + `out_router_meta[4] = bg_count` (0 extra dispatches).
    pub fn encodeP6SelectSubmodularTopKFull(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        stage2_head_scores: BufferSlice,
        shortlist_blocks: BufferSlice,
        shortlist_slots: BufferSlice,
        shortlist_count_buf: BufferSlice,
        head_weights: BufferSlice,
        out_selected_blocks: BufferSlice,
        out_selected_slots: BufferSlice,
        out_router_meta: BufferSlice,
        out_selected_bitset: BufferSlice,
        sticky_scores: BufferSlice,
        out_bg_node_ids: BufferSlice,
        out_bg_log_w: BufferSlice,
        elig_blocks: usize,
        max_shortlist_stride: usize,
        n_heads: usize,
        k_min: usize,
        k_max: usize,
        pin_sink_blocks: usize,
        use_head_weights: bool,
        require_resident: bool,
        write_bitset: bool,
        use_sticky: bool,
        emit_hier_bg: bool,
        bg_tree_l1_base: usize,
        bg_tree_l2_base: usize,
        bg_tree_l3_base: usize,
        bg_l0_log_w: f32,
        bg_out_cap: usize,
        inv_temp: f32,
        submodular_tau: f32,
        adaptive_thresh: f32,
        sticky_gamma: f32,
        sticky_beta: f32,
    ) MetalError!void {
        return self.encodeP6SelectSubmodularTopKFullXlayer(
            enc,
            stage2_head_scores,
            shortlist_blocks,
            shortlist_slots,
            shortlist_count_buf,
            head_weights,
            out_selected_blocks,
            out_selected_slots,
            out_router_meta,
            out_selected_bitset,
            sticky_scores,
            out_bg_node_ids,
            out_bg_log_w,
            sticky_scores,
            elig_blocks,
            max_shortlist_stride,
            n_heads,
            k_min,
            k_max,
            pin_sink_blocks,
            use_head_weights,
            require_resident,
            write_bitset,
            use_sticky,
            false,
            false,
            emit_hier_bg,
            bg_tree_l1_base,
            bg_tree_l2_base,
            bg_tree_l3_base,
            bg_l0_log_w,
            bg_out_cap,
            inv_temp,
            submodular_tau,
            adaptive_thresh,
            sticky_gamma,
            sticky_beta,
            0.0,
        );
    }

    /// Phase VI (P6-G2 Wave 8C-H1): Full submodular Top-K with per-layer sticky, strictly causal
    /// forward cross-layer sticky propagation (`u_xlayer`), and GPU-native disjoint hierarchical bg frontier.
    pub fn encodeP6SelectSubmodularTopKFullXlayer(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        stage2_head_scores: BufferSlice,
        shortlist_blocks: BufferSlice,
        shortlist_slots: BufferSlice,
        shortlist_count_buf: BufferSlice,
        head_weights: BufferSlice,
        out_selected_blocks: BufferSlice,
        out_selected_slots: BufferSlice,
        out_router_meta: BufferSlice,
        out_selected_bitset: BufferSlice,
        sticky_scores: BufferSlice,
        out_bg_node_ids: BufferSlice,
        out_bg_log_w: BufferSlice,
        xlayer_sticky_scores: BufferSlice,
        elig_blocks: usize,
        max_shortlist_stride: usize,
        n_heads: usize,
        k_min: usize,
        k_max: usize,
        pin_sink_blocks: usize,
        use_head_weights: bool,
        require_resident: bool,
        write_bitset: bool,
        use_sticky: bool,
        use_xlayer: bool,
        decay_xlayer: bool,
        emit_hier_bg: bool,
        bg_tree_l1_base: usize,
        bg_tree_l2_base: usize,
        bg_tree_l3_base: usize,
        bg_l0_log_w: f32,
        bg_out_cap: usize,
        inv_temp: f32,
        submodular_tau: f32,
        adaptive_thresh: f32,
        sticky_gamma: f32,
        sticky_beta: f32,
        xlayer_alpha: f32,
    ) MetalError!void {
        return self.encodeP6SelectSubmodularTopKFullXlayerTraced(
            enc,
            stage2_head_scores,
            shortlist_blocks,
            shortlist_slots,
            shortlist_count_buf,
            head_weights,
            out_selected_blocks,
            out_selected_slots,
            out_router_meta,
            out_selected_bitset,
            sticky_scores,
            out_bg_node_ids,
            out_bg_log_w,
            xlayer_sticky_scores,
            elig_blocks,
            max_shortlist_stride,
            n_heads,
            k_min,
            k_max,
            pin_sink_blocks,
            use_head_weights,
            require_resident,
            write_bitset,
            use_sticky,
            use_xlayer,
            decay_xlayer,
            emit_hier_bg,
            bg_tree_l1_base,
            bg_tree_l2_base,
            bg_tree_l3_base,
            bg_l0_log_w,
            bg_out_cap,
            inv_temp,
            submodular_tau,
            adaptive_thresh,
            sticky_gamma,
            sticky_beta,
            xlayer_alpha,
            null,
        );
    }

    /// Phase VII (G1): Full submodular Top-K with optional per-layer trace count write into `out_router_meta[16 + layer_ord]`.
    pub fn encodeP6SelectSubmodularTopKFullXlayerTraced(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        stage2_head_scores: BufferSlice,
        shortlist_blocks: BufferSlice,
        shortlist_slots: BufferSlice,
        shortlist_count_buf: BufferSlice,
        head_weights: BufferSlice,
        out_selected_blocks: BufferSlice,
        out_selected_slots: BufferSlice,
        out_router_meta: BufferSlice,
        out_selected_bitset: BufferSlice,
        sticky_scores: BufferSlice,
        out_bg_node_ids: BufferSlice,
        out_bg_log_w: BufferSlice,
        xlayer_sticky_scores: BufferSlice,
        elig_blocks: usize,
        max_shortlist_stride: usize,
        n_heads: usize,
        k_min: usize,
        k_max: usize,
        pin_sink_blocks: usize,
        use_head_weights: bool,
        require_resident: bool,
        write_bitset: bool,
        use_sticky: bool,
        use_xlayer: bool,
        decay_xlayer: bool,
        emit_hier_bg: bool,
        bg_tree_l1_base: usize,
        bg_tree_l2_base: usize,
        bg_tree_l3_base: usize,
        bg_l0_log_w: f32,
        bg_out_cap: usize,
        inv_temp: f32,
        submodular_tau: f32,
        adaptive_thresh: f32,
        sticky_gamma: f32,
        sticky_beta: f32,
        xlayer_alpha: f32,
        record_layer_ord: ?usize,
    ) MetalError!void {
        return self.encodeP6SelectSubmodularTopKFullXlayerG3(
            enc,
            stage2_head_scores,
            shortlist_blocks,
            shortlist_slots,
            shortlist_count_buf,
            head_weights,
            out_selected_blocks,
            out_selected_slots,
            out_router_meta,
            out_selected_bitset,
            sticky_scores,
            out_bg_node_ids,
            out_bg_log_w,
            xlayer_sticky_scores,
            elig_blocks,
            max_shortlist_stride,
            n_heads,
            k_min,
            k_max,
            pin_sink_blocks,
            use_head_weights,
            require_resident,
            write_bitset,
            use_sticky,
            use_xlayer,
            decay_xlayer,
            emit_hier_bg,
            bg_tree_l1_base,
            bg_tree_l2_base,
            bg_tree_l3_base,
            bg_l0_log_w,
            bg_out_cap,
            inv_temp,
            submodular_tau,
            adaptive_thresh,
            sticky_gamma,
            sticky_beta,
            xlayer_alpha,
            record_layer_ord,
            false,
            false,
        );
    }

    /// Phase VII (G3 §5.1): Full submodular Top-K with opt-in `norm_resident_only` (Axis B)
    /// and separate `sticky_resident_only` toggle.
    pub fn encodeP6SelectSubmodularTopKFullXlayerG3(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        stage2_head_scores: BufferSlice,
        shortlist_blocks: BufferSlice,
        shortlist_slots: BufferSlice,
        shortlist_count_buf: BufferSlice,
        head_weights: BufferSlice,
        out_selected_blocks: BufferSlice,
        out_selected_slots: BufferSlice,
        out_router_meta: BufferSlice,
        out_selected_bitset: BufferSlice,
        sticky_scores: BufferSlice,
        out_bg_node_ids: BufferSlice,
        out_bg_log_w: BufferSlice,
        xlayer_sticky_scores: BufferSlice,
        elig_blocks: usize,
        max_shortlist_stride: usize,
        n_heads: usize,
        k_min: usize,
        k_max: usize,
        pin_sink_blocks: usize,
        use_head_weights: bool,
        require_resident: bool,
        write_bitset: bool,
        use_sticky: bool,
        use_xlayer: bool,
        decay_xlayer: bool,
        emit_hier_bg: bool,
        bg_tree_l1_base: usize,
        bg_tree_l2_base: usize,
        bg_tree_l3_base: usize,
        bg_l0_log_w: f32,
        bg_out_cap: usize,
        inv_temp: f32,
        submodular_tau: f32,
        adaptive_thresh: f32,
        sticky_gamma: f32,
        sticky_beta: f32,
        xlayer_alpha: f32,
        record_layer_ord: ?usize,
        norm_resident_only: bool,
        sticky_resident_only: bool,
    ) MetalError!void {
        if (n_heads == 0 or n_heads > 64 or max_shortlist_stride > 256 or k_min > k_max) {
            return error.InvalidThreadgroupSize;
        }
        if (out_router_meta.offset > out_router_meta.buffer.logical_bytes or
            out_router_meta.buffer.logical_bytes - out_router_meta.offset < 8 * @sizeOf(u32))
        {
            return error.InvalidBufferBinding;
        }
        if (self.p6_select_submodular_topk_f32.max_total_threads_per_threadgroup < 256) {
            return error.InvalidThreadgroupSize;
        }
        const meta_avail_words: usize = @intCast((out_router_meta.buffer.logical_bytes - out_router_meta.offset) / @sizeOf(u32));
        if (self.p8_probe and (meta_avail_words != 64 or record_layer_ord == null or record_layer_ord.? >= 16 or k_max > 32)) return error.InvalidBufferBinding;
        const params = P6SubmodularTopKParams{
            .elig_blocks = try checkedU32(elig_blocks),
            .max_shortlist_stride = try checkedU32(max_shortlist_stride),
            .n_heads = try checkedU32(n_heads),
            .k_min = try checkedU32(k_min),
            .k_max = try checkedU32(k_max),
            .pin_sink_blocks = try checkedU32(pin_sink_blocks),
            .use_head_weights = if (use_head_weights) 1 else 0,
            .require_resident = if (require_resident) 1 else 0,
            .write_bitset = if (write_bitset) 1 else 0,
            .use_sticky = if (use_sticky) 1 else 0,
            .inv_temp = inv_temp,
            .submodular_tau = submodular_tau,
            .adaptive_thresh = adaptive_thresh,
            .sticky_gamma = sticky_gamma,
            .sticky_beta = sticky_beta,
            .emit_hier_bg = if (emit_hier_bg) 1 else 0,
            .bg_tree_l1_base = try checkedU32(bg_tree_l1_base),
            .bg_tree_l2_base = try checkedU32(bg_tree_l2_base),
            .bg_tree_l3_base = try checkedU32(bg_tree_l3_base),
            .bg_l0_log_w = bg_l0_log_w,
            .bg_out_cap = try checkedU32(bg_out_cap),
            .use_xlayer = if (use_xlayer) 1 else 0,
            .decay_xlayer = if (decay_xlayer) 1 else 0,
            .xlayer_alpha = xlayer_alpha,
            .router_meta_words = try checkedU32(meta_avail_words),
            .record_layer_ord = if (record_layer_ord) |ord| try checkedU32(ord) else 0xFFFFFFFF,
            .norm_resident_only = if (norm_resident_only) 1 else 0,
            .sticky_resident_only = if (sticky_resident_only) 1 else 0,
        };
        try enc.dispatchThreadgroups(
            &self.p6_select_submodular_topk_f32,
            .{ 1, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                stage2_head_scores.binding(0),
                shortlist_blocks.binding(1),
                shortlist_slots.binding(2),
                shortlist_count_buf.binding(3),
                head_weights.binding(4),
                out_selected_blocks.binding(5),
                out_selected_slots.binding(6),
                out_router_meta.binding(7),
                out_selected_bitset.binding(8),
                sticky_scores.binding(9),
                out_bg_node_ids.binding(10),
                out_bg_log_w.binding(11),
                xlayer_sticky_scores.binding(12),
            },
            &.{BytesBinding.fromValue(P6SubmodularTopKParams, &params, 13)},
        );
    }

    /// Phase VI (P6-G2): Lag-0 slot-indirect INT8 recall + bitset-disjoint/indexed background
    /// 4-region one-softmax decode SDPA (0 host syncs, 0 dequantization staging buffer).
    pub fn encodeCausalSdpaSwaCkvI8BgIndirect(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_pref: BufferSlice,
        v_pref: BufferSlice,
        k_ckv_i8: BufferSlice,
        v_ckv_i8: BufferSlice,
        k_ckv_scales: BufferSlice,
        v_ckv_scales: BufferSlice,
        selected_slots: BufferSlice,
        router_meta: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_bg: BufferSlice,
        v_bg: BufferSlice,
        bg_log_w: BufferSlice,
        bg_node_ids: BufferSlice,
        selected_bitset: BufferSlice,
        out: BufferSlice,
        prefix_len: usize,
        elig_blocks: usize,
        bg_count: usize,
        bg_use_l0_bitset: bool,
        bg_l0_log_w: f32,
        block_size: usize,
        swa_window: usize,
        start_tok_pos: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        return self.encodeCausalSdpaSwaCkvI8BgIndirectEx(
            enc,
            q,
            k_pref,
            v_pref,
            k_ckv_i8,
            v_ckv_i8,
            k_ckv_scales,
            v_ckv_scales,
            selected_slots,
            router_meta,
            k_ring,
            v_ring,
            k_bg,
            v_bg,
            bg_log_w,
            bg_node_ids,
            selected_bitset,
            out,
            prefix_len,
            elig_blocks,
            bg_count,
            bg_use_l0_bitset,
            false,
            bg_l0_log_w,
            block_size,
            swa_window,
            start_tok_pos,
            ring_cap,
            n_heads,
            n_kv_heads,
            head_dim,
        );
    }

    /// Phase VI (P6-G2 Wave 8C): Extended indirect INT8 recall SDPA supporting GPU-emitted
    /// hierarchical background frontier counts via `router_meta[4]` (`bg_count_from_meta = true`).
    pub fn encodeCausalSdpaSwaCkvI8BgIndirectEx(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_pref: BufferSlice,
        v_pref: BufferSlice,
        k_ckv_i8: BufferSlice,
        v_ckv_i8: BufferSlice,
        k_ckv_scales: BufferSlice,
        v_ckv_scales: BufferSlice,
        selected_slots: BufferSlice,
        router_meta: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_bg: BufferSlice,
        v_bg: BufferSlice,
        bg_log_w: BufferSlice,
        bg_node_ids: BufferSlice,
        selected_bitset: BufferSlice,
        out: BufferSlice,
        prefix_len: usize,
        elig_blocks: usize,
        bg_count: usize,
        bg_use_l0_bitset: bool,
        bg_count_from_meta: bool,
        bg_l0_log_w: f32,
        block_size: usize,
        swa_window: usize,
        start_tok_pos: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        return self.encodeCausalSdpaSwaCkvI8BgIndirectOpt(
            enc,
            q,
            k_pref,
            v_pref,
            k_ckv_i8,
            v_ckv_i8,
            k_ckv_scales,
            v_ckv_scales,
            selected_slots,
            router_meta,
            k_ring,
            v_ring,
            k_bg,
            v_bg,
            bg_log_w,
            bg_node_ids,
            selected_bitset,
            out,
            prefix_len,
            elig_blocks,
            bg_count,
            bg_use_l0_bitset,
            bg_count_from_meta,
            bg_l0_log_w,
            block_size,
            swa_window,
            start_tok_pos,
            ring_cap,
            n_heads,
            n_kv_heads,
            head_dim,
            0,
        );
    }

    /// Phase VII (G5 §7.1): Staged decode SDPA dispatcher (`opt_stage`: 0=baseline, 1=single base-2 exp2,
    /// 2=+K/V overlap, 3=+GQA-6/<=8 KV reuse with automatic fallback to stage 2 when `head_dim != 256` or `gqa > 8`).
    pub fn encodeCausalSdpaSwaCkvI8BgIndirectOpt(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_pref: BufferSlice,
        v_pref: BufferSlice,
        k_ckv_i8: BufferSlice,
        v_ckv_i8: BufferSlice,
        k_ckv_scales: BufferSlice,
        v_ckv_scales: BufferSlice,
        selected_slots: BufferSlice,
        router_meta: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_bg: BufferSlice,
        v_bg: BufferSlice,
        bg_log_w: BufferSlice,
        bg_node_ids: BufferSlice,
        selected_bitset: BufferSlice,
        out: BufferSlice,
        prefix_len: usize,
        elig_blocks: usize,
        bg_count: usize,
        bg_use_l0_bitset: bool,
        bg_count_from_meta: bool,
        bg_l0_log_w: f32,
        block_size: usize,
        swa_window: usize,
        start_tok_pos: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        opt_stage: u8,
    ) MetalError!void {
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or
            (n_heads % n_kv_heads) != 0 or block_size == 0)
        {
            return error.InvalidThreadgroupSize;
        }
        const gqa = n_heads / n_kv_heads;
        const use_gqa = (opt_stage >= 3 and head_dim == 256 and gqa >= 1 and gqa <= 8);
        const pipe: *const Pipeline = if (use_gqa)
            &self.causal_sdpa_swa_ckv_i8_bg_indirect_gqa_f32
        else if (opt_stage >= 2)
            &self.causal_sdpa_swa_ckv_i8_bg_indirect_s2_f32
        else if (opt_stage == 1)
            &self.causal_sdpa_swa_ckv_i8_bg_indirect_s1_f32
        else
            &self.causal_sdpa_swa_ckv_i8_bg_indirect_f32;
        if (pipe.max_total_threads_per_threadgroup < 256) {
            return error.InvalidThreadgroupSize;
        }
        const grid_x: u64 = if (use_gqa) @intCast(n_kv_heads) else @intCast(n_heads);
        if (self.p8_probe and (!use_gqa or router_meta.buffer.logical_bytes != 64 * @sizeOf(u32) or router_meta.offset != 0)) return error.InvalidBufferBinding;
        const params = CausalSdpaSwaCkvI8BgIndirectParams{
            .p8_probe = @intFromBool(self.p8_probe),
            .prefix_len = try checkedU32(prefix_len),
            .elig_blocks = try checkedU32(elig_blocks),
            .bg_count = try checkedU32(bg_count),
            .bg_use_l0_bitset = if (bg_use_l0_bitset) 1 else 0,
            .block_size = try checkedU32(block_size),
            .swa_window = try checkedU32(swa_window),
            .start_tok_pos = try checkedU32(start_tok_pos),
            .ring_cap = try checkedU32(ring_cap),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .bg_count_from_meta = if (bg_count_from_meta) 1 else 0,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .bg_l0_log_w = bg_l0_log_w,
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ grid_x, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                q.binding(0),
                k_pref.binding(1),
                v_pref.binding(2),
                k_ckv_i8.binding(3),
                v_ckv_i8.binding(4),
                k_ckv_scales.binding(5),
                v_ckv_scales.binding(6),
                selected_slots.binding(7),
                router_meta.binding(8),
                k_ring.binding(9),
                v_ring.binding(10),
                k_bg.binding(11),
                v_bg.binding(12),
                bg_log_w.binding(13),
                bg_node_ids.binding(14),
                selected_bitset.binding(15),
                out.binding(16),
            },
            &.{BytesBinding.fromValue(CausalSdpaSwaCkvI8BgIndirectParams, &params, 17)},
        );
    }

    /// Phase VII (G4 §6.1): Variance-ranked selective 16-child background frontier expansion.
    /// Zero extra KV bytes; strictly cover-preserving (`bg_cnt + 15 <= bg_out_cap`).
    pub fn encodeP6ExpandBgFrontier(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        block_scores: BufferSlice,
        bg_node_ids: BufferSlice,
        bg_log_w: BufferSlice,
        router_meta: BufferSlice,
        elig_blocks: usize,
        l1_base: usize,
        l2_base: usize,
        l3_base: usize,
        bg_out_cap: usize,
        expand_budget: usize,
    ) MetalError!void {
        if (expand_budget < 15 or l1_base == 0 or elig_blocks == 0 or bg_out_cap == 0) return;
        if (self.p6_expand_bg_frontier_f32.max_total_threads_per_threadgroup < 256) {
            return error.InvalidThreadgroupSize;
        }
        const params = P6ExpandBgFrontierParams{
            .elig_blocks = try checkedU32(elig_blocks),
            .l1_base = try checkedU32(l1_base),
            .l2_base = try checkedU32(l2_base),
            .l3_base = try checkedU32(l3_base),
            .bg_out_cap = try checkedU32(bg_out_cap),
            .expand_budget = try checkedU32(expand_budget),
        };
        try enc.dispatchThreadgroups(
            &self.p6_expand_bg_frontier_f32,
            .{ 1, 1, 1 },
            .{ 256, 1, 1 },
            &.{
                block_scores.binding(0),
                bg_node_ids.binding(1),
                bg_log_w.binding(2),
                router_meta.binding(3),
            },
            &.{BytesBinding.fromValue(P6ExpandBgFrontierParams, &params, 4)},
        );
    }

    /// Phase VI (P6-G2 Wave 10): Zero-sync batched group-frontier prefill SDPA directly over
    /// INT8 `compressed_kv_i8` via `selected_slots` + local exact ring `[hist_boundary..p]`
    /// + chunked prefix + GPU-emitted disjoint hierarchical/L0 background (`router_meta[4]`).
    pub fn encodeCausalSdpaGroupFrontierCkvI8Indirect(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_pref: BufferSlice,
        v_pref: BufferSlice,
        k_ckv_i8: BufferSlice,
        v_ckv_i8: BufferSlice,
        k_ckv_scales: BufferSlice,
        v_ckv_scales: BufferSlice,
        selected_slots: BufferSlice,
        router_meta: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_bg: BufferSlice,
        v_bg: BufferSlice,
        bg_log_w: BufferSlice,
        bg_node_ids: BufferSlice,
        selected_bitset: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        prefix_len: usize,
        elig_blocks: usize,
        bg_count: usize,
        bg_use_l0_bitset: bool,
        bg_count_from_meta: bool,
        bg_l0_log_w: f32,
        block_size: usize,
        chunk_size: usize,
        start_chunk_idx: usize,
        start_tok_pos: usize,
        hist_boundary: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        return self.encodeCausalSdpaGroupFrontierCkvI8IndirectOpt(
            enc,
            q,
            k_pref,
            v_pref,
            k_ckv_i8,
            v_ckv_i8,
            k_ckv_scales,
            v_ckv_scales,
            selected_slots,
            router_meta,
            k_ring,
            v_ring,
            k_bg,
            v_bg,
            bg_log_w,
            bg_node_ids,
            selected_bitset,
            out,
            q_len,
            prefix_len,
            elig_blocks,
            bg_count,
            bg_use_l0_bitset,
            bg_count_from_meta,
            bg_l0_log_w,
            block_size,
            chunk_size,
            start_chunk_idx,
            start_tok_pos,
            hist_boundary,
            ring_cap,
            n_heads,
            n_kv_heads,
            head_dim,
            0,
        );
    }

    /// Phase VII (G5 §7.1): Staged grouped-frontier prefill SDPA dispatcher (`opt_stage`: 0..3).
    pub fn encodeCausalSdpaGroupFrontierCkvI8IndirectOpt(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_pref: BufferSlice,
        v_pref: BufferSlice,
        k_ckv_i8: BufferSlice,
        v_ckv_i8: BufferSlice,
        k_ckv_scales: BufferSlice,
        v_ckv_scales: BufferSlice,
        selected_slots: BufferSlice,
        router_meta: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_bg: BufferSlice,
        v_bg: BufferSlice,
        bg_log_w: BufferSlice,
        bg_node_ids: BufferSlice,
        selected_bitset: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        prefix_len: usize,
        elig_blocks: usize,
        bg_count: usize,
        bg_use_l0_bitset: bool,
        bg_count_from_meta: bool,
        bg_l0_log_w: f32,
        block_size: usize,
        chunk_size: usize,
        start_chunk_idx: usize,
        start_tok_pos: usize,
        hist_boundary: usize,
        ring_cap: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        opt_stage: u8,
    ) MetalError!void {
        if (q_len == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or
            (n_heads % n_kv_heads) != 0 or block_size == 0)
        {
            return error.InvalidThreadgroupSize;
        }
        if (prefix_len > 0 and chunk_size == 0) return error.InvalidThreadgroupSize;
        const gqa = n_heads / n_kv_heads;
        const use_gqa = (opt_stage >= 3 and head_dim == 256 and gqa >= 1 and gqa <= 8);
        const pipe: *const Pipeline = if (use_gqa)
            &self.causal_sdpa_group_frontier_ckv_i8_indirect_gqa_f32
        else if (opt_stage >= 2)
            &self.causal_sdpa_group_frontier_ckv_i8_indirect_s2_f32
        else if (opt_stage == 1)
            &self.causal_sdpa_group_frontier_ckv_i8_indirect_s1_f32
        else
            &self.causal_sdpa_group_frontier_ckv_i8_indirect_f32;
        const tg_x: u64 = if (q_len == 1) 256 else 128;
        if (pipe.max_total_threads_per_threadgroup < tg_x) {
            return error.InvalidThreadgroupSize;
        }
        const grid_x: u64 = if (use_gqa) @intCast(n_kv_heads) else @intCast(n_heads);
        if (self.p8_probe and (!use_gqa or router_meta.buffer.logical_bytes != 64 * @sizeOf(u32) or router_meta.offset != 0)) return error.InvalidBufferBinding;
        const params = CausalSdpaGroupFrontierCkvI8IndirectParams{
            .p8_probe = @intFromBool(self.p8_probe),
            .q_len = try checkedU32(q_len),
            .prefix_len = try checkedU32(prefix_len),
            .elig_blocks = try checkedU32(elig_blocks),
            .bg_count = try checkedU32(bg_count),
            .bg_use_l0_bitset = if (bg_use_l0_bitset) 1 else 0,
            .bg_count_from_meta = if (bg_count_from_meta) 1 else 0,
            .block_size = try checkedU32(block_size),
            .chunk_size = try checkedU32(@max(chunk_size, 1)),
            .start_chunk_idx = try checkedU32(start_chunk_idx),
            .start_tok_pos = try checkedU32(start_tok_pos),
            .hist_boundary = try checkedU32(hist_boundary),
            .ring_cap = try checkedU32(ring_cap),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .bg_l0_log_w = bg_l0_log_w,
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ grid_x, @intCast(q_len), 1 },
            .{ tg_x, 1, 1 },
            &.{
                q.binding(0),
                k_pref.binding(1),
                v_pref.binding(2),
                k_ckv_i8.binding(3),
                v_ckv_i8.binding(4),
                k_ckv_scales.binding(5),
                v_ckv_scales.binding(6),
                selected_slots.binding(7),
                router_meta.binding(8),
                k_ring.binding(9),
                v_ring.binding(10),
                k_bg.binding(11),
                v_bg.binding(12),
                bg_log_w.binding(13),
                bg_node_ids.binding(14),
                selected_bitset.binding(15),
                out.binding(16),
            },
            &.{BytesBinding.fromValue(CausalSdpaGroupFrontierCkvI8IndirectParams, &params, 17)},
        );
    }
};
