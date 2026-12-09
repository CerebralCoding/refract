const std = @import("std");
const core = @import("../core/mod.zig");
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
/// Precompiled Metal library bytes for `kernels/photon_moe.metal`, built by `build.zig`.
pub const photon_moe_metallib_bytes: []const u8 = @embedFile("photon_moe_metallib");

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
    _pad: u32 = 0,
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
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const ArgmaxRowsParams = extern struct {
    rows: u32,
    vocab: u32,
    out_offset: u32,
    _pad: u32 = 0,
};

pub const RopeBlocksIndexedParams = extern struct {
    num_blocks: u32,
    block_len: u32,
    n_heads: u32,
    head_dim: u32,
    rope_theta: f32,
    _pad: u32 = 0,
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
    _pad0: u32 = 0,
    _pad1: u32 = 0,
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

pub const MoeRouterParams = extern struct {
    m: u32,
    d_model: u32,
    num_experts: u32,
    top_k: u32,
    norm_topk_prob: u32,
    _pad0: u32 = 0,
};

pub const MoeExpertParams = extern struct {
    m: u32,
    d_model: u32,
    d_exp: u32,
    num_experts: u32,
    top_k: u32,
    accumulate: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(RmsNormParams) == 16);
    std.debug.assert(@sizeOf(RopeParams) == 24);
    std.debug.assert(@sizeOf(ElementwiseParams) == 8);
    std.debug.assert(@sizeOf(RowBroadcastParams) == 8);
    std.debug.assert(@sizeOf(EmbedParams) == 16);
    std.debug.assert(@sizeOf(LinearParams) == 16);
    std.debug.assert(@sizeOf(ConverterParams) == 16);
    std.debug.assert(@sizeOf(ChunkConcatParams) == 16);
    std.debug.assert(@sizeOf(KvCacheAppendParams) == 24);
    std.debug.assert(@sizeOf(CausalSdpaParams) == 32);
    std.debug.assert(@sizeOf(KvRingAppendParams) == 24);
    std.debug.assert(@sizeOf(RopeChunkedPrefixParams) == 24);
    std.debug.assert(@sizeOf(CausalSdpaChunkedPrefixParams) == 24);
    std.debug.assert(@sizeOf(CausalSdpaSwaParams) == 48);
    std.debug.assert(@sizeOf(ArgmaxRowsParams) == 16);
    std.debug.assert(@sizeOf(RopeBlocksIndexedParams) == 24);
    std.debug.assert(@sizeOf(CausalSdpaSwaRecallParams) == 48);
    std.debug.assert(@sizeOf(CausalSdpaSwaRecallPrefillParams) == 48);
    std.debug.assert(@sizeOf(LightningIndexerParams) == 32);
    std.debug.assert(@sizeOf(MoeRouterParams) == 24);
    std.debug.assert(@sizeOf(MoeExpertParams) == 32);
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
};

pub const TransformerLayerBuffers = struct {
    attn_norm: BufferSlice, // [d_model]
    w_q: BufferSlice, // [n_heads * head_dim, d_model]
    w_k: BufferSlice, // [n_kv_heads * head_dim, d_model]
    w_v: BufferSlice, // [n_kv_heads * head_dim, d_model]
    w_o: BufferSlice, // [d_model, n_heads * head_dim]
    ffn_norm: BufferSlice, // [d_model]
    w_gate: BufferSlice, // [d_ff, d_model]
    w_up: BufferSlice, // [d_ff, d_model]
    w_down: BufferSlice, // [d_model, d_ff]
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
    library: Library,
    rmsnorm_f32: Pipeline,
    rope_f32: Pipeline,
    silu_mul_f32: Pipeline,
    residual_add_f32: Pipeline,
    add_row_broadcast_f32: Pipeline,
    embed_lookup_f32: Pipeline,
    matvec_f32: Pipeline,
    matvec_small_m_f32: Pipeline,
    matmul_f32: Pipeline,
    causal_sdpa_f32: Pipeline,
    chunk_concat_f32: Pipeline,
    converter_proj_f32: Pipeline,
    kv_cache_append_f32: Pipeline,
    kv_cache_append_i8_f32: Pipeline,
    causal_sdpa_kv_i8_f32: Pipeline,
    kv_ring_append_f32: Pipeline,
    rope_chunked_prefix_f32: Pipeline,
    causal_sdpa_chunked_prefix_f32: Pipeline,
    causal_sdpa_swa_f32: Pipeline,
    loop_mix_in_f32: Pipeline,
    loop_gate_out_f32: Pipeline,
    mtp_concat_f32: Pipeline,
    argmax_rows_f32: Pipeline,
    attn_head_avg_probs_f32: Pipeline,
    attn_head_avg_probs_kv_i8_f32: Pipeline,
    rope_blocks_indexed_f32: Pipeline,
    causal_sdpa_swa_recall_f32: Pipeline,
    causal_sdpa_swa_recall_prefill_f32: Pipeline,
    lightning_indexer_scores_f32: Pipeline,
    moe_library: Library,
    moe_router_topk_f32: Pipeline,
    moe_routed_gate_up_silu_f32: Pipeline,
    moe_routed_down_accum_f32: Pipeline,
    moe_routed_gate_up_silu_i8_f32: Pipeline,
    moe_routed_down_accum_i8_f32: Pipeline,
    moe_build_expert_buckets_u32: Pipeline,
    moe_bucket_gate_up_silu_i8_f32: Pipeline,
    moe_bucket_down_i8_f32: Pipeline,
    moe_weighted_reduce_f32: Pipeline,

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

        var silu_mul_f32 = try library.createPipeline("silu_mul_f32");
        errdefer silu_mul_f32.deinit();

        var residual_add_f32 = try library.createPipeline("residual_add_f32");
        errdefer residual_add_f32.deinit();

        var add_row_broadcast_f32 = try library.createPipeline("add_row_broadcast_f32");
        errdefer add_row_broadcast_f32.deinit();

        var embed_lookup_f32 = try library.createPipeline("embed_lookup_f32");
        errdefer embed_lookup_f32.deinit();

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

        var kv_cache_append_i8_f32 = try library.createPipeline("kv_cache_append_i8_f32");
        errdefer kv_cache_append_i8_f32.deinit();

        var causal_sdpa_kv_i8_f32 = try library.createPipeline("causal_sdpa_kv_i8_f32");
        errdefer causal_sdpa_kv_i8_f32.deinit();

        var kv_ring_append_f32 = try library.createPipeline("kv_ring_append_f32");
        errdefer kv_ring_append_f32.deinit();

        var rope_chunked_prefix_f32 = try library.createPipeline("rope_chunked_prefix_f32");
        errdefer rope_chunked_prefix_f32.deinit();

        var causal_sdpa_chunked_prefix_f32 = try library.createPipeline("causal_sdpa_chunked_prefix_f32");
        errdefer causal_sdpa_chunked_prefix_f32.deinit();

        var causal_sdpa_swa_f32 = try library.createPipeline("causal_sdpa_swa_f32");
        errdefer causal_sdpa_swa_f32.deinit();

        var loop_mix_in_f32 = try library.createPipeline("loop_mix_in_f32");
        errdefer loop_mix_in_f32.deinit();

        var loop_gate_out_f32 = try library.createPipeline("loop_gate_out_f32");
        errdefer loop_gate_out_f32.deinit();

        var mtp_concat_f32 = try library.createPipeline("mtp_concat_f32");
        errdefer mtp_concat_f32.deinit();

        var argmax_rows_f32 = try library.createPipeline("argmax_rows_f32");
        errdefer argmax_rows_f32.deinit();

        var attn_head_avg_probs_f32 = try library.createPipeline("attn_head_avg_probs_f32");
        errdefer attn_head_avg_probs_f32.deinit();

        var attn_head_avg_probs_kv_i8_f32 = try library.createPipeline("attn_head_avg_probs_kv_i8_f32");
        errdefer attn_head_avg_probs_kv_i8_f32.deinit();

        var rope_blocks_indexed_f32 = try library.createPipeline("rope_blocks_indexed_f32");
        errdefer rope_blocks_indexed_f32.deinit();

        var causal_sdpa_swa_recall_f32 = try library.createPipeline("causal_sdpa_swa_recall_f32");
        errdefer causal_sdpa_swa_recall_f32.deinit();

        var causal_sdpa_swa_recall_prefill_f32 = try library.createPipeline("causal_sdpa_swa_recall_prefill_f32");
        errdefer causal_sdpa_swa_recall_prefill_f32.deinit();

        var lightning_indexer_scores_f32 = try library.createPipeline("lightning_indexer_scores_f32");
        errdefer lightning_indexer_scores_f32.deinit();

        var moe_library = try device.loadLibraryFromData(photon_moe_metallib_bytes);
        errdefer moe_library.deinit();

        var moe_router_topk_f32 = try moe_library.createPipeline("moe_router_topk_f32");
        errdefer moe_router_topk_f32.deinit();

        var moe_routed_gate_up_silu_f32 = try moe_library.createPipeline("moe_routed_gate_up_silu_f32");
        errdefer moe_routed_gate_up_silu_f32.deinit();

        var moe_routed_down_accum_f32 = try moe_library.createPipeline("moe_routed_down_accum_f32");
        errdefer moe_routed_down_accum_f32.deinit();

        var moe_routed_gate_up_silu_i8_f32 = try moe_library.createPipeline("moe_routed_gate_up_silu_i8_f32");
        errdefer moe_routed_gate_up_silu_i8_f32.deinit();

        var moe_routed_down_accum_i8_f32 = try moe_library.createPipeline("moe_routed_down_accum_i8_f32");
        errdefer moe_routed_down_accum_i8_f32.deinit();

        var moe_build_expert_buckets_u32 = try moe_library.createPipeline("moe_build_expert_buckets_u32");
        errdefer moe_build_expert_buckets_u32.deinit();

        var moe_bucket_gate_up_silu_i8_f32 = try moe_library.createPipeline("moe_bucket_gate_up_silu_i8_f32");
        errdefer moe_bucket_gate_up_silu_i8_f32.deinit();

        var moe_bucket_down_i8_f32 = try moe_library.createPipeline("moe_bucket_down_i8_f32");
        errdefer moe_bucket_down_i8_f32.deinit();

        var moe_weighted_reduce_f32 = try moe_library.createPipeline("moe_weighted_reduce_f32");
        errdefer moe_weighted_reduce_f32.deinit();

        return .{
            .library = library,
            .rmsnorm_f32 = rmsnorm_f32,
            .rope_f32 = rope_f32,
            .silu_mul_f32 = silu_mul_f32,
            .residual_add_f32 = residual_add_f32,
            .add_row_broadcast_f32 = add_row_broadcast_f32,
            .embed_lookup_f32 = embed_lookup_f32,
            .matvec_f32 = matvec_f32,
            .matvec_small_m_f32 = matvec_small_m_f32,
            .matmul_f32 = matmul_f32,
            .causal_sdpa_f32 = causal_sdpa_f32,
            .chunk_concat_f32 = chunk_concat_f32,
            .converter_proj_f32 = converter_proj_f32,
            .kv_cache_append_f32 = kv_cache_append_f32,
            .kv_cache_append_i8_f32 = kv_cache_append_i8_f32,
            .causal_sdpa_kv_i8_f32 = causal_sdpa_kv_i8_f32,
            .kv_ring_append_f32 = kv_ring_append_f32,
            .rope_chunked_prefix_f32 = rope_chunked_prefix_f32,
            .causal_sdpa_chunked_prefix_f32 = causal_sdpa_chunked_prefix_f32,
            .causal_sdpa_swa_f32 = causal_sdpa_swa_f32,
            .loop_mix_in_f32 = loop_mix_in_f32,
            .loop_gate_out_f32 = loop_gate_out_f32,
            .mtp_concat_f32 = mtp_concat_f32,
            .argmax_rows_f32 = argmax_rows_f32,
            .attn_head_avg_probs_f32 = attn_head_avg_probs_f32,
            .attn_head_avg_probs_kv_i8_f32 = attn_head_avg_probs_kv_i8_f32,
            .rope_blocks_indexed_f32 = rope_blocks_indexed_f32,
            .causal_sdpa_swa_recall_f32 = causal_sdpa_swa_recall_f32,
            .causal_sdpa_swa_recall_prefill_f32 = causal_sdpa_swa_recall_prefill_f32,
            .lightning_indexer_scores_f32 = lightning_indexer_scores_f32,
            .moe_library = moe_library,
            .moe_router_topk_f32 = moe_router_topk_f32,
            .moe_routed_gate_up_silu_f32 = moe_routed_gate_up_silu_f32,
            .moe_routed_down_accum_f32 = moe_routed_down_accum_f32,
            .moe_routed_gate_up_silu_i8_f32 = moe_routed_gate_up_silu_i8_f32,
            .moe_routed_down_accum_i8_f32 = moe_routed_down_accum_i8_f32,
            .moe_build_expert_buckets_u32 = moe_build_expert_buckets_u32,
            .moe_bucket_gate_up_silu_i8_f32 = moe_bucket_gate_up_silu_i8_f32,
            .moe_bucket_down_i8_f32 = moe_bucket_down_i8_f32,
            .moe_weighted_reduce_f32 = moe_weighted_reduce_f32,
        };
    }

    pub fn deinit(self: *PhotonKernelLib) void {
        self.moe_weighted_reduce_f32.deinit();
        self.moe_bucket_down_i8_f32.deinit();
        self.moe_bucket_gate_up_silu_i8_f32.deinit();
        self.moe_build_expert_buckets_u32.deinit();
        self.moe_routed_down_accum_i8_f32.deinit();
        self.moe_routed_gate_up_silu_i8_f32.deinit();
        self.moe_routed_down_accum_f32.deinit();
        self.moe_routed_gate_up_silu_f32.deinit();
        self.moe_router_topk_f32.deinit();
        self.moe_library.deinit();
        self.lightning_indexer_scores_f32.deinit();
        self.causal_sdpa_swa_recall_prefill_f32.deinit();
        self.causal_sdpa_swa_recall_f32.deinit();
        self.rope_blocks_indexed_f32.deinit();
        self.attn_head_avg_probs_kv_i8_f32.deinit();
        self.attn_head_avg_probs_f32.deinit();
        self.argmax_rows_f32.deinit();
        self.mtp_concat_f32.deinit();
        self.loop_gate_out_f32.deinit();
        self.loop_mix_in_f32.deinit();
        self.causal_sdpa_swa_f32.deinit();
        self.causal_sdpa_chunked_prefix_f32.deinit();
        self.rope_chunked_prefix_f32.deinit();
        self.kv_ring_append_f32.deinit();
        self.causal_sdpa_kv_i8_f32.deinit();
        self.kv_cache_append_i8_f32.deinit();
        self.kv_cache_append_f32.deinit();
        self.converter_proj_f32.deinit();
        self.chunk_concat_f32.deinit();
        self.causal_sdpa_f32.deinit();
        self.matmul_f32.deinit();
        self.matvec_small_m_f32.deinit();
        self.matvec_f32.deinit();
        self.embed_lookup_f32.deinit();
        self.add_row_broadcast_f32.deinit();
        self.residual_add_f32.deinit();
        self.silu_mul_f32.deinit();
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
        if (seq_len == 0) return;
        if (n_heads == 0 or head_dim == 0 or (head_dim % 2) != 0) {
            return error.InvalidThreadgroupSize;
        }

        const params = RopeParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .pos_offset = try checkedU32(pos_offset),
            .rope_theta = rope_theta,
        };

        const half_dim: u64 = @intCast(head_dim / 2);
        const tg_x: u64 = @min(half_dim, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));

        try enc.dispatchThreads(
            &self.rope_f32,
            .{ half_dim, @intCast(n_heads), @intCast(seq_len) },
            .{ tg_x, tg_y, 1 },
            &.{data.binding(0)},
            &.{BytesBinding.fromValue(RopeParams, &params, 1)},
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

    /// Encodes GPU token embedding lookup `[seq_len] -> [seq_len, dim]`.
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
        try self.encodeLinear(enc, scratch.normed, weights.w_q, null, scratch.q, seq_len, q_dim, cfg.d_model);
        try self.encodeLinear(enc, scratch.normed, weights.w_k, null, scratch.k, seq_len, kv_dim, cfg.d_model);
        try self.encodeLinear(enc, scratch.normed, weights.w_v, null, scratch.v, seq_len, kv_dim, cfg.d_model);
        enc.memoryBarrier();

        // 5-6. In-place RoPE on Q and K (independent; execute in parallel under concurrent encoder)
        try self.encodeRopeInPlace(enc, scratch.q, seq_len, cfg.n_heads, cfg.head_dim, pos_offset, cfg.rope_theta);
        try self.encodeRopeInPlace(enc, scratch.k, seq_len, cfg.n_kv_heads, cfg.head_dim, pos_offset, cfg.rope_theta);
        enc.memoryBarrier();

        // 7-8. GPU-side KV cache append + causal multi-head / GQA SDPA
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

    /// Encodes chunked ephemeral prefix RoPE (`pos = k * chunk_size + r`) in-place over `[num_chunks * prefix_len, n_heads, head_dim]`.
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
        if (num_chunks == 0 or prefix_len == 0) return;
        if (n_heads == 0 or head_dim == 0 or (head_dim % 2) != 0) return error.InvalidThreadgroupSize;

        const params = RopeChunkedPrefixParams{
            .num_chunks = try checkedU32(num_chunks),
            .prefix_len = try checkedU32(prefix_len),
            .chunk_size = try checkedU32(chunk_size),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rope_theta = rope_theta,
        };
        const half_dim: u64 = @intCast(head_dim / 2);
        const total_rows: u64 = @intCast(num_chunks * prefix_len);
        const tg_x: u64 = @min(half_dim, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.rope_chunked_prefix_f32,
            .{ half_dim, @intCast(n_heads), total_rows },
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
        };
        try enc.dispatchThreadgroups(
            &self.causal_sdpa_swa_f32,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 128, 1, 1 },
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

        try self.encodeLinear(enc, scratch.normed, weights.w_q, null, scratch.q, seq_len, q_dim, cfg.d_model);
        try self.encodeLinear(enc, scratch.normed, weights.w_k, null, scratch.k, seq_len, kv_dim, cfg.d_model);
        try self.encodeLinear(enc, scratch.normed, weights.w_v, null, scratch.v, seq_len, kv_dim, cfg.d_model);
        enc.memoryBarrier();

        try self.encodeRopeInPlace(enc, scratch.q, seq_len, cfg.n_heads, cfg.head_dim, tok_pos + prefix_len, cfg.rope_theta);
        try self.encodeRopeInPlace(enc, scratch.k, seq_len, cfg.n_kv_heads, cfg.head_dim, tok_pos + prefix_len, cfg.rope_theta);
        enc.memoryBarrier();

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

    /// Encodes `out[0..dim] = a[0..dim]`, `out[dim..2*dim] = b[0..dim]` for MTP input concat (ADR-0005).
    pub fn encodeMtpConcat(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        a: BufferSlice,
        b: BufferSlice,
        out: BufferSlice,
        dim: usize,
    ) MetalError!void {
        if (dim == 0) return;
        const params = ElementwiseParams{ .count = try checkedU32(dim) };
        const total = 2 * dim;
        const tg_x: u64 = @min(@as(u64, @intCast(total)), @min(@as(u64, 256), self.mtp_concat_f32.max_total_threads_per_threadgroup));
        try enc.dispatchThreads(
            &self.mtp_concat_f32,
            .{ @intCast(total), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ a.binding(0), b.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(ElementwiseParams, &params, 3)},
        );
    }

    /// Encodes exact lowest-ID greedy argmax across `rows` rows of `[rows, vocab]` logits,
    /// writing token IDs to `out_tokens[out_offset .. out_offset + rows]` (`0xFFFF_FFFF` if non-finite).
    pub fn encodeArgmaxRows(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        out_tokens: BufferSlice,
        rows: usize,
        vocab: usize,
        out_offset: usize,
    ) MetalError!void {
        if (rows == 0) return;
        if (vocab == 0) return error.InvalidThreadgroupSize;
        const params = ArgmaxRowsParams{
            .rows = try checkedU32(rows),
            .vocab = try checkedU32(vocab),
            .out_offset = try checkedU32(out_offset),
        };
        const simd_w: u64 = @max(@as(u64, 1), self.argmax_rows_f32.thread_execution_width);
        const max_tg: u64 = @min(@as(u64, 256), self.argmax_rows_f32.max_total_threads_per_threadgroup);
        const aligned = divCeilU64(@intCast(vocab), simd_w) * simd_w;
        const tg_x: u64 = @min(max_tg, @max(simd_w, aligned));
        try enc.dispatchThreadgroups(
            &self.argmax_rows_f32,
            .{ @intCast(rows), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ logits.binding(0), out_tokens.binding(1) },
            &.{BytesBinding.fromValue(ArgmaxRowsParams, &params, 2)},
        );
    }

    /// Encodes looped top-encoder input mixing: `out = (1 - sigmoid(in_alpha)) * h0 + sigmoid(in_alpha) * hr`.
    pub fn encodeLoopMixIn(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        h0: BufferSlice,
        hr: BufferSlice,
        in_alpha: BufferSlice,
        out: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = ElementwiseParams{ .count = try checkedU32(count) };
        const tg_x: u64 = @min(@as(u64, @intCast(count)), @min(@as(u64, 256), self.loop_mix_in_f32.max_total_threads_per_threadgroup));
        try enc.dispatchThreads(
            &self.loop_mix_in_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ h0.binding(0), hr.binding(1), in_alpha.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(ElementwiseParams, &params, 4)},
        );
    }

    /// Encodes looped top-encoder residual gate update: `out = hr + tanh(out_alpha) * (enc_out - hr)`.
    pub fn encodeLoopGateOut(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        hr: BufferSlice,
        enc_out: BufferSlice,
        out_alpha: BufferSlice,
        out: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = ElementwiseParams{ .count = try checkedU32(count) };
        const tg_x: u64 = @min(@as(u64, @intCast(count)), @min(@as(u64, 256), self.loop_gate_out_f32.max_total_threads_per_threadgroup));
        try enc.dispatchThreads(
            &self.loop_gate_out_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ hr.binding(0), enc_out.binding(1), out_alpha.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(ElementwiseParams, &params, 4)},
        );
    }

    /// Encodes a single FP32 Transformer layer for LPT Recursion-1 shared-KV loops `r >= 1` (ADR-0004).
    /// Computes ONLY `Q` + RoPE and attends causally against already-written `kv_cache` (`.f32` or `.i8`)
    /// without projecting `K`/`V` or appending to `kv_cache`.
    pub fn encodeTransformerLayerSharedKv(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        cfg: TransformerLayerConfig,
        weights: TransformerLayerBuffers,
        scratch: TransformerScratchBuffers,
        kv_cache: KvCacheBuffers,
        input: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        rope_pos_offset: usize,
        cache_offset: usize,
    ) MetalError!void {
        const q_dim = cfg.n_heads * cfg.head_dim;
        const kv_len = cache_offset + seq_len;

        try self.encodeRmsNorm(enc, input, weights.attn_norm, scratch.normed, seq_len, cfg.d_model, cfg.norm_eps);
        enc.memoryBarrier();

        try self.encodeLinear(enc, scratch.normed, weights.w_q, null, scratch.q, seq_len, q_dim, cfg.d_model);
        enc.memoryBarrier();

        try self.encodeRopeInPlace(enc, scratch.q, seq_len, cfg.n_heads, cfg.head_dim, rope_pos_offset, cfg.rope_theta);
        enc.memoryBarrier();

        if (kv_cache.precision == .i8) {
            const ks = kv_cache.k_scales orelse return error.InvalidTransferRange;
            const vs = kv_cache.v_scales orelse return error.InvalidTransferRange;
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

    /// Encodes causal head-averaged attention weights `[q_len, kv_len]` from rotated `q` and FP32 `k_cache` (ADR-0006).
    pub fn encodeAttnHeadAvgProbs(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        avg_probs: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
    ) MetalError!void {
        if (q_len == 0 or kv_len == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) {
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
        try enc.dispatchThreadgroups(
            &self.attn_head_avg_probs_f32,
            .{ @intCast(q_len), 1, 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_cache.binding(1), avg_probs.binding(2) },
            &.{BytesBinding.fromValue(CausalSdpaParams, &params, 3)},
        );
    }

    /// Encodes causal head-averaged attention weights `[q_len, kv_len]` from rotated `q` and INT8 `k_cache_i8` (ADR-0006).
    pub fn encodeAttnHeadAvgProbsKvI8(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache_i8: BufferSlice,
        k_scales: BufferSlice,
        avg_probs: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
    ) MetalError!void {
        if (q_len == 0 or kv_len == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or (n_heads % n_kv_heads) != 0) {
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
        try enc.dispatchThreadgroups(
            &self.attn_head_avg_probs_kv_i8_f32,
            .{ @intCast(q_len), 1, 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_cache_i8.binding(1), k_scales.binding(2), avg_probs.binding(3) },
            &.{BytesBinding.fromValue(CausalSdpaParams, &params, 4)},
        );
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
        if (num_blocks == 0 or block_len == 0) return;
        if (n_heads == 0 or head_dim == 0 or (head_dim % 2) != 0) return error.InvalidThreadgroupSize;

        const params = RopeBlocksIndexedParams{
            .num_blocks = try checkedU32(num_blocks),
            .block_len = try checkedU32(block_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rope_theta = rope_theta,
        };
        const half_dim: u64 = @intCast(head_dim / 2);
        const total_rows: u64 = @intCast(num_blocks * block_len);
        const tg_x: u64 = @min(half_dim, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.rope_blocks_indexed_f32,
            .{ half_dim, @intCast(n_heads), total_rows },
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
        try enc.dispatchThreadgroups(
            &self.causal_sdpa_swa_recall_f32,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 128, 1, 1 },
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

        try self.encodeLinear(enc, scratch.normed, weights.w_q, null, scratch.q, seq_len, q_dim, cfg.d_model);
        try self.encodeLinear(enc, scratch.normed, weights.w_k, null, scratch.k, seq_len, kv_dim, cfg.d_model);
        try self.encodeLinear(enc, scratch.normed, weights.w_v, null, scratch.v, seq_len, kv_dim, cfg.d_model);
        enc.memoryBarrier();

        try self.encodeRopeInPlace(enc, scratch.q, seq_len, cfg.n_heads, cfg.head_dim, tok_pos + prefix_len, cfg.rope_theta);
        try self.encodeRopeInPlace(enc, scratch.k, seq_len, cfg.n_kv_heads, cfg.head_dim, tok_pos + prefix_len, cfg.rope_theta);
        enc.memoryBarrier();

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

    // -----------------------------------------------------------------------
    // Rung 8: Asymmetric Coarse MoE Kernels (kernels/photon_moe.metal)
    // -----------------------------------------------------------------------

    pub fn encodeMoeRouterTopK(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        x_norm: BufferSlice,
        w_router: BufferSlice,
        topk_ids: BufferSlice,
        topk_weights: BufferSlice,
        m: usize,
        d_model: usize,
        num_experts: usize,
        top_k: usize,
        norm_topk_prob: bool,
    ) MetalError!void {
        if (m == 0) return;
        const params = MoeRouterParams{
            .m = try checkedU32(m),
            .d_model = try checkedU32(d_model),
            .num_experts = try checkedU32(num_experts),
            .top_k = try checkedU32(top_k),
            .norm_topk_prob = if (norm_topk_prob) 1 else 0,
        };
        const tg_x: u64 = @min(@as(u64, 128), self.moe_router_topk_f32.max_total_threads_per_threadgroup);
        try enc.dispatchThreadgroups(
            &self.moe_router_topk_f32,
            .{ @intCast(m), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                x_norm.binding(0),
                w_router.binding(1),
                topk_ids.binding(2),
                topk_weights.binding(3),
            },
            &.{BytesBinding.fromValue(MoeRouterParams, &params, 4)},
        );
    }

    pub fn encodeMoeRoutedGateUpSiluF32(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        x_norm: BufferSlice,
        topk_ids: BufferSlice,
        w_gate: BufferSlice,
        w_up: BufferSlice,
        hidden: BufferSlice,
        m: usize,
        d_model: usize,
        d_exp: usize,
        num_experts: usize,
        top_k: usize,
    ) MetalError!void {
        if (m == 0) return;
        const params = MoeExpertParams{
            .m = try checkedU32(m),
            .d_model = try checkedU32(d_model),
            .d_exp = try checkedU32(d_exp),
            .num_experts = try checkedU32(num_experts),
            .top_k = try checkedU32(top_k),
            .accumulate = 0,
        };
        const simd_w: u64 = @max(@as(u64, 1), self.moe_routed_gate_up_silu_f32.thread_execution_width);
        const sg_per_tg: u64 = @min(@as(u64, 4), self.moe_routed_gate_up_silu_f32.max_total_threads_per_threadgroup / simd_w);
        const rows_per_tg = sg_per_tg * 2;
        try enc.dispatchThreadgroups(
            &self.moe_routed_gate_up_silu_f32,
            .{ divCeilU64(@intCast(d_exp), rows_per_tg), @intCast(top_k), @intCast(m) },
            .{ sg_per_tg * simd_w, 1, 1 },
            &.{
                x_norm.binding(0),
                topk_ids.binding(1),
                w_gate.binding(2),
                w_up.binding(3),
                hidden.binding(4),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 5)},
        );
    }

    pub fn encodeMoeRoutedDownAccumF32(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        hidden: BufferSlice,
        topk_ids: BufferSlice,
        topk_weights: BufferSlice,
        w_down: BufferSlice,
        out: BufferSlice,
        m: usize,
        d_model: usize,
        d_exp: usize,
        num_experts: usize,
        top_k: usize,
        accumulate: bool,
    ) MetalError!void {
        if (m == 0) return;
        const params = MoeExpertParams{
            .m = try checkedU32(m),
            .d_model = try checkedU32(d_model),
            .d_exp = try checkedU32(d_exp),
            .num_experts = try checkedU32(num_experts),
            .top_k = try checkedU32(top_k),
            .accumulate = if (accumulate) 1 else 0,
        };
        const simd_w: u64 = @max(@as(u64, 1), self.moe_routed_down_accum_f32.thread_execution_width);
        const sg_per_tg: u64 = @min(@as(u64, 4), self.moe_routed_down_accum_f32.max_total_threads_per_threadgroup / simd_w);
        const rows_per_tg = sg_per_tg * 2;
        try enc.dispatchThreadgroups(
            &self.moe_routed_down_accum_f32,
            .{ divCeilU64(@intCast(d_model), rows_per_tg), @intCast(m), 1 },
            .{ sg_per_tg * simd_w, 1, 1 },
            &.{
                hidden.binding(0),
                topk_ids.binding(1),
                topk_weights.binding(2),
                w_down.binding(3),
                out.binding(4),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 5)},
        );
    }

    pub fn encodeMoeRoutedGateUpSiluI8(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        x_norm: BufferSlice,
        topk_ids: BufferSlice,
        w_gate: BufferSlice,
        s_gate: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        hidden: BufferSlice,
        m: usize,
        d_model: usize,
        d_exp: usize,
        num_experts: usize,
        top_k: usize,
    ) MetalError!void {
        if (m == 0) return;
        const params = MoeExpertParams{
            .m = try checkedU32(m),
            .d_model = try checkedU32(d_model),
            .d_exp = try checkedU32(d_exp),
            .num_experts = try checkedU32(num_experts),
            .top_k = try checkedU32(top_k),
            .accumulate = 0,
        };
        const simd_w: u64 = @max(@as(u64, 1), self.moe_routed_gate_up_silu_i8_f32.thread_execution_width);
        const sg_per_tg: u64 = @min(@as(u64, 4), self.moe_routed_gate_up_silu_i8_f32.max_total_threads_per_threadgroup / simd_w);
        const rows_per_tg = sg_per_tg * 2;
        try enc.dispatchThreadgroups(
            &self.moe_routed_gate_up_silu_i8_f32,
            .{ divCeilU64(@intCast(d_exp), rows_per_tg), @intCast(top_k), @intCast(m) },
            .{ sg_per_tg * simd_w, 1, 1 },
            &.{
                x_norm.binding(0),
                topk_ids.binding(1),
                w_gate.binding(2),
                s_gate.binding(3),
                w_up.binding(4),
                s_up.binding(5),
                hidden.binding(6),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 7)},
        );
    }

    pub fn encodeMoeRoutedDownAccumI8(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        hidden: BufferSlice,
        topk_ids: BufferSlice,
        topk_weights: BufferSlice,
        w_down: BufferSlice,
        s_down: BufferSlice,
        out: BufferSlice,
        m: usize,
        d_model: usize,
        d_exp: usize,
        num_experts: usize,
        top_k: usize,
        accumulate: bool,
    ) MetalError!void {
        if (m == 0) return;
        const params = MoeExpertParams{
            .m = try checkedU32(m),
            .d_model = try checkedU32(d_model),
            .d_exp = try checkedU32(d_exp),
            .num_experts = try checkedU32(num_experts),
            .top_k = try checkedU32(top_k),
            .accumulate = if (accumulate) 1 else 0,
        };
        const simd_w: u64 = @max(@as(u64, 1), self.moe_routed_down_accum_i8_f32.thread_execution_width);
        const sg_per_tg: u64 = @min(@as(u64, 4), self.moe_routed_down_accum_i8_f32.max_total_threads_per_threadgroup / simd_w);
        const rows_per_tg = sg_per_tg * 2;
        try enc.dispatchThreadgroups(
            &self.moe_routed_down_accum_i8_f32,
            .{ divCeilU64(@intCast(d_model), rows_per_tg), @intCast(m), 1 },
            .{ sg_per_tg * simd_w, 1, 1 },
            &.{
                hidden.binding(0),
                topk_ids.binding(1),
                topk_weights.binding(2),
                w_down.binding(3),
                s_down.binding(4),
                out.binding(5),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 6)},
        );
    }

    pub fn encodeMoeBuildExpertBuckets(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        topk_ids: BufferSlice,
        expert_offsets: BufferSlice,
        bucket_slots: BufferSlice,
        m: usize,
        num_experts: usize,
        top_k: usize,
    ) MetalError!void {
        if (m == 0) return;
        const params = MoeExpertParams{
            .m = try checkedU32(m),
            .d_model = 0,
            .d_exp = 0,
            .num_experts = try checkedU32(num_experts),
            .top_k = try checkedU32(top_k),
            .accumulate = 0,
        };
        try enc.dispatchThreadgroups(
            &self.moe_build_expert_buckets_u32,
            .{ 1, 1, 1 },
            .{ 1, 1, 1 },
            &.{
                topk_ids.binding(0),
                expert_offsets.binding(1),
                bucket_slots.binding(2),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 3)},
        );
    }

    pub fn encodeMoeBucketGateUpSiluI8(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        x_norm: BufferSlice,
        expert_offsets: BufferSlice,
        bucket_slots: BufferSlice,
        w_gate: BufferSlice,
        s_gate: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        hidden: BufferSlice,
        m: usize,
        d_model: usize,
        d_exp: usize,
        num_experts: usize,
        top_k: usize,
    ) MetalError!void {
        if (m == 0) return;
        const params = MoeExpertParams{
            .m = try checkedU32(m),
            .d_model = try checkedU32(d_model),
            .d_exp = try checkedU32(d_exp),
            .num_experts = try checkedU32(num_experts),
            .top_k = try checkedU32(top_k),
            .accumulate = 0,
        };
        const simd_w: u64 = @max(@as(u64, 1), self.moe_bucket_gate_up_silu_i8_f32.thread_execution_width);
        const sg_per_tg: u64 = @min(@as(u64, 4), self.moe_bucket_gate_up_silu_i8_f32.max_total_threads_per_threadgroup / simd_w);
        const rows_per_tg = sg_per_tg * 2;
        try enc.dispatchThreadgroups(
            &self.moe_bucket_gate_up_silu_i8_f32,
            .{ divCeilU64(@intCast(d_exp), rows_per_tg), @intCast(num_experts), 1 },
            .{ sg_per_tg * simd_w, 1, 1 },
            &.{
                x_norm.binding(0),
                expert_offsets.binding(1),
                bucket_slots.binding(2),
                w_gate.binding(3),
                s_gate.binding(4),
                w_up.binding(5),
                s_up.binding(6),
                hidden.binding(7),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 8)},
        );
    }

    pub fn encodeMoeBucketDownI8(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        hidden: BufferSlice,
        expert_offsets: BufferSlice,
        bucket_slots: BufferSlice,
        w_down: BufferSlice,
        s_down: BufferSlice,
        expert_out: BufferSlice,
        m: usize,
        d_model: usize,
        d_exp: usize,
        num_experts: usize,
        top_k: usize,
    ) MetalError!void {
        if (m == 0) return;
        const params = MoeExpertParams{
            .m = try checkedU32(m),
            .d_model = try checkedU32(d_model),
            .d_exp = try checkedU32(d_exp),
            .num_experts = try checkedU32(num_experts),
            .top_k = try checkedU32(top_k),
            .accumulate = 0,
        };
        const simd_w: u64 = @max(@as(u64, 1), self.moe_bucket_down_i8_f32.thread_execution_width);
        const sg_per_tg: u64 = @min(@as(u64, 4), self.moe_bucket_down_i8_f32.max_total_threads_per_threadgroup / simd_w);
        const rows_per_tg = sg_per_tg * 2;
        try enc.dispatchThreadgroups(
            &self.moe_bucket_down_i8_f32,
            .{ divCeilU64(@intCast(d_model), rows_per_tg), @intCast(num_experts), 1 },
            .{ sg_per_tg * simd_w, 1, 1 },
            &.{
                hidden.binding(0),
                expert_offsets.binding(1),
                bucket_slots.binding(2),
                w_down.binding(3),
                s_down.binding(4),
                expert_out.binding(5),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 6)},
        );
    }

    pub fn encodeMoeWeightedReduce(
        self: *const PhotonKernelLib,
        enc: *ComputeEncoder,
        expert_out: BufferSlice,
        topk_weights: BufferSlice,
        out: BufferSlice,
        m: usize,
        d_model: usize,
        top_k: usize,
        accumulate: bool,
    ) MetalError!void {
        if (m == 0) return;
        const params = MoeExpertParams{
            .m = try checkedU32(m),
            .d_model = try checkedU32(d_model),
            .d_exp = 0,
            .num_experts = 0,
            .top_k = try checkedU32(top_k),
            .accumulate = if (accumulate) 1 else 0,
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d_model)), 128);
        try enc.dispatchThreads(
            &self.moe_weighted_reduce_f32,
            .{ @intCast(d_model), @intCast(m), 1 },
            .{ tg_x, 1, 1 },
            &.{
                expert_out.binding(0),
                topk_weights.binding(1),
                out.binding(2),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 3)},
        );
    }
};
