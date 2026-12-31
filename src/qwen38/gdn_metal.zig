const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const config_mod = @import("config.zig");
const cpu_mod = @import("gdn_cpu.zig");
pub const hint8_weights = @import("hint8_weights.zig");

const CoreError = core.CoreError;
const MetalError = core.MetalError;
const Device = metal.Device;
const Buffer = metal.Buffer;
const StorageMode = metal.StorageMode;
const Library = metal.Library;
const Pipeline = metal.Pipeline;
const ComputeEncoder = metal.ComputeEncoder;
const BytesBinding = metal.BytesBinding;
const BufferSlice = metal.BufferSlice;
const PhotonKernelLib = metal.PhotonKernelLib;
const Int8KernelLib = metal.int8_kernels.Int8KernelLib;
const MetalQuantizedMatrixI8 = metal.int8_kernels.MetalQuantizedMatrixI8;
const MetalW8A8HadamardMatrix = metal.int8_kernels.MetalW8A8HadamardMatrix;
const KvPrecision = metal.KvPrecision;
pub const StackedHint8Bank = hint8_weights.StackedHint8Bank;
pub const Hint8LayerBanks = hint8_weights.Hint8LayerBanks;

const Qwen38Config = config_mod.Qwen38Config;
const Qwen38HostWeights = config_mod.Qwen38HostWeights;
const Qwen38Error = config_mod.Qwen38Error;

/// Precompiled Metal library bytes for `kernels/qwen38_gdn.metal`, built by `build.zig`.
pub const qwen38_gdn_metallib_bytes: []const u8 = @embedFile("qwen38_gdn_metallib");

pub const MetalRuntimeError = Qwen38Error || MetalError || CoreError;

// ---------------------------------------------------------------------------
// Extern parameter structs matching kernels/qwen38_gdn.metal ABI exactly
// ---------------------------------------------------------------------------

pub const GdnConvParams = extern struct {
    seq_len: u32,
    conv_dim: u32,
    kernel_size: u32,
    _pad: u32 = 0,
};

pub const GdnConvCommitParams = extern struct {
    seq_len: u32,
    conv_dim: u32,
    kernel_size: u32,
    max_c: u32,
};

pub const GdnDvSplitParams = extern struct {
    seq_len: u32,
    num_k_heads: u32,
    num_v_heads: u32,
    replay_acc: u32 = 0,
    eps: f32 = 1e-6,
    norm_eps: f32 = 1e-6,
    q_scale: f32 = 1.0,
    flags: u32 = 0, // bit 0: write_qk_conv, bit 1: capture_replay, bit 2: is_pingpong, bit 3: write_cap_qkv
};

pub const GdnNormGateFwhtParams = extern struct {
    seq_len: u32,
    num_v_heads: u32,
    val_dim: u32,
    num_blocks: u32,
    norm_eps: f32,
    seed: u32,
    gate_mode: u32 = 0,
    _pad0: u32 = 0,
};

pub const GdnBatchDvSplitParams = extern struct {
    batch_size: u32,
    num_k_heads: u32,
    num_v_heads: u32,
    _pad0: u32 = 0,
    eps: f32 = 1e-6,
    norm_eps: f32 = 1e-6,
    q_scale: f32 = 1.0,
    _pad1: u32 = 0,
};

pub const GdnBatchSlotDesc = extern struct {
    conv_state_in: u64,
    conv_state_out: u64,
    ssm_state_base: u64,
    ssm_state_alt: u64,
    cap_qkv_in: u64,
    cap_sk: u64,
    cap_delta: u64,
    cap_decay: u64,
    rep_sk: u64,
    rep_delta: u64,
    rep_decay: u64,
    row_off: u32,
    seq_len: u32,
    replay_acc: u32,
    flags: u32,
};

pub const GdnStepParams = extern struct {
    seq_len: u32,
    num_k_heads: u32,
    num_v_heads: u32,
    key_head_dim: u32,
    val_head_dim: u32,
    eps: f32,
    norm_eps: f32,
    q_scale: f32,
    gate_mode: u32 = 0, // 0 = silu (Qwen3.8), 1 = sigmoid (Qwen4)
};

pub const PartialRopeParams = extern struct {
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_offset: u32,
    rope_theta: f32,
    yarn_factor: f32 = 1.0,
    yarn_orig_max_pos: u32 = 262144,
    yarn_beta_fast: f32 = 32.0,
    yarn_beta_slow: f32 = 1.0,
    log_theta_hi: f32 = 0.0,
    log_theta_lo: f32 = 0.0,
};

const FullQPrepParams = extern struct {
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_offset: u32,
    attn_output_gate: u32,
    eps: f32,
    rope_theta: f32,
    yarn_factor: f32 = 1.0,
    yarn_orig_max_pos: u32 = 262144,
    yarn_beta_fast: f32 = 32.0,
    yarn_beta_slow: f32 = 1.0,
    log_theta_hi: f32 = 0.0,
    log_theta_lo: f32 = 0.0,
};

const FullKvPrepParams = extern struct {
    seq_len: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_offset: u32,
    rope_pos_offset: u32,
    max_seq: u32,
    eps: f32,
    rope_theta: f32,
    yarn_factor: f32 = 1.0,
    yarn_orig_max_pos: u32 = 262144,
    yarn_beta_fast: f32 = 32.0,
    yarn_beta_slow: f32 = 1.0,
    log_theta_hi: f32 = 0.0,
    log_theta_lo: f32 = 0.0,
    _pad: u32 = 0,
};

pub const PartialMropeParams = extern struct {
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_add: u32 = 0,
    rope_theta: f32,
    yarn_factor: f32 = 1.0,
    yarn_orig_max_pos: u32 = 262144,
    yarn_beta_fast: f32 = 32.0,
    yarn_beta_slow: f32 = 1.0,
    log_theta_hi: f32 = 0.0,
    log_theta_lo: f32 = 0.0,
    sec_t: u32 = 11,
    sec_h: u32 = 11,
    sec_w: u32 = 10,
    interleaved: u32 = 1,
};

pub const PartialRopeChunkedPrefixParams = extern struct {
    num_chunks: u32,
    prefix_len: u32,
    chunk_size: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    start_chunk_idx: u32,
    rope_theta: f32,
};

pub const SplitQGateParams = extern struct {
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    _pad: u32 = 0,
};

pub const GateElemParams = extern struct {
    count: u32,
    _pad: u32 = 0,
};

pub const EmbedF16Params = extern struct {
    seq_len: u32,
    vocab_size: u32,
    d_model: u32,
    _pad: u32 = 0,
};

pub const Concat2dParams = extern struct {
    seq_len: u32,
    d_a: u32,
    d_b: u32,
    _pad: u32 = 0,
};

pub const ChunkAccumParams = extern struct {
    seq_len: u32,
    d_model: u32,
    scale: f32 = 1.0,
    clear_first: u32 = 0,
};

pub const SmallM8Params = extern struct {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32 = 0,
};

pub const BatchChunkMeansParams = extern struct {
    seq_len: u32,
    d_model: u32,
    chunk_size: u32,
    start_pos: u32,
    init_fill: u32,
    num_refresh: u32,
    refresh_first_chunk: u32,
    _pad: u32 = 0,
};

pub const SwaPrefillParams = extern struct {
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

pub const SdpaPrefillHd256Params = extern struct {
    q_len: u32,
    kv_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    q_pos_offset: u32,
    scale: f32,
    _pad: u32 = 0,
};

pub const TapHiddenCopyParams = extern struct {
    seq_len: u32,
    d_model: u32,
    num_taps: u32,
    tap_idx: u32,
    dst_row_offset: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const PackW8A8Params = extern struct {
    rows: u32,
    cols: u32,
    num_blocks: u32,
    seed: u32,
};

pub const KvWriteParams = extern struct {
    seq_len: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos_offset: u32,
    max_seq: u32,
    num_groups: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const BlockBoundsParams = extern struct {
    start_block: u32,
    num_blocks: u32,
    block_size: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq: u32,
    max_blocks: u32,
    num_groups: u32,
};

pub const BlockSparseSelectParams = extern struct {
    q_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    q_pos_offset: u32,
    block_size: u32,
    local_blocks: u32,
    top_k: u32,
    max_blocks: u32,
    max_selected: u32,
    tile_size: u32 = 1,
    _pad1: u32 = 0,
};

pub const BlockSparseSdpaParams = extern struct {
    q_len: u32,
    kv_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    q_pos_offset: u32,
    block_size: u32,
    max_seq: u32,
    max_selected: u32,
    num_groups: u32,
    scale: f32,
    _pad0: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(GdnConvParams) == 16);
    std.debug.assert(@sizeOf(GdnConvCommitParams) == 16);
    std.debug.assert(@sizeOf(GdnDvSplitParams) == 32);
    std.debug.assert(@sizeOf(GdnNormGateFwhtParams) == 32);
    std.debug.assert(@sizeOf(GdnBatchDvSplitParams) == 32);
    std.debug.assert(@sizeOf(GdnBatchSlotDesc) == 104);
    std.debug.assert(@sizeOf(GdnStepParams) == 36);
    std.debug.assert(@sizeOf(PartialRopeParams) == 48);
    std.debug.assert(@sizeOf(PartialMropeParams) == 64);
    std.debug.assert(@sizeOf(PartialRopeChunkedPrefixParams) == 32);
    std.debug.assert(@sizeOf(SplitQGateParams) == 16);
    std.debug.assert(@sizeOf(GateElemParams) == 8);
    std.debug.assert(@sizeOf(EmbedF16Params) == 16);
    std.debug.assert(@sizeOf(Concat2dParams) == 16);
    std.debug.assert(@sizeOf(ChunkAccumParams) == 16);
    std.debug.assert(@sizeOf(SmallM8Params) == 16);
    std.debug.assert(@sizeOf(BatchChunkMeansParams) == 32);
    std.debug.assert(@sizeOf(SwaPrefillParams) == 48);
    std.debug.assert(@sizeOf(SdpaPrefillHd256Params) == 32);
    std.debug.assert(@sizeOf(TapHiddenCopyParams) == 32);
    std.debug.assert(@sizeOf(PackW8A8Params) == 16);
    std.debug.assert(@sizeOf(KvWriteParams) == 32);
    std.debug.assert(@sizeOf(BlockBoundsParams) == 32);
    std.debug.assert(@sizeOf(BlockSparseSelectParams) == 48);
    std.debug.assert(@sizeOf(BlockSparseSdpaParams) == 48);
}

fn checkedU32(val: usize) MetalError!u32 {
    return std.math.cast(u32, val) orelse error.InvalidThreadgroupSize;
}

/// Cached Metal 4 compute pipelines for Qwen3.8 / Qwen3.5 Gated DeltaNet & full attention ops.
pub const TOPK_SPLITV_SPLITS: usize = 8;
pub const TOPK_SPLITV_MAX_K: usize = 128;
pub const MAX_GPU_PENALTY_BASE: usize = 8192;
pub const MAX_GPU_PENALTY_DRAFT: usize = 256;

pub const PenEntry = extern struct {
    token_id: u32,
    count_and_prompt: u32,
};

pub const DraftPenEntry = extern struct {
    row: u32,
    token_id: u32,
    count_and_prompt: u32,
    _pad: u32 = 0,
};

const ApplyPenaltiesParams = extern struct {
    m: u32,
    vocab_size: u32,
    num_base: u32,
    num_draft: u32,
    rep_penalty: f32,
    pres_penalty: f32,
    freq_penalty: f32,
    _pad: u32 = 0,
};

const TopKSplitVParams = extern struct {
    m: u32,
    vocab_size: u32,
    top_k: u32,
    num_splits: u32 = TOPK_SPLITV_SPLITS,
};

const TopKSplitVStatsParams = extern struct {
    m: u32,
    vocab_size: u32,
    top_k: u32,
    num_splits: u32 = TOPK_SPLITV_SPLITS,
    inv_temp: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const COARSE2_STAGE1_CANDS: usize = 512 * 4;
pub const MTP_INDIRECT_SLOTS_PER_STEP: usize = 32;

const FullQPrepGqaF16Params = extern struct {
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_offset: u32,
    attn_output_gate: u32,
    padded_rows_per_kv: u32,
    eps: f32,
    scale: f32,
    rope_theta: f32,
    yarn_factor: f32,
    yarn_orig_max_pos: u32,
    yarn_beta_fast: f32,
    yarn_beta_slow: f32,
    log_theta_hi: f32,
    log_theta_lo: f32,
    _pad: u32 = 0,
};

const Q4G64Params = extern struct {
    rows: u32,
    cols: u32,
    groups: u32,
    add_res: u32 = 0,
};

const Q4G64QkvParams = extern struct {
    n_q: u32,
    n_kv: u32,
    k: u32,
    groups: u32,
};

const MtpPrepCombineParams = extern struct {
    seq_len: u32,
    vocab_size: u32,
    d_model: u32,
    eps: f32,
};

const Coarse2LmHeadParams = extern struct {
    vocab_size: u32,
    d: u32,
    groups: u32,
    top_k: u32,
};

const Coarse2WindowParams = extern struct {
    vocab_size: u32,
    d: u32,
    groups: u32,
    top_k: u32,
    prefix_len: u32,
    tail_start: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const MtpSampleStepParams = extern struct {
    top_k_cand: u32,
    top_k_out: u32,
    step_idx: u32,
    is_stochastic: u32,
    inv_temp: f32,
    top_p: f32,
    min_p: f32,
    u_rand: f32,
};

const MtpSampleGatedParams = extern struct {
    top_k_cand: u32,
    top_k_out: u32,
    step_idx: u32,
    is_stochastic: u32,
    inv_temp: f32,
    top_p: f32,
    min_p: f32,
    u_rand: f32,
    max_k: u32,
    slots_per_step: u32,
    min_top1_prob: f32,
    min_cum_prob: f32,
};

pub const MtpSampleGatedV2Params = extern struct {
    top_k_cand: u32,
    top_k_out: u32,
    step_idx: u32,
    is_stochastic: u32,
    inv_temp: f32,
    top_p: f32,
    min_p: f32,
    u_rand: f32,
    max_k: u32,
    slots_per_step: u32,
    min_top1_prob: f32,
    min_cum_prob: f32,
    emp_step_acc: f32 = 0.0,
    cur_verify_ms: f32 = 0.0,
    step_draft_ms: f32 = 0.0,
    next_verify_delta_ms: f32 = 0.0,
};

const Q4G64BatchParams = extern struct {
    batch_size: u32,
    rows: u32,
    cols: u32,
    groups: u32,
    add_res: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

const Q4G64QkvBatchParams = extern struct {
    batch_size: u32,
    n_q: u32,
    n_kv: u32,
    k: u32,
    groups: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

const Coarse2BatchWindowParams = extern struct {
    batch_size: u32,
    vocab_size: u32,
    d: u32,
    groups: u32,
    top_k: u32,
    prefix_len: u32,
    tail_start: u32,
    _pad0: u32 = 0,
};

pub const MtpBatchSlotSampleParam = extern struct {
    is_stochastic: u32 = 0,
    top_k_out: u32 = 1,
    inv_temp: f32 = 1.0,
    top_p: f32 = 1.0,
    min_p: f32 = 0.0,
    u_rand: f32 = 0.0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const MtpBatchSampleParams = extern struct {
    batch_size: u32,
    top_k_cand: u32,
    step_idx: u32,
    _pad0: u32 = 0,
};

pub const VerifyPenaltySpec = struct {
    base_entries: []const PenEntry,
    draft_entries: []const DraftPenEntry,
    rep_penalty: f32,
    pres_penalty: f32,
    freq_penalty: f32,
};

pub const VerifyTopKResult = struct {
    ids: []const u32,
    vals: []const f32,
    flags: []const u32,
    logits: []const f32,
    top_k: usize,
};

pub const VerifyTopKStatsResult = struct {
    ids: []const u32,
    vals: []const f32,
    flags: []const u32,
    sum_exp: []const f32,
    logits: []const f32,
    top_k: usize,
};

pub const PostVerifyOp = union(enum) {
    none,
    argmax,
    topk: struct {
        top_k: usize,
        apply_penalties: bool,
        num_base_pen: usize,
        num_draft_pen: usize,
        rep_penalty: f32,
        pres_penalty: f32,
        freq_penalty: f32,
    },
    topk_stats: struct {
        top_k: usize,
        inv_temp: f32,
        apply_penalties: bool,
        num_base_pen: usize,
        num_draft_pen: usize,
        rep_penalty: f32,
        pres_penalty: f32,
        freq_penalty: f32,
    },
};

pub const VerifyTopKBuffers = struct {
    part_ids: Buffer,
    part_vals: Buffer,
    part_flags: Buffer,
    part_max: Buffer,
    part_sum_exp: Buffer,
    out_ids: Buffer,
    out_vals: Buffer,
    out_flags: Buffer,
    out_sum_exp: Buffer,
    pen_base: Buffer,
    pen_draft: Buffer,
    m_cap: usize,

    pub fn init(device: *Device, m_cap: usize) MetalError!VerifyTopKBuffers {
        var part_ids = try device.allocPrivate(m_cap * TOPK_SPLITV_SPLITS * TOPK_SPLITV_MAX_K * @sizeOf(u32));
        errdefer part_ids.deinit();
        var part_vals = try device.allocPrivate(m_cap * TOPK_SPLITV_SPLITS * TOPK_SPLITV_MAX_K * @sizeOf(f32));
        errdefer part_vals.deinit();
        var part_flags = try device.allocPrivate(m_cap * TOPK_SPLITV_SPLITS * @sizeOf(u32));
        errdefer part_flags.deinit();
        var part_max = try device.allocPrivate(m_cap * TOPK_SPLITV_SPLITS * @sizeOf(f32));
        errdefer part_max.deinit();
        var part_sum_exp = try device.allocPrivate(m_cap * TOPK_SPLITV_SPLITS * @sizeOf(f32));
        errdefer part_sum_exp.deinit();
        var out_ids = try device.allocShared(m_cap * TOPK_SPLITV_MAX_K * @sizeOf(u32));
        errdefer out_ids.deinit();
        var out_vals = try device.allocShared(m_cap * TOPK_SPLITV_MAX_K * @sizeOf(f32));
        errdefer out_vals.deinit();
        var out_flags = try device.allocShared(m_cap * @sizeOf(u32));
        errdefer out_flags.deinit();
        var out_sum_exp = try device.allocShared(m_cap * @sizeOf(f32));
        errdefer out_sum_exp.deinit();
        var pen_base = try device.allocShared(MAX_GPU_PENALTY_BASE * @sizeOf(PenEntry));
        errdefer pen_base.deinit();
        const pen_draft = try device.allocShared(MAX_GPU_PENALTY_DRAFT * @sizeOf(DraftPenEntry));
        return .{
            .part_ids = part_ids,
            .part_vals = part_vals,
            .part_flags = part_flags,
            .part_max = part_max,
            .part_sum_exp = part_sum_exp,
            .out_ids = out_ids,
            .out_vals = out_vals,
            .out_flags = out_flags,
            .out_sum_exp = out_sum_exp,
            .pen_base = pen_base,
            .pen_draft = pen_draft,
            .m_cap = m_cap,
        };
    }

    pub fn deinit(self: *VerifyTopKBuffers) void {
        self.pen_draft.deinit();
        self.pen_base.deinit();
        self.out_sum_exp.deinit();
        self.out_flags.deinit();
        self.out_vals.deinit();
        self.out_ids.deinit();
        self.part_sum_exp.deinit();
        self.part_max.deinit();
        self.part_flags.deinit();
        self.part_vals.deinit();
        self.part_ids.deinit();
    }
};

pub const Qwen38KernelLib = struct {
    library: Library,
    gdn_conv1d_silu_f32: Pipeline,
    gdn_conv1d_silu_out_f32: Pipeline,
    gdn_step_f32: Pipeline,
    gdn_step_hd128_f32: Pipeline,
    gdn_smallm_hd128_f32: Pipeline,
    gdn_prefill_f32: Pipeline,
    gdn_prefill_wy_f32: Pipeline,
    gdn_prefill_wy_pingpong_f32: Pipeline,
    gdn_verify_pingpong_hd128_f32: Pipeline,
    gdn_prefill_wy_f16out: Pipeline,
    gdn_replay_state_f32: Pipeline,
    gdn_replay_wy_hd128_f32: Pipeline,
    gdn_replay_direct_hd128_f32: Pipeline,
    gdn_conv_commit_replay_f32: Pipeline,
    gdn_conv_commit_batch_m1_f32: Pipeline,
    gdn_commit_replay_hd128_f32: Pipeline,
    gdn_conv_step_m1_hd128_dvsplit_f32: Pipeline,
    gdn_conv_step_batch_m1_hd128_dvsplit_f32: Pipeline,
    gdn_conv_step_multi_pingpong_hd128_m2_f32: Pipeline,
    gdn_conv_step_multi_pingpong_hd128_m3_f32: Pipeline,
    gdn_conv_step_multi_pingpong_hd128_m4_f32: Pipeline,
    gdn_conv_step_multi_pingpong_hd128_m5_f32: Pipeline,
    gdn_conv_step_multi_pingpong_hd128_m6_f32: Pipeline,
    gdn_conv_step_multi_pingpong_hd128_m7_f32: Pipeline,
    gdn_conv_step_multi_pingpong_hd128_m8_f32: Pipeline,
    gdn_conv_step_multi_pingpong_hd128_m9to17_f32: Pipeline,
    gdn_conv_step_batch_pingpong_hd128_m8_f32: Pipeline,
    gdn_conv_step_batch_pingpong_hd128_m17_f32: Pipeline,
    gdn_norm_gate_f32: Pipeline,
    gdn_norm_gate_fwht_f32: Pipeline,
    gdn_norm_gate_fwht_i8_pc: Pipeline,
    rope_partial_f32: Pipeline,
    full_q_prep_f32: Pipeline,
    full_q_prep_gqa_f16: Pipeline,
    full_kv_prep_i8: Pipeline,
    rope_partial_mrope_f32: Pipeline,
    rope_partial_chunked_prefix_f32: Pipeline,
    split_q_gate_f32: Pipeline,
    apply_sigmoid_gate_f32: Pipeline,
    apply_sigmoid_gate_to_f16: Pipeline,
    embed_lookup_f16_to_f32: Pipeline,
    concat_2d_f32: Pipeline,
    chunk_accum_add_f32: Pipeline,
    scale_vec_f32: Pipeline,
    matvec_i8_small_m8_f32: Pipeline,
    chunk_means_batch_f32: Pipeline,
    swa_prefill_f32: Pipeline,
    causal_sdpa_prefill_hd256_f32: Pipeline,
    causal_sdpa_prefill_kvi8_hd256_f32: Pipeline,
    tap_hidden_copy_f32: Pipeline,
    copy_f32: Pipeline,
    zero_f32: Pipeline,
    apply_penalties_verify_f32: Pipeline,
    topk_splitv_stage1_f32: Pipeline,
    topk_splitv_stage2_f32: Pipeline,
    topk_splitv_stats_stage1_f32: Pipeline,
    topk_splitv_stats_stage2_f32: Pipeline,
    i8_to_coarse2_g64: Pipeline,
    coarse2_lm_head_topk_stage1_f32: Pipeline,
    coarse2_lm_head_topk_windowed_stage1_f32: Pipeline,
    coarse2_topk_stage2_f32: Pipeline,
    i8_rescore_candidates_f32: Pipeline,
    rescore_sort_sample_mtp_f32: Pipeline,
    rescore_sort_sample_mtp_gated_f32: Pipeline,
    rescore_sort_sample_mtp_gated_v2_f32: Pipeline,
    i8_to_q4_g64: Pipeline,
    mtp_prep_combine_f16emb_f32: Pipeline,
    mtp_prep_combine_f32emb_f32: Pipeline,
    gemv_q4_g64_f32: Pipeline,
    gemv_q4_g64_qkv_f32: Pipeline,
    gemv_q4_g64_swiglu_f32: Pipeline,
    gemv_q4_g64_batch_f32: Pipeline,
    gemv_q4_g64_qkv_batch_f32: Pipeline,
    gemv_q4_g64_swiglu_batch_f32: Pipeline,
    coarse2_lm_head_topk_windowed_batch_stage1_f32: Pipeline,
    coarse2_lm_head_topk_stage2_batch_f32: Pipeline,
    coarse2_rescore_i8_batch_f32: Pipeline,
    rescore_sort_sample_mtp_batch_f32: Pipeline,
    pack_i8_to_w8a8_b256: Pipeline,
    silu_mul_fwht_i8_b256: Pipeline,
    kv_write_f32: Pipeline,
    kv_write_i8: Pipeline,
    kv_write_q4: Pipeline,
    update_block_bounds_f32: Pipeline,
    update_block_bounds_i8: Pipeline,
    update_block_bounds_q4: Pipeline,
    block_sparse_score_decode: Pipeline,
    block_sparse_score_prefill: Pipeline,
    block_sparse_radix_topk: Pipeline,
    block_sparse_sdpa_decode_f32: Pipeline,
    block_sparse_sdpa_decode_i8: Pipeline,
    block_sparse_sdpa_decode_q4: Pipeline,
    block_sparse_sdpa_prefill_f32: Pipeline,
    block_sparse_sdpa_prefill_i8: Pipeline,
    block_sparse_sdpa_prefill_q4: Pipeline,

    pub fn init(device: *Device) MetalError!Qwen38KernelLib {
        return initFromData(device, qwen38_gdn_metallib_bytes);
    }

    pub fn initFromData(device: *Device, metallib_bytes: []const u8) MetalError!Qwen38KernelLib {
        var lib: Qwen38KernelLib = undefined;
        lib.library = try device.loadLibraryFromData(metallib_bytes);
        errdefer lib.library.deinit();

        const jobs = [_]Pipeline.ParallelJob{
            .{ .fn_name = "qwen38_gdn_conv1d_silu_f32", .dst_req = &lib.gdn_conv1d_silu_f32 },
            .{ .fn_name = "qwen38_gdn_conv1d_silu_out_f32", .dst_req = &lib.gdn_conv1d_silu_out_f32 },
            .{ .fn_name = "qwen38_gdn_step_f32", .dst_req = &lib.gdn_step_f32 },
            .{ .fn_name = "qwen38_gdn_step_hd128_f32", .dst_req = &lib.gdn_step_hd128_f32 },
            .{ .fn_name = "qwen38_gdn_smallm_hd128_f32", .dst_req = &lib.gdn_smallm_hd128_f32 },
            .{ .fn_name = "qwen38_gdn_prefill_f32", .dst_req = &lib.gdn_prefill_f32 },
            .{ .fn_name = "qwen38_gdn_prefill_wy_f32", .dst_req = &lib.gdn_prefill_wy_f32 },
            .{ .fn_name = "qwen38_gdn_prefill_wy_pingpong_f32", .dst_req = &lib.gdn_prefill_wy_pingpong_f32 },
            .{ .fn_name = "qwen38_gdn_verify_pingpong_hd128_f32", .dst_req = &lib.gdn_verify_pingpong_hd128_f32 },
            .{ .fn_name = "qwen38_gdn_prefill_wy_f16out", .dst_req = &lib.gdn_prefill_wy_f16out },
            .{ .fn_name = "qwen38_gdn_replay_state_f32", .dst_req = &lib.gdn_replay_state_f32 },
            .{ .fn_name = "qwen38_gdn_replay_wy_hd128_f32", .dst_req = &lib.gdn_replay_wy_hd128_f32 },
            .{ .fn_name = "qwen38_gdn_replay_direct_hd128_f32", .dst_req = &lib.gdn_replay_direct_hd128_f32 },
            .{ .fn_name = "qwen38_gdn_conv_commit_replay_f32", .dst_req = &lib.gdn_conv_commit_replay_f32 },
            .{ .fn_name = "qwen38_gdn_conv_commit_batch_m1_f32", .dst_req = &lib.gdn_conv_commit_batch_m1_f32 },
            .{ .fn_name = "qwen38_gdn_commit_replay_hd128_f32", .dst_req = &lib.gdn_commit_replay_hd128_f32 },
            .{ .fn_name = "qwen38_gdn_conv_step_m1_hd128_dvsplit_f32", .dst_req = &lib.gdn_conv_step_m1_hd128_dvsplit_f32 },
            .{ .fn_name = "qwen38_gdn_conv_step_batch_m1_hd128_dvsplit_f32", .dst_req = &lib.gdn_conv_step_batch_m1_hd128_dvsplit_f32 },
            .{ .fn_name = "qwen38_gdn_conv_step_multi_pingpong_hd128_m2_f32", .dst_req = &lib.gdn_conv_step_multi_pingpong_hd128_m2_f32 },
            .{ .fn_name = "qwen38_gdn_conv_step_multi_pingpong_hd128_m3_f32", .dst_req = &lib.gdn_conv_step_multi_pingpong_hd128_m3_f32 },
            .{ .fn_name = "qwen38_gdn_conv_step_multi_pingpong_hd128_m4_f32", .dst_req = &lib.gdn_conv_step_multi_pingpong_hd128_m4_f32 },
            .{ .fn_name = "qwen38_gdn_conv_step_multi_pingpong_hd128_m5_f32", .dst_req = &lib.gdn_conv_step_multi_pingpong_hd128_m5_f32 },
            .{ .fn_name = "qwen38_gdn_conv_step_multi_pingpong_hd128_m6_f32", .dst_req = &lib.gdn_conv_step_multi_pingpong_hd128_m6_f32 },
            .{ .fn_name = "qwen38_gdn_conv_step_multi_pingpong_hd128_m7_f32", .dst_req = &lib.gdn_conv_step_multi_pingpong_hd128_m7_f32 },
            .{ .fn_name = "qwen38_gdn_conv_step_multi_pingpong_hd128_m8_f32", .dst_req = &lib.gdn_conv_step_multi_pingpong_hd128_m8_f32 },
            .{ .fn_name = "qwen38_gdn_conv_step_multi_pingpong_hd128_m9to17_f32", .dst_req = &lib.gdn_conv_step_multi_pingpong_hd128_m9to17_f32 },
            .{ .fn_name = "qwen38_gdn_conv_step_batch_pingpong_hd128_m8_f32", .dst_req = &lib.gdn_conv_step_batch_pingpong_hd128_m8_f32 },
            .{ .fn_name = "qwen38_gdn_conv_step_batch_pingpong_hd128_m17_f32", .dst_req = &lib.gdn_conv_step_batch_pingpong_hd128_m17_f32 },
            .{ .fn_name = "qwen38_gdn_norm_gate_f32", .dst_req = &lib.gdn_norm_gate_f32 },
            .{ .fn_name = "qwen38_gdn_norm_gate_fwht_f32", .dst_req = &lib.gdn_norm_gate_fwht_f32 },
            .{ .fn_name = "qwen38_gdn_norm_gate_fwht_i8_pc", .dst_req = &lib.gdn_norm_gate_fwht_i8_pc },
            .{ .fn_name = "qwen38_rope_partial_f32", .dst_req = &lib.rope_partial_f32 },
            .{ .fn_name = "qwen38_full_q_prep_f32", .dst_req = &lib.full_q_prep_f32 },
            .{ .fn_name = "qwen38_full_q_prep_gqa_f16", .dst_req = &lib.full_q_prep_gqa_f16 },
            .{ .fn_name = "qwen38_full_kv_prep_i8", .dst_req = &lib.full_kv_prep_i8 },
            .{ .fn_name = "qwen38_rope_partial_mrope_f32", .dst_req = &lib.rope_partial_mrope_f32 },
            .{ .fn_name = "qwen38_rope_partial_chunked_prefix_f32", .dst_req = &lib.rope_partial_chunked_prefix_f32 },
            .{ .fn_name = "qwen38_split_q_gate_f32", .dst_req = &lib.split_q_gate_f32 },
            .{ .fn_name = "qwen38_apply_sigmoid_gate_f32", .dst_req = &lib.apply_sigmoid_gate_f32 },
            .{ .fn_name = "qwen38_apply_sigmoid_gate_to_f16", .dst_req = &lib.apply_sigmoid_gate_to_f16 },
            .{ .fn_name = "qwen38_embed_lookup_f16_to_f32", .dst_req = &lib.embed_lookup_f16_to_f32 },
            .{ .fn_name = "qwen38_concat_2d_f32", .dst_req = &lib.concat_2d_f32 },
            .{ .fn_name = "qwen38_chunk_accum_add_f32", .dst_req = &lib.chunk_accum_add_f32 },
            .{ .fn_name = "qwen38_scale_vec_f32", .dst_req = &lib.scale_vec_f32 },
            .{ .fn_name = "qwen38_matvec_i8_small_m8_f32", .dst_req = &lib.matvec_i8_small_m8_f32 },
            .{ .fn_name = "qwen38_chunk_means_batch_f32", .dst_req = &lib.chunk_means_batch_f32 },
            .{ .fn_name = "qwen38_swa_prefill_f32", .dst_req = &lib.swa_prefill_f32 },
            .{ .fn_name = "qwen38_causal_sdpa_prefill_hd256_f32", .dst_req = &lib.causal_sdpa_prefill_hd256_f32 },
            .{ .fn_name = "qwen38_causal_sdpa_prefill_kvi8_hd256_f32", .dst_req = &lib.causal_sdpa_prefill_kvi8_hd256_f32 },
            .{ .fn_name = "qwen38_tap_hidden_copy_f32", .dst_req = &lib.tap_hidden_copy_f32 },
            .{ .fn_name = "qwen38_copy_f32", .dst_req = &lib.copy_f32 },
            .{ .fn_name = "qwen38_zero_f32", .dst_req = &lib.zero_f32 },
            .{ .fn_name = "qwen38_apply_penalties_verify_f32", .dst_req = &lib.apply_penalties_verify_f32 },
            .{ .fn_name = "qwen38_topk_splitv_stage1_f32", .dst_req = &lib.topk_splitv_stage1_f32 },
            .{ .fn_name = "qwen38_topk_splitv_stage2_f32", .dst_req = &lib.topk_splitv_stage2_f32 },
            .{ .fn_name = "qwen38_topk_splitv_stats_stage1_f32", .dst_req = &lib.topk_splitv_stats_stage1_f32 },
            .{ .fn_name = "qwen38_topk_splitv_stats_stage2_f32", .dst_req = &lib.topk_splitv_stats_stage2_f32 },
            .{ .fn_name = "qwen38_i8_to_coarse2_g64", .dst_req = &lib.i8_to_coarse2_g64 },
            .{ .fn_name = "qwen38_coarse2_lm_head_topk_stage1_f32", .dst_req = &lib.coarse2_lm_head_topk_stage1_f32 },
            .{ .fn_name = "qwen38_coarse2_lm_head_topk_windowed_stage1_f32", .dst_req = &lib.coarse2_lm_head_topk_windowed_stage1_f32 },
            .{ .fn_name = "qwen38_coarse2_topk_stage2_f32", .dst_req = &lib.coarse2_topk_stage2_f32 },
            .{ .fn_name = "qwen38_i8_rescore_candidates_f32", .dst_req = &lib.i8_rescore_candidates_f32 },
            .{ .fn_name = "qwen38_rescore_sort_sample_mtp_f32", .dst_req = &lib.rescore_sort_sample_mtp_f32 },
            .{ .fn_name = "qwen38_rescore_sort_sample_mtp_gated_f32", .dst_req = &lib.rescore_sort_sample_mtp_gated_f32 },
            .{ .fn_name = "qwen38_rescore_sort_sample_mtp_gated_v2_f32", .dst_req = &lib.rescore_sort_sample_mtp_gated_v2_f32 },
            .{ .fn_name = "qwen38_i8_to_q4_g64", .dst_req = &lib.i8_to_q4_g64 },
            .{ .fn_name = "qwen38_mtp_prep_combine_f16emb_f32", .dst_req = &lib.mtp_prep_combine_f16emb_f32 },
            .{ .fn_name = "qwen38_mtp_prep_combine_f32emb_f32", .dst_req = &lib.mtp_prep_combine_f32emb_f32 },
            .{ .fn_name = "qwen38_gemv_q4_g64_f32", .dst_req = &lib.gemv_q4_g64_f32 },
            .{ .fn_name = "qwen38_gemv_q4_g64_qkv_f32", .dst_req = &lib.gemv_q4_g64_qkv_f32 },
            .{ .fn_name = "qwen38_gemv_q4_g64_swiglu_f32", .dst_req = &lib.gemv_q4_g64_swiglu_f32 },
            .{ .fn_name = "qwen38_gemv_q4_g64_batch_f32", .dst_req = &lib.gemv_q4_g64_batch_f32 },
            .{ .fn_name = "qwen38_gemv_q4_g64_qkv_batch_f32", .dst_req = &lib.gemv_q4_g64_qkv_batch_f32 },
            .{ .fn_name = "qwen38_gemv_q4_g64_swiglu_batch_f32", .dst_req = &lib.gemv_q4_g64_swiglu_batch_f32 },
            .{ .fn_name = "qwen38_coarse2_lm_head_topk_windowed_batch_stage1_f32", .dst_req = &lib.coarse2_lm_head_topk_windowed_batch_stage1_f32 },
            .{ .fn_name = "qwen38_coarse2_lm_head_topk_stage2_batch_f32", .dst_req = &lib.coarse2_lm_head_topk_stage2_batch_f32 },
            .{ .fn_name = "qwen38_coarse2_rescore_i8_batch_f32", .dst_req = &lib.coarse2_rescore_i8_batch_f32 },
            .{ .fn_name = "qwen38_rescore_sort_sample_mtp_batch_f32", .dst_req = &lib.rescore_sort_sample_mtp_batch_f32 },
            .{ .fn_name = "qwen38_pack_i8_to_w8a8_b256", .dst_req = &lib.pack_i8_to_w8a8_b256 },
            .{ .fn_name = "qwen38_silu_mul_fwht_i8_b256", .dst_req = &lib.silu_mul_fwht_i8_b256 },
            .{ .fn_name = "qwen38_kv_write_f32", .dst_req = &lib.kv_write_f32 },
            .{ .fn_name = "qwen38_kv_write_i8", .dst_req = &lib.kv_write_i8 },
            .{ .fn_name = "qwen38_kv_write_q4", .dst_req = &lib.kv_write_q4 },
            .{ .fn_name = "qwen38_update_block_bounds_f32", .dst_req = &lib.update_block_bounds_f32 },
            .{ .fn_name = "qwen38_update_block_bounds_i8", .dst_req = &lib.update_block_bounds_i8 },
            .{ .fn_name = "qwen38_update_block_bounds_q4", .dst_req = &lib.update_block_bounds_q4 },
            .{ .fn_name = "qwen38_block_sparse_score_decode", .dst_req = &lib.block_sparse_score_decode },
            .{ .fn_name = "qwen38_block_sparse_score_prefill", .dst_req = &lib.block_sparse_score_prefill },
            .{ .fn_name = "qwen38_block_sparse_radix_topk", .dst_req = &lib.block_sparse_radix_topk },
            .{ .fn_name = "qwen38_block_sparse_sdpa_decode_f32", .dst_req = &lib.block_sparse_sdpa_decode_f32 },
            .{ .fn_name = "qwen38_block_sparse_sdpa_decode_i8", .dst_req = &lib.block_sparse_sdpa_decode_i8 },
            .{ .fn_name = "qwen38_block_sparse_sdpa_decode_q4", .dst_req = &lib.block_sparse_sdpa_decode_q4 },
            .{ .fn_name = "qwen38_block_sparse_sdpa_prefill_f32", .dst_req = &lib.block_sparse_sdpa_prefill_f32 },
            .{ .fn_name = "qwen38_block_sparse_sdpa_prefill_i8", .dst_req = &lib.block_sparse_sdpa_prefill_i8 },
            .{ .fn_name = "qwen38_block_sparse_sdpa_prefill_q4", .dst_req = &lib.block_sparse_sdpa_prefill_q4 },
        };
        try Pipeline.initManyParallel(device, &lib.library, &jobs);
        return lib;
    }

    pub fn deinit(self: *Qwen38KernelLib) void {
        self.block_sparse_sdpa_prefill_q4.deinit();
        self.block_sparse_sdpa_prefill_i8.deinit();
        self.block_sparse_sdpa_prefill_f32.deinit();
        self.block_sparse_sdpa_decode_q4.deinit();
        self.block_sparse_sdpa_decode_i8.deinit();
        self.block_sparse_sdpa_decode_f32.deinit();
        self.block_sparse_radix_topk.deinit();
        self.block_sparse_score_prefill.deinit();
        self.block_sparse_score_decode.deinit();
        self.update_block_bounds_q4.deinit();
        self.update_block_bounds_i8.deinit();
        self.update_block_bounds_f32.deinit();
        self.kv_write_q4.deinit();
        self.kv_write_i8.deinit();
        self.kv_write_f32.deinit();
        self.silu_mul_fwht_i8_b256.deinit();
        self.pack_i8_to_w8a8_b256.deinit();
        self.rescore_sort_sample_mtp_batch_f32.deinit();
        self.coarse2_rescore_i8_batch_f32.deinit();
        self.coarse2_lm_head_topk_stage2_batch_f32.deinit();
        self.coarse2_lm_head_topk_windowed_batch_stage1_f32.deinit();
        self.gemv_q4_g64_swiglu_batch_f32.deinit();
        self.gemv_q4_g64_qkv_batch_f32.deinit();
        self.gemv_q4_g64_batch_f32.deinit();
        self.gemv_q4_g64_swiglu_f32.deinit();
        self.gemv_q4_g64_qkv_f32.deinit();
        self.gemv_q4_g64_f32.deinit();
        self.mtp_prep_combine_f32emb_f32.deinit();
        self.mtp_prep_combine_f16emb_f32.deinit();
        self.i8_to_q4_g64.deinit();
        self.rescore_sort_sample_mtp_gated_v2_f32.deinit();
        self.rescore_sort_sample_mtp_gated_f32.deinit();
        self.rescore_sort_sample_mtp_f32.deinit();
        self.i8_rescore_candidates_f32.deinit();
        self.coarse2_topk_stage2_f32.deinit();
        self.coarse2_lm_head_topk_windowed_stage1_f32.deinit();
        self.coarse2_lm_head_topk_stage1_f32.deinit();
        self.i8_to_coarse2_g64.deinit();
        self.topk_splitv_stats_stage2_f32.deinit();
        self.topk_splitv_stats_stage1_f32.deinit();
        self.topk_splitv_stage2_f32.deinit();
        self.topk_splitv_stage1_f32.deinit();
        self.apply_penalties_verify_f32.deinit();
        self.zero_f32.deinit();
        self.copy_f32.deinit();
        self.tap_hidden_copy_f32.deinit();
        self.causal_sdpa_prefill_kvi8_hd256_f32.deinit();
        self.causal_sdpa_prefill_hd256_f32.deinit();
        self.swa_prefill_f32.deinit();
        self.chunk_means_batch_f32.deinit();
        self.matvec_i8_small_m8_f32.deinit();
        self.scale_vec_f32.deinit();
        self.chunk_accum_add_f32.deinit();
        self.concat_2d_f32.deinit();
        self.embed_lookup_f16_to_f32.deinit();
        self.apply_sigmoid_gate_to_f16.deinit();
        self.apply_sigmoid_gate_f32.deinit();
        self.split_q_gate_f32.deinit();
        self.rope_partial_chunked_prefix_f32.deinit();
        self.rope_partial_mrope_f32.deinit();
        self.full_kv_prep_i8.deinit();
        self.full_q_prep_gqa_f16.deinit();
        self.full_q_prep_f32.deinit();
        self.rope_partial_f32.deinit();
        self.gdn_norm_gate_fwht_i8_pc.deinit();
        self.gdn_norm_gate_fwht_f32.deinit();
        self.gdn_norm_gate_f32.deinit();
        self.gdn_conv_step_batch_pingpong_hd128_m17_f32.deinit();
        self.gdn_conv_step_batch_pingpong_hd128_m8_f32.deinit();
        self.gdn_conv_step_multi_pingpong_hd128_m9to17_f32.deinit();
        self.gdn_conv_step_multi_pingpong_hd128_m8_f32.deinit();
        self.gdn_conv_step_multi_pingpong_hd128_m7_f32.deinit();
        self.gdn_conv_step_multi_pingpong_hd128_m6_f32.deinit();
        self.gdn_conv_step_multi_pingpong_hd128_m5_f32.deinit();
        self.gdn_conv_step_multi_pingpong_hd128_m4_f32.deinit();
        self.gdn_conv_step_multi_pingpong_hd128_m3_f32.deinit();
        self.gdn_conv_step_multi_pingpong_hd128_m2_f32.deinit();
        self.gdn_conv_step_batch_m1_hd128_dvsplit_f32.deinit();
        self.gdn_conv_step_m1_hd128_dvsplit_f32.deinit();
        self.gdn_commit_replay_hd128_f32.deinit();
        self.gdn_conv_commit_batch_m1_f32.deinit();
        self.gdn_conv_commit_replay_f32.deinit();
        self.gdn_replay_direct_hd128_f32.deinit();
        self.gdn_replay_wy_hd128_f32.deinit();
        self.gdn_replay_state_f32.deinit();
        self.gdn_prefill_wy_f16out.deinit();
        self.gdn_verify_pingpong_hd128_f32.deinit();
        self.gdn_prefill_wy_pingpong_f32.deinit();
        self.gdn_prefill_wy_f32.deinit();
        self.gdn_prefill_f32.deinit();
        self.gdn_smallm_hd128_f32.deinit();
        self.gdn_step_hd128_f32.deinit();
        self.gdn_step_f32.deinit();
        self.gdn_conv1d_silu_out_f32.deinit();
        self.gdn_conv1d_silu_f32.deinit();
        self.library.deinit();
    }

    pub fn encodeGdnConv1dSilu(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state: BufferSlice,
        qkv_out: BufferSlice,
        seq_len: usize,
        conv_dim: usize,
        kernel_size: usize,
    ) MetalError!void {
        if (seq_len == 0 or conv_dim == 0) return;
        const params = GdnConvParams{
            .seq_len = try checkedU32(seq_len),
            .conv_dim = try checkedU32(conv_dim),
            .kernel_size = try checkedU32(kernel_size),
        };
        const max_tg: u64 = @min(@as(u64, 256), self.gdn_conv1d_silu_f32.max_total_threads_per_threadgroup);
        const tg_x: u64 = @min(@as(u64, @intCast(conv_dim)), max_tg);
        try enc.dispatchThreads(
            &self.gdn_conv1d_silu_f32,
            .{ @intCast(conv_dim), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ qkv_in.binding(0), conv_w.binding(1), conv_state.binding(2), qkv_out.binding(3) },
            &.{BytesBinding.fromValue(GdnConvParams, &params, 4)},
        );
    }

    pub fn encodeGdnConv1dSiluOut(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state_in: BufferSlice,
        conv_state_out: BufferSlice,
        qkv_out: BufferSlice,
        seq_len: usize,
        conv_dim: usize,
        kernel_size: usize,
    ) MetalError!void {
        if (seq_len == 0 or conv_dim == 0) return;
        const params = GdnConvParams{
            .seq_len = try checkedU32(seq_len),
            .conv_dim = try checkedU32(conv_dim),
            .kernel_size = try checkedU32(kernel_size),
        };
        const max_tg: u64 = @min(@as(u64, 256), self.gdn_conv1d_silu_out_f32.max_total_threads_per_threadgroup);
        const tg_x: u64 = @min(@as(u64, @intCast(conv_dim)), max_tg);
        try enc.dispatchThreads(
            &self.gdn_conv1d_silu_out_f32,
            .{ @intCast(conv_dim), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ qkv_in.binding(0), conv_w.binding(1), conv_state_in.binding(2), conv_state_out.binding(3), qkv_out.binding(4) },
            &.{BytesBinding.fromValue(GdnConvParams, &params, 5)},
        );
    }

    pub fn encodeGdnConvCommitReplay(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        cap_qkv_in: BufferSlice,
        conv_base: BufferSlice,
        conv_alt: BufferSlice,
        seq_len: usize,
        conv_dim: usize,
        kernel_size: usize,
        max_c: usize,
    ) MetalError!void {
        if (seq_len == 0 or max_c == 0 or kernel_size <= 1) return;
        const params = GdnConvCommitParams{
            .seq_len = try checkedU32(seq_len),
            .conv_dim = try checkedU32(conv_dim),
            .kernel_size = try checkedU32(kernel_size),
            .max_c = try checkedU32(max_c),
        };
        const max_tg: u64 = @min(@as(u64, 256), self.gdn_conv_commit_replay_f32.max_total_threads_per_threadgroup);
        const tg_x: u64 = @min(@as(u64, @intCast(max_c)), max_tg);
        try enc.dispatchThreads(
            &self.gdn_conv_commit_replay_f32,
            .{ @intCast(max_c), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ cap_qkv_in.binding(0), conv_base.binding(1), conv_alt.binding(2) },
            &.{BytesBinding.fromValue(GdnConvCommitParams, &params, 3)},
        );
    }

    pub fn encodeGdnConvCommitBatchM1(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        slots: []const GdnBatchSlotDesc,
        conv_dim: usize,
        max_c: usize,
    ) MetalError!void {
        if (slots.len == 0 or max_c == 0) return;
        const params = GdnConvCommitParams{
            .seq_len = try checkedU32(slots.len),
            .conv_dim = try checkedU32(conv_dim),
            .kernel_size = 4,
            .max_c = try checkedU32(max_c),
        };
        const max_tg: u64 = @min(@as(u64, 256), self.gdn_conv_commit_batch_m1_f32.max_total_threads_per_threadgroup);
        const tg_x: u64 = @min(@as(u64, @intCast(max_c)), max_tg);
        try enc.dispatchThreads(
            &self.gdn_conv_commit_batch_m1_f32,
            .{ @intCast(max_c), @intCast(slots.len), 1 },
            .{ tg_x, 1, 1 },
            &.{qkv_in.binding(0)},
            &.{
                BytesBinding.fromValue(GdnConvCommitParams, &params, 1),
                .{ .ptr = @ptrCast(slots.ptr), .length = @intCast(slots.len * @sizeOf(GdnBatchSlotDesc)), .index = 2 },
            },
        );
    }

    pub fn encodeGdnCommitReplayHd128(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        state_base: BufferSlice,
        state_alt: BufferSlice,
        cap_sk: BufferSlice,
        cap_delta: BufferSlice,
        cap_decay: BufferSlice,
        accepted_count: usize,
        num_k_heads: usize,
        num_v_heads: usize,
    ) MetalError!void {
        if (accepted_count == 0 or accepted_count > 16) return error.InvalidThreadgroupSize;
        const params = GdnDvSplitParams{
            .seq_len = try checkedU32(accepted_count),
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .replay_acc = try checkedU32(accepted_count),
            .q_scale = 1.0 / @sqrt(@as(f32, 128.0)),
        };
        try enc.dispatchThreadgroups(
            &self.gdn_commit_replay_hd128_f32,
            .{ @intCast(num_v_heads * 4), 1, 1 },
            .{ 128, 1, 1 },
            &.{ state_base.binding(0), state_alt.binding(1), cap_sk.binding(2), cap_delta.binding(3), cap_decay.binding(4) },
            &.{BytesBinding.fromValue(GdnDvSplitParams, &params, 5)},
        );
    }

    pub fn encodeGdnConvStepM1Hd128DvSplit(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state_in: BufferSlice,
        conv_state_out: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        state: BufferSlice,
        raw_out: BufferSlice,
        rep_sk: BufferSlice,
        rep_delta: BufferSlice,
        rep_decay: BufferSlice,
        num_k_heads: usize,
        num_v_heads: usize,
        replay_acc: usize,
        write_qk_conv: bool,
    ) MetalError!void {
        const params = GdnDvSplitParams{
            .seq_len = 1,
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .replay_acc = try checkedU32(replay_acc),
            .eps = 1e-6,
            .norm_eps = 1e-6,
            .q_scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .flags = if (write_qk_conv) 1 else 0,
        };
        try enc.dispatchThreadgroups(
            &self.gdn_conv_step_m1_hd128_dvsplit_f32,
            .{ @intCast(num_v_heads * 4), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                qkv_in.binding(0),
                conv_w.binding(1),
                conv_state_in.binding(2),
                conv_state_out.binding(3),
                a_in.binding(4),
                b_in.binding(5),
                a_log.binding(6),
                dt_bias.binding(7),
                state.binding(8),
                raw_out.binding(9),
                rep_sk.binding(10),
                rep_delta.binding(11),
                rep_decay.binding(12),
            },
            &.{BytesBinding.fromValue(GdnDvSplitParams, &params, 13)},
        );
    }

    pub fn encodeGdnConvStepMultiPingPongHd128DvSplit(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_base: BufferSlice,
        conv_alt: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        state_base: BufferSlice,
        state_alt: BufferSlice,
        raw_out: BufferSlice,
        cap_qkv_in: BufferSlice,
        cap_sk: BufferSlice,
        cap_delta: BufferSlice,
        cap_decay: BufferSlice,
        rep_sk: BufferSlice,
        rep_delta: BufferSlice,
        rep_decay: BufferSlice,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        replay_acc: usize,
        flags: u32,
    ) MetalError!void {
        if (seq_len < 2 or seq_len > 17) return error.InvalidThreadgroupSize;
        const params = GdnDvSplitParams{
            .seq_len = try checkedU32(seq_len),
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .replay_acc = try checkedU32(replay_acc),
            .eps = 1e-6,
            .norm_eps = 1e-6,
            .q_scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .flags = flags,
        };
        const pipe: *const Pipeline = switch (seq_len) {
            2 => &self.gdn_conv_step_multi_pingpong_hd128_m2_f32,
            3 => &self.gdn_conv_step_multi_pingpong_hd128_m3_f32,
            4 => &self.gdn_conv_step_multi_pingpong_hd128_m4_f32,
            5 => &self.gdn_conv_step_multi_pingpong_hd128_m5_f32,
            6 => &self.gdn_conv_step_multi_pingpong_hd128_m6_f32,
            7 => &self.gdn_conv_step_multi_pingpong_hd128_m7_f32,
            8 => &self.gdn_conv_step_multi_pingpong_hd128_m8_f32,
            else => &self.gdn_conv_step_multi_pingpong_hd128_m9to17_f32,
        };
        const use_dvsplit = (seq_len <= 4);
        const grid_x: u64 = if (use_dvsplit) @intCast(num_v_heads * 4) else @intCast(num_v_heads);
        const tg_x: u64 = if (use_dvsplit) 128 else 512;
        try enc.dispatchThreadgroups(
            pipe,
            .{ grid_x, 1, 1 },
            .{ tg_x, 1, 1 },
            &.{
                qkv_in.binding(0),
                conv_w.binding(1),
                conv_base.binding(2),
                conv_alt.binding(3),
                a_in.binding(4),
                b_in.binding(5),
                a_log.binding(6),
                dt_bias.binding(7),
                state_base.binding(8),
                state_alt.binding(9),
                raw_out.binding(10),
                cap_qkv_in.binding(11),
                cap_sk.binding(12),
                cap_delta.binding(13),
                cap_decay.binding(14),
                rep_sk.binding(15),
                rep_delta.binding(16),
                rep_decay.binding(17),
            },
            &.{BytesBinding.fromValue(GdnDvSplitParams, &params, 18)},
        );
    }

    pub fn encodeGdnConvStepBatchM1Hd128DvSplit(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        raw_out: BufferSlice,
        slots: []const GdnBatchSlotDesc,
        num_k_heads: usize,
        num_v_heads: usize,
    ) MetalError!void {
        if (slots.len == 0) return;
        const params = GdnBatchDvSplitParams{
            .batch_size = try checkedU32(slots.len),
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .eps = 1e-6,
            .norm_eps = 1e-6,
            .q_scale = 1.0 / @sqrt(@as(f32, 128.0)),
        };
        try enc.dispatchThreadgroups(
            &self.gdn_conv_step_batch_m1_hd128_dvsplit_f32,
            .{ @intCast(num_v_heads * 4), @intCast(slots.len), 1 },
            .{ 128, 1, 1 },
            &.{
                qkv_in.binding(0),
                conv_w.binding(1),
                a_in.binding(2),
                b_in.binding(3),
                a_log.binding(4),
                dt_bias.binding(5),
                raw_out.binding(6),
            },
            &.{
                BytesBinding.fromValue(GdnBatchDvSplitParams, &params, 7),
                .{ .ptr = @ptrCast(slots.ptr), .length = @intCast(slots.len * @sizeOf(GdnBatchSlotDesc)), .index = 8 },
            },
        );
    }

    pub fn encodeGdnConvStepBatchPingPongHd128DvSplit(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        qkv_in: BufferSlice,
        conv_w: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        raw_out: BufferSlice,
        slots: []const GdnBatchSlotDesc,
        max_slot_m: usize,
        num_k_heads: usize,
        num_v_heads: usize,
    ) MetalError!void {
        if (slots.len == 0 or max_slot_m < 2 or max_slot_m > 17) return error.InvalidThreadgroupSize;
        const params = GdnBatchDvSplitParams{
            .batch_size = try checkedU32(slots.len),
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .eps = 1e-6,
            .norm_eps = 1e-6,
            .q_scale = 1.0 / @sqrt(@as(f32, 128.0)),
        };
        const pipe: *const Pipeline = if (max_slot_m <= 8)
            &self.gdn_conv_step_batch_pingpong_hd128_m8_f32
        else
            &self.gdn_conv_step_batch_pingpong_hd128_m17_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_v_heads), @intCast(slots.len), 1 },
            .{ 512, 1, 1 },
            &.{
                qkv_in.binding(0),
                conv_w.binding(1),
                a_in.binding(2),
                b_in.binding(3),
                a_log.binding(4),
                dt_bias.binding(5),
                raw_out.binding(6),
            },
            &.{
                BytesBinding.fromValue(GdnBatchDvSplitParams, &params, 7),
                .{ .ptr = @ptrCast(slots.ptr), .length = @intCast(slots.len * @sizeOf(GdnBatchSlotDesc)), .index = 8 },
            },
        );
    }

    pub fn encodeGdnNormGateF32(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        raw_out: BufferSlice,
        z_in: BufferSlice,
        norm_w: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        num_v_heads: usize,
        norm_eps: f32,
        gate_mode: u32,
    ) MetalError!void {
        if (seq_len == 0 or num_v_heads == 0) return;
        const val_dim = num_v_heads * 128;
        const params = GdnNormGateFwhtParams{
            .seq_len = try checkedU32(seq_len),
            .num_v_heads = try checkedU32(num_v_heads),
            .val_dim = try checkedU32(val_dim),
            .num_blocks = try checkedU32(val_dim / 256),
            .norm_eps = norm_eps,
            .seed = 0,
            .gate_mode = gate_mode,
        };
        try enc.dispatchThreadgroups(
            &self.gdn_norm_gate_f32,
            .{ @intCast(num_v_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ raw_out.binding(0), z_in.binding(1), norm_w.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(GdnNormGateFwhtParams, &params, 4)},
        );
    }

    pub fn encodeGdnNormGateFwhtF32(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        raw_out: BufferSlice,
        z_in: BufferSlice,
        norm_w: BufferSlice,
        out_rot: BufferSlice,
        seq_len: usize,
        num_v_heads: usize,
        norm_eps: f32,
        seed: u32,
        gate_mode: u32,
    ) MetalError!void {
        if (seq_len == 0 or num_v_heads == 0 or (num_v_heads % 2) != 0) return error.InvalidThreadgroupSize;
        const val_dim = num_v_heads * 128;
        const num_blocks = val_dim / 256;
        const params = GdnNormGateFwhtParams{
            .seq_len = try checkedU32(seq_len),
            .num_v_heads = try checkedU32(num_v_heads),
            .val_dim = try checkedU32(val_dim),
            .num_blocks = try checkedU32(num_blocks),
            .norm_eps = norm_eps,
            .seed = seed,
            .gate_mode = gate_mode,
        };
        try enc.dispatchThreadgroups(
            &self.gdn_norm_gate_fwht_f32,
            .{ @intCast(num_blocks), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ raw_out.binding(0), z_in.binding(1), norm_w.binding(2), out_rot.binding(3) },
            &.{BytesBinding.fromValue(GdnNormGateFwhtParams, &params, 4)},
        );
    }

    pub fn encodeGdnNormGateFwhtI8Pc(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        raw_out: BufferSlice,
        z_in: BufferSlice,
        norm_w: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        seq_len: usize,
        num_v_heads: usize,
        norm_eps: f32,
        seed: u32,
        gate_mode: u32,
    ) MetalError!void {
        if (seq_len == 0 or num_v_heads == 0 or (num_v_heads % 2) != 0) return error.InvalidThreadgroupSize;
        const val_dim = num_v_heads * 128;
        const num_blocks = val_dim / 256;
        if (num_blocks == 0 or num_blocks > 32) return error.InvalidThreadgroupSize;
        const params = GdnNormGateFwhtParams{
            .seq_len = try checkedU32(seq_len),
            .num_v_heads = try checkedU32(num_v_heads),
            .val_dim = try checkedU32(val_dim),
            .num_blocks = try checkedU32(num_blocks),
            .norm_eps = norm_eps,
            .seed = seed,
            .gate_mode = gate_mode,
        };
        try enc.dispatchThreadgroups(
            &self.gdn_norm_gate_fwht_i8_pc,
            .{ @intCast(seq_len), 1, 1 },
            .{ @intCast(num_blocks * 32), 1, 1 },
            &.{ raw_out.binding(0), z_in.binding(1), norm_w.binding(2), out_i8.binding(3), out_scales.binding(4) },
            &.{BytesBinding.fromValue(GdnNormGateFwhtParams, &params, 5)},
        );
    }

    pub fn encodeGdnPrefillWyPingPong(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        qkv_conv: BufferSlice,
        z_in: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        norm_w: BufferSlice,
        state_in: BufferSlice,
        state_out: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
        norm_eps: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        if (key_head_dim > 128 or val_head_dim > 128) return error.InvalidThreadgroupSize;
        const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(key_head_dim)));
        const params = GdnStepParams{
            .seq_len = try checkedU32(seq_len),
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .key_head_dim = try checkedU32(key_head_dim),
            .val_head_dim = try checkedU32(val_head_dim),
            .eps = 1e-6,
            .norm_eps = norm_eps,
            .q_scale = q_scale,
        };
        const use_fast_single_read = (seq_len <= 16 and key_head_dim == 128 and val_head_dim == 128);
        const pipe: *const Pipeline = if (use_fast_single_read)
            &self.gdn_verify_pingpong_hd128_f32
        else
            &self.gdn_prefill_wy_pingpong_f32;
        const tg_threads: u64 = if (use_fast_single_read) 512 else 128;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ tg_threads, 1, 1 },
            &.{
                qkv_conv.binding(0),
                z_in.binding(1),
                a_in.binding(2),
                b_in.binding(3),
                a_log.binding(4),
                dt_bias.binding(5),
                norm_w.binding(6),
                state_in.binding(7),
                state_out.binding(8),
                out.binding(9),
            },
            &.{BytesBinding.fromValue(GdnStepParams, &params, 10)},
        );
    }

    pub fn encodeGdnStepOrPrefill(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        qkv_conv: BufferSlice,
        z_in: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        norm_w: BufferSlice,
        state: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
        norm_eps: f32,
        use_wy_prefill: bool,
    ) MetalError!void {
        return self.encodeGdnStepOrPrefillWithGate(
            enc,
            qkv_conv,
            z_in,
            a_in,
            b_in,
            a_log,
            dt_bias,
            norm_w,
            state,
            out,
            seq_len,
            num_k_heads,
            num_v_heads,
            key_head_dim,
            val_head_dim,
            norm_eps,
            use_wy_prefill,
            0,
        );
    }

    pub fn encodeGdnStepOrPrefillWithGate(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        qkv_conv: BufferSlice,
        z_in: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        norm_w: BufferSlice,
        state: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
        norm_eps: f32,
        use_wy_prefill: bool,
        gate_mode: u32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(key_head_dim)));
        const params = GdnStepParams{
            .seq_len = try checkedU32(seq_len),
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .key_head_dim = try checkedU32(key_head_dim),
            .val_head_dim = try checkedU32(val_head_dim),
            .eps = 1e-6,
            .norm_eps = norm_eps,
            .q_scale = q_scale,
            .gate_mode = gate_mode,
        };
        const use_hd128_fast = (seq_len == 1 and key_head_dim == 128 and val_head_dim == 128);
        if (seq_len >= 2 and seq_len <= 16 and key_head_dim == 128 and val_head_dim == 128) {
            try enc.dispatchThreadgroups(
                &self.gdn_verify_pingpong_hd128_f32,
                .{ @intCast(num_v_heads), 1, 1 },
                .{ 512, 1, 1 },
                &.{
                    qkv_conv.binding(0),
                    z_in.binding(1),
                    a_in.binding(2),
                    b_in.binding(3),
                    a_log.binding(4),
                    dt_bias.binding(5),
                    norm_w.binding(6),
                    state.binding(7),
                    state.binding(8),
                    out.binding(9),
                },
                &.{BytesBinding.fromValue(GdnStepParams, &params, 10)},
            );
            return;
        }
        const pipe: *const Pipeline = if (use_hd128_fast)
            &self.gdn_step_hd128_f32
        else if (seq_len == 1)
            &self.gdn_step_f32
        else if (use_wy_prefill and key_head_dim <= 128 and val_head_dim <= 128)
            &self.gdn_prefill_wy_f32
        else
            &self.gdn_prefill_f32;
        const tg_threads: u64 = if (use_hd128_fast) 512 else 128;

        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ tg_threads, 1, 1 },
            &.{
                qkv_conv.binding(0),
                z_in.binding(1),
                a_in.binding(2),
                b_in.binding(3),
                a_log.binding(4),
                dt_bias.binding(5),
                norm_w.binding(6),
                state.binding(7),
                out.binding(8),
            },
            &.{BytesBinding.fromValue(GdnStepParams, &params, 9)},
        );
    }

    pub fn encodePartialRopeInPlace(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
    ) MetalError!void {
        return self.encodePartialRopeYarnInPlace(enc, data, seq_len, n_heads, head_dim, rotary_dim, pos_offset, rope_theta, 1.0, 262144, 32.0, 1.0);
    }

    pub fn encodePartialRopeYarnInPlace(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
        yarn_factor: f32,
        yarn_orig_max_pos: usize,
        yarn_beta_fast: f32,
        yarn_beta_slow: f32,
    ) MetalError!void {
        if (seq_len == 0 or rotary_dim == 0) return;
        const log_theta_f64: f64 = @log(@as(f64, rope_theta));
        const log_theta_hi: f32 = @floatCast(log_theta_f64);
        const log_theta_lo: f32 = @floatCast(log_theta_f64 - @as(f64, log_theta_hi));
        const params = PartialRopeParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rotary_dim = try checkedU32(rotary_dim),
            .pos_offset = try checkedU32(pos_offset),
            .rope_theta = rope_theta,
            .yarn_factor = yarn_factor,
            .yarn_orig_max_pos = try checkedU32(yarn_orig_max_pos),
            .yarn_beta_fast = yarn_beta_fast,
            .yarn_beta_slow = yarn_beta_slow,
            .log_theta_hi = log_theta_hi,
            .log_theta_lo = log_theta_lo,
        };
        const half_rot: u64 = @intCast(rotary_dim / 2);
        const tg_x: u64 = @min(half_rot, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.rope_partial_f32,
            .{ half_rot, @intCast(n_heads), @intCast(seq_len) },
            .{ tg_x, tg_y, 1 },
            &.{data.binding(0)},
            &.{BytesBinding.fromValue(PartialRopeParams, &params, 1)},
        );
    }

    pub fn encodeFullQPrep(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        q_src: BufferSlice,
        q_norm_w: BufferSlice,
        q_out: BufferSlice,
        gate_out: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        attn_output_gate: bool,
        eps: f32,
        rope_theta: f32,
        yarn_factor: f32,
        yarn_orig_max_pos: usize,
        yarn_beta_fast: f32,
        yarn_beta_slow: f32,
    ) MetalError!void {
        if (seq_len == 0 or n_heads == 0) return;
        const log_theta_f64: f64 = @log(@as(f64, rope_theta));
        const log_theta_hi: f32 = @floatCast(log_theta_f64);
        const log_theta_lo: f32 = @floatCast(log_theta_f64 - @as(f64, log_theta_hi));
        const params = FullQPrepParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rotary_dim = try checkedU32(rotary_dim),
            .pos_offset = try checkedU32(pos_offset),
            .attn_output_gate = if (attn_output_gate) 1 else 0,
            .eps = eps,
            .rope_theta = rope_theta,
            .yarn_factor = yarn_factor,
            .yarn_orig_max_pos = try checkedU32(yarn_orig_max_pos),
            .yarn_beta_fast = yarn_beta_fast,
            .yarn_beta_slow = yarn_beta_slow,
            .log_theta_hi = log_theta_hi,
            .log_theta_lo = log_theta_lo,
        };
        try enc.dispatchThreadgroups(
            &self.full_q_prep_f32,
            .{ @intCast(n_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ q_src.binding(0), q_norm_w.binding(1), q_out.binding(2), gate_out.binding(3) },
            &.{BytesBinding.fromValue(FullQPrepParams, &params, 4)},
        );
    }

    pub fn encodeFullQPrepGqaF16(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        q_src: BufferSlice,
        q_norm_w: BufferSlice,
        q_f16_out: BufferSlice,
        gate_out: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        attn_output_gate: bool,
        eps: f32,
        rope_theta: f32,
        yarn_factor: f32,
        yarn_orig_max_pos: usize,
        yarn_beta_fast: f32,
        yarn_beta_slow: f32,
    ) MetalError!void {
        if (seq_len == 0 or n_heads == 0 or n_kv_heads == 0) return;
        const gqa = n_heads / n_kv_heads;
        const padded_rows_per_kv = std.mem.alignForward(usize, seq_len * gqa, 64);
        const log_theta_f64: f64 = @log(@as(f64, rope_theta));
        const log_theta_hi: f32 = @floatCast(log_theta_f64);
        const log_theta_lo: f32 = @floatCast(log_theta_f64 - @as(f64, log_theta_hi));
        const params = FullQPrepGqaF16Params{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .rotary_dim = try checkedU32(rotary_dim),
            .pos_offset = try checkedU32(pos_offset),
            .attn_output_gate = if (attn_output_gate) 1 else 0,
            .padded_rows_per_kv = try checkedU32(padded_rows_per_kv),
            .eps = eps,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .rope_theta = rope_theta,
            .yarn_factor = yarn_factor,
            .yarn_orig_max_pos = try checkedU32(yarn_orig_max_pos),
            .yarn_beta_fast = yarn_beta_fast,
            .yarn_beta_slow = yarn_beta_slow,
            .log_theta_hi = log_theta_hi,
            .log_theta_lo = log_theta_lo,
        };
        try enc.dispatchThreadgroups(
            &self.full_q_prep_gqa_f16,
            .{ @intCast(n_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ q_src.binding(0), q_norm_w.binding(1), q_f16_out.binding(2), gate_out.binding(3) },
            &.{BytesBinding.fromValue(FullQPrepGqaF16Params, &params, 4)},
        );
    }

    pub fn encodeFullKvPrepI8(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_norm_w: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_pos_offset: usize,
        max_seq: usize,
        eps: f32,
        rope_theta: f32,
        yarn_factor: f32,
        yarn_orig_max_pos: usize,
        yarn_beta_fast: f32,
        yarn_beta_slow: f32,
    ) MetalError!void {
        if (seq_len == 0 or n_kv_heads == 0) return;
        const log_theta_f64: f64 = @log(@as(f64, rope_theta));
        const log_theta_hi: f32 = @floatCast(log_theta_f64);
        const log_theta_lo: f32 = @floatCast(log_theta_f64 - @as(f64, log_theta_hi));
        const params = FullKvPrepParams{
            .seq_len = try checkedU32(seq_len),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .rotary_dim = try checkedU32(rotary_dim),
            .pos_offset = try checkedU32(pos_offset),
            .rope_pos_offset = try checkedU32(rope_pos_offset),
            .max_seq = try checkedU32(max_seq),
            .eps = eps,
            .rope_theta = rope_theta,
            .yarn_factor = yarn_factor,
            .yarn_orig_max_pos = try checkedU32(yarn_orig_max_pos),
            .yarn_beta_fast = yarn_beta_fast,
            .yarn_beta_slow = yarn_beta_slow,
            .log_theta_hi = log_theta_hi,
            .log_theta_lo = log_theta_lo,
        };
        try enc.dispatchThreadgroups(
            &self.full_kv_prep_i8,
            .{ @intCast(n_kv_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ k_in.binding(0), v_in.binding(1), k_norm_w.binding(2), k_fine.binding(3), v_fine.binding(4), k_scales.binding(5), v_scales.binding(6) },
            &.{BytesBinding.fromValue(FullKvPrepParams, &params, 7)},
        );
    }

    pub fn encodeRopePartialMrope(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        pos_thw: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_add: usize,
        rope_theta: f32,
        yarn_factor: f32,
        yarn_orig_max_pos: usize,
        yarn_beta_fast: f32,
        yarn_beta_slow: f32,
        mrope_section: [3]u32,
        mrope_interleaved: bool,
    ) MetalError!void {
        if (seq_len == 0 or rotary_dim == 0) return;
        const log_theta_f64: f64 = @log(@as(f64, rope_theta));
        const log_theta_hi: f32 = @floatCast(log_theta_f64);
        const log_theta_lo: f32 = @floatCast(log_theta_f64 - @as(f64, log_theta_hi));
        const params = PartialMropeParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rotary_dim = try checkedU32(rotary_dim),
            .pos_add = try checkedU32(pos_add),
            .rope_theta = rope_theta,
            .yarn_factor = yarn_factor,
            .yarn_orig_max_pos = try checkedU32(yarn_orig_max_pos),
            .yarn_beta_fast = yarn_beta_fast,
            .yarn_beta_slow = yarn_beta_slow,
            .log_theta_hi = log_theta_hi,
            .log_theta_lo = log_theta_lo,
            .sec_t = mrope_section[0],
            .sec_h = mrope_section[1],
            .sec_w = mrope_section[2],
            .interleaved = if (mrope_interleaved) 1 else 0,
        };
        const half_rot: u64 = @intCast(rotary_dim / 2);
        const tg_x: u64 = @min(half_rot, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.rope_partial_mrope_f32,
            .{ half_rot, @intCast(n_heads), @intCast(seq_len) },
            .{ tg_x, tg_y, 1 },
            &.{ data.binding(0), pos_thw.binding(1) },
            &.{BytesBinding.fromValue(PartialMropeParams, &params, 2)},
        );
    }

    pub fn encodePartialRopeChunkedPrefixInPlace(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        data: BufferSlice,
        num_chunks: usize,
        prefix_len: usize,
        chunk_size: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        start_chunk_idx: usize,
        rope_theta: f32,
    ) MetalError!void {
        if (num_chunks == 0 or prefix_len == 0 or rotary_dim == 0) return;
        const params = PartialRopeChunkedPrefixParams{
            .num_chunks = try checkedU32(num_chunks),
            .prefix_len = try checkedU32(prefix_len),
            .chunk_size = try checkedU32(chunk_size),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rotary_dim = try checkedU32(rotary_dim),
            .start_chunk_idx = try checkedU32(start_chunk_idx),
            .rope_theta = rope_theta,
        };
        const half_rot: u64 = @intCast(rotary_dim / 2);
        const total_rows: u64 = @intCast(num_chunks * prefix_len);
        const tg_x: u64 = @min(half_rot, @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.rope_partial_chunked_prefix_f32,
            .{ half_rot, @intCast(n_heads), total_rows },
            .{ tg_x, tg_y, 1 },
            &.{data.binding(0)},
            &.{BytesBinding.fromValue(PartialRopeChunkedPrefixParams, &params, 1)},
        );
    }

    pub fn encodeSplitQGate(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        q_gate: BufferSlice,
        q_out: BufferSlice,
        gate_out: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = SplitQGateParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(head_dim)), @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.split_q_gate_f32,
            .{ @intCast(head_dim), @intCast(n_heads), @intCast(seq_len) },
            .{ tg_x, tg_y, 1 },
            &.{ q_gate.binding(0), q_out.binding(1), gate_out.binding(2) },
            &.{BytesBinding.fromValue(SplitQGateParams, &params, 3)},
        );
    }

    pub fn encodeApplySigmoidGate(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        attn_out: BufferSlice,
        gate: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = GateElemParams{ .count = try checkedU32(count) };
        const max_tg: u64 = @min(@as(u64, 256), self.apply_sigmoid_gate_f32.max_total_threads_per_threadgroup);
        const tg_x: u64 = @min(@as(u64, @intCast(count)), max_tg);
        try enc.dispatchThreads(
            &self.apply_sigmoid_gate_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ attn_out.binding(0), gate.binding(1) },
            &.{BytesBinding.fromValue(GateElemParams, &params, 2)},
        );
    }

    pub fn encodeEmbedLookupF16(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        tokens: BufferSlice,
        embed_f16: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        vocab_size: usize,
        d_model: usize,
    ) MetalError!void {
        if (seq_len == 0 or d_model == 0) return;
        const params = EmbedF16Params{
            .seq_len = try checkedU32(seq_len),
            .vocab_size = try checkedU32(vocab_size),
            .d_model = try checkedU32(d_model),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d_model)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.embed_lookup_f16_to_f32,
            .{ @intCast(d_model), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ tokens.binding(0), embed_f16.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(EmbedF16Params, &params, 3)},
        );
    }

    pub fn encodeGdnReplayState(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        qkv_conv: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        state: BufferSlice,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
        norm_eps: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = GdnStepParams{
            .seq_len = try checkedU32(seq_len),
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .key_head_dim = try checkedU32(key_head_dim),
            .val_head_dim = try checkedU32(val_head_dim),
            .eps = 1e-6,
            .norm_eps = norm_eps,
            .q_scale = 1.0,
        };
        if (key_head_dim == 128 and val_head_dim == 128 and seq_len <= 8) {
            try enc.dispatchThreadgroups(
                &self.gdn_replay_direct_hd128_f32,
                .{ 4, @intCast(num_v_heads), 1 },
                .{ 128, 1, 1 },
                &.{
                    qkv_conv.binding(0),
                    a_in.binding(1),
                    b_in.binding(2),
                    a_log.binding(3),
                    dt_bias.binding(4),
                    state.binding(5),
                },
                &.{BytesBinding.fromValue(GdnStepParams, &params, 6)},
            );
            return;
        }
        const pipe: *const Pipeline = if (key_head_dim == 128 and val_head_dim == 128)
            &self.gdn_replay_wy_hd128_f32
        else
            &self.gdn_replay_state_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                qkv_conv.binding(0),
                a_in.binding(1),
                b_in.binding(2),
                a_log.binding(3),
                dt_bias.binding(4),
                state.binding(5),
            },
            &.{BytesBinding.fromValue(GdnStepParams, &params, 6)},
        );
    }

    pub fn encodeConcat2d(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        a: BufferSlice,
        b: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        d_a: usize,
        d_b: usize,
    ) MetalError!void {
        if (seq_len == 0 or (d_a + d_b) == 0) return;
        const params = Concat2dParams{
            .seq_len = try checkedU32(seq_len),
            .d_a = try checkedU32(d_a),
            .d_b = try checkedU32(d_b),
        };
        const total_d = d_a + d_b;
        const tg_x: u64 = @min(@as(u64, @intCast(total_d)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.concat_2d_f32,
            .{ @intCast(total_d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ a.binding(0), b.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(Concat2dParams, &params, 3)},
        );
    }

    pub fn encodeChunkAccumAdd(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        emb: BufferSlice,
        accum: BufferSlice,
        seq_len: usize,
        d_model: usize,
        clear_first: bool,
    ) MetalError!void {
        if (d_model == 0) return;
        const params = ChunkAccumParams{
            .seq_len = try checkedU32(seq_len),
            .d_model = try checkedU32(d_model),
            .scale = 1.0,
            .clear_first = if (clear_first) 1 else 0,
        };
        const max_tg: u64 = @min(@as(u64, 256), self.chunk_accum_add_f32.max_total_threads_per_threadgroup);
        const tg_x: u64 = @min(@as(u64, @intCast(d_model)), max_tg);
        try enc.dispatchThreads(
            &self.chunk_accum_add_f32,
            .{ @intCast(d_model), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ emb.binding(0), accum.binding(1) },
            &.{BytesBinding.fromValue(ChunkAccumParams, &params, 2)},
        );
    }

    pub fn encodeScaleVec(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        src: BufferSlice,
        dst: BufferSlice,
        d_model: usize,
        scale: f32,
    ) MetalError!void {
        if (d_model == 0) return;
        const params = ChunkAccumParams{
            .seq_len = 1,
            .d_model = try checkedU32(d_model),
            .scale = scale,
            .clear_first = 0,
        };
        const max_tg: u64 = @min(@as(u64, 256), self.scale_vec_f32.max_total_threads_per_threadgroup);
        const tg_x: u64 = @min(@as(u64, @intCast(d_model)), max_tg);
        try enc.dispatchThreads(
            &self.scale_vec_f32,
            .{ @intCast(d_model), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ src.binding(0), dst.binding(1) },
            &.{BytesBinding.fromValue(ChunkAccumParams, &params, 2)},
        );
    }

    pub fn encodeMatvecI8SmallM8(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w_i8: BufferSlice,
        scales: BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or m > 8) return error.InvalidThreadgroupSize;
        const simd_w: u64 = self.matvec_i8_small_m8_f32.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const params = SmallM8Params{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
        };
        const simd_groups: u64 = 4;
        const rows_per_tg: u64 = simd_groups * 2;
        const tg_grid_x: u64 = (@as(u64, @intCast(n)) + rows_per_tg - 1) / rows_per_tg;
        try enc.dispatchThreadgroups(
            &self.matvec_i8_small_m8_f32,
            .{ tg_grid_x, 1, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ x.binding(0), w_i8.binding(1), scales.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(SmallM8Params, &params, 4)},
        );
    }

    /// Fused WY-transform Gated DeltaNet prefill writing directly to FP16 (`gdn_out_f16`)
    /// to eliminate the extra FP32 write + FP32->FP16 cast pass before NAX16 `out_proj`.
    pub fn encodeGdnPrefillWyToF16(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        qkv_conv: BufferSlice,
        z_in: BufferSlice,
        a_in: BufferSlice,
        b_in: BufferSlice,
        a_log: BufferSlice,
        dt_bias: BufferSlice,
        norm_w: BufferSlice,
        state: BufferSlice,
        out_f16: BufferSlice,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        key_head_dim: usize,
        val_head_dim: usize,
        norm_eps: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        if (key_head_dim > 128 or val_head_dim > 128) return error.InvalidThreadgroupSize;
        const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(key_head_dim)));
        const params = GdnStepParams{
            .seq_len = try checkedU32(seq_len),
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .key_head_dim = try checkedU32(key_head_dim),
            .val_head_dim = try checkedU32(val_head_dim),
            .eps = 1e-6,
            .norm_eps = norm_eps,
            .q_scale = q_scale,
        };
        try enc.dispatchThreadgroups(
            &self.gdn_prefill_wy_f16out,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                qkv_conv.binding(0),
                z_in.binding(1),
                a_in.binding(2),
                b_in.binding(3),
                a_log.binding(4),
                dt_bias.binding(5),
                norm_w.binding(6),
                state.binding(7),
                out_f16.binding(8),
            },
            &.{BytesBinding.fromValue(GdnStepParams, &params, 9)},
        );
    }

    pub fn encodeApplySigmoidGateToF16(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        attn_out: BufferSlice,
        gate: BufferSlice,
        out_f16: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = GateElemParams{ .count = try checkedU32(count) };
        const max_tg: u64 = @min(@as(u64, 256), self.apply_sigmoid_gate_to_f16.max_total_threads_per_threadgroup);
        const tg_x: u64 = @min(@as(u64, @intCast(count)), max_tg);
        try enc.dispatchThreads(
            &self.apply_sigmoid_gate_to_f16,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ attn_out.binding(0), gate.binding(1), out_f16.binding(2) },
            &.{BytesBinding.fromValue(GateElemParams, &params, 3)},
        );
    }

    pub fn encodeChunkMeansBatch(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        emb: BufferSlice,
        accum: BufferSlice,
        means_out: BufferSlice,
        seq_len: usize,
        d_model: usize,
        chunk_size: usize,
        start_pos: usize,
        init_fill: usize,
        num_refresh: usize,
        refresh_first_chunk: bool,
    ) MetalError!void {
        if (d_model == 0) return;
        if (chunk_size == 0) return error.InvalidThreadgroupSize;
        const params = BatchChunkMeansParams{
            .seq_len = try checkedU32(seq_len),
            .d_model = try checkedU32(d_model),
            .chunk_size = try checkedU32(chunk_size),
            .start_pos = try checkedU32(start_pos),
            .init_fill = try checkedU32(init_fill),
            .num_refresh = try checkedU32(num_refresh),
            .refresh_first_chunk = if (refresh_first_chunk) 1 else 0,
        };
        const max_tg: u64 = @min(@as(u64, 256), self.chunk_means_batch_f32.max_total_threads_per_threadgroup);
        const tg_x: u64 = @min(@as(u64, @intCast(d_model)), max_tg);
        try enc.dispatchThreads(
            &self.chunk_means_batch_f32,
            .{ @intCast(d_model), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ emb.binding(0), accum.binding(1), means_out.binding(2) },
            &.{BytesBinding.fromValue(BatchChunkMeansParams, &params, 3)},
        );
    }

    pub fn encodeSwaPrefill(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_pref: BufferSlice,
        v_pref: BufferSlice,
        k_ring: BufferSlice,
        v_ring: BufferSlice,
        k_cur: BufferSlice,
        v_cur: BufferSlice,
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
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or chunk_size == 0 or ring_cap == 0 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = SwaPrefillParams{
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
            &self.swa_prefill_f32,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_pref.binding(1),
                v_pref.binding(2),
                k_ring.binding(3),
                v_ring.binding(4),
                k_cur.binding(5),
                v_cur.binding(6),
                out.binding(7),
            },
            &.{BytesBinding.fromValue(SwaPrefillParams, &params, 8)},
        );
    }

    pub fn encodeCausalSdpaPrefillHd256(
        self: *const Qwen38KernelLib,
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
        if (kv_len == 0 or n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = SdpaPrefillHd256Params{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .scale = scale,
        };
        const q_blocks: u64 = (@as(u64, @intCast(q_len)) + 15) / 16;
        try enc.dispatchThreadgroups(
            &self.causal_sdpa_prefill_hd256_f32,
            .{ @intCast(n_heads), q_blocks, 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_cache.binding(1), v_cache.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(SdpaPrefillHd256Params, &params, 4)},
        );
    }

    pub fn encodeCausalSdpaPrefillKvI8Hd256(
        self: *const Qwen38KernelLib,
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
        if (kv_len == 0 or n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const params = SdpaPrefillHd256Params{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .scale = scale,
        };
        const q_blocks: u64 = (@as(u64, @intCast(q_len)) + 15) / 16;
        try enc.dispatchThreadgroups(
            &self.causal_sdpa_prefill_kvi8_hd256_f32,
            .{ @intCast(n_heads), q_blocks, 1 },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_cache_i8.binding(1),
                v_cache_i8.binding(2),
                k_scales.binding(3),
                v_scales.binding(4),
                out.binding(5),
            },
            &.{BytesBinding.fromValue(SdpaPrefillHd256Params, &params, 6)},
        );
    }

    pub fn encodeTapHiddenCopy(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        src: BufferSlice,
        dst: BufferSlice,
        seq_len: usize,
        d_model: usize,
        num_taps: usize,
        tap_idx: usize,
        dst_row_offset: usize,
    ) MetalError!void {
        if (seq_len == 0 or d_model == 0 or num_taps == 0) return;
        const params = TapHiddenCopyParams{
            .seq_len = try checkedU32(seq_len),
            .d_model = try checkedU32(d_model),
            .num_taps = try checkedU32(num_taps),
            .tap_idx = try checkedU32(tap_idx),
            .dst_row_offset = try checkedU32(dst_row_offset),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d_model)), @as(u64, 256));
        try enc.dispatchThreads(
            &self.tap_hidden_copy_f32,
            .{ @intCast(d_model), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ src.binding(0), dst.binding(1) },
            &.{BytesBinding.fromValue(TapHiddenCopyParams, &params, 2)},
        );
    }

    pub fn encodeCopyF32(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        src: BufferSlice,
        dst: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const params = GateElemParams{ .count = try checkedU32(count) };
        const max_tg: u64 = @min(@as(u64, 256), self.copy_f32.max_total_threads_per_threadgroup);
        const tg_x: u64 = @min(@as(u64, @intCast(count)), max_tg);
        try enc.dispatchThreads(
            &self.copy_f32,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ src.binding(0), dst.binding(1) },
            &.{BytesBinding.fromValue(GateElemParams, &params, 2)},
        );
    }

    pub fn encodeZeroF32(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        dst: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const count_u32: u32 = try checkedU32(count);
        const vec_count: usize = (count + 3) / 4;
        const max_tg: u64 = @min(@as(u64, 256), self.zero_f32.max_total_threads_per_threadgroup);
        const tg_x: u64 = @min(@as(u64, @intCast(vec_count)), max_tg);
        try enc.dispatchThreads(
            &self.zero_f32,
            .{ @intCast(vec_count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{dst.binding(0)},
            &.{BytesBinding.fromValue(u32, &count_u32, 1)},
        );
    }

    pub fn encodeApplyPenaltiesVerifyF32(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        base_entries: BufferSlice,
        draft_entries: BufferSlice,
        m: usize,
        vocab_size: usize,
        num_base: usize,
        num_draft: usize,
        rep_penalty: f32,
        pres_penalty: f32,
        freq_penalty: f32,
    ) MetalError!void {
        const work = @max(num_base * m, num_draft);
        if (work == 0 or m == 0) return;
        const params = ApplyPenaltiesParams{
            .m = try checkedU32(m),
            .vocab_size = try checkedU32(vocab_size),
            .num_base = try checkedU32(num_base),
            .num_draft = try checkedU32(num_draft),
            .rep_penalty = rep_penalty,
            .pres_penalty = pres_penalty,
            .freq_penalty = freq_penalty,
        };
        const tg_x: u64 = @min(@as(u64, @intCast(work)), 256);
        try enc.dispatchThreads(
            &self.apply_penalties_verify_f32,
            .{ @intCast(work), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ logits.binding(0), base_entries.binding(1), draft_entries.binding(2) },
            &.{BytesBinding.fromValue(ApplyPenaltiesParams, &params, 3)},
        );
    }

    pub fn encodeTopkSplitVF32(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        part_ids: BufferSlice,
        part_vals: BufferSlice,
        part_flags: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        out_flags: BufferSlice,
        m: usize,
        vocab_size: usize,
        top_k: usize,
    ) MetalError!void {
        if (m == 0 or top_k == 0 or top_k > TOPK_SPLITV_MAX_K) return error.InvalidThreadgroupSize;
        const params = TopKSplitVParams{
            .m = try checkedU32(m),
            .vocab_size = try checkedU32(vocab_size),
            .top_k = try checkedU32(top_k),
            .num_splits = @intCast(TOPK_SPLITV_SPLITS),
        };
        try enc.dispatchThreadgroups(
            &self.topk_splitv_stage1_f32,
            .{ @intCast(TOPK_SPLITV_SPLITS), @intCast(m), 1 },
            .{ 256, 1, 1 },
            &.{ logits.binding(0), part_ids.binding(1), part_vals.binding(2), part_flags.binding(3) },
            &.{BytesBinding.fromValue(TopKSplitVParams, &params, 4)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.topk_splitv_stage2_f32,
            .{ 1, @intCast(m), 1 },
            .{ 256, 1, 1 },
            &.{
                part_ids.binding(0),
                part_vals.binding(1),
                part_flags.binding(2),
                out_ids.binding(3),
                out_vals.binding(4),
                out_flags.binding(5),
            },
            &.{BytesBinding.fromValue(TopKSplitVParams, &params, 6)},
        );
    }

    pub fn encodeTopkSplitVStatsF32(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        part_ids: BufferSlice,
        part_vals: BufferSlice,
        part_flags: BufferSlice,
        part_max: BufferSlice,
        part_sum_exp: BufferSlice,
        out_ids: BufferSlice,
        out_vals: BufferSlice,
        out_flags: BufferSlice,
        out_sum_exp: BufferSlice,
        m: usize,
        vocab_size: usize,
        top_k: usize,
        inv_temp: f32,
    ) MetalError!void {
        if (m == 0 or top_k == 0 or top_k > TOPK_SPLITV_MAX_K) return error.InvalidThreadgroupSize;
        const params = TopKSplitVStatsParams{
            .m = try checkedU32(m),
            .vocab_size = try checkedU32(vocab_size),
            .top_k = try checkedU32(top_k),
            .num_splits = @intCast(TOPK_SPLITV_SPLITS),
            .inv_temp = inv_temp,
        };
        try enc.dispatchThreadgroups(
            &self.topk_splitv_stats_stage1_f32,
            .{ @intCast(TOPK_SPLITV_SPLITS), @intCast(m), 1 },
            .{ 256, 1, 1 },
            &.{
                logits.binding(0),
                part_ids.binding(1),
                part_vals.binding(2),
                part_flags.binding(3),
                part_max.binding(4),
                part_sum_exp.binding(5),
            },
            &.{BytesBinding.fromValue(TopKSplitVStatsParams, &params, 6)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.topk_splitv_stats_stage2_f32,
            .{ 1, @intCast(m), 1 },
            .{ 256, 1, 1 },
            &.{
                part_ids.binding(0),
                part_vals.binding(1),
                part_flags.binding(2),
                part_max.binding(3),
                part_sum_exp.binding(4),
                out_ids.binding(5),
                out_vals.binding(6),
                out_flags.binding(7),
                out_sum_exp.binding(8),
            },
            &.{BytesBinding.fromValue(TopKSplitVStatsParams, &params, 9)},
        );
    }

    pub fn encodeI8ToCoarse2G64(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        lm_w: BufferSlice,
        lm_s: BufferSlice,
        coarse_w: BufferSlice,
        coarse_sb: BufferSlice,
        vocab_size: usize,
        d: usize,
    ) MetalError!void {
        if (vocab_size == 0 or d == 0 or (d % 64) != 0) return error.InvalidThreadgroupSize;
        const params = Coarse2LmHeadParams{
            .vocab_size = try checkedU32(vocab_size),
            .d = try checkedU32(d),
            .groups = try checkedU32(d / 64),
            .top_k = 32,
        };
        try enc.dispatchThreadgroups(
            &self.i8_to_coarse2_g64,
            .{ @intCast(vocab_size), 1, 1 },
            .{ 128, 1, 1 },
            &.{ lm_w.binding(0), lm_s.binding(1), coarse_w.binding(2), coarse_sb.binding(3) },
            &.{BytesBinding.fromValue(Coarse2LmHeadParams, &params, 4)},
        );
    }

    pub fn encodeCoarse2FusedRescoreAndSampleMtp(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        x_in: BufferSlice,
        coarse_w: BufferSlice,
        coarse_sb: BufferSlice,
        lm_w: BufferSlice,
        lm_s: BufferSlice,
        part_ids: BufferSlice,
        part_vals: BufferSlice,
        cand_ids: BufferSlice,
        rescored_vals: BufferSlice,
        next_tok_buf: BufferSlice,
        out_tokens: BufferSlice,
        out_top1_probs: BufferSlice,
        out_topk_ids: BufferSlice,
        out_topk_probs: BufferSlice,
        out_topk_lens: BufferSlice,
        vocab_size: usize,
        d: usize,
        cand_k: usize,
        out_top_k: usize,
        step_idx: usize,
        is_stochastic: bool,
        inv_temp: f32,
        top_p: f32,
        min_p: f32,
        u_rand: f32,
    ) MetalError!void {
        if (vocab_size == 0 or d == 0 or (d % 64) != 0 or cand_k == 0 or cand_k > 128) return error.InvalidThreadgroupSize;
        const c_params = Coarse2LmHeadParams{
            .vocab_size = try checkedU32(vocab_size),
            .d = try checkedU32(d),
            .groups = try checkedU32(d / 64),
            .top_k = try checkedU32(cand_k),
        };
        try enc.dispatchThreadgroups(
            &self.coarse2_lm_head_topk_stage1_f32,
            .{ 128, 1, 1 },
            .{ 128, 1, 1 },
            &.{ x_in.binding(0), coarse_w.binding(1), coarse_sb.binding(2), part_ids.binding(3), part_vals.binding(4) },
            &.{BytesBinding.fromValue(Coarse2LmHeadParams, &c_params, 5)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.coarse2_topk_stage2_f32,
            .{ 1, 1, 1 },
            .{ 256, 1, 1 },
            &.{ part_ids.binding(0), part_vals.binding(1), cand_ids.binding(2) },
            &.{BytesBinding.fromValue(Coarse2LmHeadParams, &c_params, 3)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.i8_rescore_candidates_f32,
            .{ @intCast(cand_k), 1, 1 },
            .{ 128, 1, 1 },
            &.{ x_in.binding(0), lm_w.binding(1), lm_s.binding(2), cand_ids.binding(3), rescored_vals.binding(4) },
            &.{BytesBinding.fromValue(Coarse2LmHeadParams, &c_params, 5)},
        );
        enc.memoryBarrier();
        const s_params = MtpSampleStepParams{
            .top_k_cand = try checkedU32(cand_k),
            .top_k_out = try checkedU32(@max(@as(usize, 1), @min(out_top_k, cand_k))),
            .step_idx = try checkedU32(step_idx),
            .is_stochastic = if (is_stochastic) 1 else 0,
            .inv_temp = inv_temp,
            .top_p = top_p,
            .min_p = min_p,
            .u_rand = u_rand,
        };
        try enc.dispatchThreadgroups(
            &self.rescore_sort_sample_mtp_f32,
            .{ 1, 1, 1 },
            .{ 32, 1, 1 },
            &.{
                cand_ids.binding(0),
                rescored_vals.binding(1),
                next_tok_buf.binding(2),
                out_tokens.binding(3),
                out_top1_probs.binding(4),
                out_topk_ids.binding(5),
                out_topk_probs.binding(6),
                out_topk_lens.binding(7),
            },
            &.{BytesBinding.fromValue(MtpSampleStepParams, &s_params, 8)},
        );
    }

    pub fn encodeCoarse2FusedRescoreAndSampleMtpGated(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        x_in: BufferSlice,
        coarse_w: BufferSlice,
        coarse_sb: BufferSlice,
        lm_w: BufferSlice,
        lm_s: BufferSlice,
        part_ids: BufferSlice,
        part_vals: BufferSlice,
        cand_ids: BufferSlice,
        rescored_vals: BufferSlice,
        next_tok_buf: BufferSlice,
        out_tokens: BufferSlice,
        out_top1_probs: BufferSlice,
        out_topk_ids: BufferSlice,
        out_topk_probs: BufferSlice,
        out_topk_lens: BufferSlice,
        ctrl_buf: BufferSlice,
        indirect_args: BufferSlice,
        vocab_size: usize,
        d: usize,
        cand_k: usize,
        out_top_k: usize,
        prefix_len: usize,
        tail_start: usize,
        step_idx: usize,
        max_k: usize,
        slots_per_step: usize,
        is_stochastic: bool,
        inv_temp: f32,
        top_p: f32,
        min_p: f32,
        u_rand: f32,
        min_top1_prob: f32,
        min_cum_prob: f32,
    ) MetalError!void {
        if (vocab_size == 0 or d == 0 or (d % 64) != 0 or cand_k == 0 or cand_k > 128) return error.InvalidThreadgroupSize;
        const w_params = Coarse2WindowParams{
            .vocab_size = try checkedU32(vocab_size),
            .d = try checkedU32(d),
            .groups = try checkedU32(d / 64),
            .top_k = try checkedU32(cand_k),
            .prefix_len = try checkedU32(prefix_len),
            .tail_start = try checkedU32(tail_start),
        };
        const c_params = Coarse2LmHeadParams{
            .vocab_size = w_params.vocab_size,
            .d = w_params.d,
            .groups = w_params.groups,
            .top_k = w_params.top_k,
        };
        try enc.dispatchThreadgroups(
            &self.coarse2_lm_head_topk_windowed_stage1_f32,
            .{ 128, 1, 1 },
            .{ 128, 1, 1 },
            &.{ x_in.binding(0), coarse_w.binding(1), coarse_sb.binding(2), part_ids.binding(3), part_vals.binding(4) },
            &.{BytesBinding.fromValue(Coarse2WindowParams, &w_params, 5)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.coarse2_topk_stage2_f32,
            .{ 1, 1, 1 },
            .{ 256, 1, 1 },
            &.{ part_ids.binding(0), part_vals.binding(1), cand_ids.binding(2) },
            &.{BytesBinding.fromValue(Coarse2LmHeadParams, &c_params, 3)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.i8_rescore_candidates_f32,
            .{ @intCast(cand_k), 1, 1 },
            .{ 128, 1, 1 },
            &.{ x_in.binding(0), lm_w.binding(1), lm_s.binding(2), cand_ids.binding(3), rescored_vals.binding(4) },
            &.{BytesBinding.fromValue(Coarse2LmHeadParams, &c_params, 5)},
        );
        enc.memoryBarrier();
        const s_params = MtpSampleGatedParams{
            .top_k_cand = try checkedU32(cand_k),
            .top_k_out = try checkedU32(@max(@as(usize, 1), @min(out_top_k, cand_k))),
            .step_idx = try checkedU32(step_idx),
            .is_stochastic = if (is_stochastic) 1 else 0,
            .inv_temp = inv_temp,
            .top_p = top_p,
            .min_p = min_p,
            .u_rand = u_rand,
            .max_k = try checkedU32(max_k),
            .slots_per_step = try checkedU32(slots_per_step),
            .min_top1_prob = min_top1_prob,
            .min_cum_prob = min_cum_prob,
        };
        try enc.dispatchThreadgroups(
            &self.rescore_sort_sample_mtp_gated_f32,
            .{ 1, 1, 1 },
            .{ 32, 1, 1 },
            &.{
                cand_ids.binding(0),
                rescored_vals.binding(1),
                next_tok_buf.binding(2),
                out_tokens.binding(3),
                out_top1_probs.binding(4),
                out_topk_ids.binding(5),
                out_topk_probs.binding(6),
                out_topk_lens.binding(7),
                ctrl_buf.binding(8),
                indirect_args.binding(9),
            },
            &.{BytesBinding.fromValue(MtpSampleGatedParams, &s_params, 10)},
        );
    }

    pub fn encodeCoarse2FusedRescoreAndSampleMtpGatedV2(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        x_in: BufferSlice,
        coarse_w: BufferSlice,
        coarse_sb: BufferSlice,
        lm_w: BufferSlice,
        lm_s: BufferSlice,
        part_ids: BufferSlice,
        part_vals: BufferSlice,
        cand_ids: BufferSlice,
        rescored_vals: BufferSlice,
        next_tok_buf: BufferSlice,
        out_tokens: BufferSlice,
        out_top1_probs: BufferSlice,
        out_topk_ids: BufferSlice,
        out_topk_probs: BufferSlice,
        out_topk_lens: BufferSlice,
        ctrl_buf: BufferSlice,
        indirect_args: BufferSlice,
        vocab_size: usize,
        d: usize,
        cand_k: usize,
        out_top_k: usize,
        prefix_len: usize,
        tail_start: usize,
        step_idx: usize,
        max_k: usize,
        slots_per_step: usize,
        is_stochastic: bool,
        inv_temp: f32,
        top_p: f32,
        min_p: f32,
        u_rand: f32,
        min_top1_prob: f32,
        min_cum_prob: f32,
        emp_step_acc: f32,
        cur_verify_ms: f32,
        step_draft_ms: f32,
        next_verify_delta_ms: f32,
    ) MetalError!void {
        if (vocab_size == 0 or d == 0 or (d % 64) != 0 or cand_k == 0 or cand_k > 128) return error.InvalidThreadgroupSize;
        const w_params = Coarse2WindowParams{
            .vocab_size = try checkedU32(vocab_size),
            .d = try checkedU32(d),
            .groups = try checkedU32(d / 64),
            .top_k = try checkedU32(cand_k),
            .prefix_len = try checkedU32(prefix_len),
            .tail_start = try checkedU32(tail_start),
        };
        const c_params = Coarse2LmHeadParams{
            .vocab_size = w_params.vocab_size,
            .d = w_params.d,
            .groups = w_params.groups,
            .top_k = w_params.top_k,
        };
        try enc.dispatchThreadgroups(
            &self.coarse2_lm_head_topk_windowed_stage1_f32,
            .{ 128, 1, 1 },
            .{ 128, 1, 1 },
            &.{ x_in.binding(0), coarse_w.binding(1), coarse_sb.binding(2), part_ids.binding(3), part_vals.binding(4) },
            &.{BytesBinding.fromValue(Coarse2WindowParams, &w_params, 5)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.coarse2_topk_stage2_f32,
            .{ 1, 1, 1 },
            .{ 256, 1, 1 },
            &.{ part_ids.binding(0), part_vals.binding(1), cand_ids.binding(2) },
            &.{BytesBinding.fromValue(Coarse2LmHeadParams, &c_params, 3)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.i8_rescore_candidates_f32,
            .{ @intCast(cand_k), 1, 1 },
            .{ 128, 1, 1 },
            &.{ x_in.binding(0), lm_w.binding(1), lm_s.binding(2), cand_ids.binding(3), rescored_vals.binding(4) },
            &.{BytesBinding.fromValue(Coarse2LmHeadParams, &c_params, 5)},
        );
        enc.memoryBarrier();
        const s_params = MtpSampleGatedV2Params{
            .top_k_cand = try checkedU32(cand_k),
            .top_k_out = try checkedU32(@max(@as(usize, 1), @min(out_top_k, cand_k))),
            .step_idx = try checkedU32(step_idx),
            .is_stochastic = if (is_stochastic) 1 else 0,
            .inv_temp = inv_temp,
            .top_p = top_p,
            .min_p = min_p,
            .u_rand = u_rand,
            .max_k = try checkedU32(max_k),
            .slots_per_step = try checkedU32(slots_per_step),
            .min_top1_prob = min_top1_prob,
            .min_cum_prob = min_cum_prob,
            .emp_step_acc = emp_step_acc,
            .cur_verify_ms = cur_verify_ms,
            .step_draft_ms = step_draft_ms,
            .next_verify_delta_ms = next_verify_delta_ms,
        };
        try enc.dispatchThreadgroups(
            &self.rescore_sort_sample_mtp_gated_v2_f32,
            .{ 1, 1, 1 },
            .{ 32, 1, 1 },
            &.{
                cand_ids.binding(0),
                rescored_vals.binding(1),
                next_tok_buf.binding(2),
                out_tokens.binding(3),
                out_top1_probs.binding(4),
                out_topk_ids.binding(5),
                out_topk_probs.binding(6),
                out_topk_lens.binding(7),
                ctrl_buf.binding(8),
                indirect_args.binding(9),
            },
            &.{BytesBinding.fromValue(MtpSampleGatedV2Params, &s_params, 10)},
        );
    }

    pub fn encodeI8ToQ4G64(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        src_w: BufferSlice,
        src_s: BufferSlice,
        dst_w: BufferSlice,
        dst_sb: BufferSlice,
        rows: usize,
        cols: usize,
    ) MetalError!void {
        if (rows == 0 or cols == 0 or (cols % 64) != 0) return error.InvalidThreadgroupSize;
        const params = Q4G64Params{
            .rows = try checkedU32(rows),
            .cols = try checkedU32(cols),
            .groups = try checkedU32(cols / 64),
        };
        try enc.dispatchThreadgroups(
            &self.i8_to_q4_g64,
            .{ @intCast(rows), 1, 1 },
            .{ 128, 1, 1 },
            &.{ src_w.binding(0), src_s.binding(1), dst_w.binding(2), dst_sb.binding(3) },
            &.{BytesBinding.fromValue(Q4G64Params, &params, 4)},
        );
    }

    pub fn encodeMtpPrepCombine(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        tok_ids: BufferSlice,
        embed_w: BufferSlice,
        embed_is_f16: bool,
        prev_hid: BufferSlice,
        norm_emb_w: BufferSlice,
        norm_hid_w: BufferSlice,
        concat_out: BufferSlice,
        seq_len: usize,
        vocab_size: usize,
        d_model: usize,
        eps: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = MtpPrepCombineParams{
            .seq_len = try checkedU32(seq_len),
            .vocab_size = try checkedU32(vocab_size),
            .d_model = try checkedU32(d_model),
            .eps = eps,
        };
        const pipe = if (embed_is_f16) &self.mtp_prep_combine_f16emb_f32 else &self.mtp_prep_combine_f32emb_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(seq_len), 1, 1 },
            .{ 256, 1, 1 },
            &.{ tok_ids.binding(0), embed_w.binding(1), prev_hid.binding(2), norm_emb_w.binding(3), norm_hid_w.binding(4), concat_out.binding(5) },
            &.{BytesBinding.fromValue(MtpPrepCombineParams, &params, 6)},
        );
    }

    pub fn encodeGemvQ4G64(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: BufferSlice,
        sb: BufferSlice,
        residual: ?BufferSlice,
        out: BufferSlice,
        rows: usize,
        cols: usize,
    ) MetalError!void {
        if (rows == 0 or cols == 0 or (cols % 64) != 0) return error.InvalidThreadgroupSize;
        const params = Q4G64Params{
            .rows = try checkedU32(rows),
            .cols = try checkedU32(cols),
            .groups = try checkedU32(cols / 64),
            .add_res = if (residual != null) 1 else 0,
        };
        const res_sl = residual orelse out;
        try enc.dispatchThreadgroups(
            &self.gemv_q4_g64_f32,
            .{ (@as(u64, @intCast(rows)) + 7) / 8, 1, 1 },
            .{ 128, 1, 1 },
            &.{ x.binding(0), w.binding(1), sb.binding(2), res_sl.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(Q4G64Params, &params, 5)},
        );
    }

    pub fn encodeGemvQ4G64Qkv(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        wq: BufferSlice,
        sbq: BufferSlice,
        wk: BufferSlice,
        sbk: BufferSlice,
        wv: BufferSlice,
        sbv: BufferSlice,
        out_q: BufferSlice,
        out_k: BufferSlice,
        out_v: BufferSlice,
        n_q: usize,
        n_kv: usize,
        k: usize,
    ) MetalError!void {
        const total = n_q + 2 * n_kv;
        if (total == 0 or k == 0 or (k % 64) != 0) return error.InvalidThreadgroupSize;
        const params = Q4G64QkvParams{
            .n_q = try checkedU32(n_q),
            .n_kv = try checkedU32(n_kv),
            .k = try checkedU32(k),
            .groups = try checkedU32(k / 64),
        };
        try enc.dispatchThreadgroups(
            &self.gemv_q4_g64_qkv_f32,
            .{ (@as(u64, @intCast(total)) + 7) / 8, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                x.binding(0),
                wq.binding(1),
                sbq.binding(2),
                wk.binding(3),
                sbk.binding(4),
                wv.binding(5),
                sbv.binding(6),
                out_q.binding(7),
                out_k.binding(8),
                out_v.binding(9),
            },
            &.{BytesBinding.fromValue(Q4G64QkvParams, &params, 10)},
        );
    }

    pub fn encodeGemvQ4G64SwiGlu(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        wg: BufferSlice,
        sbg: BufferSlice,
        wu: BufferSlice,
        sbu: BufferSlice,
        out: BufferSlice,
        rows: usize,
        cols: usize,
    ) MetalError!void {
        if (rows == 0 or cols == 0 or (cols % 64) != 0) return error.InvalidThreadgroupSize;
        const params = Q4G64Params{
            .rows = try checkedU32(rows),
            .cols = try checkedU32(cols),
            .groups = try checkedU32(cols / 64),
        };
        try enc.dispatchThreadgroups(
            &self.gemv_q4_g64_swiglu_f32,
            .{ (@as(u64, @intCast(rows)) + 7) / 8, 1, 1 },
            .{ 128, 1, 1 },
            &.{ x.binding(0), wg.binding(1), sbg.binding(2), wu.binding(3), sbu.binding(4), out.binding(5) },
            &.{BytesBinding.fromValue(Q4G64Params, &params, 6)},
        );
    }

    pub fn encodeGemvQ4G64Batch(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: BufferSlice,
        sb: BufferSlice,
        residual: ?BufferSlice,
        out: BufferSlice,
        batch_size: usize,
        rows: usize,
        cols: usize,
    ) MetalError!void {
        if (batch_size == 0 or batch_size > 8 or rows == 0 or cols == 0 or (cols % 64) != 0) return error.InvalidThreadgroupSize;
        const params = Q4G64BatchParams{
            .batch_size = try checkedU32(batch_size),
            .rows = try checkedU32(rows),
            .cols = try checkedU32(cols),
            .groups = try checkedU32(cols / 64),
            .add_res = if (residual != null) 1 else 0,
        };
        const res_sl = residual orelse out;
        try enc.dispatchThreadgroups(
            &self.gemv_q4_g64_batch_f32,
            .{ (@as(u64, @intCast(rows)) + 3) / 4, 1, 1 },
            .{ 128, 1, 1 },
            &.{ x.binding(0), w.binding(1), sb.binding(2), res_sl.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(Q4G64BatchParams, &params, 5)},
        );
    }

    pub fn encodeGemvQ4G64QkvBatch(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        wq: BufferSlice,
        sbq: BufferSlice,
        wk: BufferSlice,
        sbk: BufferSlice,
        wv: BufferSlice,
        sbv: BufferSlice,
        out_q: BufferSlice,
        out_k: BufferSlice,
        out_v: BufferSlice,
        batch_size: usize,
        n_q: usize,
        n_kv: usize,
        k: usize,
    ) MetalError!void {
        const total = n_q + 2 * n_kv;
        if (batch_size == 0 or batch_size > 8 or total == 0 or k == 0 or (k % 64) != 0) return error.InvalidThreadgroupSize;
        const params = Q4G64QkvBatchParams{
            .batch_size = try checkedU32(batch_size),
            .n_q = try checkedU32(n_q),
            .n_kv = try checkedU32(n_kv),
            .k = try checkedU32(k),
            .groups = try checkedU32(k / 64),
        };
        try enc.dispatchThreadgroups(
            &self.gemv_q4_g64_qkv_batch_f32,
            .{ (@as(u64, @intCast(total)) + 3) / 4, 1, 1 },
            .{ 128, 1, 1 },
            &.{
                x.binding(0),
                wq.binding(1),
                sbq.binding(2),
                wk.binding(3),
                sbk.binding(4),
                wv.binding(5),
                sbv.binding(6),
                out_q.binding(7),
                out_k.binding(8),
                out_v.binding(9),
            },
            &.{BytesBinding.fromValue(Q4G64QkvBatchParams, &params, 10)},
        );
    }

    pub fn encodeGemvQ4G64SwiGluBatch(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        wg: BufferSlice,
        sbg: BufferSlice,
        wu: BufferSlice,
        sbu: BufferSlice,
        out: BufferSlice,
        batch_size: usize,
        rows: usize,
        cols: usize,
    ) MetalError!void {
        if (batch_size == 0 or batch_size > 8 or rows == 0 or cols == 0 or (cols % 64) != 0) return error.InvalidThreadgroupSize;
        const params = Q4G64BatchParams{
            .batch_size = try checkedU32(batch_size),
            .rows = try checkedU32(rows),
            .cols = try checkedU32(cols),
            .groups = try checkedU32(cols / 64),
        };
        try enc.dispatchThreadgroups(
            &self.gemv_q4_g64_swiglu_batch_f32,
            .{ (@as(u64, @intCast(rows)) + 3) / 4, 1, 1 },
            .{ 128, 1, 1 },
            &.{ x.binding(0), wg.binding(1), sbg.binding(2), wu.binding(3), sbu.binding(4), out.binding(5) },
            &.{BytesBinding.fromValue(Q4G64BatchParams, &params, 6)},
        );
    }

    pub fn encodeCoarse2FusedRescoreAndSampleMtpBatch(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        x_in: BufferSlice,
        coarse_w: BufferSlice,
        coarse_sb: BufferSlice,
        lm_w: BufferSlice,
        lm_s: BufferSlice,
        part_ids: BufferSlice,
        part_vals: BufferSlice,
        cand_ids: BufferSlice,
        rescored_vals: BufferSlice,
        slot_params: BufferSlice,
        next_tok_buf: BufferSlice,
        out_tokens: BufferSlice,
        out_top1_probs: BufferSlice,
        out_topk_ids: BufferSlice,
        out_topk_probs: BufferSlice,
        out_topk_lens: BufferSlice,
        batch_size: usize,
        vocab_size: usize,
        d: usize,
        cand_k: usize,
        prefix_len: usize,
        tail_start: usize,
        step_idx: usize,
    ) MetalError!void {
        if (batch_size == 0 or batch_size > 8 or vocab_size == 0 or d == 0 or (d % 64) != 0 or cand_k == 0 or cand_k > 128) {
            return error.InvalidThreadgroupSize;
        }
        const wp = Coarse2BatchWindowParams{
            .batch_size = try checkedU32(batch_size),
            .vocab_size = try checkedU32(vocab_size),
            .d = try checkedU32(d),
            .groups = try checkedU32(d / 64),
            .top_k = try checkedU32(cand_k),
            .prefix_len = try checkedU32(prefix_len),
            .tail_start = try checkedU32(tail_start),
        };
        try enc.dispatchThreadgroups(
            &self.coarse2_lm_head_topk_windowed_batch_stage1_f32,
            .{ 128, 1, 1 },
            .{ 128, 1, 1 },
            &.{ x_in.binding(0), coarse_w.binding(1), coarse_sb.binding(2), part_ids.binding(3), part_vals.binding(4) },
            &.{BytesBinding.fromValue(Coarse2BatchWindowParams, &wp, 5)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.coarse2_lm_head_topk_stage2_batch_f32,
            .{ 1, @intCast(batch_size), 1 },
            .{ 256, 1, 1 },
            &.{ part_ids.binding(0), part_vals.binding(1), cand_ids.binding(2) },
            &.{BytesBinding.fromValue(Coarse2BatchWindowParams, &wp, 3)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.coarse2_rescore_i8_batch_f32,
            .{ @intCast(cand_k), @intCast(batch_size), 1 },
            .{ 128, 1, 1 },
            &.{ x_in.binding(0), lm_w.binding(1), lm_s.binding(2), cand_ids.binding(3), rescored_vals.binding(4) },
            &.{BytesBinding.fromValue(Coarse2BatchWindowParams, &wp, 5)},
        );
        enc.memoryBarrier();
        const sp = MtpBatchSampleParams{
            .batch_size = try checkedU32(batch_size),
            .top_k_cand = try checkedU32(cand_k),
            .step_idx = try checkedU32(step_idx),
        };
        try enc.dispatchThreadgroups(
            &self.rescore_sort_sample_mtp_batch_f32,
            .{ @intCast(batch_size), 1, 1 },
            .{ 32, 1, 1 },
            &.{
                cand_ids.binding(0),
                rescored_vals.binding(1),
                slot_params.binding(2),
                next_tok_buf.binding(3),
                out_tokens.binding(4),
                out_top1_probs.binding(5),
                out_topk_ids.binding(6),
                out_topk_probs.binding(7),
                out_topk_lens.binding(8),
            },
            &.{BytesBinding.fromValue(MtpBatchSampleParams, &sp, 9)},
        );
    }

    pub fn encodePackI8ToW8A8B256(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        w_i8: BufferSlice,
        row_scales: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        rows: usize,
        cols: usize,
        seed: u32,
    ) MetalError!void {
        if (rows == 0) return;
        if (cols == 0 or (cols % metal.int8_kernels.w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const simd_w: u64 = self.pack_i8_to_w8a8_b256.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const num_blocks = cols / metal.int8_kernels.w8a8_hadamard_block_size;
        const params = PackW8A8Params{
            .rows = try checkedU32(rows),
            .cols = try checkedU32(cols),
            .num_blocks = try checkedU32(num_blocks),
            .seed = seed,
        };
        const simd_groups: u64 = 4;
        const tg_grid_y: u64 = (@as(u64, @intCast(rows)) + simd_groups - 1) / simd_groups;
        try enc.dispatchThreadgroups(
            &self.pack_i8_to_w8a8_b256,
            .{ @intCast(num_blocks), tg_grid_y, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ w_i8.binding(0), row_scales.binding(1), out_i8.binding(2), out_scales.binding(3) },
            &.{BytesBinding.fromValue(PackW8A8Params, &params, 4)},
        );
    }

    pub fn encodeSiluMulFwhtI8B256(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        gate: BufferSlice,
        up: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        rows: usize,
        cols: usize,
        seed: u32,
    ) MetalError!void {
        if (rows == 0) return;
        if (cols == 0 or (cols % metal.int8_kernels.w8a8_hadamard_block_size) != 0) return error.InvalidThreadgroupSize;
        const simd_w: u64 = self.silu_mul_fwht_i8_b256.thread_execution_width;
        if (simd_w != 32) return error.InvalidThreadgroupSize;
        const num_blocks = cols / metal.int8_kernels.w8a8_hadamard_block_size;
        const params = PackW8A8Params{
            .rows = try checkedU32(rows),
            .cols = try checkedU32(cols),
            .num_blocks = try checkedU32(num_blocks),
            .seed = seed,
        };
        const simd_groups: u64 = 4;
        const tg_grid_y: u64 = (@as(u64, @intCast(rows)) + simd_groups - 1) / simd_groups;
        try enc.dispatchThreadgroups(
            &self.silu_mul_fwht_i8_b256,
            .{ @intCast(num_blocks), tg_grid_y, 1 },
            .{ simd_w * simd_groups, 1, 1 },
            &.{ gate.binding(0), up.binding(1), out_i8.binding(2), out_scales.binding(3) },
            &.{BytesBinding.fromValue(PackW8A8Params, &params, 4)},
        );
    }

    pub fn encodeKvWriteF32(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        max_seq: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = KvWriteParams{
            .seq_len = try checkedU32(seq_len),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .pos_offset = try checkedU32(pos_offset),
            .max_seq = try checkedU32(max_seq),
            .num_groups = try checkedU32((head_dim + 31) / 32),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(head_dim)), @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(n_kv_heads)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.kv_write_f32,
            .{ @intCast(head_dim), @intCast(n_kv_heads), @intCast(seq_len) },
            .{ tg_x, tg_y, 1 },
            &.{ k_in.binding(0), v_in.binding(1), k_fine.binding(2), v_fine.binding(3) },
            &.{BytesBinding.fromValue(KvWriteParams, &params, 4)},
        );
    }

    pub fn encodeKvWriteI8(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        max_seq: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = KvWriteParams{
            .seq_len = try checkedU32(seq_len),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .pos_offset = try checkedU32(pos_offset),
            .max_seq = try checkedU32(max_seq),
            .num_groups = try checkedU32((head_dim + 31) / 32),
        };
        try enc.dispatchThreadgroups(
            &self.kv_write_i8,
            .{ @intCast(n_kv_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{
                k_in.binding(0),
                v_in.binding(1),
                k_fine.binding(2),
                v_fine.binding(3),
                k_scales.binding(4),
                v_scales.binding(5),
            },
            &.{BytesBinding.fromValue(KvWriteParams, &params, 6)},
        );
    }

    pub fn encodeKvWriteQ4(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        k_in: BufferSlice,
        v_in: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        max_seq: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        const num_groups = (head_dim + 31) / 32;
        const params = KvWriteParams{
            .seq_len = try checkedU32(seq_len),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .pos_offset = try checkedU32(pos_offset),
            .max_seq = try checkedU32(max_seq),
            .num_groups = try checkedU32(num_groups),
        };
        try enc.dispatchThreadgroups(
            &self.kv_write_q4,
            .{ @intCast(num_groups), @intCast(n_kv_heads), @intCast(seq_len) },
            .{ 32, 1, 1 },
            &.{ k_in.binding(0), v_in.binding(1), k_fine.binding(2), v_fine.binding(3) },
            &.{BytesBinding.fromValue(KvWriteParams, &params, 4)},
        );
    }

    pub fn encodeUpdateBlockBoundsF32(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        k_fine: BufferSlice,
        k_bounds: BufferSlice,
        start_block: usize,
        num_blocks: usize,
        block_size: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_blocks: usize,
    ) MetalError!void {
        if (num_blocks == 0) return;
        const params = BlockBoundsParams{
            .start_block = try checkedU32(start_block),
            .num_blocks = try checkedU32(num_blocks),
            .block_size = try checkedU32(block_size),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .max_seq = try checkedU32(max_seq),
            .max_blocks = try checkedU32(max_blocks),
            .num_groups = try checkedU32((head_dim + 31) / 32),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(head_dim)), @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(num_blocks)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.update_block_bounds_f32,
            .{ @intCast(head_dim), @intCast(num_blocks), @intCast(n_kv_heads) },
            .{ tg_x, tg_y, 1 },
            &.{ k_fine.binding(0), k_bounds.binding(1) },
            &.{BytesBinding.fromValue(BlockBoundsParams, &params, 2)},
        );
    }

    pub fn encodeUpdateBlockBoundsI8(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        k_fine: BufferSlice,
        k_scales: BufferSlice,
        k_bounds: BufferSlice,
        start_block: usize,
        num_blocks: usize,
        block_size: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_blocks: usize,
    ) MetalError!void {
        if (num_blocks == 0) return;
        const params = BlockBoundsParams{
            .start_block = try checkedU32(start_block),
            .num_blocks = try checkedU32(num_blocks),
            .block_size = try checkedU32(block_size),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .max_seq = try checkedU32(max_seq),
            .max_blocks = try checkedU32(max_blocks),
            .num_groups = try checkedU32((head_dim + 31) / 32),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(head_dim)), @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(num_blocks)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.update_block_bounds_i8,
            .{ @intCast(head_dim), @intCast(num_blocks), @intCast(n_kv_heads) },
            .{ tg_x, tg_y, 1 },
            &.{ k_fine.binding(0), k_scales.binding(1), k_bounds.binding(2) },
            &.{BytesBinding.fromValue(BlockBoundsParams, &params, 3)},
        );
    }

    pub fn encodeUpdateBlockBoundsQ4(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        k_fine: BufferSlice,
        k_bounds: BufferSlice,
        start_block: usize,
        num_blocks: usize,
        block_size: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq: usize,
        max_blocks: usize,
    ) MetalError!void {
        if (num_blocks == 0) return;
        const params = BlockBoundsParams{
            .start_block = try checkedU32(start_block),
            .num_blocks = try checkedU32(num_blocks),
            .block_size = try checkedU32(block_size),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .max_seq = try checkedU32(max_seq),
            .max_blocks = try checkedU32(max_blocks),
            .num_groups = try checkedU32((head_dim + 31) / 32),
        };
        const tg_x: u64 = @min(@as(u64, @intCast(head_dim)), @as(u64, 64));
        const tg_y: u64 = @min(@as(u64, @intCast(num_blocks)), @as(u64, 4));
        try enc.dispatchThreads(
            &self.update_block_bounds_q4,
            .{ @intCast(head_dim), @intCast(num_blocks), @intCast(n_kv_heads) },
            .{ tg_x, tg_y, 1 },
            &.{ k_fine.binding(0), k_bounds.binding(1) },
            &.{BytesBinding.fromValue(BlockBoundsParams, &params, 2)},
        );
    }

    pub fn encodeBlockSparseSelectDecode(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_bounds: BufferSlice,
        block_scores: BufferSlice,
        selected_blocks: BufferSlice,
        num_selected: BufferSlice,
        q_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        local_blocks: usize,
        top_k: usize,
        max_blocks: usize,
        max_selected: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or block_size == 0 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const params = BlockSparseSelectParams{
            .q_len = try checkedU32(q_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .block_size = try checkedU32(block_size),
            .local_blocks = try checkedU32(local_blocks),
            .top_k = try checkedU32(top_k),
            .max_blocks = try checkedU32(max_blocks),
            .max_selected = try checkedU32(max_selected),
            .tile_size = 1,
        };
        const last_blk = (q_pos_offset + q_len - 1) / block_size;
        const local_start_max = last_blk -| local_blocks;
        const max_cand = local_start_max -| 1;
        const eff_top_k: usize = @min(top_k, @as(usize, 64));
        if (eff_top_k > 0 and max_cand > eff_top_k) {
            const blk_groups: u64 = (@as(u64, @intCast(max_cand)) + 15) / 16;
            try enc.dispatchThreadgroups(
                &self.block_sparse_score_decode,
                .{ blk_groups, @intCast(n_kv_heads), @intCast(q_len) },
                .{ 128, 1, 1 },
                &.{ q.binding(0), k_bounds.binding(1), block_scores.binding(2) },
                &.{BytesBinding.fromValue(BlockSparseSelectParams, &params, 3)},
            );
            enc.memoryBarrier();
        }
        try enc.dispatchThreadgroups(
            &self.block_sparse_radix_topk,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 256, 1, 1 },
            &.{ block_scores.binding(0), selected_blocks.binding(1), num_selected.binding(2) },
            &.{BytesBinding.fromValue(BlockSparseSelectParams, &params, 3)},
        );
    }

    pub fn encodeBlockSparseSelectPrefill(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_bounds: BufferSlice,
        block_scores: BufferSlice,
        selected_blocks: BufferSlice,
        num_selected: BufferSlice,
        q_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        local_blocks: usize,
        top_k: usize,
        max_blocks: usize,
        max_selected: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or head_dim > 256 or block_size == 0 or (n_heads % n_kv_heads) != 0) {
            return error.InvalidThreadgroupSize;
        }
        const params = BlockSparseSelectParams{
            .q_len = try checkedU32(q_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .block_size = try checkedU32(block_size),
            .local_blocks = try checkedU32(local_blocks),
            .top_k = try checkedU32(top_k),
            .max_blocks = try checkedU32(max_blocks),
            .max_selected = try checkedU32(max_selected),
            .tile_size = 16,
        };
        const q_tiles_usize: usize = (q_len + 15) / 16;
        const q_tiles: u64 = @intCast(q_tiles_usize);
        const last_tile_first_pos = q_pos_offset + (q_tiles_usize - 1) * 16;
        const first_blk_last = last_tile_first_pos / block_size;
        const local_start_max = first_blk_last -| local_blocks;
        const max_cand = local_start_max -| 1;
        const eff_top_k: usize = @min(top_k, @as(usize, 64));
        if (eff_top_k > 0 and max_cand > eff_top_k) {
            const blk_groups: u64 = (@as(u64, @intCast(max_cand)) + 31) / 32;
            const q_tile_groups: u64 = (q_tiles + 3) / 4;
            try enc.dispatchThreadgroups(
                &self.block_sparse_score_prefill,
                .{ blk_groups, @intCast(n_kv_heads), q_tile_groups },
                .{ 128, 1, 1 },
                &.{ q.binding(0), k_bounds.binding(1), block_scores.binding(2) },
                &.{BytesBinding.fromValue(BlockSparseSelectParams, &params, 3)},
            );
            enc.memoryBarrier();
        }
        try enc.dispatchThreadgroups(
            &self.block_sparse_radix_topk,
            .{ @intCast(n_heads), q_tiles, 1 },
            .{ 256, 1, 1 },
            &.{ block_scores.binding(0), selected_blocks.binding(1), num_selected.binding(2) },
            &.{BytesBinding.fromValue(BlockSparseSelectParams, &params, 3)},
        );
    }

    pub fn encodeBlockSparseSdpaDecodeF32(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        selected_blocks: BufferSlice,
        num_selected: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
        max_selected: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const params = BlockSparseSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .block_size = try checkedU32(block_size),
            .max_seq = try checkedU32(max_seq),
            .max_selected = try checkedU32(max_selected),
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        try enc.dispatchThreadgroups(
            &self.block_sparse_sdpa_decode_f32,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 256, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), selected_blocks.binding(3), num_selected.binding(4), out.binding(5) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 6)},
        );
    }

    pub fn encodeBlockSparseSdpaDecodeI8(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        selected_blocks: BufferSlice,
        num_selected: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
        max_selected: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const params = BlockSparseSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .block_size = try checkedU32(block_size),
            .max_seq = try checkedU32(max_seq),
            .max_selected = try checkedU32(max_selected),
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        try enc.dispatchThreadgroups(
            &self.block_sparse_sdpa_decode_i8,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 256, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), k_scales.binding(3), v_scales.binding(4), selected_blocks.binding(5), num_selected.binding(6), out.binding(7) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 8)},
        );
    }

    pub fn encodeBlockSparseSdpaDecodeQ4(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        selected_blocks: BufferSlice,
        num_selected: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
        max_selected: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const params = BlockSparseSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .block_size = try checkedU32(block_size),
            .max_seq = try checkedU32(max_seq),
            .max_selected = try checkedU32(max_selected),
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        try enc.dispatchThreadgroups(
            &self.block_sparse_sdpa_decode_q4,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 256, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), selected_blocks.binding(3), num_selected.binding(4), out.binding(5) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 6)},
        );
    }

    pub fn encodeBlockSparseSdpaPrefillF32(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        selected_blocks: BufferSlice,
        num_selected: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
        max_selected: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const params = BlockSparseSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .block_size = try checkedU32(block_size),
            .max_seq = try checkedU32(max_seq),
            .max_selected = try checkedU32(max_selected),
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        const q_tiles: u64 = (@as(u64, @intCast(q_len)) + 15) / 16;
        try enc.dispatchThreadgroups(
            &self.block_sparse_sdpa_prefill_f32,
            .{ @intCast(n_heads), q_tiles, 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), selected_blocks.binding(3), num_selected.binding(4), out.binding(5) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 6)},
        );
    }

    pub fn encodeBlockSparseSdpaPrefillI8(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        selected_blocks: BufferSlice,
        num_selected: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
        max_selected: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const params = BlockSparseSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .block_size = try checkedU32(block_size),
            .max_seq = try checkedU32(max_seq),
            .max_selected = try checkedU32(max_selected),
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        const q_tiles: u64 = (@as(u64, @intCast(q_len)) + 15) / 16;
        try enc.dispatchThreadgroups(
            &self.block_sparse_sdpa_prefill_i8,
            .{ @intCast(n_heads), q_tiles, 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), k_scales.binding(3), v_scales.binding(4), selected_blocks.binding(5), num_selected.binding(6), out.binding(7) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 8)},
        );
    }

    pub fn encodeBlockSparseSdpaPrefillQ4(
        self: *const Qwen38KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        selected_blocks: BufferSlice,
        num_selected: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
        max_selected: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const params = BlockSparseSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .block_size = try checkedU32(block_size),
            .max_seq = try checkedU32(max_seq),
            .max_selected = try checkedU32(max_selected),
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        const q_tiles: u64 = (@as(u64, @intCast(q_len)) + 15) / 16;
        try enc.dispatchThreadgroups(
            &self.block_sparse_sdpa_prefill_q4,
            .{ @intCast(n_heads), q_tiles, 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), selected_blocks.binding(3), num_selected.binding(4), out.binding(5) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 6)},
        );
    }
};

// ============================================================================
// Device-Resident Weights (FP32 exact parity OR i8-nax16 fast execution)
// ============================================================================

pub const WeightPrecision = enum {
    f32,
    i8,
};

pub const MetalLinearWeight = union(WeightPrecision) {
    f32: Buffer,
    i8: MetalQuantizedMatrixI8,

    pub fn upload(
        allocator: std.mem.Allocator,
        device: *Device,
        data: []const f32,
        rows: usize,
        cols: usize,
        precision: WeightPrecision,
        mode: StorageMode,
    ) MetalRuntimeError!MetalLinearWeight {
        return switch (precision) {
            .f32 => .{ .f32 = try uploadF32Buffer(device, data, mode) },
            .i8 => blk: {
                var q = try core.quant.quantizeRowWiseI8(allocator, data, rows, cols);
                defer q.deinit();
                break :blk .{ .i8 = try MetalQuantizedMatrixI8.upload(device, &q, mode) };
            },
        };
    }

    pub fn uploadRawI8(
        device: *Device,
        q_data: []const i8,
        scales: []const f32,
        rows: usize,
        cols: usize,
        mode: StorageMode,
    ) (MetalError || CoreError)!MetalLinearWeight {
        const w_bytes = std.mem.sliceAsBytes(q_data);
        const s_bytes = std.mem.sliceAsBytes(scales);
        var w_buf = try uploadBytesChunked(device, w_bytes, mode);
        errdefer w_buf.deinit();
        const s_buf = try uploadBytesChunked(device, s_bytes, mode);
        return .{ .i8 = .{
            .weights = w_buf,
            .scales = s_buf,
            .rows = rows,
            .cols = cols,
            .scheme = .per_row,
            .group_size = cols,
            .num_groups_per_row = 1,
        } };
    }

    pub fn deinit(self: *MetalLinearWeight) void {
        switch (self.*) {
            .f32 => |*b| b.deinit(),
            .i8 => |*q| q.deinit(),
        }
    }

    pub fn byteLen(self: *const MetalLinearWeight) usize {
        return switch (self.*) {
            .f32 => |*b| @intCast(b.logical_bytes),
            .i8 => |*q| q.byteLen(),
        };
    }
};

pub fn uploadBytesChunked(device: *Device, data: []const u8, mode: StorageMode) (MetalError || CoreError)!Buffer {
    if (data.len == 0) return error.BufferAllocationFailed;
    if (mode == .shared) {
        var buf = try device.allocShared(data.len);
        errdefer buf.deinit();
        @memcpy(try buf.asBytesMut(), data);
        return buf;
    }
    var priv = try device.allocPrivate(data.len);
    errdefer priv.deinit();

    const chunk_max: usize = @min(data.len, @as(usize, 64 * 1024 * 1024));
    var stage = try device.allocShared(chunk_max);
    defer stage.deinit();

    var offset: usize = 0;
    while (offset < data.len) {
        const take: usize = @min(chunk_max, data.len - offset);
        @memcpy((try stage.asBytesMut())[0..take], data[offset .. offset + take]);
        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        try cmd.encodeBlitCopy(&stage, 0, &priv, @intCast(offset), @intCast(take));
        _ = try cmd.commitAndWait(null, "qwen38_upload_chunk");
        offset += take;
    }
    return priv;
}

pub fn uploadF32Buffer(device: *Device, data: []const f32, mode: StorageMode) (MetalError || CoreError)!Buffer {
    return uploadBytesChunked(device, std.mem.sliceAsBytes(data), mode);
}

pub fn uploadF16Buffer(device: *Device, data: []const u16, mode: StorageMode) (MetalError || CoreError)!Buffer {
    return uploadBytesChunked(device, std.mem.sliceAsBytes(data), mode);
}

pub fn encodeLinearDispatch(
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: ?*const Qwen38KernelLib,
    int8_kernels: ?*const Int8KernelLib,
    enc: *ComputeEncoder,
    x: BufferSlice,
    x_f16: ?BufferSlice,
    w: *const MetalLinearWeight,
    out: BufferSlice,
    m: usize,
    n: usize,
    k: usize,
) MetalError!void {
    switch (w.*) {
        .f32 => |*buf| {
            try photon_kernels.encodeLinear(enc, x, BufferSlice.whole(buf), null, out, m, n, k);
        },
        .i8 => |*qw| {
            const ik = int8_kernels orelse return error.Metal4Unavailable;
            if (qw.isHint8Pc()) {
                if (x_f16 != null and ik.device_supports_nax and ik.matmul_i8_hint8_pc_inline_f16in_f32 != null) {
                    return ik.encodeMatmulHint8PcInlineF16In(enc, x_f16.?, qw.weightsSlice(), qw.scalesSlice(), null, out, m, n, k, qw.hint8_seed);
                }
                return ik.encodeLinearHint8Pc(enc, x, qw.weightsSlice(), qw.scalesSlice(), null, out, m, n, k, qw.hint8_seed);
            }
            if (qw.is_hint8) {
                if (m == 1) {
                    if (x_f16) |xf16| {
                        try ik.encodeGemvHint8InlineF16In(enc, xf16, qw.weightsSlice(), qw.scalesSlice(), null, out, 1, n, k, qw.hint8_seed);
                    } else {
                        try ik.encodeGemvHint8Inline(enc, x, qw.weightsSlice(), qw.scalesSlice(), null, out, 1, n, k, qw.hint8_seed);
                    }
                    return;
                }
                if (x_f16) |xf16| {
                    if (ik.hasHint8InlineNax()) {
                        try ik.encodeMatmulI8Hint8InlineF16In(enc, xf16, qw.weightsSlice(), qw.scalesSlice(), null, out, m, n, k, qw.hint8_seed);
                    } else {
                        try ik.encodeGemvHint8InlineF16In(enc, xf16, qw.weightsSlice(), qw.scalesSlice(), null, out, m, n, k, qw.hint8_seed);
                    }
                    return;
                }
                if (ik.hasHint8InlineNax()) {
                    try ik.encodeMatmulI8Hint8Inline(enc, x, qw.weightsSlice(), qw.scalesSlice(), null, out, m, n, k, qw.hint8_seed);
                } else {
                    try ik.encodeGemvHint8Inline(enc, x, qw.weightsSlice(), qw.scalesSlice(), null, out, m, n, k, qw.hint8_seed);
                }
                return;
            }
            if (m >= Int8KernelLib.nax_f16_min_m and ik.hasNaxF16()) {
                if (x_f16) |xf16| {
                    try ik.encodeMatmulNaxPerRowF16(enc, xf16, qw.weightsSlice(), qw.scalesSlice(), null, out, m, n, k);
                    return;
                }
            }
            if (m >= 5 and m <= 8) {
                if (qwen38_kernels) |qk| {
                    try qk.encodeMatvecI8SmallM8(enc, x, qw.weightsSlice(), qw.scalesSlice(), out, m, n, k);
                    return;
                }
            }
            try ik.encodeLinearPerRow(enc, x, qw.weightsSlice(), qw.scalesSlice(), null, out, m, n, k);
        },
    }
}

/// Unified linear dispatcher with optional HINT8 scratch (`x_rot` for M=1 decode, `x_i8`/`x_scales`
/// for M=2..63 Narrow W8A8 NAX and M>=64 Layout-S W8A8 NAX). Falls back cleanly to `encodeLinearDispatch`
/// for `.f32` or non-256-aligned per-row `.i8` weights.
pub fn encodeLinearAny(
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: ?*const Qwen38KernelLib,
    int8_kernels: ?*const Int8KernelLib,
    enc: *ComputeEncoder,
    x: BufferSlice,
    x_f16: ?BufferSlice,
    x_rot_scratch: ?BufferSlice,
    x_i8_scratch: ?BufferSlice,
    x_scales_scratch: ?BufferSlice,
    w: *const MetalLinearWeight,
    out: BufferSlice,
    m: usize,
    n: usize,
    k: usize,
) MetalError!void {
    // Fused RMSNorm may write only x_f16. Scratch-backed rotation reads x_f32.
    if (x_f16 == null and w.* == .i8 and w.i8.is_hint8) {
        const ik = int8_kernels orelse return error.Metal4Unavailable;
        const can_rotate = ik.rotate_hint8_b256_f32 != null and
            (if (w.i8.isHint8Pc()) ik.gemv_hint8_pc_prerotated_f32 != null else ik.gemv_hint8_prerotated_f32 != null);
        return ik.encodeLinearAny(enc, x, if (can_rotate) x_rot_scratch else null, x_i8_scratch, x_scales_scratch, &w.i8, null, out, m);
    }
    return encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, enc, x, x_f16, w, out, m, n, k);
}

/// Single-dispatch stacked GDN input projections (`[in_proj_qkv; z; a; b]`) from pre-rotated `x_rot`.
pub fn encodeGdnInStacked(
    int8_kernels: *const Int8KernelLib,
    enc: *ComputeEncoder,
    x_rot: BufferSlice,
    bank: *const StackedHint8Bank,
    qkv_dst: BufferSlice,
    z_dst: BufferSlice,
    a_dst: BufferSlice,
    b_dst: BufferSlice,
    m: usize,
) MetalError!void {
    try bank.encodePreRotatedStacked(int8_kernels, enc, x_rot, qkv_dst, z_dst, a_dst, b_dst, m, false);
}

/// Single-dispatch stacked Full-Attention QKV projections (`[q_proj; k_proj; v_proj]`) from pre-rotated `x_rot`.
pub fn encodeQkvStacked(
    int8_kernels: *const Int8KernelLib,
    enc: *ComputeEncoder,
    x_rot: BufferSlice,
    bank: *const StackedHint8Bank,
    q_dst: BufferSlice,
    k_dst: BufferSlice,
    v_dst: BufferSlice,
    m: usize,
) MetalError!void {
    try bank.encodePreRotatedStacked(int8_kernels, enc, x_rot, q_dst, k_dst, v_dst, null, m, false);
}

/// Single-dispatch stacked MLP `[gate; up]` projections into separate buffers from pre-rotated `x_rot`.
pub fn encodeGateUpStacked(
    int8_kernels: *const Int8KernelLib,
    enc: *ComputeEncoder,
    x_rot: BufferSlice,
    bank: *const StackedHint8Bank,
    gate_dst: BufferSlice,
    up_dst: BufferSlice,
    m: usize,
) MetalError!void {
    try bank.encodePreRotatedStacked(int8_kernels, enc, x_rot, gate_dst, up_dst, null, null, m, false);
}

/// Single-dispatch fused SwiGLU on stacked `[gate; up]` HINT8 bank from pre-rotated `x_rot`.
pub fn encodeGateUpSwiGluStacked(
    int8_kernels: *const Int8KernelLib,
    enc: *ComputeEncoder,
    x_rot: BufferSlice,
    bank: *const StackedHint8Bank,
    out_dst: BufferSlice,
    m: usize,
) MetalError!void {
    try bank.encodePreRotatedSwiGlu(int8_kernels, enc, x_rot, out_dst, m);
}

pub fn canUseStackedW8A8(ik: *const Int8KernelLib, bank: *const StackedHint8Bank) bool {
    return if (bank.is_per_channel) ik.hasW8A8PcStacked() else ik.hasW8A8Stacked();
}

pub fn canUseW8A8(ik: *const Int8KernelLib, pc: bool) bool {
    if (!pc) return ik.hasW8A8Nax();
    return ik.hasW8A8PcNax() and ik.rmsnorm_fwht_quantize_i8_pc_f32 != null and
        ik.residual_add_rmsnorm_fwht_i8_pc_f32 != null and ik.silu_mul_fwht_i8_pc_f32 != null;
}

pub fn canUseDualFp16(ik: *const Int8KernelLib) bool {
    return ik.hasDualFp16Nax() and ik.hasDualFp16NaxAddResidual() and ik.hasDualFp16NaxStacked4() and
        ik.rmsnorm_rotate_hint8_dualfp16_f32 != null and ik.silu_mul_rotate_hint8_dualfp16_f32 != null;
}

pub fn canUsePrerotatedHint8(ik: *const Int8KernelLib, pc: bool, m: usize) bool {
    if (ik.rotate_hint8_b256_f32 == null or ik.rmsnorm_rotate_hint8_b256_f32 == null) return false;
    if (!pc) return if (m == 1)
        ik.hasHint8Decode() and ik.gemv_hint8_prerotated_add_residual_f32 != null and ik.gemv_hint8_prerotated_swiglu_f32 != null
    else
        ik.hasHint8SmallM();
    return (ik.gemv_hint8_pc_prerotated_stacked_f32 != null or (m >= 2 and ik.gemv_hint8_pc_prerotated_stacked_small_m_f32 != null)) and
        (ik.gemv_hint8_pc_prerotated_add_residual_f32 != null or (m >= 2 and ik.gemv_hint8_pc_prerotated_add_residual_small_m_f32 != null)) and
        (ik.gemv_hint8_pc_prerotated_swiglu_f32 != null or (m >= 2 and ik.gemv_hint8_pc_prerotated_swiglu_small_m_f32 != null));
}

test "Qwen3.8 HINT8-PC fallback checks the matching stacked, residual and FP16 pipelines" {
    const pipe = std.mem.zeroes(Pipeline);
    var ik: Int8KernelLib = undefined;
    ik.device_supports_nax = true;
    ik.fwht_quantize_i8_pc_f32 = pipe;
    ik.matmul_i8_w8a8_nax_pc_layouts_f32 = pipe;
    ik.matmul_i8_w8a8_nax_pc_narrow_16x32_f32 = pipe;
    ik.matmul_i8_w8a8_nax_pc_narrow_stacked4_f32 = pipe;
    ik.matmul_i8_w8a8_nax_pc_layouts_stacked4_f32 = null;
    var banks = [_]Hint8LayerBanks{.{ .linear_attention = undefined }};
    const bank = &banks[0].linear_attention.in_proj_bank;
    bank.is_per_channel = true;
    try std.testing.expect(ik.hasW8A8PcNax());
    try std.testing.expect(!canUseStackedW8A8(&ik, bank));
    ik.matmul_i8_w8a8_nax_pc_layouts_stacked4_f32 = pipe;
    try std.testing.expect(canUseStackedW8A8(&ik, bank));

    ik.rotate_hint8_b256_f32 = pipe;
    ik.rmsnorm_rotate_hint8_b256_f32 = pipe;
    ik.gemv_hint8_pc_prerotated_stacked_f32 = pipe;
    ik.gemv_hint8_pc_prerotated_swiglu_f32 = pipe;
    ik.gemv_hint8_pc_prerotated_add_residual_f32 = null;
    ik.gemv_hint8_pc_prerotated_add_residual_small_m_f32 = pipe;
    try std.testing.expect(!canUsePrerotatedHint8(&ik, true, 1));
    try std.testing.expect(canUsePrerotatedHint8(&ik, true, 2));
    ik.gemv_hint8_pc_prerotated_add_residual_small_m_f32 = null;
    try std.testing.expect(!canUsePrerotatedHint8(&ik, true, 2));

    var weights: Qwen38MetalWeights = undefined;
    weights.precision = .i8;
    weights.w8a8_prefill = .{ .allocator = std.testing.allocator, .banks = &banks, .layers = &.{} };
    ik.matmul_i8_nax_f16_f32 = pipe;
    ik.cast_f32_to_f16 = pipe;
    ik.matmul_i8_hint8_pc_inline_f16in_f32 = null;
    try std.testing.expect(!weights.canUseNaxF16(&ik));
    ik.matmul_i8_hint8_pc_inline_f16in_f32 = pipe;
    try std.testing.expect(weights.canUseNaxF16(&ik));
}

/// Single-dispatch stacked W8A8 NAX GEMM for GDN input projections (`[in_proj_qkv; z; a; b]`).
pub fn encodeGdnInW8A8Stacked(
    int8_kernels: *const Int8KernelLib,
    enc: *ComputeEncoder,
    x_i8: BufferSlice,
    x_scales: BufferSlice,
    bank: *const StackedHint8Bank,
    qkv_dst: BufferSlice,
    z_dst: BufferSlice,
    a_dst: BufferSlice,
    b_dst: BufferSlice,
    m: usize,
) MetalError!void {
    if (bank.is_per_channel) {
        try int8_kernels.encodeMatmulI8W8A8PcStacked4(
            enc,
            x_i8,
            x_scales,
            BufferSlice.whole(&bank.weights),
            BufferSlice.whole(&bank.scales),
            qkv_dst,
            z_dst,
            a_dst,
            b_dst,
            m,
            bank.cols,
            bank.num_slices,
            bank.slice_rows,
            bank.scale_elem_offsets,
            false,
        );
        return;
    }
    try int8_kernels.encodeMatmulI8W8A8HadamardB256Stacked4(
        enc,
        x_i8,
        x_scales,
        BufferSlice.whole(&bank.weights),
        BufferSlice.whole(&bank.scales),
        qkv_dst,
        z_dst,
        a_dst,
        b_dst,
        m,
        bank.cols,
        bank.num_slices,
        bank.slice_rows,
        bank.scale_elem_offsets,
        false,
    );
}

/// Single-dispatch stacked W8A8 NAX GEMM for Full-Attention QKV projections (`[q_proj; k_proj; v_proj]`).
pub fn encodeQkvW8A8Stacked(
    int8_kernels: *const Int8KernelLib,
    enc: *ComputeEncoder,
    x_i8: BufferSlice,
    x_scales: BufferSlice,
    bank: *const StackedHint8Bank,
    q_dst: BufferSlice,
    k_dst: BufferSlice,
    v_dst: BufferSlice,
    m: usize,
) MetalError!void {
    if (bank.is_per_channel) {
        try int8_kernels.encodeMatmulI8W8A8PcStacked4(
            enc,
            x_i8,
            x_scales,
            BufferSlice.whole(&bank.weights),
            BufferSlice.whole(&bank.scales),
            q_dst,
            k_dst,
            v_dst,
            null,
            m,
            bank.cols,
            bank.num_slices,
            bank.slice_rows,
            bank.scale_elem_offsets,
            false,
        );
        return;
    }
    try int8_kernels.encodeMatmulI8W8A8HadamardB256Stacked4(
        enc,
        x_i8,
        x_scales,
        BufferSlice.whole(&bank.weights),
        BufferSlice.whole(&bank.scales),
        q_dst,
        k_dst,
        v_dst,
        null,
        m,
        bank.cols,
        bank.num_slices,
        bank.slice_rows,
        bank.scale_elem_offsets,
        false,
    );
}

/// Single-dispatch stacked W8A8 NAX GEMM for MLP `[gate; up]` projections.
pub fn encodeGateUpW8A8Stacked(
    int8_kernels: *const Int8KernelLib,
    enc: *ComputeEncoder,
    x_i8: BufferSlice,
    x_scales: BufferSlice,
    bank: *const StackedHint8Bank,
    gate_dst: BufferSlice,
    up_dst: BufferSlice,
    m: usize,
) MetalError!void {
    if (bank.is_per_channel) {
        try int8_kernels.encodeMatmulI8W8A8PcStacked4(
            enc,
            x_i8,
            x_scales,
            BufferSlice.whole(&bank.weights),
            BufferSlice.whole(&bank.scales),
            gate_dst,
            up_dst,
            null,
            null,
            m,
            bank.cols,
            bank.num_slices,
            bank.slice_rows,
            bank.scale_elem_offsets,
            false,
        );
        return;
    }
    try int8_kernels.encodeMatmulI8W8A8HadamardB256Stacked4(
        enc,
        x_i8,
        x_scales,
        BufferSlice.whole(&bank.weights),
        BufferSlice.whole(&bank.scales),
        gate_dst,
        up_dst,
        null,
        null,
        m,
        bank.cols,
        bank.num_slices,
        bank.slice_rows,
        bank.scale_elem_offsets,
        false,
    );
}

pub fn encodeLinearAddResidualDispatch(
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: ?*const Qwen38KernelLib,
    int8_kernels: ?*const Int8KernelLib,
    enc: *ComputeEncoder,
    x: BufferSlice,
    x_f16: ?BufferSlice,
    w: *const MetalLinearWeight,
    residual: BufferSlice,
    tmp_sub_out: BufferSlice,
    out: BufferSlice,
    m: usize,
    n: usize,
    k: usize,
) MetalError!void {
    if (m == 1 and w.* == .i8 and !w.i8.isHint8Pc()) {
        const ik = int8_kernels orelse return error.Metal4Unavailable;
        const qw = &w.i8;
        if (qw.is_hint8) {
            try ik.encodeGemvHint8InlineAddResidual(enc, x, qw.weightsSlice(), qw.scalesSlice(), null, residual, out, 1, n, k, qw.hint8_seed);
            return;
        }
        try ik.encodeMatvecPerRowAddResidual(enc, x, qw.weightsSlice(), qw.scalesSlice(), null, residual, out, 1, n, k);
        return;
    }
    try encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, enc, x, x_f16, w, tmp_sub_out, m, n, k);
    enc.memoryBarrier();
    try photon_kernels.encodeResidualAdd(enc, residual, tmp_sub_out, out, m * n);
}

pub fn encodeSwiGluMlp(
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: ?*const Qwen38KernelLib,
    int8_kernels: ?*const Int8KernelLib,
    enc: *ComputeEncoder,
    normed: BufferSlice,
    normed_f16: ?BufferSlice,
    w_gate: *const MetalLinearWeight,
    w_up: *const MetalLinearWeight,
    w_down: *const MetalLinearWeight,
    residual: BufferSlice,
    ffn_gate: BufferSlice,
    ffn_up: BufferSlice,
    ffn_f16: ?BufferSlice,
    sub_out: BufferSlice,
    out: BufferSlice,
    m: usize,
    d: usize,
    ff: usize,
) MetalError!void {
    if (m == 1 and w_gate.* == .i8 and w_up.* == .i8 and
        !w_gate.i8.isHint8Pc() and !w_up.i8.isHint8Pc() and
        w_gate.i8.is_hint8 == w_up.i8.is_hint8 and
        (!w_gate.i8.is_hint8 or w_gate.i8.hint8_seed == w_up.i8.hint8_seed))
    {
        const ik = int8_kernels orelse return error.Metal4Unavailable;
        if (w_gate.i8.is_hint8 and w_up.i8.is_hint8) {
            try ik.encodeGemvHint8InlineSwiGlu(
                enc,
                normed,
                w_gate.i8.weightsSlice(),
                w_gate.i8.scalesSlice(),
                w_up.i8.weightsSlice(),
                w_up.i8.scalesSlice(),
                ffn_gate,
                1,
                ff,
                d,
                w_gate.i8.hint8_seed,
            );
        } else {
            try ik.encodeMatvecSwiGlu(
                enc,
                normed,
                w_gate.i8.weightsSlice(),
                w_gate.i8.scalesSlice(),
                w_up.i8.weightsSlice(),
                w_up.i8.scalesSlice(),
                ffn_gate,
                1,
                ff,
                d,
            );
        }
        enc.memoryBarrier();
        try encodeLinearAddResidualDispatch(photon_kernels, qwen38_kernels, int8_kernels, enc, ffn_gate, null, w_down, residual, sub_out, out, 1, d, ff);
        return;
    }

    try encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, enc, normed, normed_f16, w_gate, ffn_gate, m, ff, d);
    try encodeLinearDispatch(photon_kernels, qwen38_kernels, int8_kernels, enc, normed, normed_f16, w_up, ffn_up, m, ff, d);
    enc.memoryBarrier();

    if (m >= Int8KernelLib.nax_f16_min_m and w_down.* == .i8 and int8_kernels != null and int8_kernels.?.hasNaxF16() and
        (!w_down.i8.isHint8Pc() or int8_kernels.?.matmul_i8_hint8_pc_inline_f16in_f32 != null) and ffn_f16 != null)
    {
        try photon_kernels.encodeSiluMulToF16(enc, ffn_gate, ffn_up, ffn_f16.?, m * ff);
        enc.memoryBarrier();
        try encodeLinearAddResidualDispatch(photon_kernels, qwen38_kernels, int8_kernels, enc, ffn_gate, ffn_f16, w_down, residual, sub_out, out, m, d, ff);
    } else {
        try photon_kernels.encodeSiluMul(enc, ffn_gate, ffn_up, ffn_gate, m * ff);
        enc.memoryBarrier();
        try encodeLinearAddResidualDispatch(photon_kernels, qwen38_kernels, int8_kernels, enc, ffn_gate, null, w_down, residual, sub_out, out, m, d, ff);
    }
}

pub const MetalGdnLayerWeights = struct {
    input_layernorm: Buffer,
    post_attention_layernorm: Buffer,
    in_proj_qkv: MetalLinearWeight,
    in_proj_z: MetalLinearWeight,
    in_proj_a: MetalLinearWeight,
    in_proj_b: MetalLinearWeight,
    out_proj: MetalLinearWeight,
    conv1d: Buffer,
    a_log: Buffer,
    dt_bias: Buffer,
    norm_weight: Buffer,
    mlp_gate: MetalLinearWeight,
    mlp_up: MetalLinearWeight,
    mlp_down: MetalLinearWeight,

    pub fn deinit(self: *MetalGdnLayerWeights) void {
        self.mlp_down.deinit();
        self.mlp_up.deinit();
        self.mlp_gate.deinit();
        self.norm_weight.deinit();
        self.dt_bias.deinit();
        self.a_log.deinit();
        self.conv1d.deinit();
        self.out_proj.deinit();
        self.in_proj_b.deinit();
        self.in_proj_a.deinit();
        self.in_proj_z.deinit();
        self.in_proj_qkv.deinit();
        self.post_attention_layernorm.deinit();
        self.input_layernorm.deinit();
    }

    pub fn byteLen(self: *const MetalGdnLayerWeights) usize {
        return @as(usize, @intCast(self.input_layernorm.logical_bytes +
            self.post_attention_layernorm.logical_bytes +
            self.conv1d.logical_bytes +
            self.a_log.logical_bytes +
            self.dt_bias.logical_bytes +
            self.norm_weight.logical_bytes)) +
            self.in_proj_qkv.byteLen() +
            self.in_proj_z.byteLen() +
            self.in_proj_a.byteLen() +
            self.in_proj_b.byteLen() +
            self.out_proj.byteLen() +
            self.mlp_gate.byteLen() +
            self.mlp_up.byteLen() +
            self.mlp_down.byteLen();
    }
};

pub const MetalFullAttnLayerWeights = struct {
    input_layernorm: Buffer,
    post_attention_layernorm: Buffer,
    q_proj: MetalLinearWeight,
    k_proj: MetalLinearWeight,
    v_proj: MetalLinearWeight,
    o_proj: MetalLinearWeight,
    q_norm: Buffer,
    k_norm: Buffer,
    mlp_gate: MetalLinearWeight,
    mlp_up: MetalLinearWeight,
    mlp_down: MetalLinearWeight,

    pub fn deinit(self: *MetalFullAttnLayerWeights) void {
        self.mlp_down.deinit();
        self.mlp_up.deinit();
        self.mlp_gate.deinit();
        self.k_norm.deinit();
        self.q_norm.deinit();
        self.o_proj.deinit();
        self.v_proj.deinit();
        self.k_proj.deinit();
        self.q_proj.deinit();
        self.post_attention_layernorm.deinit();
        self.input_layernorm.deinit();
    }

    pub fn byteLen(self: *const MetalFullAttnLayerWeights) usize {
        return @as(usize, @intCast(self.input_layernorm.logical_bytes +
            self.post_attention_layernorm.logical_bytes +
            self.q_norm.logical_bytes +
            self.k_norm.logical_bytes)) +
            self.q_proj.byteLen() +
            self.k_proj.byteLen() +
            self.v_proj.byteLen() +
            self.o_proj.byteLen() +
            self.mlp_gate.byteLen() +
            self.mlp_up.byteLen() +
            self.mlp_down.byteLen();
    }
};

pub const MetalLayerWeights = union(config_mod.LayerType) {
    linear_attention: MetalGdnLayerWeights,
    full_attention: MetalFullAttnLayerWeights,

    pub fn deinit(self: *MetalLayerWeights) void {
        switch (self.*) {
            .linear_attention => |*w| w.deinit(),
            .full_attention => |*w| w.deinit(),
        }
    }

    pub fn byteLen(self: *const MetalLayerWeights) usize {
        return switch (self.*) {
            .linear_attention => |*w| w.byteLen(),
            .full_attention => |*w| w.byteLen(),
        };
    }
};

pub const MetalGdnW8A8LayerWeights = struct {
    in_proj_qkv: MetalW8A8HadamardMatrix,
    in_proj_z: MetalW8A8HadamardMatrix,
    in_proj_a: MetalW8A8HadamardMatrix,
    in_proj_b: MetalW8A8HadamardMatrix,
    out_proj: MetalW8A8HadamardMatrix,
    mlp_gate: MetalW8A8HadamardMatrix,
    mlp_up: MetalW8A8HadamardMatrix,
    mlp_down: MetalW8A8HadamardMatrix,

    pub fn deinit(self: *MetalGdnW8A8LayerWeights) void {
        self.mlp_down.deinit();
        self.mlp_up.deinit();
        self.mlp_gate.deinit();
        self.out_proj.deinit();
        self.in_proj_b.deinit();
        self.in_proj_a.deinit();
        self.in_proj_z.deinit();
        self.in_proj_qkv.deinit();
    }
};

pub const MetalFullAttnW8A8LayerWeights = struct {
    q_proj: MetalW8A8HadamardMatrix,
    k_proj: MetalW8A8HadamardMatrix,
    v_proj: MetalW8A8HadamardMatrix,
    o_proj: MetalW8A8HadamardMatrix,
    mlp_gate: MetalW8A8HadamardMatrix,
    mlp_up: MetalW8A8HadamardMatrix,
    mlp_down: MetalW8A8HadamardMatrix,

    pub fn deinit(self: *MetalFullAttnW8A8LayerWeights) void {
        self.mlp_down.deinit();
        self.mlp_up.deinit();
        self.mlp_gate.deinit();
        self.o_proj.deinit();
        self.v_proj.deinit();
        self.k_proj.deinit();
        self.q_proj.deinit();
    }
};

pub const MetalW8A8LayerWeights = union(config_mod.LayerType) {
    linear_attention: MetalGdnW8A8LayerWeights,
    full_attention: MetalFullAttnW8A8LayerWeights,

    pub fn deinit(self: *MetalW8A8LayerWeights) void {
        switch (self.*) {
            .linear_attention => |*w| w.deinit(),
            .full_attention => |*w| w.deinit(),
        }
    }
};

/// Unified single-store HINT8 (`I8-H256-B256F`) weight store with stacked decode banks
/// (`[qkv; z; a; b]`, `[q; k; v]`, `[gate; up]`). Replaces and releases original per-row `.i8`
/// layer buffers in-place (cutting 27B GPU weight RAM in half from ~52 GiB -> ~27 GiB) while
/// preserving non-owning views in both `layers` (`MetalW8A8LayerWeights`) and `Qwen38MetalWeights.layers`.
pub const Qwen38W8A8PrefillWeights = struct {
    allocator: std.mem.Allocator,
    banks: []Hint8LayerBanks,
    layers: []MetalW8A8LayerWeights,

    fn validateLinearForHint8(w: *const MetalLinearWeight) MetalRuntimeError!void {
        if (w.* != .i8) return error.InvalidConfig;
        const qw = &w.i8;
        const b = metal.int8_kernels.w8a8_hadamard_block_size;
        if (qw.is_hint8 or qw.rows == 0 or qw.cols == 0 or (qw.cols % b) != 0) {
            return error.InvalidConfig;
        }
    }

    fn validateAllLayers(src_layers: []const MetalLayerWeights) MetalRuntimeError!void {
        for (src_layers) |*sl| {
            switch (sl.*) {
                .linear_attention => |*w| {
                    try validateLinearForHint8(&w.in_proj_qkv);
                    try validateLinearForHint8(&w.in_proj_z);
                    try validateLinearForHint8(&w.in_proj_a);
                    try validateLinearForHint8(&w.in_proj_b);
                    try validateLinearForHint8(&w.out_proj);
                    try validateLinearForHint8(&w.mlp_gate);
                    try validateLinearForHint8(&w.mlp_up);
                    try validateLinearForHint8(&w.mlp_down);
                },
                .full_attention => |*w| {
                    try validateLinearForHint8(&w.q_proj);
                    try validateLinearForHint8(&w.k_proj);
                    try validateLinearForHint8(&w.v_proj);
                    try validateLinearForHint8(&w.o_proj);
                    try validateLinearForHint8(&w.mlp_gate);
                    try validateLinearForHint8(&w.mlp_up);
                    try validateLinearForHint8(&w.mlp_down);
                },
            }
        }
    }

    /// Packs all layers in 4-layer batches into unified stacked HINT8 banks, immediately releasing
    /// the original per-row `.i8` weight & scale buffers in `src_layers` after each batch commits
    /// (keeping peak VRAM overhead minimal and final VRAM at 1x!).
    /// Destructive on mid-batch error: `deinit()` remains leak/double-free safe, but the caller
    /// must discard `src_layers` rather than continuing inference after a failed conversion.
    pub fn buildAndReplaceInPlace(
        allocator: std.mem.Allocator,
        device: *Device,
        qwen38_kernels: *const Qwen38KernelLib,
        src_layers: []MetalLayerWeights,
    ) MetalRuntimeError!Qwen38W8A8PrefillWeights {
        try validateAllLayers(src_layers);

        const banks = try allocator.alloc(Hint8LayerBanks, src_layers.len);
        errdefer allocator.free(banks);
        const layers = try allocator.alloc(MetalW8A8LayerWeights, src_layers.len);
        errdefer allocator.free(layers);

        var built: usize = 0;
        errdefer {
            for (banks[0..built]) |*b| b.deinit();
        }

        const seed = metal.int8_kernels.default_hadamard_seed;
        const batch_layers: usize = 4;
        var batch_start: usize = 0;
        while (batch_start < src_layers.len) {
            const batch_end = @min(batch_start + batch_layers, src_layers.len);

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            var enc = try cmd.beginComputeEncoder();
            errdefer enc.end();

            for (batch_start..batch_end) |li| {
                switch (src_layers[li]) {
                    .linear_attention => |*w| {
                        var in_bank = try StackedHint8Bank.allocAndEncodePackFromI8(
                            device,
                            qwen38_kernels,
                            &enc,
                            &.{ &w.in_proj_qkv.i8, &w.in_proj_z.i8, &w.in_proj_a.i8, &w.in_proj_b.i8 },
                            seed,
                        );
                        errdefer in_bank.deinit();
                        var out_p = try hint8_weights.allocAndEncodePackSingleFromI8(device, qwen38_kernels, &enc, &w.out_proj.i8, seed);
                        errdefer out_p.deinit();
                        var mlp_gu = try StackedHint8Bank.allocAndEncodePackFromI8(
                            device,
                            qwen38_kernels,
                            &enc,
                            &.{ &w.mlp_gate.i8, &w.mlp_up.i8 },
                            seed,
                        );
                        errdefer mlp_gu.deinit();
                        const mlp_d = try hint8_weights.allocAndEncodePackSingleFromI8(device, qwen38_kernels, &enc, &w.mlp_down.i8, seed);

                        banks[li] = .{ .linear_attention = .{
                            .in_proj_bank = in_bank,
                            .out_proj = out_p,
                            .mlp_gate_up_bank = mlp_gu,
                            .mlp_down = mlp_d,
                        } };
                    },
                    .full_attention => |*w| {
                        var qkv_bank = try StackedHint8Bank.allocAndEncodePackFromI8(
                            device,
                            qwen38_kernels,
                            &enc,
                            &.{ &w.q_proj.i8, &w.k_proj.i8, &w.v_proj.i8 },
                            seed,
                        );
                        errdefer qkv_bank.deinit();
                        var o_p = try hint8_weights.allocAndEncodePackSingleFromI8(device, qwen38_kernels, &enc, &w.o_proj.i8, seed);
                        errdefer o_p.deinit();
                        var mlp_gu = try StackedHint8Bank.allocAndEncodePackFromI8(
                            device,
                            qwen38_kernels,
                            &enc,
                            &.{ &w.mlp_gate.i8, &w.mlp_up.i8 },
                            seed,
                        );
                        errdefer mlp_gu.deinit();
                        const mlp_d = try hint8_weights.allocAndEncodePackSingleFromI8(device, qwen38_kernels, &enc, &w.mlp_down.i8, seed);

                        banks[li] = .{ .full_attention = .{
                            .qkv_bank = qkv_bank,
                            .o_proj = o_p,
                            .mlp_gate_up_bank = mlp_gu,
                            .mlp_down = mlp_d,
                        } };
                    },
                }
                built += 1;
            }

            enc.end();
            _ = try cmd.commitAndWait(null, "qwen38_pack_hint8_unified");

            // GPU packing for this batch is complete: release original per-row `.i8` buffers
            // immediately and bind non-owning HINT8 views into both `src_layers` and `layers`.
            for (batch_start..batch_end) |li| {
                switch (src_layers[li]) {
                    .linear_attention => |*w| {
                        w.in_proj_qkv.deinit();
                        w.in_proj_z.deinit();
                        w.in_proj_a.deinit();
                        w.in_proj_b.deinit();
                        w.out_proj.deinit();
                        w.mlp_gate.deinit();
                        w.mlp_up.deinit();
                        w.mlp_down.deinit();
                    },
                    .full_attention => |*w| {
                        w.q_proj.deinit();
                        w.k_proj.deinit();
                        w.v_proj.deinit();
                        w.o_proj.deinit();
                        w.mlp_gate.deinit();
                        w.mlp_up.deinit();
                        w.mlp_down.deinit();
                    },
                }
                bindLayerViewsFromBank(&banks[li], &src_layers[li], &layers[li]);
            }

            batch_start = batch_end;
        }

        return .{ .allocator = allocator, .banks = banks, .layers = layers };
    }

    /// Binds non-owning HINT8 views from `bank` into both `dst_layer` (`MetalLayerWeights`)
    /// and `dst_w8` (`MetalW8A8LayerWeights`). Used identically by both in-place GPU packing
    /// (`buildAndReplaceInPlace`) and zero-repack on-disk `hint8_b256` loading (`loadQ38pToMetal`).
    pub fn bindLayerViewsFromBank(
        bank: *const Hint8LayerBanks,
        dst_layer: *MetalLayerWeights,
        dst_w8: *MetalW8A8LayerWeights,
    ) void {
        switch (bank.*) {
            .linear_attention => |*b| {
                const w = &dst_layer.linear_attention;
                w.in_proj_qkv = .{ .i8 = b.in_proj_bank.sliceAsQuantizedI8(0) };
                w.in_proj_z = .{ .i8 = b.in_proj_bank.sliceAsQuantizedI8(1) };
                w.in_proj_a = .{ .i8 = b.in_proj_bank.sliceAsQuantizedI8(2) };
                w.in_proj_b = .{ .i8 = b.in_proj_bank.sliceAsQuantizedI8(3) };
                w.out_proj = .{ .i8 = b.out_proj.asHint8QuantizedView() };
                w.mlp_gate = .{ .i8 = b.mlp_gate_up_bank.sliceAsQuantizedI8(0) };
                w.mlp_up = .{ .i8 = b.mlp_gate_up_bank.sliceAsQuantizedI8(1) };
                w.mlp_down = .{ .i8 = b.mlp_down.asHint8QuantizedView() };

                dst_w8.* = .{ .linear_attention = .{
                    .in_proj_qkv = b.in_proj_bank.sliceAsW8A8(0),
                    .in_proj_z = b.in_proj_bank.sliceAsW8A8(1),
                    .in_proj_a = b.in_proj_bank.sliceAsW8A8(2),
                    .in_proj_b = b.in_proj_bank.sliceAsW8A8(3),
                    .out_proj = b.out_proj.borrowView(),
                    .mlp_gate = b.mlp_gate_up_bank.sliceAsW8A8(0),
                    .mlp_up = b.mlp_gate_up_bank.sliceAsW8A8(1),
                    .mlp_down = b.mlp_down.borrowView(),
                } };
            },
            .full_attention => |*b| {
                const w = &dst_layer.full_attention;
                w.q_proj = .{ .i8 = b.qkv_bank.sliceAsQuantizedI8(0) };
                w.k_proj = .{ .i8 = b.qkv_bank.sliceAsQuantizedI8(1) };
                w.v_proj = .{ .i8 = b.qkv_bank.sliceAsQuantizedI8(2) };
                w.o_proj = .{ .i8 = b.o_proj.asHint8QuantizedView() };
                w.mlp_gate = .{ .i8 = b.mlp_gate_up_bank.sliceAsQuantizedI8(0) };
                w.mlp_up = .{ .i8 = b.mlp_gate_up_bank.sliceAsQuantizedI8(1) };
                w.mlp_down = .{ .i8 = b.mlp_down.asHint8QuantizedView() };

                dst_w8.* = .{ .full_attention = .{
                    .q_proj = b.qkv_bank.sliceAsW8A8(0),
                    .k_proj = b.qkv_bank.sliceAsW8A8(1),
                    .v_proj = b.qkv_bank.sliceAsW8A8(2),
                    .o_proj = b.o_proj.borrowView(),
                    .mlp_gate = b.mlp_gate_up_bank.sliceAsW8A8(0),
                    .mlp_up = b.mlp_gate_up_bank.sliceAsW8A8(1),
                    .mlp_down = b.mlp_down.borrowView(),
                } };
            },
        }
    }

    pub fn isPerChannel(self: *const Qwen38W8A8PrefillWeights) bool {
        if (self.banks.len == 0) return false;
        return switch (self.banks[0]) {
            .linear_attention => |*b| b.in_proj_bank.is_per_channel,
            .full_attention => |*b| b.qkv_bank.is_per_channel,
        };
    }

    pub fn byteLen(self: *const Qwen38W8A8PrefillWeights) usize {
        var total: usize = 0;
        for (self.banks) |*b| total += b.byteLen();
        return total;
    }

    pub fn deinit(self: *Qwen38W8A8PrefillWeights) void {
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
        for (self.banks) |*b| b.deinit();
        self.allocator.free(self.banks);
    }
};

pub const Qwen38MetalWeights = struct {
    allocator: std.mem.Allocator,
    config: Qwen38Config,
    precision: WeightPrecision,
    embed_is_f16: bool = false,
    embed_tokens: Buffer, // [vocab_size, D] FP32 or FP16 when `embed_is_f16 == true`
    final_norm: Buffer, // [D] FP32 (folded 1+w)
    lm_head: ?MetalLinearWeight, // null only when tied AND precision == .f32
    layers: []MetalLayerWeights,
    w8a8_prefill: ?Qwen38W8A8PrefillWeights = null,

    /// Returns true if backbone layers are resident in unified HINT8 (`hint8_b256`) stacked banks.
    pub fn hasHint8Weights(self: *const Qwen38MetalWeights) bool {
        return self.w8a8_prefill != null;
    }

    pub fn canUseNaxF16(self: *const Qwen38MetalWeights, kernels: ?*const Int8KernelLib) bool {
        const ik = kernels orelse return false;
        if (self.precision != .i8 or !ik.hasNaxF16()) return false;
        // Fused norm and SwiGLU write only the FP16 scratch on this path.
        if (self.w8a8_prefill) |*w| {
            if (w.isPerChannel()) return ik.matmul_i8_hint8_pc_inline_f16in_f32 != null;
        }
        return true;
    }

    /// Converts all layers' per-row INT8 linear weights on GPU into a SINGLE unified HINT8
    /// (`I8-H256-B256F`) weight store with stacked decode banks, immediately releasing the
    /// original unrotated per-row buffers in-place (zero 2x VRAM blowup!).
    /// Instant 0 ms no-op when `self.w8a8_prefill != null` (e.g. direct on-disk `hint8_b256` load).
    pub fn prepareW8A8PrefillWeights(
        self: *Qwen38MetalWeights,
        device: *Device,
        qwen38_kernels: *const Qwen38KernelLib,
    ) MetalRuntimeError!void {
        if (self.w8a8_prefill != null) return;
        if (self.precision != .i8) return error.InvalidConfig;
        self.w8a8_prefill = try Qwen38W8A8PrefillWeights.buildAndReplaceInPlace(self.allocator, device, qwen38_kernels, self.layers);
    }

    pub fn uploadFromHost(
        allocator: std.mem.Allocator,
        device: *Device,
        host: *const Qwen38HostWeights,
        precision: WeightPrecision,
        storage_mode: StorageMode,
    ) MetalRuntimeError!Qwen38MetalWeights {
        const cfg_layers = try allocator.dupe(config_mod.LayerType, host.config.layer_types);
        errdefer allocator.free(cfg_layers);

        var cfg = host.config;
        cfg.allocator = allocator;
        cfg.layer_types = cfg_layers;

        var embed_tokens = try uploadF32Buffer(device, host.embed_tokens, storage_mode);
        errdefer embed_tokens.deinit();

        var final_norm = try uploadF32Buffer(device, host.final_norm, storage_mode);
        errdefer final_norm.deinit();

        var lm_head: ?MetalLinearWeight = null;
        errdefer if (lm_head) |*h| h.deinit();
        if (host.lm_head) |h| {
            lm_head = try MetalLinearWeight.upload(allocator, device, h, cfg.vocab_size, cfg.hidden_size, precision, storage_mode);
        } else if (precision == .i8) {
            // Quantize tied lm_head into I8 for fast 248K-vocab decode matvec!
            lm_head = try MetalLinearWeight.upload(allocator, device, host.embed_tokens, cfg.vocab_size, cfg.hidden_size, .i8, storage_mode);
        }

        const layers = try allocator.alloc(MetalLayerWeights, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*l| l.deinit();
            allocator.free(layers);
        }

        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const conv_dim = cfg.convDim();
        const val_dim = cfg.valueDim();
        const hv = cfg.linear_num_value_heads;
        const q_proj_out = cfg.qProjOutDim();
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();

        for (host.layers, 0..) |*hl, li| {
            switch (hl.*) {
                .linear_attention => |*w| {
                    var in_norm = try uploadF32Buffer(device, w.input_layernorm, storage_mode);
                    errdefer in_norm.deinit();
                    var post_norm = try uploadF32Buffer(device, w.post_attention_layernorm, storage_mode);
                    errdefer post_norm.deinit();
                    var in_qkv = try MetalLinearWeight.upload(allocator, device, w.in_proj_qkv, conv_dim, d, precision, storage_mode);
                    errdefer in_qkv.deinit();
                    var in_z = try MetalLinearWeight.upload(allocator, device, w.in_proj_z, val_dim, d, precision, storage_mode);
                    errdefer in_z.deinit();
                    var in_a = try MetalLinearWeight.upload(allocator, device, w.in_proj_a, hv, d, precision, storage_mode);
                    errdefer in_a.deinit();
                    var in_b = try MetalLinearWeight.upload(allocator, device, w.in_proj_b, hv, d, precision, storage_mode);
                    errdefer in_b.deinit();
                    var out_proj = try MetalLinearWeight.upload(allocator, device, w.out_proj, d, val_dim, precision, storage_mode);
                    errdefer out_proj.deinit();
                    var conv1d = try uploadF32Buffer(device, w.conv1d, storage_mode);
                    errdefer conv1d.deinit();
                    var a_log = try uploadF32Buffer(device, w.a_log, storage_mode);
                    errdefer a_log.deinit();
                    var dt_bias = try uploadF32Buffer(device, w.dt_bias, storage_mode);
                    errdefer dt_bias.deinit();
                    var norm_w = try uploadF32Buffer(device, w.norm_weight, storage_mode);
                    errdefer norm_w.deinit();
                    var mlp_gate = try MetalLinearWeight.upload(allocator, device, w.mlp_gate, ff, d, precision, storage_mode);
                    errdefer mlp_gate.deinit();
                    var mlp_up = try MetalLinearWeight.upload(allocator, device, w.mlp_up, ff, d, precision, storage_mode);
                    errdefer mlp_up.deinit();
                    const mlp_down = try MetalLinearWeight.upload(allocator, device, w.mlp_down, d, ff, precision, storage_mode);

                    layers[li] = .{ .linear_attention = .{
                        .input_layernorm = in_norm,
                        .post_attention_layernorm = post_norm,
                        .in_proj_qkv = in_qkv,
                        .in_proj_z = in_z,
                        .in_proj_a = in_a,
                        .in_proj_b = in_b,
                        .out_proj = out_proj,
                        .conv1d = conv1d,
                        .a_log = a_log,
                        .dt_bias = dt_bias,
                        .norm_weight = norm_w,
                        .mlp_gate = mlp_gate,
                        .mlp_up = mlp_up,
                        .mlp_down = mlp_down,
                    } };
                },
                .full_attention => |*w| {
                    var in_norm = try uploadF32Buffer(device, w.input_layernorm, storage_mode);
                    errdefer in_norm.deinit();
                    var post_norm = try uploadF32Buffer(device, w.post_attention_layernorm, storage_mode);
                    errdefer post_norm.deinit();
                    var q_proj = try MetalLinearWeight.upload(allocator, device, w.q_proj, q_proj_out, d, precision, storage_mode);
                    errdefer q_proj.deinit();
                    var k_proj = try MetalLinearWeight.upload(allocator, device, w.k_proj, kv_dim, d, precision, storage_mode);
                    errdefer k_proj.deinit();
                    var v_proj = try MetalLinearWeight.upload(allocator, device, w.v_proj, kv_dim, d, precision, storage_mode);
                    errdefer v_proj.deinit();
                    var o_proj = try MetalLinearWeight.upload(allocator, device, w.o_proj, d, q_dim, precision, storage_mode);
                    errdefer o_proj.deinit();
                    var q_norm = try uploadF32Buffer(device, w.q_norm, storage_mode);
                    errdefer q_norm.deinit();
                    var k_norm = try uploadF32Buffer(device, w.k_norm, storage_mode);
                    errdefer k_norm.deinit();
                    var mlp_gate = try MetalLinearWeight.upload(allocator, device, w.mlp_gate, ff, d, precision, storage_mode);
                    errdefer mlp_gate.deinit();
                    var mlp_up = try MetalLinearWeight.upload(allocator, device, w.mlp_up, ff, d, precision, storage_mode);
                    errdefer mlp_up.deinit();
                    const mlp_down = try MetalLinearWeight.upload(allocator, device, w.mlp_down, d, ff, precision, storage_mode);

                    layers[li] = .{ .full_attention = .{
                        .input_layernorm = in_norm,
                        .post_attention_layernorm = post_norm,
                        .q_proj = q_proj,
                        .k_proj = k_proj,
                        .v_proj = v_proj,
                        .o_proj = o_proj,
                        .q_norm = q_norm,
                        .k_norm = k_norm,
                        .mlp_gate = mlp_gate,
                        .mlp_up = mlp_up,
                        .mlp_down = mlp_down,
                    } };
                },
            }
            built += 1;
        }

        return .{
            .allocator = allocator,
            .config = cfg,
            .precision = precision,
            .embed_tokens = embed_tokens,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .layers = layers,
        };
    }

    pub fn deinit(self: *Qwen38MetalWeights) void {
        if (self.w8a8_prefill) |*w8| w8.deinit();
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
        if (self.lm_head) |*h| h.deinit();
        self.final_norm.deinit();
        self.embed_tokens.deinit();
        self.config.deinit();
    }

    pub fn totalWeightBytes(self: *const Qwen38MetalWeights) usize {
        var total: usize = @intCast(self.embed_tokens.logical_bytes + self.final_norm.logical_bytes);
        if (self.lm_head) |*h| total += h.byteLen();
        for (self.layers) |*l| total += l.byteLen();
        if (self.w8a8_prefill) |*w8| total += w8.byteLen();
        return total;
    }
};

/// Device-resident native `Qwen3_5` / `Qwen3.8-27B` MTP-1 drafter weights (`15` tensors,
/// shares `embed_tokens` + `lm_head` with `Qwen38MetalWeights`).
pub const MtpMetalWeights = struct {
    pre_fc_norm_embedding: Buffer, // [D] f32
    pre_fc_norm_hidden: Buffer, // [D] f32
    fc: MetalLinearWeight, // [D, 2*D]
    norm: Buffer, // [D] f32
    layer0: MetalFullAttnLayerWeights,

    pub fn uploadFromHost(
        allocator: std.mem.Allocator,
        device: *Device,
        cfg: *const Qwen38Config,
        host: *const config_mod.MtpHostWeights,
        precision: WeightPrecision,
        storage_mode: StorageMode,
    ) MetalRuntimeError!MtpMetalWeights {
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const q_proj_out = cfg.qProjOutDim();
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();

        var pre_fc_emb = try uploadF32Buffer(device, host.pre_fc_norm_embedding, storage_mode);
        errdefer pre_fc_emb.deinit();
        var pre_fc_hid = try uploadF32Buffer(device, host.pre_fc_norm_hidden, storage_mode);
        errdefer pre_fc_hid.deinit();
        var fc = try MetalLinearWeight.upload(allocator, device, host.fc, d, 2 * d, precision, storage_mode);
        errdefer fc.deinit();
        var norm = try uploadF32Buffer(device, host.norm, storage_mode);
        errdefer norm.deinit();

        const w = &host.layer0;
        var in_norm = try uploadF32Buffer(device, w.input_layernorm, storage_mode);
        errdefer in_norm.deinit();
        var post_norm = try uploadF32Buffer(device, w.post_attention_layernorm, storage_mode);
        errdefer post_norm.deinit();
        var q_proj = try MetalLinearWeight.upload(allocator, device, w.q_proj, q_proj_out, d, precision, storage_mode);
        errdefer q_proj.deinit();
        var k_proj = try MetalLinearWeight.upload(allocator, device, w.k_proj, kv_dim, d, precision, storage_mode);
        errdefer k_proj.deinit();
        var v_proj = try MetalLinearWeight.upload(allocator, device, w.v_proj, kv_dim, d, precision, storage_mode);
        errdefer v_proj.deinit();
        var o_proj = try MetalLinearWeight.upload(allocator, device, w.o_proj, d, q_dim, precision, storage_mode);
        errdefer o_proj.deinit();
        var q_norm = try uploadF32Buffer(device, w.q_norm, storage_mode);
        errdefer q_norm.deinit();
        var k_norm = try uploadF32Buffer(device, w.k_norm, storage_mode);
        errdefer k_norm.deinit();
        var mlp_gate = try MetalLinearWeight.upload(allocator, device, w.mlp_gate, ff, d, precision, storage_mode);
        errdefer mlp_gate.deinit();
        var mlp_up = try MetalLinearWeight.upload(allocator, device, w.mlp_up, ff, d, precision, storage_mode);
        errdefer mlp_up.deinit();
        const mlp_down = try MetalLinearWeight.upload(allocator, device, w.mlp_down, d, ff, precision, storage_mode);

        return .{
            .pre_fc_norm_embedding = pre_fc_emb,
            .pre_fc_norm_hidden = pre_fc_hid,
            .fc = fc,
            .norm = norm,
            .layer0 = .{
                .input_layernorm = in_norm,
                .post_attention_layernorm = post_norm,
                .q_proj = q_proj,
                .k_proj = k_proj,
                .v_proj = v_proj,
                .o_proj = o_proj,
                .q_norm = q_norm,
                .k_norm = k_norm,
                .mlp_gate = mlp_gate,
                .mlp_up = mlp_up,
                .mlp_down = mlp_down,
            },
        };
    }

    pub fn deinit(self: *MtpMetalWeights) void {
        self.layer0.deinit();
        self.norm.deinit();
        self.fc.deinit();
        self.pre_fc_norm_hidden.deinit();
        self.pre_fc_norm_embedding.deinit();
    }

    pub fn totalWeightBytes(self: *const MtpMetalWeights) usize {
        return @as(usize, @intCast(self.pre_fc_norm_embedding.logical_bytes +
            self.pre_fc_norm_hidden.logical_bytes +
            self.norm.logical_bytes)) +
            self.fc.byteLen() +
            self.layer0.byteLen();
    }
};

// ============================================================================
// Vanilla Qwen3.5 / Qwen3.8 Metal Session (O(1) GDN + Full Growing KV Cache)
// ============================================================================

/// Contiguous GPU-private pool holding all linear-attention layers' `conv_state` and `ssm_state`.
/// Enables 2-blit prefix checkpoint save/restore, O(1) ping-pong swaps, and GPU-private caching.
pub const GdnStatePool = struct {
    num_lin_layers: usize,
    conv_stride_bytes: usize,
    ssm_stride_bytes: usize,
    conv_bytes: usize,
    ssm_bytes: usize,
    conv_buf: ?Buffer = null,
    ssm_buf: ?Buffer = null,

    pub fn init(device: *Device, cfg: *const Qwen38Config) MetalError!GdnStatePool {
        var num_lin: usize = 0;
        for (cfg.layer_types) |lt| {
            if (lt == .linear_attention) num_lin += 1;
        }
        const conv_bytes = cfg.convDim() * cfg.linear_conv_kernel_dim * @sizeOf(f32);
        const ssm_bytes = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * @sizeOf(f32);
        const conv_stride = std.mem.alignForward(usize, conv_bytes, 256);
        const ssm_stride = std.mem.alignForward(usize, ssm_bytes, 256);
        if (num_lin == 0) {
            return .{
                .num_lin_layers = 0,
                .conv_stride_bytes = conv_stride,
                .ssm_stride_bytes = ssm_stride,
                .conv_bytes = conv_bytes,
                .ssm_bytes = ssm_bytes,
            };
        }
        var conv_buf = try device.allocPrivate(num_lin * conv_stride);
        errdefer conv_buf.deinit();
        const ssm_buf = try device.allocPrivate(num_lin * ssm_stride);
        return .{
            .num_lin_layers = num_lin,
            .conv_stride_bytes = conv_stride,
            .ssm_stride_bytes = ssm_stride,
            .conv_bytes = conv_bytes,
            .ssm_bytes = ssm_bytes,
            .conv_buf = conv_buf,
            .ssm_buf = ssm_buf,
        };
    }

    pub fn deinit(self: *GdnStatePool) void {
        if (self.ssm_buf) |*b| b.deinit();
        if (self.conv_buf) |*b| b.deinit();
        self.ssm_buf = null;
        self.conv_buf = null;
    }

    pub fn convSlice(self: *const GdnStatePool, lin_idx: usize) BufferSlice {
        return BufferSlice.at(&self.conv_buf.?, @intCast(lin_idx * self.conv_stride_bytes));
    }

    pub fn ssmSlice(self: *const GdnStatePool, lin_idx: usize) BufferSlice {
        return BufferSlice.at(&self.ssm_buf.?, @intCast(lin_idx * self.ssm_stride_bytes));
    }

    pub fn byteLen(self: *const GdnStatePool) usize {
        var total: u64 = 0;
        if (self.conv_buf) |*b| total += b.logical_bytes;
        if (self.ssm_buf) |*b| total += b.logical_bytes;
        return @intCast(total);
    }

    pub fn encodeZero(self: *const GdnStatePool, enc: *ComputeEncoder, qwen38_kernels: *const Qwen38KernelLib) MetalError!void {
        if (self.num_lin_layers == 0) return;
        if (self.conv_buf) |*b| {
            try qwen38_kernels.encodeZeroF32(enc, BufferSlice.whole(b), @intCast(b.logical_bytes / @sizeOf(f32)));
        }
        if (self.ssm_buf) |*b| {
            try qwen38_kernels.encodeZeroF32(enc, BufferSlice.whole(b), @intCast(b.logical_bytes / @sizeOf(f32)));
        }
    }

    pub fn encodeCopyTo(self: *const GdnStatePool, blit: *metal.BlitEncoder, dst: *const GdnStatePool) MetalError!void {
        if (self.num_lin_layers == 0) return;
        const sc = &(self.conv_buf orelse return);
        const dc = &(dst.conv_buf orelse return);
        const ss = &(self.ssm_buf orelse return);
        const ds = &(dst.ssm_buf orelse return);
        try blit.copy(sc, 0, dc, 0, sc.logical_bytes);
        try blit.copy(ss, 0, ds, 0, ss.logical_bytes);
    }

    pub fn swapWith(self: *GdnStatePool, other: *GdnStatePool) void {
        std.mem.swap(?Buffer, &self.conv_buf, &other.conv_buf);
        std.mem.swap(?Buffer, &self.ssm_buf, &other.ssm_buf);
    }
};

pub const MetalGdnLayerState = struct {
    lin_idx: usize,
    conv_bytes: usize,
    ssm_bytes: usize,

    pub fn initIndexed(lin_idx: usize, cfg: *const Qwen38Config) MetalGdnLayerState {
        return .{
            .lin_idx = lin_idx,
            .conv_bytes = cfg.convDim() * cfg.linear_conv_kernel_dim * @sizeOf(f32),
            .ssm_bytes = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * @sizeOf(f32),
        };
    }

    pub fn deinit(_: *MetalGdnLayerState) void {}

    pub fn byteLen(self: *const MetalGdnLayerState) usize {
        return self.conv_bytes + self.ssm_bytes;
    }
};

pub const MetalFullKvState = struct {
    k_cache: Buffer,
    v_cache: Buffer,
    k_scales: ?Buffer = null,
    v_scales: ?Buffer = null,
    max_seq: usize,
    precision: KvPrecision,

    pub fn init(device: *Device, cfg: *const Qwen38Config, max_seq: usize, precision: KvPrecision) MetalError!MetalFullKvState {
        const kv_elems = max_seq * cfg.kvDim();
        const elem_bytes: usize = if (precision == .i8) @sizeOf(i8) else @sizeOf(f32);
        var k_cache = try device.allocPrivate(kv_elems * elem_bytes);
        errdefer k_cache.deinit();
        var v_cache = try device.allocPrivate(kv_elems * elem_bytes);
        errdefer v_cache.deinit();

        var k_scales: ?Buffer = null;
        errdefer if (k_scales) |*b| b.deinit();
        var v_scales: ?Buffer = null;
        errdefer if (v_scales) |*b| b.deinit();

        if (precision == .i8) {
            const scale_bytes = max_seq * cfg.num_key_value_heads * @sizeOf(f32);
            k_scales = try device.allocPrivate(scale_bytes);
            v_scales = try device.allocPrivate(scale_bytes);
        }

        return .{
            .k_cache = k_cache,
            .v_cache = v_cache,
            .k_scales = k_scales,
            .v_scales = v_scales,
            .max_seq = max_seq,
            .precision = precision,
        };
    }

    pub fn deinit(self: *MetalFullKvState) void {
        if (self.v_scales) |*b| b.deinit();
        if (self.k_scales) |*b| b.deinit();
        self.v_cache.deinit();
        self.k_cache.deinit();
    }

    pub fn byteLen(self: *const MetalFullKvState) usize {
        var total: u64 = self.k_cache.logical_bytes + self.v_cache.logical_bytes;
        if (self.k_scales) |*b| total += b.logical_bytes;
        if (self.v_scales) |*b| total += b.logical_bytes;
        return @intCast(total);
    }
};

const MetalLayerState = union(config_mod.LayerType) {
    linear_attention: MetalGdnLayerState,
    full_attention: MetalFullKvState,

    fn deinit(self: *MetalLayerState) void {
        switch (self.*) {
            .linear_attention => |*s| s.deinit(),
            .full_attention => |*s| s.deinit(),
        }
    }
};

pub fn encodeEmbedLookupAny(
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
    enc: *ComputeEncoder,
    tokens: BufferSlice,
    weights: *const Qwen38MetalWeights,
    out: BufferSlice,
    seq_len: usize,
) MetalError!void {
    const cfg = &weights.config;
    if (weights.embed_is_f16) {
        try qwen38_kernels.encodeEmbedLookupF16(
            enc,
            tokens,
            BufferSlice.whole(&weights.embed_tokens),
            out,
            seq_len,
            cfg.vocab_size,
            cfg.hidden_size,
        );
    } else {
        try photon_kernels.encodeEmbedLookup(
            enc,
            tokens,
            BufferSlice.whole(&weights.embed_tokens),
            out,
            seq_len,
            cfg.vocab_size,
            cfg.hidden_size,
        );
    }
}

pub const MultimodalChunkInput = struct {
    expanded: *const cpu_mod.ExpandedMultimodalPrompt,
    images: []const cpu_mod.MultimodalImageSpan,
    chunk_start: usize,
    base_rope_pos: usize,
};

pub fn prepareMultimodalChunkHost(
    tok_dst: []u32,
    pos_thw_dst: []u32,
    embed_staging_dst: []f32,
    mm: MultimodalChunkInput,
    seq_len: usize,
    d_model: usize,
    vocab_size: usize,
) MetalRuntimeError!usize {
    const chunk_start = mm.chunk_start;
    const chunk_end = chunk_start + seq_len;
    @memcpy(tok_dst[0..seq_len], mm.expanded.tokens[chunk_start..chunk_end]);
    @memcpy(pos_thw_dst[0 .. seq_len * 3], mm.expanded.pos_thw[chunk_start * 3 .. chunk_end * 3]);

    var total_ov_rows: usize = 0;
    for (mm.expanded.image_spans) |span| {
        const span_end = span.start_token + span.num_tokens;
        if (span_end <= chunk_start) continue;
        if (span.start_token >= chunk_end) break;

        const ov_start = @max(chunk_start, span.start_token);
        const ov_end = @min(chunk_end, span_end);
        const row_in_chunk = ov_start - chunk_start;
        const row_in_img = ov_start - span.start_token;
        const ov_rows = ov_end - ov_start;

        const src = mm.images[span.image_index].embeddings[row_in_img * d_model .. (row_in_img + ov_rows) * d_model];
        const dst = embed_staging_dst[row_in_chunk * d_model .. (row_in_chunk + ov_rows) * d_model];
        @memcpy(dst, src);
        // Zero out image placeholder token IDs so embed lookup never indexes out-of-bounds
        // even on synthetic configs where image_token_id >= vocab_size.
        @memset(tok_dst[row_in_chunk .. row_in_chunk + ov_rows], 0);
        total_ov_rows += ov_rows;
    }

    for (tok_dst[0..seq_len]) |t| {
        if (t >= vocab_size) return error.InvalidTokenId;
    }
    return total_ov_rows;
}

pub fn encodeMultimodalChunkEmbeddings(
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
    enc: *ComputeEncoder,
    tok_buf: *const Buffer,
    weights: *const Qwen38MetalWeights,
    embed_staging: *const Buffer,
    hidden_out: *const Buffer,
    mm: MultimodalChunkInput,
    seq_len: usize,
    total_ov_rows: usize,
) MetalError!void {
    const d = weights.config.hidden_size;
    if (total_ov_rows == seq_len) {
        try qwen38_kernels.encodeCopyF32(
            enc,
            BufferSlice.whole(embed_staging),
            BufferSlice.whole(hidden_out),
            seq_len * d,
        );
        enc.memoryBarrier();
        return;
    }

    try encodeEmbedLookupAny(
        photon_kernels,
        qwen38_kernels,
        enc,
        BufferSlice.whole(tok_buf),
        weights,
        BufferSlice.whole(hidden_out),
        seq_len,
    );
    enc.memoryBarrier();

    if (total_ov_rows == 0) return;

    const chunk_start = mm.chunk_start;
    const chunk_end = chunk_start + seq_len;
    for (mm.expanded.image_spans) |span| {
        const span_end = span.start_token + span.num_tokens;
        if (span_end <= chunk_start) continue;
        if (span.start_token >= chunk_end) break;

        const ov_start = @max(chunk_start, span.start_token);
        const ov_end = @min(chunk_end, span_end);
        const row_in_chunk = ov_start - chunk_start;
        const ov_rows = ov_end - ov_start;
        const byte_off: u64 = @intCast(row_in_chunk * d * @sizeOf(f32));
        try qwen38_kernels.encodeCopyF32(
            enc,
            BufferSlice.at(embed_staging, byte_off),
            BufferSlice.at(hidden_out, byte_off),
            ov_rows * d,
        );
    }
    enc.memoryBarrier();
}

/// Reusable GPU-private snapshot of all Gated DeltaNet recurrent states (`conv_state` + `ssm_state`)
/// plus saved verify-step `(qkv, a, b)` projections for O(1) GPU blit + state-only replay rollback.
pub const GdnVerifySnapshot = struct {
    allocator: std.mem.Allocator,
    num_lin_layers: usize,
    max_verify_m: usize,
    layer_to_lin_idx: []?usize,
    pool: GdnStatePool,
    saved_qkv: []Buffer,
    saved_a: []Buffer,
    saved_b: []Buffer,
    replay_qkv_conv: ?Buffer = null, // [num_lin_layers, replay_layer_stride_bytes] private
    replay_layer_stride_bytes: usize = 0,
    cap_sk: [2]?Buffer = .{ null, null },
    cap_delta: [2]?Buffer = .{ null, null },
    cap_decay: [2]?Buffer = .{ null, null },
    cap_sk_stride: usize = 0,
    cap_delta_stride: usize = 0,
    cap_decay_stride: usize = 0,
    saved_pos: usize = 0,
    last_verify_m: usize = 0,
    valid: bool = false,

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        cfg: *const Qwen38Config,
        max_verify_m: usize,
    ) MetalRuntimeError!GdnVerifySnapshot {
        const m_cap = @max(@as(usize, 1), max_verify_m);
        const layer_to_lin_idx = try allocator.alloc(?usize, cfg.num_hidden_layers);
        errdefer allocator.free(layer_to_lin_idx);

        var num_lin: usize = 0;
        for (cfg.layer_types, 0..) |lt, li| {
            if (lt == .linear_attention) {
                layer_to_lin_idx[li] = num_lin;
                num_lin += 1;
            } else {
                layer_to_lin_idx[li] = null;
            }
        }

        var pool = try GdnStatePool.init(device, cfg);
        errdefer pool.deinit();

        const saved_qkv = try allocator.alloc(Buffer, num_lin);
        errdefer allocator.free(saved_qkv);
        const saved_a = try allocator.alloc(Buffer, num_lin);
        errdefer allocator.free(saved_a);
        const saved_b = try allocator.alloc(Buffer, num_lin);
        errdefer allocator.free(saved_b);

        const qkv_bytes = m_cap * cfg.convDim() * @sizeOf(f32);
        const replay_stride = std.mem.alignForward(usize, qkv_bytes, 256);
        const ab_bytes = m_cap * cfg.linear_num_value_heads * @sizeOf(f32);

        var replay_qkv_conv: ?Buffer = null;
        if (num_lin > 0) {
            replay_qkv_conv = try device.allocPrivate(num_lin * replay_stride);
        }
        errdefer if (replay_qkv_conv) |*b| b.deinit();

        var cap_sk: [2]?Buffer = .{ null, null };
        var cap_delta: [2]?Buffer = .{ null, null };
        var cap_decay: [2]?Buffer = .{ null, null };
        var cap_sk_stride: usize = 0;
        var cap_delta_stride: usize = 0;
        var cap_decay_stride: usize = 0;
        errdefer {
            for (0..2) |si| {
                if (cap_decay[si]) |*b| b.deinit();
                if (cap_delta[si]) |*b| b.deinit();
                if (cap_sk[si]) |*b| b.deinit();
            }
        }
        if (num_lin > 0 and cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128 and m_cap >= 2) {
            const cap_steps = m_cap - 1;
            cap_sk_stride = std.mem.alignForward(usize, cap_steps * cfg.linear_num_key_heads * 128 * @sizeOf(f32), 256);
            cap_delta_stride = std.mem.alignForward(usize, cap_steps * cfg.linear_num_value_heads * 128 * @sizeOf(f32), 256);
            cap_decay_stride = std.mem.alignForward(usize, cap_steps * cfg.linear_num_value_heads * @sizeOf(f32), 256);
            for (0..2) |si| {
                cap_sk[si] = try device.allocPrivate(num_lin * cap_sk_stride);
                cap_delta[si] = try device.allocPrivate(num_lin * cap_delta_stride);
                cap_decay[si] = try device.allocPrivate(num_lin * cap_decay_stride);
            }
        }

        var built: usize = 0;
        errdefer {
            for (0..built) |i| {
                saved_b[i].deinit();
                saved_a[i].deinit();
                saved_qkv[i].deinit();
            }
        }

        for (0..num_lin) |i| {
            saved_qkv[i] = try device.allocPrivate(qkv_bytes);
            errdefer saved_qkv[i].deinit();
            saved_a[i] = try device.allocPrivate(ab_bytes);
            errdefer saved_a[i].deinit();
            saved_b[i] = try device.allocPrivate(ab_bytes);
            built += 1;
        }

        return .{
            .allocator = allocator,
            .num_lin_layers = num_lin,
            .max_verify_m = m_cap,
            .layer_to_lin_idx = layer_to_lin_idx,
            .pool = pool,
            .saved_qkv = saved_qkv,
            .saved_a = saved_a,
            .saved_b = saved_b,
            .replay_qkv_conv = replay_qkv_conv,
            .replay_layer_stride_bytes = replay_stride,
            .cap_sk = cap_sk,
            .cap_delta = cap_delta,
            .cap_decay = cap_decay,
            .cap_sk_stride = cap_sk_stride,
            .cap_delta_stride = cap_delta_stride,
            .cap_decay_stride = cap_decay_stride,
        };
    }

    pub fn deinit(self: *GdnVerifySnapshot) void {
        for (0..2) |si| {
            if (self.cap_decay[si]) |*b| b.deinit();
            if (self.cap_delta[si]) |*b| b.deinit();
            if (self.cap_sk[si]) |*b| b.deinit();
        }
        if (self.replay_qkv_conv) |*b| b.deinit();
        for (0..self.num_lin_layers) |i| {
            self.saved_b[i].deinit();
            self.saved_a[i].deinit();
            self.saved_qkv[i].deinit();
        }
        self.allocator.free(self.saved_b);
        self.allocator.free(self.saved_a);
        self.allocator.free(self.saved_qkv);
        self.pool.deinit();
        self.allocator.free(self.layer_to_lin_idx);
    }

    pub fn hasCompactReplay(self: *const GdnVerifySnapshot) bool {
        return self.cap_sk[0] != null and self.cap_delta[0] != null and self.cap_decay[0] != null;
    }

    pub fn capSkSlice(self: *const GdnVerifySnapshot, slot: u1, lin_idx: usize) BufferSlice {
        return BufferSlice.at(&self.cap_sk[slot].?, @intCast(lin_idx * self.cap_sk_stride));
    }

    pub fn capDeltaSlice(self: *const GdnVerifySnapshot, slot: u1, lin_idx: usize) BufferSlice {
        return BufferSlice.at(&self.cap_delta[slot].?, @intCast(lin_idx * self.cap_delta_stride));
    }

    pub fn capDecaySlice(self: *const GdnVerifySnapshot, slot: u1, lin_idx: usize) BufferSlice {
        return BufferSlice.at(&self.cap_decay[slot].?, @intCast(lin_idx * self.cap_decay_stride));
    }

    pub fn byteLen(self: *const GdnVerifySnapshot) usize {
        var total: u64 = @intCast(self.pool.byteLen());
        for (0..self.num_lin_layers) |i| {
            total += self.saved_qkv[i].logical_bytes +
                self.saved_a[i].logical_bytes +
                self.saved_b[i].logical_bytes;
        }
        if (self.replay_qkv_conv) |*b| total += b.logical_bytes;
        for (0..2) |si| {
            if (self.cap_sk[si]) |*b| total += b.logical_bytes;
            if (self.cap_delta[si]) |*b| total += b.logical_bytes;
            if (self.cap_decay[si]) |*b| total += b.logical_bytes;
        }
        return @intCast(total);
    }

    pub fn encodeCaptureBlitsInto(
        self: *const GdnVerifySnapshot,
        blit: *metal.BlitEncoder,
        src_pool: *const GdnStatePool,
    ) MetalError!void {
        try src_pool.encodeCopyTo(blit, &self.pool);
    }

    pub fn encodeCaptureBlits(
        self: *const GdnVerifySnapshot,
        cmd: *metal.CommandBuffer,
        src_pool: *const GdnStatePool,
    ) MetalError!void {
        if (self.num_lin_layers == 0) return;
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        try self.encodeCaptureBlitsInto(&blit, src_pool);
        blit.end();
    }

    pub fn restoreAndReplay(
        self: *const GdnVerifySnapshot,
        device: *Device,
        qwen38_kernels: *const Qwen38KernelLib,
        weights: *const Qwen38MetalWeights,
        dst_pool: *const GdnStatePool,
        tmp_qkv_conv: *const Buffer,
        accepted_count: usize,
    ) MetalError!void {
        const cfg = &weights.config;
        if (self.num_lin_layers == 0) return;
        if (accepted_count == self.last_verify_m and self.last_verify_m > 0) return;

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();

        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            try self.pool.encodeCopyTo(&blit, dst_pool);
            blit.end();
        }

        if (accepted_count > 0) {
            _ = tmp_qkv_conv;
            if (accepted_count > self.max_verify_m) return error.InvalidThreadgroupSize;
            const replay_buf = &(self.replay_qkv_conv orelse return error.InvalidBufferBinding);

            var enc = try cmd.beginComputeEncoderConcurrent();
            errdefer enc.end();

            const conv_dim = cfg.convDim();
            const ck = cfg.linear_conv_kernel_dim;
            const hk = cfg.linear_num_key_heads;
            const hv = cfg.linear_num_value_heads;
            const d_k = cfg.linear_key_head_dim;
            const d_v = cfg.linear_value_head_dim;

            // Pass 1: dispatch ALL linear layers' conv1d+SiLU in parallel into per-layer slices.
            for (self.layer_to_lin_idx, 0..) |lin_opt, li| {
                if (lin_opt) |k| {
                    const w = &weights.layers[li].linear_attention;
                    const dst_slice = BufferSlice.at(replay_buf, @as(u64, @intCast(k * self.replay_layer_stride_bytes)));
                    try qwen38_kernels.encodeGdnConv1dSilu(
                        &enc,
                        BufferSlice.whole(&self.saved_qkv[k]),
                        BufferSlice.whole(&w.conv1d),
                        dst_pool.convSlice(k),
                        dst_slice,
                        accepted_count,
                        conv_dim,
                        ck,
                    );
                }
            }
            // Single barrier across all linear layers before parallel state replay.
            enc.memoryBarrier();
            // Pass 2: dispatch ALL linear layers' GDN state-only replay in parallel.
            for (self.layer_to_lin_idx, 0..) |lin_opt, li| {
                if (lin_opt) |k| {
                    const w = &weights.layers[li].linear_attention;
                    const src_slice = BufferSlice.at(replay_buf, @as(u64, @intCast(k * self.replay_layer_stride_bytes)));
                    try qwen38_kernels.encodeGdnReplayState(
                        &enc,
                        src_slice,
                        BufferSlice.whole(&self.saved_a[k]),
                        BufferSlice.whole(&self.saved_b[k]),
                        BufferSlice.whole(&w.a_log),
                        BufferSlice.whole(&w.dt_bias),
                        dst_pool.ssmSlice(k),
                        accepted_count,
                        hk,
                        hv,
                        d_k,
                        d_v,
                        cfg.rms_norm_eps,
                    );
                }
            }
            enc.end();
        }

        _ = try cmd.commitAndWait(null, "qwen38_gdn_restore");
    }

    /// Encodes deferred in-place state-only GDN commit replay (`accepted_count` tokens) directly
    /// into an active compute encoder without any blit copies or extra command buffer sync.
    /// Used after ping-pong speculative verify where `dst_pool` remains untouched at `saved_pos`
    /// while `saved_qkv/a/b` hold the verified tokens' projections.
    pub fn encodeReplayPendingInPlace(
        self: *const GdnVerifySnapshot,
        enc: *ComputeEncoder,
        qwen38_kernels: *const Qwen38KernelLib,
        weights: *const Qwen38MetalWeights,
        dst_pool: *const GdnStatePool,
        accepted_count: usize,
    ) MetalError!void {
        const cfg = &weights.config;
        if (self.num_lin_layers == 0 or accepted_count == 0) return;
        if (accepted_count > self.max_verify_m) return error.InvalidThreadgroupSize;
        const replay_buf = &(self.replay_qkv_conv orelse return error.InvalidBufferBinding);

        const conv_dim = cfg.convDim();
        const ck = cfg.linear_conv_kernel_dim;
        const hk = cfg.linear_num_key_heads;
        const hv = cfg.linear_num_value_heads;
        const d_k = cfg.linear_key_head_dim;
        const d_v = cfg.linear_value_head_dim;

        for (self.layer_to_lin_idx, 0..) |lin_opt, li| {
            if (lin_opt) |k| {
                const w = &weights.layers[li].linear_attention;
                const dst_slice = BufferSlice.at(replay_buf, @as(u64, @intCast(k * self.replay_layer_stride_bytes)));
                try qwen38_kernels.encodeGdnConv1dSilu(
                    enc,
                    BufferSlice.whole(&self.saved_qkv[k]),
                    BufferSlice.whole(&w.conv1d),
                    dst_pool.convSlice(k),
                    dst_slice,
                    accepted_count,
                    conv_dim,
                    ck,
                );
            }
        }
        enc.memoryBarrier();
        for (self.layer_to_lin_idx, 0..) |lin_opt, li| {
            if (lin_opt) |k| {
                const w = &weights.layers[li].linear_attention;
                const src_slice = BufferSlice.at(replay_buf, @as(u64, @intCast(k * self.replay_layer_stride_bytes)));
                try qwen38_kernels.encodeGdnReplayState(
                    enc,
                    src_slice,
                    BufferSlice.whole(&self.saved_a[k]),
                    BufferSlice.whole(&self.saved_b[k]),
                    BufferSlice.whole(&w.a_log),
                    BufferSlice.whole(&w.dt_bias),
                    dst_pool.ssmSlice(k),
                    accepted_count,
                    hk,
                    hv,
                    d_k,
                    d_v,
                    cfg.rms_norm_eps,
                );
            }
        }
        enc.memoryBarrier();
    }

    /// Commits only `conv_state` in-place across all linear layers (for when SSM replay is fused
    /// in-register inside `dv`-split GDN kernels!).
    pub fn encodeConvCommitReplayInPlace(
        self: *const GdnVerifySnapshot,
        enc: *ComputeEncoder,
        qwen38_kernels: *const Qwen38KernelLib,
        weights: *const Qwen38MetalWeights,
        dst_pool: *const GdnStatePool,
        accepted_count: usize,
    ) MetalError!void {
        const cfg = &weights.config;
        if (self.num_lin_layers == 0 or accepted_count == 0) return;
        const conv_dim = cfg.convDim();
        const ck = cfg.linear_conv_kernel_dim;
        for (0..self.num_lin_layers) |k| {
            const csl = dst_pool.convSlice(k);
            try qwen38_kernels.encodeGdnConvCommitReplay(
                enc,
                BufferSlice.whole(&self.saved_qkv[k]),
                csl,
                csl,
                accepted_count,
                conv_dim,
                ck,
                conv_dim,
            );
        }
    }

    /// Commits both `conv_state` and `ssm_state` in-place in ONE concurrent pass using the compact
    /// `(cap_sk, cap_delta, cap_decay)` buffers captured by `dv`-split verify!
    pub fn encodeCommitCompactReplayInPlace(
        self: *const GdnVerifySnapshot,
        enc: *ComputeEncoder,
        qwen38_kernels: *const Qwen38KernelLib,
        weights: *const Qwen38MetalWeights,
        dst_pool: *const GdnStatePool,
        accepted_count: usize,
        cap_slot: u1,
    ) MetalError!void {
        const cfg = &weights.config;
        if (self.num_lin_layers == 0 or accepted_count == 0) return;
        if (!self.hasCompactReplay() or accepted_count > 16) {
            return self.encodeReplayPendingInPlace(enc, qwen38_kernels, weights, dst_pool, accepted_count);
        }
        const conv_dim = cfg.convDim();
        const ck = cfg.linear_conv_kernel_dim;
        const hk = cfg.linear_num_key_heads;
        const hv = cfg.linear_num_value_heads;
        for (0..self.num_lin_layers) |k| {
            const csl = dst_pool.convSlice(k);
            const ssl = dst_pool.ssmSlice(k);
            try qwen38_kernels.encodeGdnConvCommitReplay(
                enc,
                BufferSlice.whole(&self.saved_qkv[k]),
                csl,
                csl,
                accepted_count,
                conv_dim,
                ck,
                conv_dim,
            );
            try qwen38_kernels.encodeGdnCommitReplayHd128(
                enc,
                ssl,
                ssl,
                self.capSkSlice(cap_slot, k),
                self.capDeltaSlice(cap_slot, k),
                self.capDecaySlice(cap_slot, k),
                accepted_count,
                hk,
                hv,
            );
        }
        enc.memoryBarrier();
    }
};

/// Persistent GPU-private prompt-boundary checkpoint of all Gated DeltaNet recurrent states
/// (`conv_state` + `ssm_state`), isolated from `GdnVerifySnapshot` so speculative decode
/// snapshots never overwrite the saved prompt boundary. Backed by contiguous `.private` buffers
/// so capture and restore run as 2 copies inside ONE `BlitEncoder` (instead of 96 separate encoders).
pub const GdnPrefixCheckpoint = struct {
    num_lin_layers: usize,
    pool: GdnStatePool,
    saved_pos: usize = 0,
    valid: bool = false,

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        cfg: *const Qwen38Config,
    ) MetalRuntimeError!GdnPrefixCheckpoint {
        _ = allocator;
        const pool = try GdnStatePool.init(device, cfg);
        return .{
            .num_lin_layers = pool.num_lin_layers,
            .pool = pool,
        };
    }

    pub fn deinit(self: *GdnPrefixCheckpoint) void {
        self.pool.deinit();
    }

    pub fn encodeCaptureBlitsInto(
        self: *const GdnPrefixCheckpoint,
        blit: *metal.BlitEncoder,
        src_pool: *const GdnStatePool,
    ) MetalError!void {
        try src_pool.encodeCopyTo(blit, &self.pool);
    }

    pub fn encodeRestoreBlitsInto(
        self: *const GdnPrefixCheckpoint,
        blit: *metal.BlitEncoder,
        dst_pool: *const GdnStatePool,
    ) MetalError!void {
        try self.pool.encodeCopyTo(blit, dst_pool);
    }

    pub fn encodeCaptureBlits(
        self: *const GdnPrefixCheckpoint,
        cmd: *metal.CommandBuffer,
        src_pool: *const GdnStatePool,
    ) MetalError!void {
        if (self.num_lin_layers == 0) return;
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        try self.encodeCaptureBlitsInto(&blit, src_pool);
        blit.end();
    }

    pub fn encodeRestoreBlits(
        self: *const GdnPrefixCheckpoint,
        cmd: *metal.CommandBuffer,
        dst_pool: *const GdnStatePool,
    ) MetalError!void {
        if (self.num_lin_layers == 0) return;
        var blit = try cmd.beginBlitEncoder();
        errdefer blit.end();
        try self.encodeRestoreBlitsInto(&blit, dst_pool);
        blit.end();
    }
};

pub const SessionOptions = struct {
    max_seq: usize = 2048,
    max_prefill_chunk: usize = 256,
    kv_precision: KvPrecision = .f32,
    use_wy_prefill: bool = false,
    max_verify_tokens: usize = 8,
    use_nax_verify: bool = false,
};

pub const SessionMemoryReport = struct {
    gdn_state_bytes: usize,
    full_kv_bytes: usize,
    scratch_bytes: usize,
    total_session_bytes: usize,
};

pub const Qwen38MetalSession = struct {
    pub const MAX_TAP_LAYERS: usize = 8;
    pub const MAX_PREFIX_CHECKPOINTS: usize = 8;
    pub const TOPK_SPLITV_SPLITS: usize = @import("gdn_metal.zig").TOPK_SPLITV_SPLITS;
    pub const TOPK_SPLITV_MAX_K: usize = @import("gdn_metal.zig").TOPK_SPLITV_MAX_K;
    pub const MAX_GPU_PENALTY_BASE: usize = @import("gdn_metal.zig").MAX_GPU_PENALTY_BASE;
    pub const MAX_GPU_PENALTY_DRAFT: usize = @import("gdn_metal.zig").MAX_GPU_PENALTY_DRAFT;
    pub const PenEntry = @import("gdn_metal.zig").PenEntry;
    pub const DraftPenEntry = @import("gdn_metal.zig").DraftPenEntry;
    pub const VerifyPenaltySpec = @import("gdn_metal.zig").VerifyPenaltySpec;
    pub const VerifyTopKResult = @import("gdn_metal.zig").VerifyTopKResult;

    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
    int8_kernels: ?*const Int8KernelLib,
    weights: *const Qwen38MetalWeights,
    options: SessionOptions,
    pos: usize = 0,
    mrope_pos_offset: i64 = 0,

    layer_states: []MetalLayerState,
    gdn_pool: GdnStatePool,
    pending_gdn_zero: bool = true,

    // Reusable GPU scratch buffers sized for up to `max_prefill_chunk` tokens
    tok_buf: Buffer, // [max_chunk] u32 (shared)
    hidden_a: Buffer, // [max_chunk, D] f32
    hidden_b: Buffer, // [max_chunk, D] f32
    normed: Buffer, // [max_chunk, D] f32
    normed_f16: Buffer, // [max_chunk, D] f16
    sub_out: Buffer, // [max_chunk, D] f32
    qkv_buf: Buffer, // [max_chunk, conv_dim] f32
    qkv_conv_buf: Buffer, // [max_chunk, conv_dim] f32
    z_buf: Buffer, // [max_chunk, val_dim] f32
    a_buf: Buffer, // [max_chunk, H_v] f32
    b_buf: Buffer, // [max_chunk, H_v] f32
    gdn_out: Buffer, // [max_chunk, val_dim] f32
    gdn_out_f16: Buffer, // [max_chunk, val_dim] f16
    q_gate_buf: Buffer, // [max_chunk, q_proj_out] f32
    q_buf: Buffer, // [max_chunk, q_dim] f32
    gate_buf: Buffer, // [max_chunk, q_dim] f32
    k_buf: Buffer, // [max_chunk, kv_dim] f32
    v_buf: Buffer, // [max_chunk, kv_dim] f32
    attn_out: Buffer, // [max_chunk, q_dim] f32
    attn_out_f16: Buffer, // [max_chunk, q_dim] f16
    ffn_gate: Buffer, // [max_chunk, d_ff] f32
    ffn_up: Buffer, // [max_chunk, d_ff] f32
    ffn_f16: Buffer, // [max_chunk, d_ff] f16
    logits_buf: Buffer, // [vocab_size] f32 (shared)
    argmax_vals: Buffer, // [ARGMAX_MAX_BLOCKS] f32
    argmax_idxs: Buffer, // [ARGMAX_MAX_BLOCKS] u32
    argmax_out: Buffer, // [1] u32 (shared)
    splitk_max: Buffer,
    splitk_sum: Buffer,
    splitk_out: Buffer,
    // Lazy speculative-verification buffers (allocated on first `snapshotState` / `verifyDraftTokens`
    // so non-speculative multi-session workloads pay zero snapshot overhead!)
    gdn_snapshot: ?GdnVerifySnapshot = null,
    pending_snapshot_capture: bool = false,
    // Separate lazy prompt-boundary checkpoint (isolated from speculative `gdn_snapshot`)
    prefix_checkpoints: [MAX_PREFIX_CHECKPOINTS]?GdnPrefixCheckpoint = @splat(null),
    verify_logits_buf: ?Buffer = null, // [max_verify_tokens, vocab_size] shared
    verify_topk_bufs: ?VerifyTopKBuffers = null,
    last_chunk_len: usize = 0,
    last_all_logits: bool = false,

    // Lazy multi-layer hidden-state tap buffer for DFlash-2 (zero overhead when unset)
    tap_layers: [MAX_TAP_LAYERS]u16 = @splat(0),
    num_tap_layers: usize = 0,
    tap_hidden_buf: ?Buffer = null, // [max_chunk, num_taps * D] f32 private
    tap_buf_num_taps: usize = 0,
    tap_last_rows: usize = 0,

    // Optional unified HINT8 / W8A8 Block-Hadamard scratch (allocated only when weights.w8a8_prefill != null)
    w8a8_x_i8: ?Buffer = null,
    w8a8_x_scales: ?Buffer = null,
    w8a8_part_amax: ?Buffer = null,
    hint8_x_rot: ?Buffer = null,

    // Lazy multimodal staging buffers (allocated only on first `prefillMultimodal*` call)
    mrope_pos_buf: ?Buffer = null, // [max_chunk * 3] u32 shared
    mm_embed_staging: ?Buffer = null, // [max_chunk * D] f32 shared

    pub fn init(
        allocator: std.mem.Allocator,
        device: *Device,
        photon_kernels: *const PhotonKernelLib,
        qwen38_kernels: *const Qwen38KernelLib,
        int8_kernels: ?*const Int8KernelLib,
        weights: *const Qwen38MetalWeights,
        options: SessionOptions,
    ) MetalRuntimeError!Qwen38MetalSession {
        const cfg = &weights.config;
        const max_chunk = @max(@as(usize, 1), @min(options.max_prefill_chunk, options.max_seq));
        const d = cfg.hidden_size;
        const ff = cfg.intermediate_size;
        const conv_dim = cfg.convDim();
        const val_dim = cfg.valueDim();
        const hv = cfg.linear_num_value_heads;
        const q_proj_out = cfg.qProjOutDim();
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();

        var gdn_pool = try GdnStatePool.init(device, cfg);
        errdefer gdn_pool.deinit();

        const layer_states = try allocator.alloc(MetalLayerState, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layer_states[0..built]) |*s| s.deinit();
            allocator.free(layer_states);
        }
        var lin_idx: usize = 0;
        for (0..cfg.num_hidden_layers) |li| {
            layer_states[li] = switch (cfg.layer_types[li]) {
                .linear_attention => blk: {
                    const idx = lin_idx;
                    lin_idx += 1;
                    break :blk .{ .linear_attention = MetalGdnLayerState.initIndexed(idx, cfg) };
                },
                .full_attention => .{ .full_attention = try MetalFullKvState.init(device, cfg, options.max_seq, options.kv_precision) },
            };
            built += 1;
        }

        var tok_buf = try device.allocShared(max_chunk * @sizeOf(u32));
        errdefer tok_buf.deinit();
        var hidden_a = try device.allocPrivate(max_chunk * d * @sizeOf(f32));
        errdefer hidden_a.deinit();
        var hidden_b = try device.allocPrivate(max_chunk * d * @sizeOf(f32));
        errdefer hidden_b.deinit();
        var normed = try device.allocPrivate(max_chunk * d * @sizeOf(f32));
        errdefer normed.deinit();
        const normed_f16_rows = std.mem.alignForward(usize, max_chunk, 16);
        var normed_f16 = try device.allocPrivate(normed_f16_rows * d * @sizeOf(u16));
        errdefer normed_f16.deinit();
        var sub_out = try device.allocPrivate(max_chunk * d * @sizeOf(f32));
        errdefer sub_out.deinit();
        var qkv_buf = try device.allocPrivate(max_chunk * conv_dim * @sizeOf(f32));
        errdefer qkv_buf.deinit();
        var qkv_conv_buf = try device.allocPrivate(max_chunk * conv_dim * @sizeOf(f32));
        errdefer qkv_conv_buf.deinit();
        var z_buf = try device.allocPrivate(max_chunk * val_dim * @sizeOf(f32));
        errdefer z_buf.deinit();
        var a_buf = try device.allocPrivate(max_chunk * hv * @sizeOf(f32));
        errdefer a_buf.deinit();
        var b_buf = try device.allocPrivate(max_chunk * hv * @sizeOf(f32));
        errdefer b_buf.deinit();
        var gdn_out = try device.allocPrivate(max_chunk * val_dim * @sizeOf(f32));
        errdefer gdn_out.deinit();
        var gdn_out_f16 = try device.allocPrivate(max_chunk * val_dim * @sizeOf(u16));
        errdefer gdn_out_f16.deinit();
        var q_gate_buf = try device.allocPrivate(max_chunk * q_proj_out * @sizeOf(f32));
        errdefer q_gate_buf.deinit();
        var q_buf = try device.allocPrivate(max_chunk * q_dim * @sizeOf(f32));
        errdefer q_buf.deinit();
        var gate_buf = try device.allocPrivate(max_chunk * q_dim * @sizeOf(f32));
        errdefer gate_buf.deinit();
        var k_buf = try device.allocPrivate(max_chunk * kv_dim * @sizeOf(f32));
        errdefer k_buf.deinit();
        var v_buf = try device.allocPrivate(max_chunk * kv_dim * @sizeOf(f32));
        errdefer v_buf.deinit();
        var attn_out = try device.allocPrivate(max_chunk * q_dim * @sizeOf(f32));
        errdefer attn_out.deinit();
        var attn_out_f16 = try device.allocPrivate(max_chunk * q_dim * @sizeOf(u16));
        errdefer attn_out_f16.deinit();
        var ffn_gate = try device.allocPrivate(max_chunk * ff * @sizeOf(f32));
        errdefer ffn_gate.deinit();
        var ffn_up = try device.allocPrivate(max_chunk * ff * @sizeOf(f32));
        errdefer ffn_up.deinit();
        const dual_max_k = @max(@max(d, ff), @max(val_dim, q_dim));
        var ffn_f16 = try device.allocPrivate(@max(max_chunk, @as(usize, 16)) * dual_max_k * @sizeOf(u16));
        errdefer ffn_f16.deinit();
        var logits_buf = try device.allocShared(cfg.vocab_size * @sizeOf(f32));
        errdefer logits_buf.deinit();
        const argmax_rows: usize = @max(@as(usize, 1), @min(options.max_verify_tokens, max_chunk));
        var argmax_vals = try device.allocPrivate(argmax_rows * metal.photon_kernels.ARGMAX_MAX_BLOCKS * @sizeOf(f32));
        errdefer argmax_vals.deinit();
        var argmax_idxs = try device.allocPrivate(argmax_rows * metal.photon_kernels.ARGMAX_MAX_BLOCKS * @sizeOf(u32));
        errdefer argmax_idxs.deinit();
        var argmax_out = try device.allocShared(argmax_rows * @sizeOf(u32));
        errdefer argmax_out.deinit();

        const max_splits = metal.SPLITK_MAX_SPLITS;
        var splitk_max = try device.allocPrivate(cfg.num_attention_heads * max_splits * @sizeOf(f32));
        errdefer splitk_max.deinit();
        var splitk_sum = try device.allocPrivate(cfg.num_attention_heads * max_splits * @sizeOf(f32));
        errdefer splitk_sum.deinit();
        var splitk_out = try device.allocPrivate(cfg.num_attention_heads * max_splits * cfg.head_dim * @sizeOf(f32));
        errdefer splitk_out.deinit();

        var w8a8_x_i8: ?Buffer = null;
        errdefer if (w8a8_x_i8) |*b| b.deinit();
        var w8a8_x_scales: ?Buffer = null;
        errdefer if (w8a8_x_scales) |*b| b.deinit();
        var w8a8_part_amax: ?Buffer = null;
        errdefer if (w8a8_part_amax) |*b| b.deinit();
        var hint8_x_rot: ?Buffer = null;
        errdefer if (hint8_x_rot) |*b| b.deinit();
        if (weights.w8a8_prefill != null) {
            const max_k = @max(@max(d, ff), @max(val_dim, q_dim));
            const max_blocks = (max_k + metal.int8_kernels.w8a8_hadamard_block_size - 1) / metal.int8_kernels.w8a8_hadamard_block_size;
            const w8_max_rows = @max(max_chunk, 16);
            w8a8_x_i8 = try device.allocPrivate(w8_max_rows * max_k * @sizeOf(i8));
            w8a8_x_scales = try device.allocPrivate(w8_max_rows * max_blocks * @sizeOf(f32));
            w8a8_part_amax = try device.allocPrivate(w8_max_rows * @max(@as(usize, 1), (max_blocks + 3) / 4) * @sizeOf(f32));
            hint8_x_rot = try device.allocPrivate(Int8KernelLib.hint8_small_m_max * max_k * @sizeOf(f32));
        }

        var resolved_opts = options;
        resolved_opts.max_prefill_chunk = max_chunk;

        return .{
            .allocator = allocator,
            .device = device,
            .photon_kernels = photon_kernels,
            .qwen38_kernels = qwen38_kernels,
            .int8_kernels = int8_kernels,
            .weights = weights,
            .options = resolved_opts,
            .layer_states = layer_states,
            .gdn_pool = gdn_pool,
            .pending_gdn_zero = true,
            .tok_buf = tok_buf,
            .hidden_a = hidden_a,
            .hidden_b = hidden_b,
            .normed = normed,
            .normed_f16 = normed_f16,
            .sub_out = sub_out,
            .qkv_buf = qkv_buf,
            .qkv_conv_buf = qkv_conv_buf,
            .z_buf = z_buf,
            .a_buf = a_buf,
            .b_buf = b_buf,
            .gdn_out = gdn_out,
            .gdn_out_f16 = gdn_out_f16,
            .q_gate_buf = q_gate_buf,
            .q_buf = q_buf,
            .gate_buf = gate_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out = attn_out,
            .attn_out_f16 = attn_out_f16,
            .ffn_gate = ffn_gate,
            .ffn_up = ffn_up,
            .ffn_f16 = ffn_f16,
            .logits_buf = logits_buf,
            .argmax_vals = argmax_vals,
            .argmax_idxs = argmax_idxs,
            .argmax_out = argmax_out,
            .splitk_max = splitk_max,
            .splitk_sum = splitk_sum,
            .splitk_out = splitk_out,
            .w8a8_x_i8 = w8a8_x_i8,
            .w8a8_x_scales = w8a8_x_scales,
            .w8a8_part_amax = w8a8_part_amax,
            .hint8_x_rot = hint8_x_rot,
        };
    }

    pub fn deinit(self: *Qwen38MetalSession) void {
        if (self.mm_embed_staging) |*b| b.deinit();
        if (self.mrope_pos_buf) |*b| b.deinit();
        if (self.hint8_x_rot) |*b| b.deinit();
        if (self.w8a8_part_amax) |*b| b.deinit();
        if (self.w8a8_x_scales) |*b| b.deinit();
        if (self.w8a8_x_i8) |*b| b.deinit();
        if (self.tap_hidden_buf) |*b| b.deinit();
        if (self.verify_topk_bufs) |*tb| tb.deinit();
        if (self.verify_logits_buf) |*b| b.deinit();
        for (&self.prefix_checkpoints) |*slot| {
            if (slot.*) |*p| p.deinit();
        }
        if (self.gdn_snapshot) |*s| s.deinit();
        self.splitk_out.deinit();
        self.splitk_sum.deinit();
        self.splitk_max.deinit();
        self.argmax_out.deinit();
        self.argmax_idxs.deinit();
        self.argmax_vals.deinit();
        self.logits_buf.deinit();
        self.ffn_f16.deinit();
        self.ffn_up.deinit();
        self.ffn_gate.deinit();
        self.attn_out_f16.deinit();
        self.attn_out.deinit();
        self.v_buf.deinit();
        self.k_buf.deinit();
        self.gate_buf.deinit();
        self.q_buf.deinit();
        self.q_gate_buf.deinit();
        self.gdn_out_f16.deinit();
        self.gdn_out.deinit();
        self.b_buf.deinit();
        self.a_buf.deinit();
        self.z_buf.deinit();
        self.qkv_conv_buf.deinit();
        self.qkv_buf.deinit();
        self.sub_out.deinit();
        self.normed_f16.deinit();
        self.normed.deinit();
        self.hidden_b.deinit();
        self.hidden_a.deinit();
        self.tok_buf.deinit();
        for (self.layer_states) |*s| s.deinit();
        self.allocator.free(self.layer_states);
        self.gdn_pool.deinit();
    }

    pub fn reset(self: *Qwen38MetalSession) void {
        self.pos = 0;
        self.mrope_pos_offset = 0;
        self.last_chunk_len = 0;
        self.last_all_logits = false;
        self.tap_last_rows = 0;
        self.pending_snapshot_capture = false;
        self.pending_gdn_zero = true;
        if (self.gdn_snapshot) |*s| {
            s.valid = false;
            s.last_verify_m = 0;
        }
        for (&self.prefix_checkpoints) |*slot| {
            if (slot.*) |*p| {
                p.valid = false;
                p.saved_pos = 0;
            }
        }
    }

    fn ensureSpeculativeBuffers(self: *Qwen38MetalSession) MetalRuntimeError!void {
        const m_cap = @max(@as(usize, 1), @min(self.options.max_verify_tokens, self.options.max_prefill_chunk));
        if (self.gdn_snapshot == null) {
            self.gdn_snapshot = try GdnVerifySnapshot.init(self.allocator, self.device, &self.weights.config, m_cap);
        }
        if (self.verify_logits_buf == null) {
            self.verify_logits_buf = try self.device.allocShared(m_cap * self.weights.config.vocab_size * @sizeOf(f32));
        }
    }

    /// Defers the GPU-to-GPU blit snapshot of all GDN recurrent states so it is fused
    /// at the start of the next forward/verify command buffer with zero extra `commitAndWait()`.
    pub fn snapshotState(self: *Qwen38MetalSession) MetalRuntimeError!void {
        try self.ensureSpeculativeBuffers();
        const snap = &self.gdn_snapshot.?;
        snap.saved_pos = self.pos;
        snap.last_verify_m = 0;
        snap.valid = true;
        self.pending_snapshot_capture = true;
    }

    /// Runs ONE batched forward pass over `tokens` (`M = K + 1 <= max_verify_tokens`), returning
    /// borrowed FP32 logits `[M * vocab_size]`. Automatically captures a pre-step GDN snapshot if
    /// `snapshotState()` was not already called for this position, and saves per-layer GDN inputs
    /// so `restoreStateTo(accepted_count)` rolls back bit-exactly in `< 0.5 ms`!
    pub fn verifyDraftTokens(self: *Qwen38MetalSession, tokens: []const u32) MetalRuntimeError![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        const m_cap = @max(@as(usize, 1), @min(self.options.max_verify_tokens, self.options.max_prefill_chunk));
        if (tokens.len > m_cap) return error.ContextLengthExceeded;
        if (self.pos + tokens.len > self.options.max_seq) return error.ContextLengthExceeded;

        try self.ensureSpeculativeBuffers();
        const snap = &self.gdn_snapshot.?;
        if (!snap.valid or snap.saved_pos != self.pos) {
            try self.snapshotState();
        }
        try self.runForwardChunkInternal(tokens, true, .none, true, snap, null);
        snap.last_verify_m = tokens.len;
        const total = tokens.len * self.weights.config.vocab_size;
        return (try self.verify_logits_buf.?.asSliceConst(f32))[0..total];
    }

    fn ensureVerifyTopKBuffers(self: *Qwen38MetalSession) MetalRuntimeError!void {
        if (self.verify_topk_bufs == null) {
            const m_cap = @max(@as(usize, 1), @min(self.options.max_verify_tokens, self.options.max_prefill_chunk));
            self.verify_topk_bufs = try VerifyTopKBuffers.init(self.device, m_cap);
        }
    }

    /// Fast greedy multi-token verification (`M = K + 1 <= max_verify_tokens`) using batched GPU argmax.
    pub fn verifyDraftTokensGreedy(self: *Qwen38MetalSession, tokens: []const u32) MetalRuntimeError![]const u32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        const m_cap = @max(@as(usize, 1), @min(self.options.max_verify_tokens, self.options.max_prefill_chunk));
        if (tokens.len > m_cap) return error.ContextLengthExceeded;
        if (self.pos + tokens.len > self.options.max_seq) return error.ContextLengthExceeded;

        try self.ensureSpeculativeBuffers();
        const snap = &self.gdn_snapshot.?;
        if (!snap.valid or snap.saved_pos != self.pos) {
            try self.snapshotState();
        }
        try self.runForwardChunkInternal(tokens, true, .argmax, true, snap, null);
        snap.last_verify_m = tokens.len;
        return (try self.argmax_out.asSliceConst(u32))[0..tokens.len];
    }

    /// Fast GPU-assisted stochastic multi-token verification (`M = 1..max_verify_tokens`, `top_k in 1..64`):
    /// optionally applies exact HF/OpenAI penalties in-place on GPU, then runs spill-free Split-V GPU Top-K
    /// so CPU reads `< 8 KB` instead of scanning up to 15.9 MB of FP32 logits!
    pub fn verifyDraftTokensTopK(
        self: *Qwen38MetalSession,
        tokens: []const u32,
        top_k: usize,
        penalty_opt: ?Qwen38MetalSession.VerifyPenaltySpec,
    ) MetalRuntimeError!Qwen38MetalSession.VerifyTopKResult {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (top_k == 0 or top_k > Qwen38MetalSession.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        const m_cap = @max(@as(usize, 1), @min(self.options.max_verify_tokens, self.options.max_prefill_chunk));
        if (tokens.len > m_cap) return error.ContextLengthExceeded;
        if (self.pos + tokens.len > self.options.max_seq) return error.ContextLengthExceeded;

        try self.ensureSpeculativeBuffers();
        try self.ensureVerifyTopKBuffers();
        const snap = &self.gdn_snapshot.?;
        if (!snap.valid or snap.saved_pos != self.pos) {
            try self.snapshotState();
        }
        const tb = &self.verify_topk_bufs.?;
        var post_op: PostVerifyOp = .{ .topk = .{
            .top_k = top_k,
            .apply_penalties = false,
            .num_base_pen = 0,
            .num_draft_pen = 0,
            .rep_penalty = 1.0,
            .pres_penalty = 0.0,
            .freq_penalty = 0.0,
        } };
        if (penalty_opt) |pen| {
            if (pen.base_entries.len > Qwen38MetalSession.MAX_GPU_PENALTY_BASE or pen.draft_entries.len > Qwen38MetalSession.MAX_GPU_PENALTY_DRAFT) {
                return error.InvalidConfig;
            }
            if (pen.base_entries.len > 0) {
                const dst = try tb.pen_base.asSliceMut(Qwen38MetalSession.PenEntry);
                @memcpy(dst[0..pen.base_entries.len], pen.base_entries);
            }
            if (pen.draft_entries.len > 0) {
                const dst = try tb.pen_draft.asSliceMut(Qwen38MetalSession.DraftPenEntry);
                @memcpy(dst[0..pen.draft_entries.len], pen.draft_entries);
            }
            post_op.topk.apply_penalties = (pen.base_entries.len > 0 or pen.draft_entries.len > 0);
            post_op.topk.num_base_pen = pen.base_entries.len;
            post_op.topk.num_draft_pen = pen.draft_entries.len;
            post_op.topk.rep_penalty = pen.rep_penalty;
            post_op.topk.pres_penalty = pen.pres_penalty;
            post_op.topk.freq_penalty = pen.freq_penalty;
        }

        try self.runForwardChunkInternal(tokens, true, post_op, true, snap, null);
        snap.last_verify_m = tokens.len;
        const m = tokens.len;
        const total = m * self.weights.config.vocab_size;
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0 .. m * top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0 .. m * top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..m],
            .logits = (try self.verify_logits_buf.?.asSliceConst(f32))[0..total],
            .top_k = top_k,
        };
    }

    pub fn verifyDraftTokensTopKWithSumExp(
        self: *Qwen38MetalSession,
        tokens: []const u32,
        top_k: usize,
        temperature: f32,
        penalty_opt: ?Qwen38MetalSession.VerifyPenaltySpec,
    ) MetalRuntimeError!VerifyTopKStatsResult {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (top_k == 0 or top_k > Qwen38MetalSession.TOPK_SPLITV_MAX_K) return error.InvalidConfig;
        if (!std.math.isFinite(temperature) or temperature <= 0.0) return error.InvalidConfig;
        const m_cap = @max(@as(usize, 1), @min(self.options.max_verify_tokens, self.options.max_prefill_chunk));
        if (tokens.len > m_cap) return error.ContextLengthExceeded;
        if (self.pos + tokens.len > self.options.max_seq) return error.ContextLengthExceeded;

        try self.ensureSpeculativeBuffers();
        try self.ensureVerifyTopKBuffers();
        const snap = &self.gdn_snapshot.?;
        if (!snap.valid or snap.saved_pos != self.pos) {
            try self.snapshotState();
        }
        const tb = &self.verify_topk_bufs.?;
        var post_op: PostVerifyOp = .{ .topk_stats = .{
            .top_k = top_k,
            .inv_temp = 1.0 / temperature,
            .apply_penalties = false,
            .num_base_pen = 0,
            .num_draft_pen = 0,
            .rep_penalty = 1.0,
            .pres_penalty = 0.0,
            .freq_penalty = 0.0,
        } };
        if (penalty_opt) |pen| {
            if (pen.base_entries.len > Qwen38MetalSession.MAX_GPU_PENALTY_BASE or pen.draft_entries.len > Qwen38MetalSession.MAX_GPU_PENALTY_DRAFT) {
                return error.InvalidConfig;
            }
            if (pen.base_entries.len > 0) {
                const dst = try tb.pen_base.asSliceMut(Qwen38MetalSession.PenEntry);
                @memcpy(dst[0..pen.base_entries.len], pen.base_entries);
            }
            if (pen.draft_entries.len > 0) {
                const dst = try tb.pen_draft.asSliceMut(Qwen38MetalSession.DraftPenEntry);
                @memcpy(dst[0..pen.draft_entries.len], pen.draft_entries);
            }
            post_op.topk_stats.apply_penalties = (pen.base_entries.len > 0 or pen.draft_entries.len > 0);
            post_op.topk_stats.num_base_pen = pen.base_entries.len;
            post_op.topk_stats.num_draft_pen = pen.draft_entries.len;
            post_op.topk_stats.rep_penalty = pen.rep_penalty;
            post_op.topk_stats.pres_penalty = pen.pres_penalty;
            post_op.topk_stats.freq_penalty = pen.freq_penalty;
        }

        try self.runForwardChunkInternal(tokens, true, post_op, true, snap, null);
        snap.last_verify_m = tokens.len;
        const m = tokens.len;
        const total = m * self.weights.config.vocab_size;
        return .{
            .ids = (try tb.out_ids.asSliceConst(u32))[0 .. m * top_k],
            .vals = (try tb.out_vals.asSliceConst(f32))[0 .. m * top_k],
            .flags = (try tb.out_flags.asSliceConst(u32))[0..m],
            .sum_exp = (try tb.out_sum_exp.asSliceConst(f32))[0..m],
            .logits = (try self.verify_logits_buf.?.asSliceConst(f32))[0..total],
            .top_k = top_k,
        };
    }

    /// Rolls back KV cache position AND GDN recurrent state to `saved_pos + accepted_count`
    /// (`accepted_count` in `[0..M]`), bit-exact with stepping those tokens sequentially.
    pub fn restoreStateTo(self: *Qwen38MetalSession, accepted_count: usize) MetalRuntimeError!void {
        const snap = &(self.gdn_snapshot orelse return error.InvalidConfig);
        if (!snap.valid) return error.InvalidConfig;
        if (accepted_count > snap.last_verify_m) return error.ContextLengthExceeded;
        if (self.pending_snapshot_capture) {
            self.pending_snapshot_capture = false;
            self.pos = snap.saved_pos;
            snap.valid = false;
            return;
        }
        try snap.restoreAndReplay(
            self.device,
            self.qwen38_kernels,
            self.weights,
            &self.gdn_pool,
            &self.qkv_conv_buf,
            accepted_count,
        );
        self.pos = snap.saved_pos + accepted_count;
        snap.valid = false;
    }

    pub fn prefixCheckpointPos(self: *const Qwen38MetalSession) ?usize {
        return self.prefixCheckpointPosAt(0);
    }

    pub fn prefixCheckpointPosAt(self: *const Qwen38MetalSession, slot: usize) ?usize {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return null;
        if (self.prefix_checkpoints[slot]) |*ckpt| {
            if (ckpt.valid) return ckpt.saved_pos;
        }
        return null;
    }

    pub fn savePrefixCheckpoint(self: *Qwen38MetalSession) MetalRuntimeError!bool {
        return self.savePrefixCheckpointAt(0);
    }

    pub fn encodeSavePrefixCheckpointAt(
        self: *Qwen38MetalSession,
        slot: usize,
        blit: *metal.BlitEncoder,
    ) MetalRuntimeError!bool {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return false;
        if (self.pos == 0 or self.mrope_pos_offset != 0) {
            if (self.prefix_checkpoints[slot]) |*ckpt| ckpt.valid = false;
            return false;
        }
        if (self.prefix_checkpoints[slot] == null) {
            self.prefix_checkpoints[slot] = try GdnPrefixCheckpoint.init(self.allocator, self.device, &self.weights.config);
        }
        const ckpt = &self.prefix_checkpoints[slot].?;
        if (ckpt.num_lin_layers > 0) {
            try ckpt.encodeCaptureBlitsInto(blit, &self.gdn_pool);
        }
        return true;
    }

    pub fn finishSavePrefixCheckpointAt(self: *Qwen38MetalSession, slot: usize) void {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return;
        if (self.prefix_checkpoints[slot]) |*ckpt| {
            ckpt.saved_pos = self.pos;
            ckpt.valid = true;
        }
    }

    /// Captures a persistent prompt-boundary GPU blit checkpoint of all GDN recurrent states
    /// into `slot` separate from `gdn_snapshot`. Returns `false` if `pos == 0` or `mrope_pos_offset != 0`.
    pub fn savePrefixCheckpointAt(self: *Qwen38MetalSession, slot: usize) MetalRuntimeError!bool {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return false;
        if (self.pos == 0 or self.mrope_pos_offset != 0) {
            if (self.prefix_checkpoints[slot]) |*ckpt| ckpt.valid = false;
            return false;
        }
        if (self.prefix_checkpoints[slot] == null) {
            self.prefix_checkpoints[slot] = try GdnPrefixCheckpoint.init(self.allocator, self.device, &self.weights.config);
        }
        const ckpt = &self.prefix_checkpoints[slot].?;
        if (ckpt.num_lin_layers > 0) {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            try ckpt.encodeCaptureBlits(&cmd, &self.gdn_pool);
            _ = try cmd.commitAndWait(null, "qwen38_save_prefix_ckpt");
        }
        self.finishSavePrefixCheckpointAt(slot);
        return true;
    }

    pub fn restorePrefixCheckpoint(self: *Qwen38MetalSession) MetalRuntimeError!void {
        return self.restorePrefixCheckpointAt(0);
    }

    pub fn encodeRestorePrefixCheckpointAt(
        self: *Qwen38MetalSession,
        slot: usize,
        blit: *metal.BlitEncoder,
    ) MetalRuntimeError!void {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return error.InvalidConfig;
        const ckpt = &(self.prefix_checkpoints[slot] orelse return error.InvalidConfig);
        if (!ckpt.valid or ckpt.saved_pos > self.pos or self.mrope_pos_offset != 0) {
            return error.InvalidConfig;
        }
        if (ckpt.num_lin_layers > 0) {
            try ckpt.encodeRestoreBlitsInto(blit, &self.gdn_pool);
        }
    }

    pub fn finishRestorePrefixCheckpointAt(self: *Qwen38MetalSession, slot: usize) void {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return;
        const ckpt = &(self.prefix_checkpoints[slot] orelse return);
        const target_pos = ckpt.saved_pos;
        self.pos = target_pos;
        self.mrope_pos_offset = 0;
        self.last_chunk_len = 0;
        self.last_all_logits = false;
        self.tap_last_rows = 0;
        self.pending_snapshot_capture = false;
        self.pending_gdn_zero = false;
        if (self.gdn_snapshot) |*s| {
            s.valid = false;
            s.last_verify_m = 0;
        }
        for (&self.prefix_checkpoints, 0..) |*other_opt, idx| {
            if (idx == slot) continue;
            if (other_opt.*) |*other| {
                if (other.valid and other.saved_pos > target_pos) {
                    other.valid = false;
                    other.saved_pos = 0;
                }
            }
        }
    }

    /// Restores GDN recurrent states and Full-Attn KV position to the saved prompt-boundary
    /// checkpoint in `slot` (`saved_pos`), invalidating any deeper checkpoint slots (`> saved_pos`)
    /// while preserving `slot` and shallower checkpoints.
    pub fn restorePrefixCheckpointAt(self: *Qwen38MetalSession, slot: usize) MetalRuntimeError!void {
        if (slot >= MAX_PREFIX_CHECKPOINTS) return error.InvalidConfig;
        const ckpt = &(self.prefix_checkpoints[slot] orelse return error.InvalidConfig);
        if (!ckpt.valid or ckpt.saved_pos > self.pos or self.mrope_pos_offset != 0) {
            return error.InvalidConfig;
        }
        if (ckpt.num_lin_layers > 0) {
            var cmd = try self.device.beginCommandBuffer();
            defer cmd.deinit();
            try ckpt.encodeRestoreBlits(&cmd, &self.gdn_pool);
            _ = try cmd.commitAndWait(null, "qwen38_restore_prefix_ckpt");
        }
        self.finishRestorePrefixCheckpointAt(slot);
    }

    /// Returns a GPU `BufferSlice` to the raw final-layer hidden state `[D]` for row `row`
    /// from the most recent forward call (`prefill`, `decodeStep`, or `verifyDraftTokens`).
    pub fn lastRawHiddenSlice(self: *const Qwen38MetalSession, row: usize) BufferSlice {
        const d = self.weights.config.hidden_size;
        const r = @min(row, if (self.last_chunk_len > 0) self.last_chunk_len - 1 else 0);
        return BufferSlice.at(&self.hidden_a, @as(u64, @intCast(r * d * @sizeOf(f32))));
    }

    /// Returns a GPU `BufferSlice` to the post-`final_norm` hidden state `[D]` for row `row`
    /// from the most recent forward call (`0` after `prefill`/`decodeStep`, `row` after `verifyDraftTokens`).
    pub fn lastNormedHiddenSlice(self: *const Qwen38MetalSession, row: usize) BufferSlice {
        const d = self.weights.config.hidden_size;
        const r: usize = if (self.last_all_logits)
            @min(row, if (self.last_chunk_len > 0) self.last_chunk_len - 1 else 0)
        else
            0;
        return BufferSlice.at(&self.normed, @as(u64, @intCast(r * d * @sizeOf(f32))));
    }

    /// Configures optional post-layer hidden-state tapping (e.g. 5 layers for DFlash-2).
    /// Lazily allocates private `tap_hidden_buf: [max_prefill_chunk, num_taps * D] f32`
    /// with zero overhead when `layer_indices.len == 0`.
    pub fn setHiddenTapLayers(self: *Qwen38MetalSession, layer_indices: []const u16) MetalRuntimeError!void {
        if (layer_indices.len > MAX_TAP_LAYERS) return error.InvalidConfig;
        const num_layers = self.weights.config.num_hidden_layers;
        for (layer_indices) |li| {
            if (li >= num_layers) return error.InvalidConfig;
        }
        const needed_taps = layer_indices.len;
        if (needed_taps > 0 and (self.tap_hidden_buf == null or self.tap_buf_num_taps < needed_taps)) {
            const bytes = self.options.max_prefill_chunk * needed_taps * self.weights.config.hidden_size * @sizeOf(f32);
            const new_buf = try self.device.allocPrivate(bytes);
            if (self.tap_hidden_buf) |*old| old.deinit();
            self.tap_hidden_buf = new_buf;
            self.tap_buf_num_taps = needed_taps;
        }
        if (needed_taps > 0) {
            @memcpy(self.tap_layers[0..needed_taps], layer_indices);
        }
        self.num_tap_layers = needed_taps;
        self.tap_last_rows = 0;
    }

    /// Returns a GPU `BufferSlice` to the concatenated `[num_taps * D]` FP32 tapped hidden states
    /// for `token_idx` in the most recent forward/verify batch, or `null` if tapping is disabled.
    pub fn tappedHiddenSlice(self: *const Qwen38MetalSession, token_idx: usize) ?BufferSlice {
        if (self.num_tap_layers == 0 or token_idx >= self.tap_last_rows) return null;
        const buf = &(self.tap_hidden_buf orelse return null);
        const row_stride = self.num_tap_layers * self.weights.config.hidden_size * @sizeOf(f32);
        return BufferSlice.at(buf, @as(u64, @intCast(token_idx * row_stride)));
    }

    /// Returns a GPU `BufferSlice` covering `[count, num_taps * D]` FP32 tapped hidden states
    /// from the most recent forward/verify batch, or `null` if tapping is disabled or `count` is out of range.
    pub fn tappedHiddenRange(self: *const Qwen38MetalSession, count: usize) ?BufferSlice {
        if (self.num_tap_layers == 0 or count == 0 or count > self.tap_last_rows) return null;
        const buf = &(self.tap_hidden_buf orelse return null);
        return BufferSlice.whole(buf);
    }

    pub fn memoryReport(self: *const Qwen38MetalSession) SessionMemoryReport {
        var gdn_bytes: usize = 0;
        var kv_bytes: usize = 0;
        for (self.layer_states) |*s| {
            switch (s.*) {
                .linear_attention => |*g| gdn_bytes += g.byteLen(),
                .full_attention => |*k| kv_bytes += k.byteLen(),
            }
        }
        const scratch_bytes: usize = @intCast(self.tok_buf.logical_bytes +
            self.hidden_a.logical_bytes + self.hidden_b.logical_bytes +
            self.normed.logical_bytes + self.normed_f16.logical_bytes + self.sub_out.logical_bytes +
            self.qkv_buf.logical_bytes + self.qkv_conv_buf.logical_bytes +
            self.z_buf.logical_bytes + self.a_buf.logical_bytes + self.b_buf.logical_bytes +
            self.gdn_out.logical_bytes + self.gdn_out_f16.logical_bytes +
            self.q_gate_buf.logical_bytes + self.q_buf.logical_bytes + self.gate_buf.logical_bytes +
            self.k_buf.logical_bytes + self.v_buf.logical_bytes +
            self.attn_out.logical_bytes + self.attn_out_f16.logical_bytes +
            self.ffn_gate.logical_bytes + self.ffn_up.logical_bytes + self.ffn_f16.logical_bytes +
            self.logits_buf.logical_bytes + self.argmax_vals.logical_bytes + self.argmax_idxs.logical_bytes +
            self.argmax_out.logical_bytes + self.splitk_max.logical_bytes + self.splitk_sum.logical_bytes + self.splitk_out.logical_bytes);
        return .{
            .gdn_state_bytes = gdn_bytes,
            .full_kv_bytes = kv_bytes,
            .scratch_bytes = scratch_bytes,
            .total_session_bytes = gdn_bytes + kv_bytes + scratch_bytes,
        };
    }

    /// Prefills `tokens` in chunks of `max_prefill_chunk` without running `lm_head`.
    pub fn prefillNoLogits(self: *Qwen38MetalSession, tokens: []const u32) MetalRuntimeError!void {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (self.pos + tokens.len > self.options.max_seq) return error.ContextLengthExceeded;

        var offset: usize = 0;
        while (offset < tokens.len) {
            const chunk_len: usize = @min(self.options.max_prefill_chunk, tokens.len - offset);
            try self.runForwardChunk(tokens[offset .. offset + chunk_len], false, false);
            offset += chunk_len;
        }
    }

    /// Prefills `tokens` in chunks of `max_prefill_chunk` and returns final token logits `[vocab_size]`.
    pub fn prefill(self: *Qwen38MetalSession, tokens: []const u32) MetalRuntimeError![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (self.pos + tokens.len > self.options.max_seq) return error.ContextLengthExceeded;

        var offset: usize = 0;
        while (offset < tokens.len) {
            const chunk_len: usize = @min(self.options.max_prefill_chunk, tokens.len - offset);
            const is_last = (offset + chunk_len == tokens.len);
            try self.runForwardChunk(tokens[offset .. offset + chunk_len], is_last, false);
            offset += chunk_len;
        }
        return self.logits_buf.asSliceConst(f32);
    }

    /// Prefills `tokens` and returns greedy argmax token ID directly from GPU.
    pub fn prefillGreedy(self: *Qwen38MetalSession, tokens: []const u32) MetalRuntimeError!u32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (self.pos + tokens.len > self.options.max_seq) return error.ContextLengthExceeded;

        var offset: usize = 0;
        while (offset < tokens.len) {
            const chunk_len: usize = @min(self.options.max_prefill_chunk, tokens.len - offset);
            const is_last = (offset + chunk_len == tokens.len);
            try self.runForwardChunk(tokens[offset .. offset + chunk_len], is_last, is_last);
            offset += chunk_len;
        }
        return (try self.argmax_out.asSliceConst(u32))[0];
    }

    fn ensureMultimodalBuffers(self: *Qwen38MetalSession) MetalError!void {
        const max_chunk = self.options.max_prefill_chunk;
        const d = self.weights.config.hidden_size;
        if (self.mrope_pos_buf == null) {
            self.mrope_pos_buf = try self.device.allocShared(max_chunk * 3 * @sizeOf(u32));
        }
        if (self.mm_embed_staging == null) {
            self.mm_embed_staging = try self.device.allocShared(max_chunk * d * @sizeOf(f32));
        }
    }

    /// Prefills a sub-range `[start_token .. start_token + count)` of an expanded multimodal prompt
    /// in `max_prefill_chunk` chunks (for streaming DFlash-2 tap ingestion). When `start_token + count`
    /// reaches `expanded.tokens.len`, updates `self.mrope_pos_offset` for subsequent 1D decode steps.
    pub fn prefillMultimodalRange(
        self: *Qwen38MetalSession,
        expanded: *const cpu_mod.ExpandedMultimodalPrompt,
        images: []const cpu_mod.MultimodalImageSpan,
        start_token: usize,
        count: usize,
        base_rope_pos: usize,
        compute_logits: bool,
        run_argmax: bool,
    ) MetalRuntimeError!void {
        const cfg = &self.weights.config;
        try cpu_mod.validateMultimodalPrompt(expanded, images, cfg.hidden_size, cfg.vocab_size);
        if (count == 0) return error.EmptyPrompt;
        if (start_token + count > expanded.tokens.len) return error.InvalidConfig;
        if (self.pos + count > self.options.max_seq) return error.ContextLengthExceeded;
        try self.ensureMultimodalBuffers();

        var offset: usize = 0;
        while (offset < count) {
            const chunk_len: usize = @min(self.options.max_prefill_chunk, count - offset);
            const is_last = (offset + chunk_len == count);
            const chunk_start = start_token + offset;
            try self.runForwardChunkInternal(
                expanded.tokens[chunk_start .. chunk_start + chunk_len],
                compute_logits and is_last,
                if (run_argmax and is_last) .argmax else .none,
                false,
                null,
                .{
                    .expanded = expanded,
                    .images = images,
                    .chunk_start = chunk_start,
                    .base_rope_pos = base_rope_pos,
                },
            );
            offset += chunk_len;
        }
        if (start_token + count == expanded.tokens.len) {
            self.mrope_pos_offset += expanded.mropePositionDelta();
        }
    }

    /// Prefills an expanded multimodal prompt with visual embeddings & interleaved 3D M-RoPE
    /// without computing `lm_head` logits.
    pub fn prefillMultimodalNoLogits(
        self: *Qwen38MetalSession,
        expanded: *const cpu_mod.ExpandedMultimodalPrompt,
        images: []const cpu_mod.MultimodalImageSpan,
    ) MetalRuntimeError!void {
        const base_rope_pos = cpu_mod.effectiveRopePos(self.pos, self.mrope_pos_offset);
        try self.prefillMultimodalRange(expanded, images, 0, expanded.tokens.len, base_rope_pos, false, false);
    }

    /// Prefills an expanded multimodal prompt with visual embeddings & interleaved 3D M-RoPE
    /// and returns borrowed FP32 logits `[vocab_size]` for the final prompt token.
    pub fn prefillMultimodal(
        self: *Qwen38MetalSession,
        expanded: *const cpu_mod.ExpandedMultimodalPrompt,
        images: []const cpu_mod.MultimodalImageSpan,
    ) MetalRuntimeError![]const f32 {
        const base_rope_pos = cpu_mod.effectiveRopePos(self.pos, self.mrope_pos_offset);
        try self.prefillMultimodalRange(expanded, images, 0, expanded.tokens.len, base_rope_pos, true, false);
        return self.logits_buf.asSliceConst(f32);
    }

    /// Prefills an expanded multimodal prompt and returns greedy argmax token ID from GPU.
    pub fn prefillMultimodalGreedy(
        self: *Qwen38MetalSession,
        expanded: *const cpu_mod.ExpandedMultimodalPrompt,
        images: []const cpu_mod.MultimodalImageSpan,
    ) MetalRuntimeError!u32 {
        const base_rope_pos = cpu_mod.effectiveRopePos(self.pos, self.mrope_pos_offset);
        try self.prefillMultimodalRange(expanded, images, 0, expanded.tokens.len, base_rope_pos, true, true);
        return (try self.argmax_out.asSliceConst(u32))[0];
    }

    /// Decodes a single token and returns borrowed FP32 logits `[vocab_size]`.
    pub fn decodeStep(self: *Qwen38MetalSession, token_id: u32) MetalRuntimeError![]const f32 {
        if (self.pos >= self.options.max_seq) return error.ContextLengthExceeded;
        const toks = [1]u32{token_id};
        try self.runForwardChunk(&toks, true, false);
        return self.logits_buf.asSliceConst(f32);
    }

    /// Decodes a single token and returns greedy argmax token ID via GPU argmax (zero CPU logit scan).
    pub fn decodeGreedy(self: *Qwen38MetalSession, token_id: u32) MetalRuntimeError!u32 {
        if (self.pos >= self.options.max_seq) return error.ContextLengthExceeded;
        const toks = [1]u32{token_id};
        try self.runForwardChunk(&toks, true, true);
        return (try self.argmax_out.asSliceConst(u32))[0];
    }

    fn runForwardChunk(
        self: *Qwen38MetalSession,
        tokens: []const u32,
        compute_logits: bool,
        run_argmax: bool,
    ) MetalRuntimeError!void {
        return self.runForwardChunkInternal(tokens, compute_logits, if (run_argmax) .argmax else .none, false, null, null);
    }

    fn runForwardChunkInternal(
        self: *Qwen38MetalSession,
        tokens: []const u32,
        compute_logits: bool,
        post_op: PostVerifyOp,
        all_logits: bool,
        save_gdn_inputs: ?*const GdnVerifySnapshot,
        mm_input: ?MultimodalChunkInput,
    ) MetalRuntimeError!void {
        const cfg = &self.weights.config;
        const seq_len = tokens.len;
        const d = cfg.hidden_size;
        var total_ov_rows: usize = 0;
        if (mm_input) |mm| {
            total_ov_rows = try prepareMultimodalChunkHost(
                try self.tok_buf.asSliceMut(u32),
                try self.mrope_pos_buf.?.asSliceMut(u32),
                try self.mm_embed_staging.?.asSliceMut(f32),
                mm,
                seq_len,
                d,
                cfg.vocab_size,
            );
        } else {
            for (tokens) |t| {
                if (t >= cfg.vocab_size) return error.InvalidTokenId;
            }
            @memcpy((try self.tok_buf.asSliceMut(u32))[0..seq_len], tokens);
        }

        const ff = cfg.intermediate_size;
        const conv_dim = cfg.convDim();
        const val_dim = cfg.valueDim();
        const hv = cfg.linear_num_value_heads;
        const hk = cfg.linear_num_key_heads;
        const d_k = cfg.linear_key_head_dim;
        const d_v = cfg.linear_value_head_dim;
        const ck = cfg.linear_conv_kernel_dim;
        const n_heads = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const rdim = cfg.rotaryDim();
        const q_dim = cfg.qDim();
        const q_proj_out = cfg.qProjOutDim();
        const kv_dim = cfg.kvDim();
        const has_unified_hint8 = (self.weights.w8a8_prefill != null and self.int8_kernels != null);
        const has_pc_hint8 = if (self.weights.w8a8_prefill) |*w8p| w8p.isPerChannel() else false;
        const has_w8a8_nax = has_unified_hint8 and self.w8a8_x_i8 != null and self.w8a8_x_scales != null and
            canUseW8A8(self.int8_kernels.?, has_pc_hint8);
        const use_dual_fp16 = has_unified_hint8 and has_pc_hint8 and
            seq_len >= 3 and seq_len <= Int8KernelLib.dual_fp16_max_m and
            canUseDualFp16(self.int8_kernels.?) and
            (d % 256) == 0 and (val_dim % 256) == 0 and (q_dim % 256) == 0 and (ff % 256) == 0;
        const hint8_small_m_limit: usize = if (has_w8a8_nax) Int8KernelLib.hint8_small_m_route_max else Int8KernelLib.hint8_small_m_max;
        const use_hint8_decode = !use_dual_fp16 and has_unified_hint8 and self.hint8_x_rot != null and
            seq_len <= hint8_small_m_limit and canUsePrerotatedHint8(self.int8_kernels.?, has_pc_hint8, seq_len);
        const use_w8a8 = (!use_dual_fp16 and !use_hint8_decode and seq_len >= 2 and has_w8a8_nax);
        const auto_nax_verify = all_logits and ((self.options.use_nax_verify and seq_len >= Int8KernelLib.nax_f16_min_m) or (seq_len >= 5 and d >= 512));
        const use_nax_f16 = !use_dual_fp16 and !use_w8a8 and !use_hint8_decode and self.weights.canUseNaxF16(self.int8_kernels) and
            ((!all_logits and seq_len >= Int8KernelLib.nax_f16_min_m) or auto_nax_verify);
        const use_wy = (seq_len >= 5 and self.options.use_wy_prefill);
        const w8_seed = metal.int8_kernels.default_hadamard_seed;

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        const capture_pending = self.pending_snapshot_capture;
        if (capture_pending and self.pending_gdn_zero) {
            var zenc = try cmd.beginComputeEncoderConcurrent();
            errdefer zenc.end();
            try self.gdn_pool.encodeZero(&zenc, self.qwen38_kernels);
            zenc.end();
            self.pending_gdn_zero = false;
        }
        if (capture_pending) {
            if (self.gdn_snapshot) |*sn| {
                try sn.encodeCaptureBlits(&cmd, &self.gdn_pool);
            }
        }
        var enc = try cmd.beginComputeEncoderConcurrent();
        errdefer enc.end();

        if (self.pending_gdn_zero) {
            try self.gdn_pool.encodeZero(&enc, self.qwen38_kernels);
            enc.memoryBarrier();
            self.pending_gdn_zero = false;
        }

        // 1. Embedding lookup into hidden_a (+ visual embedding injection for multimodal chunks)
        if (mm_input) |mm| {
            try encodeMultimodalChunkEmbeddings(
                self.photon_kernels,
                self.qwen38_kernels,
                &enc,
                &self.tok_buf,
                self.weights,
                &self.mm_embed_staging.?,
                &self.hidden_a,
                mm,
                seq_len,
                total_ov_rows,
            );
        } else {
            try encodeEmbedLookupAny(
                self.photon_kernels,
                self.qwen38_kernels,
                &enc,
                BufferSlice.whole(&self.tok_buf),
                self.weights,
                BufferSlice.whole(&self.hidden_a),
                seq_len,
            );
            enc.memoryBarrier();
        }

        const cur_in = BufferSlice.whole(&self.hidden_a);
        const cur_out = BufferSlice.whole(&self.hidden_b);

        for (0..cfg.num_hidden_layers) |li| {
            switch (self.weights.layers[li]) {
                .linear_attention => |*w| {
                    const st = &self.layer_states[li].linear_attention;
                    const qkv_dst = if (save_gdn_inputs) |sn| BufferSlice.whole(&sn.saved_qkv[sn.layer_to_lin_idx[li].?]) else BufferSlice.whole(&self.qkv_buf);
                    const a_dst = if (save_gdn_inputs) |sn| BufferSlice.whole(&sn.saved_a[sn.layer_to_lin_idx[li].?]) else BufferSlice.whole(&self.a_buf);
                    const b_dst = if (save_gdn_inputs) |sn| BufferSlice.whole(&sn.saved_b[sn.layer_to_lin_idx[li].?]) else BufferSlice.whole(&self.b_buf);

                    const nf16: ?BufferSlice = if (use_nax_f16) BufferSlice.whole(&self.normed_f16) else null;
                    if (use_dual_fp16) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_dual = BufferSlice.whole(&self.ffn_f16);
                        try ik.encodeRmsNormRotateHint8DualFp16(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_dual, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8DualFp16PcStacked4(&enc, x_dual, BufferSlice.whole(&bank.in_proj_bank.weights), BufferSlice.whole(&bank.in_proj_bank.scales), qkv_dst, BufferSlice.whole(&self.z_buf), a_dst, b_dst, seq_len, d, bank.in_proj_bank.num_slices, bank.in_proj_bank.slice_rows, bank.in_proj_bank.scale_elem_offsets, false);
                    } else if (use_hint8_decode) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_rot = BufferSlice.whole(&self.hint8_x_rot.?);
                        try ik.encodeRmsNormRotateHint8B256(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_rot, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        try encodeGdnInStacked(ik, &enc, x_rot, &bank.in_proj_bank, qkv_dst, BufferSlice.whole(&self.z_buf), a_dst, b_dst, seq_len);
                    } else if (use_w8a8) {
                        const ik = self.int8_kernels.?;
                        const w8 = &self.weights.w8a8_prefill.?.layers[li].linear_attention;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_i8 = BufferSlice.whole(&self.w8a8_x_i8.?);
                        const x_sc = BufferSlice.whole(&self.w8a8_x_scales.?);
                        if (bank.in_proj_bank.is_per_channel) {
                            try ik.encodeRmsNormFwhtQuantizeI8Pc(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        } else {
                            try ik.encodeRmsNormFwhtQuantizeI8B256(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        }
                        enc.memoryBarrier();
                        if (canUseStackedW8A8(ik, &bank.in_proj_bank)) {
                            try encodeGdnInW8A8Stacked(ik, &enc, x_i8, x_sc, &bank.in_proj_bank, qkv_dst, BufferSlice.whole(&self.z_buf), a_dst, b_dst, seq_len);
                        } else if (bank.in_proj_bank.is_per_channel) {
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.in_proj_qkv.weightsSlice(), w8.in_proj_qkv.scalesSlice(), null, qkv_dst, seq_len, conv_dim, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.in_proj_z.weightsSlice(), w8.in_proj_z.scalesSlice(), null, BufferSlice.whole(&self.z_buf), seq_len, val_dim, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.in_proj_a.weightsSlice(), w8.in_proj_a.scalesSlice(), null, a_dst, seq_len, hv, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.in_proj_b.weightsSlice(), w8.in_proj_b.scalesSlice(), null, b_dst, seq_len, hv, d);
                        } else {
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.in_proj_qkv.weightsSlice(), w8.in_proj_qkv.scalesSlice(), null, qkv_dst, seq_len, conv_dim, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.in_proj_z.weightsSlice(), w8.in_proj_z.scalesSlice(), null, BufferSlice.whole(&self.z_buf), seq_len, val_dim, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.in_proj_a.weightsSlice(), w8.in_proj_a.scalesSlice(), null, a_dst, seq_len, hv, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.in_proj_b.weightsSlice(), w8.in_proj_b.scalesSlice(), null, b_dst, seq_len, hv, d);
                        }
                    } else {
                        if (use_nax_f16) {
                            try self.photon_kernels.encodeRmsNormToF16(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed_f16), seq_len, d, cfg.rms_norm_eps);
                        } else {
                            try self.photon_kernels.encodeRmsNorm(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                        }
                        enc.memoryBarrier();
                        try encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.in_proj_qkv, qkv_dst, seq_len, conv_dim, d);
                        try encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.in_proj_z, BufferSlice.whole(&self.z_buf), seq_len, val_dim, d);
                        try encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.in_proj_a, a_dst, seq_len, hv, d);
                        try encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.in_proj_b, b_dst, seq_len, hv, d);
                    }
                    enc.memoryBarrier();

                    // Causal depthwise Conv1d + SiLU
                    try self.qwen38_kernels.encodeGdnConv1dSilu(
                        &enc,
                        qkv_dst,
                        BufferSlice.whole(&w.conv1d),
                        self.gdn_pool.convSlice(st.lin_idx),
                        BufferSlice.whole(&self.qkv_conv_buf),
                        seq_len,
                        conv_dim,
                        ck,
                    );
                    enc.memoryBarrier();

                    // Gated DeltaNet recurrent/WY step + fused Gated RMSNorm (direct FP16 output for NAX16 prefill!)
                    var gdn_f16: ?BufferSlice = null;
                    if (use_nax_f16 and use_wy and seq_len > 1 and d_k <= 128 and d_v <= 128) {
                        try self.qwen38_kernels.encodeGdnPrefillWyToF16(
                            &enc,
                            BufferSlice.whole(&self.qkv_conv_buf),
                            BufferSlice.whole(&self.z_buf),
                            a_dst,
                            b_dst,
                            BufferSlice.whole(&w.a_log),
                            BufferSlice.whole(&w.dt_bias),
                            BufferSlice.whole(&w.norm_weight),
                            self.gdn_pool.ssmSlice(st.lin_idx),
                            BufferSlice.whole(&self.gdn_out_f16),
                            seq_len,
                            hk,
                            hv,
                            d_k,
                            d_v,
                            cfg.rms_norm_eps,
                        );
                        enc.memoryBarrier();
                        gdn_f16 = BufferSlice.whole(&self.gdn_out_f16);
                    } else {
                        try self.qwen38_kernels.encodeGdnStepOrPrefill(
                            &enc,
                            BufferSlice.whole(&self.qkv_conv_buf),
                            BufferSlice.whole(&self.z_buf),
                            a_dst,
                            b_dst,
                            BufferSlice.whole(&w.a_log),
                            BufferSlice.whole(&w.dt_bias),
                            BufferSlice.whole(&w.norm_weight),
                            self.gdn_pool.ssmSlice(st.lin_idx),
                            BufferSlice.whole(&self.gdn_out),
                            seq_len,
                            hk,
                            hv,
                            d_k,
                            d_v,
                            cfg.rms_norm_eps,
                            use_wy,
                        );
                        enc.memoryBarrier();
                        if (use_nax_f16) {
                            try self.int8_kernels.?.encodeCastF32ToF16(&enc, BufferSlice.whole(&self.gdn_out), BufferSlice.whole(&self.gdn_out_f16), seq_len * val_dim);
                            enc.memoryBarrier();
                            gdn_f16 = BufferSlice.whole(&self.gdn_out_f16);
                        }
                    }

                    // Output projection + fused residual add & post-attention RMSNorm
                    if (use_dual_fp16) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_dual = BufferSlice.whole(&self.ffn_f16);
                        try ik.encodeRotateHint8DualFp16(&enc, BufferSlice.whole(&self.gdn_out), x_dual, seq_len, val_dim, w8_seed);
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8DualFp16PcAddResidual(&enc, x_dual, bank.out_proj.weightsSlice(), bank.out_proj.scalesSlice(), null, cur_in, cur_out, seq_len, d, val_dim);
                        enc.memoryBarrier();
                        try ik.encodeRmsNormRotateHint8DualFp16(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), x_dual, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8DualFp16PcStacked4(&enc, x_dual, BufferSlice.whole(&bank.mlp_gate_up_bank.weights), BufferSlice.whole(&bank.mlp_gate_up_bank.scales), BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), null, null, seq_len, d, 2, bank.mlp_gate_up_bank.slice_rows, bank.mlp_gate_up_bank.scale_elem_offsets, false);
                        enc.memoryBarrier();
                        try ik.encodeSiluMulRotateHint8DualFp16(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), x_dual, seq_len, ff, w8_seed);
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8DualFp16PcAddResidual(&enc, x_dual, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), null, cur_out, cur_in, seq_len, d, ff);
                        enc.memoryBarrier();
                    } else if (use_hint8_decode) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_rot = BufferSlice.whole(&self.hint8_x_rot.?);
                        try ik.encodeRotateHint8B256(&enc, BufferSlice.whole(&self.gdn_out), x_rot, seq_len, val_dim, w8_seed);
                        enc.memoryBarrier();
                        if (bank.out_proj.is_per_channel) {
                            try ik.encodeGemvHint8PcPreRotatedAddResidual(&enc, x_rot, bank.out_proj.weightsSlice(), bank.out_proj.scalesSlice(), null, cur_in, cur_out, seq_len, d, val_dim);
                        } else {
                            try ik.encodeGemvHint8PreRotatedAddResidual(&enc, x_rot, bank.out_proj.weightsSlice(), bank.out_proj.scalesSlice(), null, cur_in, cur_out, seq_len, d, val_dim);
                        }
                        enc.memoryBarrier();
                        try ik.encodeRmsNormRotateHint8B256(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), x_rot, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        try encodeGateUpSwiGluStacked(ik, &enc, x_rot, &bank.mlp_gate_up_bank, BufferSlice.whole(&self.ffn_gate), seq_len);
                        enc.memoryBarrier();
                        try ik.encodeRotateHint8B256(&enc, BufferSlice.whole(&self.ffn_gate), x_rot, seq_len, ff, w8_seed);
                        enc.memoryBarrier();
                        if (bank.mlp_down.is_per_channel) {
                            try ik.encodeGemvHint8PcPreRotatedAddResidual(&enc, x_rot, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), null, cur_out, cur_in, seq_len, d, ff);
                        } else {
                            try ik.encodeGemvHint8PreRotatedAddResidual(&enc, x_rot, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), null, cur_out, cur_in, seq_len, d, ff);
                        }
                        enc.memoryBarrier();
                    } else if (use_w8a8) {
                        const ik = self.int8_kernels.?;
                        const w8 = &self.weights.w8a8_prefill.?.layers[li].linear_attention;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].linear_attention;
                        const x_i8 = BufferSlice.whole(&self.w8a8_x_i8.?);
                        const x_sc = BufferSlice.whole(&self.w8a8_x_scales.?);
                        try ik.dispatchMatmulI8W8A8Hadamard(&enc, BufferSlice.whole(&self.gdn_out), x_i8, x_sc, &w8.out_proj, null, BufferSlice.whole(&self.sub_out), seq_len);
                        enc.memoryBarrier();
                        if (bank.mlp_gate_up_bank.is_per_channel) {
                            try ik.encodeResidualAddRmsNormFwhtI8Pc(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        } else {
                            try ik.encodeResidualAddRmsNormFwhtI8B256(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        }
                        enc.memoryBarrier();
                        if (canUseStackedW8A8(ik, &bank.mlp_gate_up_bank)) {
                            try encodeGateUpW8A8Stacked(ik, &enc, x_i8, x_sc, &bank.mlp_gate_up_bank, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), seq_len);
                        } else if (bank.mlp_gate_up_bank.is_per_channel) {
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.mlp_gate.weightsSlice(), w8.mlp_gate.scalesSlice(), null, BufferSlice.whole(&self.ffn_gate), seq_len, ff, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.mlp_up.weightsSlice(), w8.mlp_up.scalesSlice(), null, BufferSlice.whole(&self.ffn_up), seq_len, ff, d);
                        } else {
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_gate.weightsSlice(), w8.mlp_gate.scalesSlice(), null, BufferSlice.whole(&self.ffn_gate), seq_len, ff, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_up.weightsSlice(), w8.mlp_up.scalesSlice(), null, BufferSlice.whole(&self.ffn_up), seq_len, ff, d);
                        }
                        enc.memoryBarrier();
                        if (w8.mlp_down.is_per_channel) {
                            if (seq_len <= 16 and ff >= 8192 and self.w8a8_part_amax != null) {
                                try ik.encodeSiluMulFwhtI8PcSplit(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.w8a8_part_amax.?), x_i8, x_sc, seq_len, ff, w8_seed);
                            } else {
                                try ik.encodeSiluMulFwhtI8Pc(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), x_i8, x_sc, seq_len, ff, w8_seed);
                            }
                            enc.memoryBarrier();
                            if (seq_len < 64 and ik.hasW8A8PcNarrowAddResidual()) {
                                try ik.encodeMatmulI8W8A8PcNarrowAddResidual(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, cur_out, cur_in, seq_len, d, ff);
                                enc.memoryBarrier();
                            } else {
                                try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, BufferSlice.whole(&self.sub_out), seq_len, d, ff);
                                enc.memoryBarrier();
                                try self.photon_kernels.encodeResidualAdd(&enc, cur_out, BufferSlice.whole(&self.sub_out), cur_in, seq_len * d);
                                enc.memoryBarrier();
                            }
                        } else {
                            try ik.encodeSiluMulFwhtI8B256(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), x_i8, x_sc, seq_len, ff, w8_seed);
                            enc.memoryBarrier();
                            if (seq_len < 64 and ik.hasW8A8NarrowAddResidual()) {
                                try ik.encodeMatmulI8W8A8HadamardB256NarrowAddResidual(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, cur_out, cur_in, seq_len, d, ff);
                                enc.memoryBarrier();
                            } else {
                                try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, BufferSlice.whole(&self.sub_out), seq_len, d, ff);
                                enc.memoryBarrier();
                                try self.photon_kernels.encodeResidualAdd(&enc, cur_out, BufferSlice.whole(&self.sub_out), cur_in, seq_len * d);
                                enc.memoryBarrier();
                            }
                        }
                    } else {
                        if (seq_len == 1 and w.out_proj == .i8) {
                            try encodeLinearAddResidualDispatch(
                                self.photon_kernels,
                                self.qwen38_kernels,
                                self.int8_kernels,
                                &enc,
                                BufferSlice.whole(&self.gdn_out),
                                gdn_f16,
                                &w.out_proj,
                                cur_in,
                                BufferSlice.whole(&self.sub_out),
                                cur_out,
                                seq_len,
                                d,
                                val_dim,
                            );
                            enc.memoryBarrier();
                            try self.photon_kernels.encodeRmsNorm(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                            enc.memoryBarrier();
                        } else {
                            try encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.gdn_out), gdn_f16, &w.out_proj, BufferSlice.whole(&self.sub_out), seq_len, d, val_dim);
                            enc.memoryBarrier();
                            if (use_nax_f16) {
                                try self.photon_kernels.encodeResidualAddRmsNormToF16(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, BufferSlice.whole(&self.normed_f16), seq_len, d, cfg.rms_norm_eps);
                            } else {
                                try self.photon_kernels.encodeResidualAddRmsNorm(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                            }
                            enc.memoryBarrier();
                        }

                        try encodeSwiGluMlp(
                            self.photon_kernels,
                            self.qwen38_kernels,
                            self.int8_kernels,
                            &enc,
                            BufferSlice.whole(&self.normed),
                            nf16,
                            &w.mlp_gate,
                            &w.mlp_up,
                            &w.mlp_down,
                            cur_out,
                            BufferSlice.whole(&self.ffn_gate),
                            BufferSlice.whole(&self.ffn_up),
                            if (use_nax_f16) BufferSlice.whole(&self.ffn_f16) else null,
                            BufferSlice.whole(&self.sub_out),
                            cur_in,
                            seq_len,
                            d,
                            ff,
                        );
                        enc.memoryBarrier();
                    }
                },
                .full_attention => |*w| {
                    const st = &self.layer_states[li].full_attention;
                    const nf16: ?BufferSlice = if (use_nax_f16) BufferSlice.whole(&self.normed_f16) else null;
                    if (use_dual_fp16) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_dual = BufferSlice.whole(&self.ffn_f16);
                        try ik.encodeRmsNormRotateHint8DualFp16(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_dual, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        const q_dst = if (cfg.attn_output_gate) BufferSlice.whole(&self.q_gate_buf) else BufferSlice.whole(&self.q_buf);
                        try ik.encodeMatmulI8DualFp16PcStacked4(&enc, x_dual, BufferSlice.whole(&bank.qkv_bank.weights), BufferSlice.whole(&bank.qkv_bank.scales), q_dst, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), null, seq_len, d, bank.qkv_bank.num_slices, bank.qkv_bank.slice_rows, bank.qkv_bank.scale_elem_offsets, false);
                    } else if (use_hint8_decode) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_rot = BufferSlice.whole(&self.hint8_x_rot.?);
                        try ik.encodeRmsNormRotateHint8B256(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_rot, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        const q_dst = if (cfg.attn_output_gate) BufferSlice.whole(&self.q_gate_buf) else BufferSlice.whole(&self.q_buf);
                        try encodeQkvStacked(ik, &enc, x_rot, &bank.qkv_bank, q_dst, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), seq_len);
                    } else if (use_w8a8) {
                        const ik = self.int8_kernels.?;
                        const w8 = &self.weights.w8a8_prefill.?.layers[li].full_attention;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_i8 = BufferSlice.whole(&self.w8a8_x_i8.?);
                        const x_sc = BufferSlice.whole(&self.w8a8_x_scales.?);
                        if (bank.qkv_bank.is_per_channel) {
                            try ik.encodeRmsNormFwhtQuantizeI8Pc(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        } else {
                            try ik.encodeRmsNormFwhtQuantizeI8B256(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        }
                        enc.memoryBarrier();
                        const q_dst = if (cfg.attn_output_gate) BufferSlice.whole(&self.q_gate_buf) else BufferSlice.whole(&self.q_buf);
                        if (canUseStackedW8A8(ik, &bank.qkv_bank)) {
                            try encodeQkvW8A8Stacked(ik, &enc, x_i8, x_sc, &bank.qkv_bank, q_dst, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&self.v_buf), seq_len);
                        } else if (bank.qkv_bank.is_per_channel) {
                            const q_out_dim = if (cfg.attn_output_gate) q_proj_out else q_dim;
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.q_proj.weightsSlice(), w8.q_proj.scalesSlice(), null, q_dst, seq_len, q_out_dim, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.k_proj.weightsSlice(), w8.k_proj.scalesSlice(), null, BufferSlice.whole(&self.k_buf), seq_len, kv_dim, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.v_proj.weightsSlice(), w8.v_proj.scalesSlice(), null, BufferSlice.whole(&self.v_buf), seq_len, kv_dim, d);
                        } else {
                            const q_out_dim = if (cfg.attn_output_gate) q_proj_out else q_dim;
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.q_proj.weightsSlice(), w8.q_proj.scalesSlice(), null, q_dst, seq_len, q_out_dim, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.k_proj.weightsSlice(), w8.k_proj.scalesSlice(), null, BufferSlice.whole(&self.k_buf), seq_len, kv_dim, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.v_proj.weightsSlice(), w8.v_proj.scalesSlice(), null, BufferSlice.whole(&self.v_buf), seq_len, kv_dim, d);
                        }
                    } else {
                        if (use_nax_f16) {
                            try self.photon_kernels.encodeRmsNormToF16(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed_f16), seq_len, d, cfg.rms_norm_eps);
                        } else {
                            try self.photon_kernels.encodeRmsNorm(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                        }
                        enc.memoryBarrier();
                        if (cfg.attn_output_gate) {
                            try encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.q_proj, BufferSlice.whole(&self.q_gate_buf), seq_len, q_proj_out, d);
                        } else {
                            try encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.q_proj, BufferSlice.whole(&self.q_buf), seq_len, q_dim, d);
                        }
                        try encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.k_proj, BufferSlice.whole(&self.k_buf), seq_len, kv_dim, d);
                        try encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.v_proj, BufferSlice.whole(&self.v_buf), seq_len, kv_dim, d);
                    }
                    enc.memoryBarrier();

                    if (cfg.attn_output_gate) {
                        try self.qwen38_kernels.encodeSplitQGate(&enc, BufferSlice.whole(&self.q_gate_buf), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.gate_buf), seq_len, n_heads, hd);
                        enc.memoryBarrier();
                    }

                    // Per-head QK-RMSNorm (folded 1+w)
                    try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.q_buf), BufferSlice.whole(&w.q_norm), BufferSlice.whole(&self.q_buf), seq_len * n_heads, hd, cfg.rms_norm_eps);
                    try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&w.k_norm), BufferSlice.whole(&self.k_buf), seq_len * n_kv, hd, cfg.rms_norm_eps);
                    enc.memoryBarrier();

                    // Partial RoPE (interleaved 3D M-RoPE for multimodal prefill, or 1D with mrope_pos_offset) on [0..rotary_dim)
                    if (mm_input) |mm| {
                        try self.qwen38_kernels.encodeRopePartialMrope(
                            &enc,
                            BufferSlice.whole(&self.q_buf),
                            BufferSlice.whole(&self.mrope_pos_buf.?),
                            seq_len,
                            n_heads,
                            hd,
                            rdim,
                            mm.base_rope_pos,
                            cfg.rope_theta,
                            cfg.rope_yarn_factor,
                            cfg.rope_yarn_orig_max_pos,
                            cfg.rope_yarn_beta_fast,
                            cfg.rope_yarn_beta_slow,
                            cfg.mrope_section,
                            cfg.mrope_interleaved,
                        );
                        try self.qwen38_kernels.encodeRopePartialMrope(
                            &enc,
                            BufferSlice.whole(&self.k_buf),
                            BufferSlice.whole(&self.mrope_pos_buf.?),
                            seq_len,
                            n_kv,
                            hd,
                            rdim,
                            mm.base_rope_pos,
                            cfg.rope_theta,
                            cfg.rope_yarn_factor,
                            cfg.rope_yarn_orig_max_pos,
                            cfg.rope_yarn_beta_fast,
                            cfg.rope_yarn_beta_slow,
                            cfg.mrope_section,
                            cfg.mrope_interleaved,
                        );
                    } else {
                        const rope_pos_off = cpu_mod.effectiveRopePos(self.pos, self.mrope_pos_offset);
                        try self.qwen38_kernels.encodePartialRopeYarnInPlace(
                            &enc,
                            BufferSlice.whole(&self.q_buf),
                            seq_len,
                            n_heads,
                            hd,
                            rdim,
                            rope_pos_off,
                            cfg.rope_theta,
                            cfg.rope_yarn_factor,
                            cfg.rope_yarn_orig_max_pos,
                            cfg.rope_yarn_beta_fast,
                            cfg.rope_yarn_beta_slow,
                        );
                        try self.qwen38_kernels.encodePartialRopeYarnInPlace(
                            &enc,
                            BufferSlice.whole(&self.k_buf),
                            seq_len,
                            n_kv,
                            hd,
                            rdim,
                            rope_pos_off,
                            cfg.rope_theta,
                            cfg.rope_yarn_factor,
                            cfg.rope_yarn_orig_max_pos,
                            cfg.rope_yarn_beta_fast,
                            cfg.rope_yarn_beta_slow,
                        );
                    }
                    enc.memoryBarrier();

                    // Append KV + Causal GQA SDPA (automatic Split-K for long decode!)
                    const kv_len = self.pos + seq_len;
                    const splitk = metal.SplitKScratchBuffers{
                        .partial_max = BufferSlice.whole(&self.splitk_max),
                        .partial_sum = BufferSlice.whole(&self.splitk_sum),
                        .partial_out = BufferSlice.whole(&self.splitk_out),
                        .max_splits = metal.SPLITK_MAX_SPLITS,
                    };
                    const num_splits: usize = if (seq_len == 1)
                        PhotonKernelLib.splitKNumSplits(kv_len, n_heads, splitk.max_splits)
                    else
                        1;

                    if (st.precision == .i8) {
                        try self.photon_kernels.encodeKvCacheAppendI8(
                            &enc,
                            BufferSlice.whole(&self.k_buf),
                            BufferSlice.whole(&self.v_buf),
                            BufferSlice.whole(&st.k_cache),
                            BufferSlice.whole(&st.v_cache),
                            BufferSlice.whole(&st.k_scales.?),
                            BufferSlice.whole(&st.v_scales.?),
                            seq_len,
                            n_kv,
                            hd,
                            self.pos,
                            st.max_seq,
                        );
                        enc.memoryBarrier();
                        if (num_splits > 1) {
                            try self.photon_kernels.encodeCausalSdpaSplitKKvI8(
                                &enc,
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&st.k_cache),
                                BufferSlice.whole(&st.v_cache),
                                BufferSlice.whole(&st.k_scales.?),
                                BufferSlice.whole(&st.v_scales.?),
                                splitk,
                                BufferSlice.whole(&self.attn_out),
                                kv_len,
                                n_heads,
                                n_kv,
                                hd,
                                self.pos,
                                num_splits,
                            );
                        } else if (seq_len >= 8 and hd > 64 and hd <= 256) {
                            try self.qwen38_kernels.encodeCausalSdpaPrefillKvI8Hd256(
                                &enc,
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&st.k_cache),
                                BufferSlice.whole(&st.v_cache),
                                BufferSlice.whole(&st.k_scales.?),
                                BufferSlice.whole(&st.v_scales.?),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                kv_len,
                                n_heads,
                                n_kv,
                                hd,
                                self.pos,
                            );
                        } else {
                            try self.photon_kernels.encodeCausalSdpaKvI8(
                                &enc,
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&st.k_cache),
                                BufferSlice.whole(&st.v_cache),
                                BufferSlice.whole(&st.k_scales.?),
                                BufferSlice.whole(&st.v_scales.?),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                kv_len,
                                n_heads,
                                n_kv,
                                hd,
                                self.pos,
                            );
                        }
                    } else {
                        try self.photon_kernels.encodeKvCacheAppend(
                            &enc,
                            BufferSlice.whole(&self.k_buf),
                            BufferSlice.whole(&self.v_buf),
                            BufferSlice.whole(&st.k_cache),
                            BufferSlice.whole(&st.v_cache),
                            seq_len,
                            n_kv,
                            hd,
                            self.pos,
                            st.max_seq,
                        );
                        enc.memoryBarrier();
                        if (num_splits > 1) {
                            try self.photon_kernels.encodeCausalSdpaSplitK(
                                &enc,
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&st.k_cache),
                                BufferSlice.whole(&st.v_cache),
                                splitk,
                                BufferSlice.whole(&self.attn_out),
                                kv_len,
                                n_heads,
                                n_kv,
                                hd,
                                self.pos,
                                num_splits,
                            );
                        } else if (seq_len >= 8 and hd > 64 and hd <= 256) {
                            try self.qwen38_kernels.encodeCausalSdpaPrefillHd256(
                                &enc,
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&st.k_cache),
                                BufferSlice.whole(&st.v_cache),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                kv_len,
                                n_heads,
                                n_kv,
                                hd,
                                self.pos,
                            );
                        } else {
                            try self.photon_kernels.encodeCausalSdpa(
                                &enc,
                                BufferSlice.whole(&self.q_buf),
                                BufferSlice.whole(&st.k_cache),
                                BufferSlice.whole(&st.v_cache),
                                BufferSlice.whole(&self.attn_out),
                                seq_len,
                                kv_len,
                                n_heads,
                                n_kv,
                                hd,
                                self.pos,
                            );
                        }
                    }
                    enc.memoryBarrier();

                    // Attention output sigmoid gate epilogue (fused directly to FP16 when using NAX16!)
                    var attn_f16: ?BufferSlice = null;
                    if (cfg.attn_output_gate) {
                        if (use_nax_f16) {
                            try self.qwen38_kernels.encodeApplySigmoidGateToF16(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), BufferSlice.whole(&self.attn_out_f16), seq_len * q_dim);
                            enc.memoryBarrier();
                            attn_f16 = BufferSlice.whole(&self.attn_out_f16);
                        } else {
                            try self.qwen38_kernels.encodeApplySigmoidGate(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), seq_len * q_dim);
                            enc.memoryBarrier();
                        }
                    } else if (use_nax_f16) {
                        try self.int8_kernels.?.encodeCastF32ToF16(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.attn_out_f16), seq_len * q_dim);
                        enc.memoryBarrier();
                        attn_f16 = BufferSlice.whole(&self.attn_out_f16);
                    }

                    // Output projection + fused residual add & post-attention RMSNorm
                    if (use_dual_fp16) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_dual = BufferSlice.whole(&self.ffn_f16);
                        try ik.encodeRotateHint8DualFp16(&enc, BufferSlice.whole(&self.attn_out), x_dual, seq_len, q_dim, w8_seed);
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8DualFp16PcAddResidual(&enc, x_dual, bank.o_proj.weightsSlice(), bank.o_proj.scalesSlice(), null, cur_in, cur_out, seq_len, d, q_dim);
                        enc.memoryBarrier();
                        try ik.encodeRmsNormRotateHint8DualFp16(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), x_dual, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8DualFp16PcStacked4(&enc, x_dual, BufferSlice.whole(&bank.mlp_gate_up_bank.weights), BufferSlice.whole(&bank.mlp_gate_up_bank.scales), BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), null, null, seq_len, d, 2, bank.mlp_gate_up_bank.slice_rows, bank.mlp_gate_up_bank.scale_elem_offsets, false);
                        enc.memoryBarrier();
                        try ik.encodeSiluMulRotateHint8DualFp16(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), x_dual, seq_len, ff, w8_seed);
                        enc.memoryBarrier();
                        try ik.encodeMatmulI8DualFp16PcAddResidual(&enc, x_dual, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), null, cur_out, cur_in, seq_len, d, ff);
                        enc.memoryBarrier();
                    } else if (use_hint8_decode) {
                        const ik = self.int8_kernels.?;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_rot = BufferSlice.whole(&self.hint8_x_rot.?);
                        try ik.encodeRotateHint8B256(&enc, BufferSlice.whole(&self.attn_out), x_rot, seq_len, q_dim, w8_seed);
                        enc.memoryBarrier();
                        if (bank.o_proj.is_per_channel) {
                            try ik.encodeGemvHint8PcPreRotatedAddResidual(&enc, x_rot, bank.o_proj.weightsSlice(), bank.o_proj.scalesSlice(), null, cur_in, cur_out, seq_len, d, q_dim);
                        } else {
                            try ik.encodeGemvHint8PreRotatedAddResidual(&enc, x_rot, bank.o_proj.weightsSlice(), bank.o_proj.scalesSlice(), null, cur_in, cur_out, seq_len, d, q_dim);
                        }
                        enc.memoryBarrier();
                        try ik.encodeRmsNormRotateHint8B256(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), x_rot, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        enc.memoryBarrier();
                        try encodeGateUpSwiGluStacked(ik, &enc, x_rot, &bank.mlp_gate_up_bank, BufferSlice.whole(&self.ffn_gate), seq_len);
                        enc.memoryBarrier();
                        try ik.encodeRotateHint8B256(&enc, BufferSlice.whole(&self.ffn_gate), x_rot, seq_len, ff, w8_seed);
                        enc.memoryBarrier();
                        if (bank.mlp_down.is_per_channel) {
                            try ik.encodeGemvHint8PcPreRotatedAddResidual(&enc, x_rot, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), null, cur_out, cur_in, seq_len, d, ff);
                        } else {
                            try ik.encodeGemvHint8PreRotatedAddResidual(&enc, x_rot, bank.mlp_down.weightsSlice(), bank.mlp_down.scalesSlice(), null, cur_out, cur_in, seq_len, d, ff);
                        }
                        enc.memoryBarrier();
                    } else if (use_w8a8) {
                        const ik = self.int8_kernels.?;
                        const w8 = &self.weights.w8a8_prefill.?.layers[li].full_attention;
                        const bank = &self.weights.w8a8_prefill.?.banks[li].full_attention;
                        const x_i8 = BufferSlice.whole(&self.w8a8_x_i8.?);
                        const x_sc = BufferSlice.whole(&self.w8a8_x_scales.?);
                        try ik.dispatchMatmulI8W8A8Hadamard(&enc, BufferSlice.whole(&self.attn_out), x_i8, x_sc, &w8.o_proj, null, BufferSlice.whole(&self.sub_out), seq_len);
                        enc.memoryBarrier();
                        if (bank.mlp_gate_up_bank.is_per_channel) {
                            try ik.encodeResidualAddRmsNormFwhtI8Pc(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        } else {
                            try ik.encodeResidualAddRmsNormFwhtI8B256(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, x_i8, x_sc, seq_len, d, cfg.rms_norm_eps, w8_seed);
                        }
                        enc.memoryBarrier();
                        if (canUseStackedW8A8(ik, &bank.mlp_gate_up_bank)) {
                            try encodeGateUpW8A8Stacked(ik, &enc, x_i8, x_sc, &bank.mlp_gate_up_bank, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), seq_len);
                        } else if (bank.mlp_gate_up_bank.is_per_channel) {
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.mlp_gate.weightsSlice(), w8.mlp_gate.scalesSlice(), null, BufferSlice.whole(&self.ffn_gate), seq_len, ff, d);
                            try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.mlp_up.weightsSlice(), w8.mlp_up.scalesSlice(), null, BufferSlice.whole(&self.ffn_up), seq_len, ff, d);
                        } else {
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_gate.weightsSlice(), w8.mlp_gate.scalesSlice(), null, BufferSlice.whole(&self.ffn_gate), seq_len, ff, d);
                            try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_up.weightsSlice(), w8.mlp_up.scalesSlice(), null, BufferSlice.whole(&self.ffn_up), seq_len, ff, d);
                        }
                        enc.memoryBarrier();
                        if (w8.mlp_down.is_per_channel) {
                            if (seq_len <= 16 and ff >= 8192 and self.w8a8_part_amax != null) {
                                try ik.encodeSiluMulFwhtI8PcSplit(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.w8a8_part_amax.?), x_i8, x_sc, seq_len, ff, w8_seed);
                            } else {
                                try ik.encodeSiluMulFwhtI8Pc(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), x_i8, x_sc, seq_len, ff, w8_seed);
                            }
                            enc.memoryBarrier();
                            if (seq_len < 64 and ik.hasW8A8PcNarrowAddResidual()) {
                                try ik.encodeMatmulI8W8A8PcNarrowAddResidual(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, cur_out, cur_in, seq_len, d, ff);
                                enc.memoryBarrier();
                            } else {
                                try ik.encodeMatmulI8W8A8Pc(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, BufferSlice.whole(&self.sub_out), seq_len, d, ff);
                                enc.memoryBarrier();
                                try self.photon_kernels.encodeResidualAdd(&enc, cur_out, BufferSlice.whole(&self.sub_out), cur_in, seq_len * d);
                                enc.memoryBarrier();
                            }
                        } else {
                            try ik.encodeSiluMulFwhtI8B256(&enc, BufferSlice.whole(&self.ffn_gate), BufferSlice.whole(&self.ffn_up), x_i8, x_sc, seq_len, ff, w8_seed);
                            enc.memoryBarrier();
                            if (seq_len < 64 and ik.hasW8A8NarrowAddResidual()) {
                                try ik.encodeMatmulI8W8A8HadamardB256NarrowAddResidual(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, cur_out, cur_in, seq_len, d, ff);
                                enc.memoryBarrier();
                            } else {
                                try ik.encodeMatmulI8W8A8HadamardB256(&enc, x_i8, x_sc, w8.mlp_down.weightsSlice(), w8.mlp_down.scalesSlice(), null, BufferSlice.whole(&self.sub_out), seq_len, d, ff);
                                enc.memoryBarrier();
                                try self.photon_kernels.encodeResidualAdd(&enc, cur_out, BufferSlice.whole(&self.sub_out), cur_in, seq_len * d);
                                enc.memoryBarrier();
                            }
                        }
                    } else {
                        if (seq_len == 1 and w.o_proj == .i8) {
                            try encodeLinearAddResidualDispatch(
                                self.photon_kernels,
                                self.qwen38_kernels,
                                self.int8_kernels,
                                &enc,
                                BufferSlice.whole(&self.attn_out),
                                attn_f16,
                                &w.o_proj,
                                cur_in,
                                BufferSlice.whole(&self.sub_out),
                                cur_out,
                                seq_len,
                                d,
                                q_dim,
                            );
                            enc.memoryBarrier();
                            try self.photon_kernels.encodeRmsNorm(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                            enc.memoryBarrier();
                        } else {
                            try encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.attn_out), attn_f16, &w.o_proj, BufferSlice.whole(&self.sub_out), seq_len, d, q_dim);
                            enc.memoryBarrier();
                            if (use_nax_f16) {
                                try self.photon_kernels.encodeResidualAddRmsNormToF16(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, BufferSlice.whole(&self.normed_f16), seq_len, d, cfg.rms_norm_eps);
                            } else {
                                try self.photon_kernels.encodeResidualAddRmsNorm(&enc, cur_in, BufferSlice.whole(&self.sub_out), BufferSlice.whole(&w.post_attention_layernorm), cur_out, BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                            }
                            enc.memoryBarrier();
                        }

                        try encodeSwiGluMlp(
                            self.photon_kernels,
                            self.qwen38_kernels,
                            self.int8_kernels,
                            &enc,
                            BufferSlice.whole(&self.normed),
                            nf16,
                            &w.mlp_gate,
                            &w.mlp_up,
                            &w.mlp_down,
                            cur_out,
                            BufferSlice.whole(&self.ffn_gate),
                            BufferSlice.whole(&self.ffn_up),
                            if (use_nax_f16) BufferSlice.whole(&self.ffn_f16) else null,
                            BufferSlice.whole(&self.sub_out),
                            cur_in,
                            seq_len,
                            d,
                            ff,
                        );
                        enc.memoryBarrier();
                    }
                },
            }

            if (self.num_tap_layers > 0) {
                if (self.tap_hidden_buf) |*tb| {
                    var tapped = false;
                    for (0..self.num_tap_layers) |ti| {
                        if (self.tap_layers[ti] == li) {
                            try self.qwen38_kernels.encodeTapHiddenCopy(
                                &enc,
                                cur_in,
                                BufferSlice.whole(tb),
                                seq_len,
                                d,
                                self.num_tap_layers,
                                ti,
                                0,
                            );
                            tapped = true;
                        }
                    }
                    if (tapped) enc.memoryBarrier();
                }
            }
        }

        if (compute_logits) {
            if (all_logits) {
                try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.hidden_a), BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                enc.memoryBarrier();

                const out_logits = BufferSlice.whole(&self.verify_logits_buf.?);
                const use_dual_lm_head = self.weights.lm_head != null and self.weights.lm_head.? == .i8 and
                    self.weights.lm_head.?.i8.scheme == .per_row and
                    seq_len >= 5 and seq_len <= Int8KernelLib.dual_fp16_max_m and
                    self.int8_kernels != null and self.int8_kernels.?.hasDualFp16Nax() and
                    (!self.weights.lm_head.?.i8.is_hint8 or (d % 256) == 0);
                if (use_dual_lm_head) {
                    const ik = self.int8_kernels.?;
                    const lm_i8 = &self.weights.lm_head.?.i8;
                    const x_dual = BufferSlice.whole(&self.normed_f16);
                    if (lm_i8.is_hint8) {
                        try ik.encodeRotateHint8DualFp16(&enc, BufferSlice.whole(&self.normed), x_dual, seq_len, d, lm_i8.hint8_seed);
                    } else {
                        try ik.encodePackDualFp16(&enc, BufferSlice.whole(&self.normed), x_dual, seq_len, d);
                    }
                    enc.memoryBarrier();
                    try ik.encodeMatmulI8DualFp16Pc(&enc, x_dual, lm_i8.weightsSlice(), lm_i8.scalesSlice(), null, out_logits, seq_len, cfg.vocab_size, d);
                } else if (self.weights.lm_head) |*h| {
                    var lm_f16: ?BufferSlice = null;
                    // Empirically tuned on M5 Max (248320x5120): M=2..4 scalar small_m hits 581 GB/s,
                    // while M>=5 NAX FP16 (522 GB/s) beats small_m8 by 1.15x-1.89x.
                    if ((use_dual_fp16 or use_nax_f16 or use_w8a8 or use_hint8_decode) and h.* == .i8 and !h.i8.is_hint8 and seq_len >= 5 and self.int8_kernels != null and self.int8_kernels.?.hasNaxF16()) {
                        try self.int8_kernels.?.encodeCastF32ToF16(&enc, BufferSlice.whole(&self.normed), BufferSlice.whole(&self.normed_f16), seq_len * d);
                        enc.memoryBarrier();
                        lm_f16 = BufferSlice.whole(&self.normed_f16);
                    }
                    try encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), lm_f16, h, out_logits, seq_len, cfg.vocab_size, d);
                } else {
                    try self.photon_kernels.encodeLinear(&enc, BufferSlice.whole(&self.normed), BufferSlice.whole(&self.weights.embed_tokens), null, out_logits, seq_len, cfg.vocab_size, d);
                }
                switch (post_op) {
                    .none => {},
                    .argmax => {
                        enc.memoryBarrier();
                        try self.photon_kernels.encodeArgmaxBatched(
                            &enc,
                            out_logits,
                            BufferSlice.whole(&self.argmax_vals),
                            BufferSlice.whole(&self.argmax_idxs),
                            BufferSlice.whole(&self.argmax_out),
                            seq_len,
                            cfg.vocab_size,
                        );
                    },
                    .topk => |tk| {
                        const tb = &self.verify_topk_bufs.?;
                        enc.memoryBarrier();
                        if (tk.apply_penalties) {
                            try self.qwen38_kernels.encodeApplyPenaltiesVerifyF32(
                                &enc,
                                out_logits,
                                BufferSlice.whole(&tb.pen_base),
                                BufferSlice.whole(&tb.pen_draft),
                                seq_len,
                                cfg.vocab_size,
                                tk.num_base_pen,
                                tk.num_draft_pen,
                                tk.rep_penalty,
                                tk.pres_penalty,
                                tk.freq_penalty,
                            );
                            enc.memoryBarrier();
                        }
                        try self.qwen38_kernels.encodeTopkSplitVF32(
                            &enc,
                            out_logits,
                            BufferSlice.whole(&tb.part_ids),
                            BufferSlice.whole(&tb.part_vals),
                            BufferSlice.whole(&tb.part_flags),
                            BufferSlice.whole(&tb.out_ids),
                            BufferSlice.whole(&tb.out_vals),
                            BufferSlice.whole(&tb.out_flags),
                            seq_len,
                            cfg.vocab_size,
                            tk.top_k,
                        );
                    },
                    .topk_stats => |tks| {
                        const tb = &self.verify_topk_bufs.?;
                        enc.memoryBarrier();
                        if (tks.apply_penalties) {
                            try self.qwen38_kernels.encodeApplyPenaltiesVerifyF32(
                                &enc,
                                out_logits,
                                BufferSlice.whole(&tb.pen_base),
                                BufferSlice.whole(&tb.pen_draft),
                                seq_len,
                                cfg.vocab_size,
                                tks.num_base_pen,
                                tks.num_draft_pen,
                                tks.rep_penalty,
                                tks.pres_penalty,
                                tks.freq_penalty,
                            );
                            enc.memoryBarrier();
                        }
                        try self.qwen38_kernels.encodeTopkSplitVStatsF32(
                            &enc,
                            out_logits,
                            BufferSlice.whole(&tb.part_ids),
                            BufferSlice.whole(&tb.part_vals),
                            BufferSlice.whole(&tb.part_flags),
                            BufferSlice.whole(&tb.part_max),
                            BufferSlice.whole(&tb.part_sum_exp),
                            BufferSlice.whole(&tb.out_ids),
                            BufferSlice.whole(&tb.out_vals),
                            BufferSlice.whole(&tb.out_flags),
                            BufferSlice.whole(&tb.out_sum_exp),
                            seq_len,
                            cfg.vocab_size,
                            tks.top_k,
                            tks.inv_temp,
                        );
                    },
                }
            } else {
                const last_row_off: u64 = @intCast((seq_len - 1) * d * @sizeOf(f32));
                const last_hidden = BufferSlice.at(&self.hidden_a, last_row_off);
                try self.photon_kernels.encodeRmsNorm(&enc, last_hidden, BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
                enc.memoryBarrier();

                if (self.weights.lm_head) |*h| {
                    try encodeLinearDispatch(self.photon_kernels, self.qwen38_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, h, BufferSlice.whole(&self.logits_buf), 1, cfg.vocab_size, d);
                } else {
                    try self.photon_kernels.encodeLinear(&enc, BufferSlice.whole(&self.normed), BufferSlice.whole(&self.weights.embed_tokens), null, BufferSlice.whole(&self.logits_buf), 1, cfg.vocab_size, d);
                }

                if (post_op == .argmax) {
                    enc.memoryBarrier();
                    try self.photon_kernels.encodeArgmax(
                        &enc,
                        BufferSlice.whole(&self.logits_buf),
                        BufferSlice.whole(&self.argmax_vals),
                        BufferSlice.whole(&self.argmax_idxs),
                        BufferSlice.whole(&self.argmax_out),
                        cfg.vocab_size,
                    );
                }
            }
        }

        enc.end();
        _ = try cmd.commitAndWait(null, "qwen38_forward");
        if (capture_pending) {
            self.pending_snapshot_capture = false;
        }
        self.pos += seq_len;
        self.last_chunk_len = seq_len;
        self.last_all_logits = all_logits;
        self.tap_last_rows = if (self.num_tap_layers > 0) seq_len else 0;
    }
};
