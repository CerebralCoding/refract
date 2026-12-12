const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const config_mod = @import("config.zig");

const Device = metal.Device;
const Library = metal.Library;
const Pipeline = metal.Pipeline;
const ComputeEncoder = metal.ComputeEncoder;
const BufferSlice = metal.BufferSlice;
const BytesBinding = metal.BytesBinding;
const MetalError = core.MetalError;

pub const QWEN4_MOE_METALLIB_BYTES: []const u8 = @embedFile("qwen4_moe_metallib");

const AffineLinearParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
    groups: u32,
};

const MvHcInjectParams = extern struct {
    n: u32,
    k: u32,
    groups: u32,
    hc_count: u32,
};

const HcDownMvParams = extern struct {
    down_rows: u32,
    hc_dim: u32,
    groups: u32,
    lowrank: u32,
    hc_count: u32,
    use_combine: u32,
    m: u32 = 1,
    _pad: u32 = 0,
};

const HcUpMixMvParams = extern struct {
    d: u32,
    lowrank: u32,
    groups: u32,
    hc_count: u32,
    m: u32 = 1,
    _pad: u32 = 0,
};

const EmbedTileParams = extern struct {
    seq_len: u32,
    d: u32,
    groups: u32,
    hc_count: u32,
};

const GroupRmsNormParams = extern struct {
    seq_len: u32,
    groups: u32,
    group_size: u32,
    eps: f32,
};

const HcDownActParams = extern struct {
    seq_len: u32,
    lowrank: u32,
    hc_count: u32,
    use_combine: u32,
};

const HcMixParams = extern struct {
    seq_len: u32,
    d: u32,
    hc_count: u32,
    _pad: u32 = 0,
};

const PleConvParams = extern struct {
    seq_len: u32,
    hc_dim: u32,
    k_size: u32,
    dilation: u32,
    state_len: u32,
    _pad: u32 = 0,
};

const GdnGateNormParams = extern struct {
    seq_len: u32,
    n_v: u32,
    dv: u32,
    use_silu: u32,
    eps: f32,
};

const MoeRouterParams = extern struct {
    m: u32,
    d: u32,
    num_experts: u32,
    top_k: u32,
};

const MoeExpertParams = extern struct {
    m: u32,
    d: u32,
    moe_ff: u32,
    shared_ff: u32,
    top_k: u32,
    num_experts: u32,
    d_groups: u32,
    ff_groups: u32,
    sh_ff_groups: u32,
    _pad: u32 = 0,
};

const QsaPrepParams = extern struct {
    seq_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_offset: u32,
    rope_theta: f32,
    eps: f32,
};

const QsaIndexerParams = extern struct {
    seq_len: u32,
    idx_n_heads: u32,
    idx_head_dim: u32,
    rotary_dim: u32,
    compress_ratio: u32,
    block_topk: u32,
    pos_offset: u32,
    kv_len: u32,
    first_blk: u32,
    num_new_blks: u32,
    rope_theta: f32,
    eps: f32,
};

const QsaSdpaParams = extern struct {
    q_len: u32,
    kv_len: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    q_pos_offset: u32,
    compress_ratio: u32,
    max_seq: u32,
    max_selected: u32,
    num_splits: u32,
    scale: f32,
    _pad: u32 = 0,
};

pub const Qwen4KernelLib = struct {
    library: Library,
    a8g64_mv: Pipeline,
    a8g64_mv2: Pipeline,
    a8g64_mv_hc_inject: Pipeline,
    a8g64_smallm_hc_inject: Pipeline,
    a8g64_mv_splitk: Pipeline,
    a8g64_m2: Pipeline,
    a8g64_m2_2row: Pipeline,
    a8g64_m3: Pipeline,
    a8g64_m4: Pipeline,
    a8g64_smallm: Pipeline,
    a8g64_gemm_prefill: Pipeline,
    a8g64_gemm_prefill_nax64: ?Pipeline,
    a8g64_gemm_prefill_nax128: ?Pipeline,
    embed_tile_a8g64: Pipeline,
    group_rmsnorm_bf16: Pipeline,
    hc_down_act: Pipeline,
    hc_down_act_mv: Pipeline,
    hc_down_act_smallm: Pipeline,
    hc_up_mix_mv: Pipeline,
    hc_up_mix_smallm: Pipeline,
    hc_mix_reduce: Pipeline,
    hc_inject: Pipeline,
    ple_gate: Pipeline,
    ple_dilated_conv1d_add: Pipeline,
    gdn_rms_norm_gated_bf16: Pipeline,
    attn_sigmoid_gate: Pipeline,
    moe_router_proj_bf16: Pipeline,
    moe_router_topk_select: Pipeline,
    moe_gate_up_silu: Pipeline,
    shared_gate_up_silu: Pipeline,
    shared_gate_up_silu_smallm: Pipeline,
    shared_gate_up_silu_nax: ?Pipeline,
    moe_down_reduce: Pipeline,
    moe_down_inject: Pipeline,
    moe_down_inject_smallm: Pipeline,
    moe_smallm_dedup: Pipeline,
    moe_gate_up_silu_dedup: Pipeline,
    moe_down_inject_dedup: Pipeline,
    moe_bucket_sort: Pipeline,
    moe_grouped_gate_up_silu: Pipeline,
    moe_grouped_down: Pipeline,
    moe_grouped_gate_up_silu_nax: ?Pipeline,
    moe_grouped_gate_up_silu_nax64: ?Pipeline,
    moe_grouped_down_nax: ?Pipeline,
    moe_grouped_down_nax64: ?Pipeline,
    moe_gather_reduce: Pipeline,
    qsa_prep_q_bf16: Pipeline,
    qsa_prep_k_bf16: Pipeline,
    qsa_indexer_prep: Pipeline,
    qsa_update_block_keys: Pipeline,
    qsa_score_blocks: Pipeline,
    qsa_select_topk: Pipeline,
    qsa_sdpa_splitk_f32: Pipeline,
    qsa_sdpa_splitk_i8: Pipeline,
    qsa_sdpa_splitk_merge: Pipeline,
    mtp_combine: Pipeline,

    pub fn init(device: *Device) MetalError!Qwen4KernelLib {
        var library = try Library.initFromData(device, QWEN4_MOE_METALLIB_BYTES);
        errdefer library.deinit();

        var a8g64_mv = try Pipeline.init(device, &library, "qwen4_a8g64_mv_f32");
        errdefer a8g64_mv.deinit();
        var a8g64_mv2 = try Pipeline.init(device, &library, "qwen4_a8g64_mv2_f32");
        errdefer a8g64_mv2.deinit();
        var a8g64_mv_hc_inject = try Pipeline.init(device, &library, "qwen4_a8g64_mv_hc_inject_f32");
        errdefer a8g64_mv_hc_inject.deinit();
        var a8g64_smallm_hc_inject = try Pipeline.init(device, &library, "qwen4_a8g64_smallm_hc_inject_f32");
        errdefer a8g64_smallm_hc_inject.deinit();
        var a8g64_mv_splitk = try Pipeline.init(device, &library, "qwen4_a8g64_mv_splitk_f32");
        errdefer a8g64_mv_splitk.deinit();
        var a8g64_m2 = try Pipeline.init(device, &library, "qwen4_a8g64_m2_f32");
        errdefer a8g64_m2.deinit();
        var a8g64_m2_2row = try Pipeline.init(device, &library, "qwen4_a8g64_m2_2row_f32");
        errdefer a8g64_m2_2row.deinit();
        var a8g64_m3 = try Pipeline.init(device, &library, "qwen4_a8g64_m3_f32");
        errdefer a8g64_m3.deinit();
        var a8g64_m4 = try Pipeline.init(device, &library, "qwen4_a8g64_m4_f32");
        errdefer a8g64_m4.deinit();
        var a8g64_smallm = try Pipeline.init(device, &library, "qwen4_a8g64_smallm_f32");
        errdefer a8g64_smallm.deinit();
        var a8g64_gemm_prefill = try Pipeline.init(device, &library, "qwen4_a8g64_gemm_prefill");
        errdefer a8g64_gemm_prefill.deinit();
        var a8g64_gemm_prefill_nax64: ?Pipeline = if (device.info.supports_apple10 and device.info.supports_metal4)
            (Pipeline.init(device, &library, "qwen4_a8g64_gemm_prefill_nax64") catch null)
        else
            null;
        errdefer if (a8g64_gemm_prefill_nax64) |*p| p.deinit();
        var a8g64_gemm_prefill_nax128: ?Pipeline = if (device.info.supports_apple10 and device.info.supports_metal4)
            (Pipeline.init(device, &library, "qwen4_a8g64_gemm_prefill_nax128") catch null)
        else
            null;
        errdefer if (a8g64_gemm_prefill_nax128) |*p| p.deinit();
        var embed_tile_a8g64 = try Pipeline.init(device, &library, "qwen4_embed_tile_a8g64");
        errdefer embed_tile_a8g64.deinit();
        var group_rmsnorm_bf16 = try Pipeline.init(device, &library, "qwen4_group_rmsnorm_bf16");
        errdefer group_rmsnorm_bf16.deinit();
        var hc_down_act = try Pipeline.init(device, &library, "qwen4_hc_down_act");
        errdefer hc_down_act.deinit();
        var hc_down_act_mv = try Pipeline.init(device, &library, "qwen4_hc_down_act_mv_f32");
        errdefer hc_down_act_mv.deinit();
        var hc_down_act_smallm = try Pipeline.init(device, &library, "qwen4_hc_down_act_smallm_f32");
        errdefer hc_down_act_smallm.deinit();
        var hc_up_mix_mv = try Pipeline.init(device, &library, "qwen4_hc_up_mix_mv_f32");
        errdefer hc_up_mix_mv.deinit();
        var hc_up_mix_smallm = try Pipeline.init(device, &library, "qwen4_hc_up_mix_smallm_f32");
        errdefer hc_up_mix_smallm.deinit();
        var hc_mix_reduce = try Pipeline.init(device, &library, "qwen4_hc_mix_reduce");
        errdefer hc_mix_reduce.deinit();
        var hc_inject = try Pipeline.init(device, &library, "qwen4_hc_inject");
        errdefer hc_inject.deinit();
        var ple_gate = try Pipeline.init(device, &library, "qwen4_ple_gate");
        errdefer ple_gate.deinit();
        var ple_dilated_conv1d_add = try Pipeline.init(device, &library, "qwen4_ple_dilated_conv1d_add");
        errdefer ple_dilated_conv1d_add.deinit();
        var gdn_rms_norm_gated_bf16 = try Pipeline.init(device, &library, "qwen4_gdn_rms_norm_gated_bf16");
        errdefer gdn_rms_norm_gated_bf16.deinit();
        var attn_sigmoid_gate = try Pipeline.init(device, &library, "qwen4_attn_sigmoid_gate");
        errdefer attn_sigmoid_gate.deinit();
        var moe_router_proj_bf16 = try Pipeline.init(device, &library, "qwen4_moe_router_proj_bf16");
        errdefer moe_router_proj_bf16.deinit();
        var moe_router_topk_select = try Pipeline.init(device, &library, "qwen4_moe_router_topk_select");
        errdefer moe_router_topk_select.deinit();
        var moe_gate_up_silu = try Pipeline.init(device, &library, "qwen4_moe_gate_up_silu_a8g64");
        errdefer moe_gate_up_silu.deinit();
        var shared_gate_up_silu = try Pipeline.init(device, &library, "qwen4_shared_gate_up_silu_a8g64");
        errdefer shared_gate_up_silu.deinit();
        var shared_gate_up_silu_smallm = try Pipeline.init(device, &library, "qwen4_shared_gate_up_silu_smallm_a8g64");
        errdefer shared_gate_up_silu_smallm.deinit();
        var shared_gate_up_silu_nax: ?Pipeline = if (device.info.supports_apple10 and device.info.supports_metal4)
            (Pipeline.init(device, &library, "qwen4_shared_gate_up_silu_nax") catch null)
        else
            null;
        errdefer if (shared_gate_up_silu_nax) |*p| p.deinit();
        var moe_down_reduce = try Pipeline.init(device, &library, "qwen4_moe_down_reduce_a8g64");
        errdefer moe_down_reduce.deinit();
        var moe_down_inject = try Pipeline.init(device, &library, "qwen4_moe_down_inject_a8g64");
        errdefer moe_down_inject.deinit();
        var moe_down_inject_smallm = try Pipeline.init(device, &library, "qwen4_moe_down_inject_smallm_a8g64");
        errdefer moe_down_inject_smallm.deinit();
        var moe_smallm_dedup = try Pipeline.init(device, &library, "qwen4_moe_smallm_dedup");
        errdefer moe_smallm_dedup.deinit();
        var moe_gate_up_silu_dedup = try Pipeline.init(device, &library, "qwen4_moe_gate_up_silu_dedup_a8g64");
        errdefer moe_gate_up_silu_dedup.deinit();
        var moe_down_inject_dedup = try Pipeline.init(device, &library, "qwen4_moe_down_inject_dedup_a8g64");
        errdefer moe_down_inject_dedup.deinit();
        var moe_bucket_sort = try Pipeline.init(device, &library, "qwen4_moe_bucket_sort");
        errdefer moe_bucket_sort.deinit();
        var moe_grouped_gate_up_silu = try Pipeline.init(device, &library, "qwen4_moe_grouped_gate_up_silu_a8g64");
        errdefer moe_grouped_gate_up_silu.deinit();
        var moe_grouped_down = try Pipeline.init(device, &library, "qwen4_moe_grouped_down_a8g64");
        errdefer moe_grouped_down.deinit();
        var moe_grouped_gate_up_silu_nax: ?Pipeline = if (device.info.supports_apple10 and device.info.supports_metal4)
            (Pipeline.init(device, &library, "qwen4_moe_grouped_gate_up_silu_nax") catch null)
        else
            null;
        errdefer if (moe_grouped_gate_up_silu_nax) |*p| p.deinit();
        var moe_grouped_gate_up_silu_nax64: ?Pipeline = if (device.info.supports_apple10 and device.info.supports_metal4)
            (Pipeline.init(device, &library, "qwen4_moe_grouped_gate_up_silu_nax64") catch null)
        else
            null;
        errdefer if (moe_grouped_gate_up_silu_nax64) |*p| p.deinit();
        var moe_grouped_down_nax: ?Pipeline = if (device.info.supports_apple10 and device.info.supports_metal4)
            (Pipeline.init(device, &library, "qwen4_moe_grouped_down_nax") catch null)
        else
            null;
        errdefer if (moe_grouped_down_nax) |*p| p.deinit();
        var moe_grouped_down_nax64: ?Pipeline = if (device.info.supports_apple10 and device.info.supports_metal4)
            (Pipeline.init(device, &library, "qwen4_moe_grouped_down_nax64") catch null)
        else
            null;
        errdefer if (moe_grouped_down_nax64) |*p| p.deinit();
        var moe_gather_reduce = try Pipeline.init(device, &library, "qwen4_moe_gather_reduce");
        errdefer moe_gather_reduce.deinit();
        var qsa_prep_q_bf16 = try Pipeline.init(device, &library, "qwen4_qsa_prep_q_bf16");
        errdefer qsa_prep_q_bf16.deinit();
        var qsa_prep_k_bf16 = try Pipeline.init(device, &library, "qwen4_qsa_prep_k_bf16");
        errdefer qsa_prep_k_bf16.deinit();
        var qsa_indexer_prep = try Pipeline.init(device, &library, "qwen4_qsa_indexer_prep");
        errdefer qsa_indexer_prep.deinit();
        var qsa_update_block_keys = try Pipeline.init(device, &library, "qwen4_qsa_update_block_keys");
        errdefer qsa_update_block_keys.deinit();
        var qsa_score_blocks = try Pipeline.init(device, &library, "qwen4_qsa_score_blocks");
        errdefer qsa_score_blocks.deinit();
        var qsa_select_topk = try Pipeline.init(device, &library, "qwen4_qsa_select_topk");
        errdefer qsa_select_topk.deinit();
        var qsa_sdpa_splitk_f32 = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_f32");
        errdefer qsa_sdpa_splitk_f32.deinit();
        var qsa_sdpa_splitk_i8 = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_i8");
        errdefer qsa_sdpa_splitk_i8.deinit();
        var qsa_sdpa_splitk_merge = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_merge");
        errdefer qsa_sdpa_splitk_merge.deinit();
        var mtp_combine = try Pipeline.init(device, &library, "qwen4_mtp_combine");
        errdefer mtp_combine.deinit();

        return .{
            .library = library,
            .a8g64_mv = a8g64_mv,
            .a8g64_mv2 = a8g64_mv2,
            .a8g64_mv_hc_inject = a8g64_mv_hc_inject,
            .a8g64_smallm_hc_inject = a8g64_smallm_hc_inject,
            .a8g64_mv_splitk = a8g64_mv_splitk,
            .a8g64_m2 = a8g64_m2,
            .a8g64_m2_2row = a8g64_m2_2row,
            .a8g64_m3 = a8g64_m3,
            .a8g64_m4 = a8g64_m4,
            .a8g64_smallm = a8g64_smallm,
            .a8g64_gemm_prefill = a8g64_gemm_prefill,
            .a8g64_gemm_prefill_nax64 = a8g64_gemm_prefill_nax64,
            .a8g64_gemm_prefill_nax128 = a8g64_gemm_prefill_nax128,
            .embed_tile_a8g64 = embed_tile_a8g64,
            .group_rmsnorm_bf16 = group_rmsnorm_bf16,
            .hc_down_act = hc_down_act,
            .hc_down_act_mv = hc_down_act_mv,
            .hc_down_act_smallm = hc_down_act_smallm,
            .hc_up_mix_mv = hc_up_mix_mv,
            .hc_up_mix_smallm = hc_up_mix_smallm,
            .hc_mix_reduce = hc_mix_reduce,
            .hc_inject = hc_inject,
            .ple_gate = ple_gate,
            .ple_dilated_conv1d_add = ple_dilated_conv1d_add,
            .gdn_rms_norm_gated_bf16 = gdn_rms_norm_gated_bf16,
            .attn_sigmoid_gate = attn_sigmoid_gate,
            .moe_router_proj_bf16 = moe_router_proj_bf16,
            .moe_router_topk_select = moe_router_topk_select,
            .moe_gate_up_silu = moe_gate_up_silu,
            .shared_gate_up_silu = shared_gate_up_silu,
            .shared_gate_up_silu_smallm = shared_gate_up_silu_smallm,
            .shared_gate_up_silu_nax = shared_gate_up_silu_nax,
            .moe_down_reduce = moe_down_reduce,
            .moe_down_inject = moe_down_inject,
            .moe_down_inject_smallm = moe_down_inject_smallm,
            .moe_smallm_dedup = moe_smallm_dedup,
            .moe_gate_up_silu_dedup = moe_gate_up_silu_dedup,
            .moe_down_inject_dedup = moe_down_inject_dedup,
            .moe_bucket_sort = moe_bucket_sort,
            .moe_grouped_gate_up_silu = moe_grouped_gate_up_silu,
            .moe_grouped_down = moe_grouped_down,
            .moe_grouped_gate_up_silu_nax = moe_grouped_gate_up_silu_nax,
            .moe_grouped_gate_up_silu_nax64 = moe_grouped_gate_up_silu_nax64,
            .moe_grouped_down_nax = moe_grouped_down_nax,
            .moe_grouped_down_nax64 = moe_grouped_down_nax64,
            .moe_gather_reduce = moe_gather_reduce,
            .qsa_prep_q_bf16 = qsa_prep_q_bf16,
            .qsa_prep_k_bf16 = qsa_prep_k_bf16,
            .qsa_indexer_prep = qsa_indexer_prep,
            .qsa_update_block_keys = qsa_update_block_keys,
            .qsa_score_blocks = qsa_score_blocks,
            .qsa_select_topk = qsa_select_topk,
            .qsa_sdpa_splitk_f32 = qsa_sdpa_splitk_f32,
            .qsa_sdpa_splitk_i8 = qsa_sdpa_splitk_i8,
            .qsa_sdpa_splitk_merge = qsa_sdpa_splitk_merge,
            .mtp_combine = mtp_combine,
        };
    }

    pub fn deinit(self: *Qwen4KernelLib) void {
        self.mtp_combine.deinit();
        self.qsa_sdpa_splitk_merge.deinit();
        self.qsa_sdpa_splitk_i8.deinit();
        self.qsa_sdpa_splitk_f32.deinit();
        self.qsa_select_topk.deinit();
        self.qsa_score_blocks.deinit();
        self.qsa_update_block_keys.deinit();
        self.qsa_indexer_prep.deinit();
        self.qsa_prep_k_bf16.deinit();
        self.qsa_prep_q_bf16.deinit();
        self.moe_gather_reduce.deinit();
        if (self.moe_grouped_down_nax64) |*p| p.deinit();
        if (self.moe_grouped_down_nax) |*p| p.deinit();
        if (self.moe_grouped_gate_up_silu_nax64) |*p| p.deinit();
        if (self.moe_grouped_gate_up_silu_nax) |*p| p.deinit();
        self.moe_grouped_down.deinit();
        self.moe_grouped_gate_up_silu.deinit();
        self.moe_bucket_sort.deinit();
        self.moe_down_inject_dedup.deinit();
        self.moe_gate_up_silu_dedup.deinit();
        self.moe_smallm_dedup.deinit();
        self.moe_down_inject_smallm.deinit();
        self.moe_down_inject.deinit();
        self.moe_down_reduce.deinit();
        if (self.shared_gate_up_silu_nax) |*p| p.deinit();
        self.shared_gate_up_silu_smallm.deinit();
        self.shared_gate_up_silu.deinit();
        self.moe_gate_up_silu.deinit();
        self.moe_router_topk_select.deinit();
        self.moe_router_proj_bf16.deinit();
        self.attn_sigmoid_gate.deinit();
        self.gdn_rms_norm_gated_bf16.deinit();
        self.ple_dilated_conv1d_add.deinit();
        self.ple_gate.deinit();
        self.hc_inject.deinit();
        self.hc_mix_reduce.deinit();
        self.hc_up_mix_smallm.deinit();
        self.hc_up_mix_mv.deinit();
        self.hc_down_act_smallm.deinit();
        self.hc_down_act_mv.deinit();
        self.hc_down_act.deinit();
        self.group_rmsnorm_bf16.deinit();
        self.embed_tile_a8g64.deinit();
        if (self.a8g64_gemm_prefill_nax128) |*p| p.deinit();
        if (self.a8g64_gemm_prefill_nax64) |*p| p.deinit();
        self.a8g64_gemm_prefill.deinit();
        self.a8g64_smallm.deinit();
        self.a8g64_m4.deinit();
        self.a8g64_m3.deinit();
        self.a8g64_m2_2row.deinit();
        self.a8g64_m2.deinit();
        self.a8g64_mv_splitk.deinit();
        self.a8g64_smallm_hc_inject.deinit();
        self.a8g64_mv_hc_inject.deinit();
        self.a8g64_mv2.deinit();
        self.a8g64_mv.deinit();
        self.library.deinit();
    }

    pub fn encodeLinearA8G64(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        biases: BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        const params = AffineLinearParams{
            .m = @intCast(m),
            .n = @intCast(n),
            .k = @intCast(k),
            .groups = @intCast(k / config_mod.AFFINE_GROUP_SIZE),
        };
        if (m == 1) {
            if (n <= 512 and k >= 1024) {
                try enc.dispatchThreadgroups(
                    &self.a8g64_mv_splitk,
                    .{ @intCast(n), 1, 1 },
                    .{ 128, 1, 1 },
                    &.{ x.binding(0), w.binding(1), scales.binding(2), biases.binding(3), out.binding(4) },
                    &.{BytesBinding.fromValue(AffineLinearParams, &params, 5)},
                );
            } else if (n >= 1024) {
                try enc.dispatchThreadgroups(
                    &self.a8g64_mv2,
                    .{ @intCast((n + 7) / 8), 1, 1 },
                    .{ 128, 1, 1 },
                    &.{ x.binding(0), w.binding(1), scales.binding(2), biases.binding(3), out.binding(4) },
                    &.{BytesBinding.fromValue(AffineLinearParams, &params, 5)},
                );
            } else {
                try enc.dispatchThreadgroups(
                    &self.a8g64_mv,
                    .{ @intCast((n + 3) / 4), 1, 1 },
                    .{ 128, 1, 1 },
                    &.{ x.binding(0), w.binding(1), scales.binding(2), biases.binding(3), out.binding(4) },
                    &.{BytesBinding.fromValue(AffineLinearParams, &params, 5)},
                );
            }
        } else if (m <= 8) {
            if (m == 2 and n >= 2048) {
                try enc.dispatchThreadgroups(
                    &self.a8g64_m2_2row,
                    .{ @intCast((n + 7) / 8), 1, 1 },
                    .{ 128, 1, 1 },
                    &.{ x.binding(0), w.binding(1), scales.binding(2), biases.binding(3), out.binding(4) },
                    &.{BytesBinding.fromValue(AffineLinearParams, &params, 5)},
                );
            } else {
                const pipe: *const Pipeline = switch (m) {
                    2 => &self.a8g64_m2,
                    3 => &self.a8g64_m3,
                    4 => &self.a8g64_m4,
                    else => &self.a8g64_smallm,
                };
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ @intCast((n + 3) / 4), 1, 1 },
                    .{ 128, 1, 1 },
                    &.{ x.binding(0), w.binding(1), scales.binding(2), biases.binding(3), out.binding(4) },
                    &.{BytesBinding.fromValue(AffineLinearParams, &params, 5)},
                );
            }
        } else if (m >= 64 and n > 512 and self.a8g64_gemm_prefill_nax128 != null) {
            try enc.dispatchThreadgroups(
                &self.a8g64_gemm_prefill_nax128.?,
                .{ @intCast((n + 63) / 64), @intCast((m + 127) / 128), 1 },
                .{ 256, 1, 1 },
                &.{ x.binding(0), w.binding(1), scales.binding(2), biases.binding(3), out.binding(4) },
                &.{BytesBinding.fromValue(AffineLinearParams, &params, 5)},
            );
        } else if (m >= 32 and self.a8g64_gemm_prefill_nax64 != null) {
            try enc.dispatchThreadgroups(
                &self.a8g64_gemm_prefill_nax64.?,
                .{ @intCast((n + 63) / 64), @intCast((m + 63) / 64), 1 },
                .{ 256, 1, 1 },
                &.{ x.binding(0), w.binding(1), scales.binding(2), biases.binding(3), out.binding(4) },
                &.{BytesBinding.fromValue(AffineLinearParams, &params, 5)},
            );
        } else {
            try enc.dispatchThreadgroups(
                &self.a8g64_gemm_prefill,
                .{ @intCast((n + 63) / 64), @intCast((m + 31) / 32), 1 },
                .{ 128, 1, 1 },
                &.{ x.binding(0), w.binding(1), scales.binding(2), biases.binding(3), out.binding(4) },
                &.{BytesBinding.fromValue(AffineLinearParams, &params, 5)},
            );
        }
    }

    pub fn encodeLinearA8G64MvHcInject(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        biases: BufferSlice,
        inject: BufferSlice,
        hyper: BufferSlice,
        n: usize,
        k: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MvHcInjectParams{
            .n = @intCast(n),
            .k = @intCast(k),
            .groups = @intCast(k / config_mod.AFFINE_GROUP_SIZE),
            .hc_count = @intCast(hc_count),
        };
        try enc.dispatchThreadgroups(
            &self.a8g64_mv_hc_inject,
            .{ @intCast((n + 7) / 8), 1, 1 },
            .{ 128, 1, 1 },
            &.{ x.binding(0), w.binding(1), scales.binding(2), biases.binding(3), inject.binding(4), hyper.binding(5) },
            &.{BytesBinding.fromValue(MvHcInjectParams, &params, 6)},
        );
    }

    pub fn encodeLinearA8G64SmallMHcInject(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        biases: BufferSlice,
        inject: BufferSlice,
        hyper: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MvHcInjectParams{
            .n = @intCast(n),
            .k = @intCast(k),
            .groups = @intCast(k / config_mod.AFFINE_GROUP_SIZE),
            .hc_count = @intCast((m << 16) | hc_count),
        };
        try enc.dispatchThreadgroups(
            &self.a8g64_smallm_hc_inject,
            .{ @intCast((n + 3) / 4), 1, 1 },
            .{ 128, 1, 1 },
            &.{ x.binding(0), w.binding(1), scales.binding(2), biases.binding(3), inject.binding(4), hyper.binding(5) },
            &.{BytesBinding.fromValue(MvHcInjectParams, &params, 6)},
        );
    }

    pub fn encodeHcDownActMv(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        normed: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        biases: BufferSlice,
        low_out: BufferSlice,
        inject_out: BufferSlice,
        hc_dim: usize,
        lowrank: usize,
        hc_count: usize,
        use_combine: bool,
    ) MetalError!void {
        const down_rows = lowrank + (if (use_combine) hc_count else 0);
        const params = HcDownMvParams{
            .down_rows = @intCast(down_rows),
            .hc_dim = @intCast(hc_dim),
            .groups = @intCast(hc_dim / config_mod.AFFINE_GROUP_SIZE),
            .lowrank = @intCast(lowrank),
            .hc_count = @intCast(hc_count),
            .use_combine = if (use_combine) 1 else 0,
            .m = 1,
        };
        try enc.dispatchThreadgroups(
            &self.hc_down_act_mv,
            .{ @intCast((down_rows + 1) / 2), 1, 1 },
            .{ 128, 1, 1 },
            &.{ normed.binding(0), w.binding(1), scales.binding(2), biases.binding(3), low_out.binding(4), inject_out.binding(5) },
            &.{BytesBinding.fromValue(HcDownMvParams, &params, 6)},
        );
    }

    pub fn encodeHcDownActSmallM(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        normed: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        biases: BufferSlice,
        low_out: BufferSlice,
        inject_out: BufferSlice,
        m: usize,
        hc_dim: usize,
        lowrank: usize,
        hc_count: usize,
        use_combine: bool,
    ) MetalError!void {
        const down_rows = lowrank + (if (use_combine) hc_count else 0);
        const params = HcDownMvParams{
            .down_rows = @intCast(down_rows),
            .hc_dim = @intCast(hc_dim),
            .groups = @intCast(hc_dim / config_mod.AFFINE_GROUP_SIZE),
            .lowrank = @intCast(lowrank),
            .hc_count = @intCast(hc_count),
            .use_combine = if (use_combine) 1 else 0,
            .m = @intCast(m),
        };
        try enc.dispatchThreadgroups(
            &self.hc_down_act_smallm,
            .{ @intCast(down_rows), 1, 1 },
            .{ 128, 1, 1 },
            &.{ normed.binding(0), w.binding(1), scales.binding(2), biases.binding(3), low_out.binding(4), inject_out.binding(5) },
            &.{BytesBinding.fromValue(HcDownMvParams, &params, 6)},
        );
    }

    pub fn encodeHcUpMixMv(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        low: BufferSlice,
        normed: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        biases: BufferSlice,
        mixed_out: BufferSlice,
        d: usize,
        lowrank: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = HcUpMixMvParams{
            .d = @intCast(d),
            .lowrank = @intCast(lowrank),
            .groups = @intCast(lowrank / config_mod.AFFINE_GROUP_SIZE),
            .hc_count = @intCast(hc_count),
            .m = 1,
        };
        try enc.dispatchThreadgroups(
            &self.hc_up_mix_mv,
            .{ @intCast((d + 7) / 8), 1, 1 },
            .{ 128, 1, 1 },
            &.{ low.binding(0), normed.binding(1), w.binding(2), scales.binding(3), biases.binding(4), mixed_out.binding(5) },
            &.{BytesBinding.fromValue(HcUpMixMvParams, &params, 6)},
        );
    }

    pub fn encodeHcUpMixSmallM(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        low: BufferSlice,
        normed: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        biases: BufferSlice,
        mixed_out: BufferSlice,
        m: usize,
        d: usize,
        lowrank: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = HcUpMixMvParams{
            .d = @intCast(d),
            .lowrank = @intCast(lowrank),
            .groups = @intCast(lowrank / config_mod.AFFINE_GROUP_SIZE),
            .hc_count = @intCast(hc_count),
            .m = @intCast(m),
        };
        try enc.dispatchThreadgroups(
            &self.hc_up_mix_smallm,
            .{ @intCast((d + 3) / 4), 1, 1 },
            .{ 128, 1, 1 },
            &.{ low.binding(0), normed.binding(1), w.binding(2), scales.binding(3), biases.binding(4), mixed_out.binding(5) },
            &.{BytesBinding.fromValue(HcUpMixMvParams, &params, 6)},
        );
    }

    pub fn encodeMoeDecodeMvInject(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        topk_idx: BufferSlice,
        topk_w: BufferSlice,
        sh_gate_scalar: BufferSlice,
        exp_gate_w: BufferSlice,
        exp_gate_s: BufferSlice,
        exp_gate_b: BufferSlice,
        exp_up_w: BufferSlice,
        exp_up_s: BufferSlice,
        exp_up_b: BufferSlice,
        exp_down_w: BufferSlice,
        exp_down_s: BufferSlice,
        exp_down_b: BufferSlice,
        sh_gate_w: BufferSlice,
        sh_gate_s: BufferSlice,
        sh_gate_b: BufferSlice,
        sh_up_w: BufferSlice,
        sh_up_s: BufferSlice,
        sh_up_b: BufferSlice,
        sh_down_w: BufferSlice,
        sh_down_s: BufferSlice,
        sh_down_b: BufferSlice,
        moe_act: BufferSlice,
        sh_act: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        d: usize,
        moe_ff: usize,
        shared_ff: usize,
        top_k: usize,
        num_experts: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = 1,
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = @intCast(shared_ff),
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_groups = @intCast(d / config_mod.AFFINE_GROUP_SIZE),
            .ff_groups = @intCast(moe_ff / config_mod.AFFINE_GROUP_SIZE),
            .sh_ff_groups = @intCast(shared_ff / config_mod.AFFINE_GROUP_SIZE),
            ._pad = @intCast(hc_count),
        };

        try enc.dispatchThreadgroups(
            &self.moe_gate_up_silu,
            .{ @intCast((moe_ff + 7) / 8), @intCast(top_k), 1 },
            .{ 128, 1, 1 },
            &.{
                x.binding(0),          topk_idx.binding(1),
                exp_gate_w.binding(2), exp_gate_s.binding(3),
                exp_gate_b.binding(4), exp_up_w.binding(5),
                exp_up_s.binding(6),   exp_up_b.binding(7),
                moe_act.binding(8),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 9)},
        );

        try enc.dispatchThreadgroups(
            &self.shared_gate_up_silu,
            .{ @intCast((shared_ff + 3) / 4), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                x.binding(0),       sh_gate_w.binding(1), sh_gate_s.binding(2), sh_gate_b.binding(3),
                sh_up_w.binding(4), sh_up_s.binding(5),   sh_up_b.binding(6),   sh_act.binding(7),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 8)},
        );
        enc.memoryBarrier();

        try enc.dispatchThreadgroups(
            &self.moe_down_inject,
            .{ @intCast((d + 7) / 8), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                moe_act.binding(0),    topk_idx.binding(1),       topk_w.binding(2),
                exp_down_w.binding(3), exp_down_s.binding(4),     exp_down_b.binding(5),
                sh_act.binding(6),     sh_gate_scalar.binding(7), sh_down_w.binding(8),
                sh_down_s.binding(9),  sh_down_b.binding(10),     hc_inject.binding(11),
                hyper.binding(12),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 13)},
        );
    }

    pub fn encodeMoeSmallMInject(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        topk_idx: BufferSlice,
        topk_w: BufferSlice,
        sh_gate_scalar: BufferSlice,
        exp_gate_w: BufferSlice,
        exp_gate_s: BufferSlice,
        exp_gate_b: BufferSlice,
        exp_up_w: BufferSlice,
        exp_up_s: BufferSlice,
        exp_up_b: BufferSlice,
        exp_down_w: BufferSlice,
        exp_down_s: BufferSlice,
        exp_down_b: BufferSlice,
        sh_gate_w: BufferSlice,
        sh_gate_s: BufferSlice,
        sh_gate_b: BufferSlice,
        sh_up_w: BufferSlice,
        sh_up_s: BufferSlice,
        sh_up_b: BufferSlice,
        sh_down_w: BufferSlice,
        sh_down_s: BufferSlice,
        sh_down_b: BufferSlice,
        unique_meta: BufferSlice,
        unique_masks: BufferSlice,
        moe_act: BufferSlice,
        sh_act: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        shared_ff: usize,
        top_k: usize,
        num_experts: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = @intCast(shared_ff),
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_groups = @intCast(d / config_mod.AFFINE_GROUP_SIZE),
            .ff_groups = @intCast(moe_ff / config_mod.AFFINE_GROUP_SIZE),
            .sh_ff_groups = @intCast(shared_ff / config_mod.AFFINE_GROUP_SIZE),
            ._pad = @intCast(hc_count),
        };

        if (m * top_k <= 32) {
            const rparams = MoeRouterParams{
                .m = @intCast(m),
                .d = @intCast(d),
                .num_experts = @intCast(num_experts),
                .top_k = @intCast(top_k),
            };
            try enc.dispatchThreadgroups(
                &self.moe_smallm_dedup,
                .{ 1, 1, 1 },
                .{ 32, 1, 1 },
                &.{ topk_idx.binding(0), unique_meta.binding(1), unique_masks.binding(2) },
                &.{BytesBinding.fromValue(MoeRouterParams, &rparams, 3)},
            );
            try enc.dispatchThreadgroups(
                &self.shared_gate_up_silu_smallm,
                .{ @intCast((shared_ff + 3) / 4), 1, 1 },
                .{ 128, 1, 1 },
                &.{
                    x.binding(0),       sh_gate_w.binding(1), sh_gate_s.binding(2), sh_gate_b.binding(3),
                    sh_up_w.binding(4), sh_up_s.binding(5),   sh_up_b.binding(6),   sh_act.binding(7),
                },
                &.{BytesBinding.fromValue(MoeExpertParams, &params, 8)},
            );
            enc.memoryBarrier();

            try enc.dispatchThreadgroups(
                &self.moe_gate_up_silu_dedup,
                .{ @intCast((moe_ff + 7) / 8), @intCast(m * top_k), 1 },
                .{ 128, 1, 1 },
                &.{
                    x.binding(0),          unique_meta.binding(1), unique_masks.binding(2),
                    exp_gate_w.binding(3), exp_gate_s.binding(4),  exp_gate_b.binding(5),
                    exp_up_w.binding(6),   exp_up_s.binding(7),    exp_up_b.binding(8),
                    moe_act.binding(9),
                },
                &.{BytesBinding.fromValue(MoeExpertParams, &params, 10)},
            );
            enc.memoryBarrier();

            try enc.dispatchThreadgroups(
                &self.moe_down_inject_dedup,
                .{ @intCast((d + 7) / 8), 1, 1 },
                .{ 128, 1, 1 },
                &.{
                    moe_act.binding(0),    unique_meta.binding(1), unique_masks.binding(2),
                    topk_w.binding(3),     exp_down_w.binding(4),  exp_down_s.binding(5),
                    exp_down_b.binding(6), sh_act.binding(7),      sh_gate_scalar.binding(8),
                    sh_down_w.binding(9),  sh_down_s.binding(10),  sh_down_b.binding(11),
                    hc_inject.binding(12), hyper.binding(13),
                },
                &.{BytesBinding.fromValue(MoeExpertParams, &params, 14)},
            );
            return;
        }

        try enc.dispatchThreadgroups(
            &self.moe_gate_up_silu,
            .{ @intCast((moe_ff + 7) / 8), @intCast(top_k), @intCast(m) },
            .{ 128, 1, 1 },
            &.{
                x.binding(0),          topk_idx.binding(1),
                exp_gate_w.binding(2), exp_gate_s.binding(3),
                exp_gate_b.binding(4), exp_up_w.binding(5),
                exp_up_s.binding(6),   exp_up_b.binding(7),
                moe_act.binding(8),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 9)},
        );

        try enc.dispatchThreadgroups(
            &self.shared_gate_up_silu_smallm,
            .{ @intCast((shared_ff + 3) / 4), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                x.binding(0),       sh_gate_w.binding(1), sh_gate_s.binding(2), sh_gate_b.binding(3),
                sh_up_w.binding(4), sh_up_s.binding(5),   sh_up_b.binding(6),   sh_act.binding(7),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 8)},
        );
        enc.memoryBarrier();

        try enc.dispatchThreadgroups(
            &self.moe_down_inject_smallm,
            .{ @intCast((d + 3) / 4), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                moe_act.binding(0),    topk_idx.binding(1),       topk_w.binding(2),
                exp_down_w.binding(3), exp_down_s.binding(4),     exp_down_b.binding(5),
                sh_act.binding(6),     sh_gate_scalar.binding(7), sh_down_w.binding(8),
                sh_down_s.binding(9),  sh_down_b.binding(10),     hc_inject.binding(11),
                hyper.binding(12),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 13)},
        );
    }

    pub fn encodeEmbedTileA8G64(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        tokens: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        biases: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = EmbedTileParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .groups = @intCast(d / config_mod.AFFINE_GROUP_SIZE),
            .hc_count = @intCast(hc_count),
        };
        try enc.dispatchThreads(
            &self.embed_tile_a8g64,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ @intCast(@min(d, 256)), 1, 1 },
            &.{ tokens.binding(0), w.binding(1), scales.binding(2), biases.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(EmbedTileParams, &params, 5)},
        );
    }

    pub fn encodeGroupRmsNormBf16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        weight: BufferSlice,
        out: BufferSlice,
        seq_len: usize,
        groups: usize,
        group_size: usize,
        eps: f32,
    ) MetalError!void {
        const params = GroupRmsNormParams{
            .seq_len = @intCast(seq_len),
            .groups = @intCast(groups),
            .group_size = @intCast(group_size),
            .eps = eps,
        };
        const tg_x: u64 = if (group_size >= 256) 256 else 128;
        try enc.dispatchThreadgroups(
            &self.group_rmsnorm_bf16,
            .{ @intCast(groups), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), weight.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(GroupRmsNormParams, &params, 3)},
        );
    }

    pub fn encodeHcDownAct(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        down_in: BufferSlice,
        low_out: BufferSlice,
        inject_out: BufferSlice,
        seq_len: usize,
        lowrank: usize,
        hc_count: usize,
        use_combine: bool,
    ) MetalError!void {
        const params = HcDownActParams{
            .seq_len = @intCast(seq_len),
            .lowrank = @intCast(lowrank),
            .hc_count = @intCast(hc_count),
            .use_combine = if (use_combine) 1 else 0,
        };
        const down_dim = lowrank + (if (use_combine) hc_count else 0);
        try enc.dispatchThreads(
            &self.hc_down_act,
            .{ @intCast(down_dim), @intCast(seq_len), 1 },
            .{ @intCast(@min(down_dim, 256)), 1, 1 },
            &.{ down_in.binding(0), low_out.binding(1), inject_out.binding(2) },
            &.{BytesBinding.fromValue(HcDownActParams, &params, 3)},
        );
    }

    pub fn encodeHcMixReduce(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        normed: BufferSlice,
        up_out: BufferSlice,
        mixed: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = HcMixParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .hc_count = @intCast(hc_count),
        };
        try enc.dispatchThreads(
            &self.hc_mix_reduce,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ @intCast(@min(d, 256)), 1, 1 },
            &.{ normed.binding(0), up_out.binding(1), mixed.binding(2) },
            &.{BytesBinding.fromValue(HcMixParams, &params, 3)},
        );
    }

    pub fn encodeHcInject(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        hyper: BufferSlice,
        sub: BufferSlice,
        inject: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = HcMixParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .hc_count = @intCast(hc_count),
        };
        try enc.dispatchThreads(
            &self.hc_inject,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ @intCast(@min(d, 256)), 1, 1 },
            &.{ hyper.binding(0), sub.binding(1), inject.binding(2) },
            &.{BytesBinding.fromValue(HcMixParams, &params, 3)},
        );
    }

    pub fn encodePleGate(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        key_norm: BufferSlice,
        query_norm: BufferSlice,
        value: BufferSlice,
        gated_out: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = HcMixParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .hc_count = @intCast(hc_count),
        };
        const tg_x: u64 = if (d >= 256) 256 else 128;
        try enc.dispatchThreadgroups(
            &self.ple_gate,
            .{ @intCast(hc_count), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ key_norm.binding(0), query_norm.binding(1), value.binding(2), gated_out.binding(3) },
            &.{BytesBinding.fromValue(HcMixParams, &params, 4)},
        );
    }

    pub fn encodePleDilatedConv1dAdd(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        hyper: BufferSlice,
        gated: BufferSlice,
        conv_in: BufferSlice,
        conv_w: BufferSlice,
        conv_state: BufferSlice,
        seq_len: usize,
        hc_dim: usize,
        k_size: usize,
        dilation: usize,
    ) MetalError!void {
        const params = PleConvParams{
            .seq_len = @intCast(seq_len),
            .hc_dim = @intCast(hc_dim),
            .k_size = @intCast(k_size),
            .dilation = @intCast(dilation),
            .state_len = @intCast((k_size - 1) * dilation),
        };
        try enc.dispatchThreads(
            &self.ple_dilated_conv1d_add,
            .{ @intCast(hc_dim), 1, 1 },
            .{ @intCast(@min(hc_dim, 256)), 1, 1 },
            &.{ hyper.binding(0), gated.binding(1), conv_in.binding(2), conv_w.binding(3), conv_state.binding(4) },
            &.{BytesBinding.fromValue(PleConvParams, &params, 5)},
        );
    }

    pub fn encodeAttnSigmoidGate(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        attn_out: BufferSlice,
        gate: BufferSlice,
        count: usize,
    ) MetalError!void {
        const cnt: u32 = @intCast(count);
        try enc.dispatchThreads(
            &self.attn_sigmoid_gate,
            .{ @intCast(count), 1, 1 },
            .{ @intCast(@min(count, 256)), 1, 1 },
            &.{ attn_out.binding(0), gate.binding(1) },
            &.{BytesBinding.fromValue(u32, &cnt, 2)},
        );
    }

    pub fn encodeMoeRouterTopkBf16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        gate_w: BufferSlice,
        sh_egate_w: BufferSlice,
        router_logits: BufferSlice,
        topk_idx: BufferSlice,
        topk_w: BufferSlice,
        sh_gate_out: BufferSlice,
        m: usize,
        d: usize,
        num_experts: usize,
        top_k: usize,
    ) MetalError!void {
        const params = MoeRouterParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .num_experts = @intCast(num_experts),
            .top_k = @intCast(top_k),
        };
        const total_rows = num_experts + 1; // num_experts + shared_expert_gate
        try enc.dispatchThreadgroups(
            &self.moe_router_proj_bf16,
            .{ @intCast((total_rows + 3) / 4), @intCast(m), 1 },
            .{ 128, 1, 1 },
            &.{ x.binding(0), gate_w.binding(1), sh_egate_w.binding(2), router_logits.binding(3), sh_gate_out.binding(4) },
            &.{BytesBinding.fromValue(MoeRouterParams, &params, 5)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.moe_router_topk_select,
            .{ @intCast(m), 1, 1 },
            .{ 32, 1, 1 },
            &.{ router_logits.binding(0), topk_idx.binding(1), topk_w.binding(2) },
            &.{BytesBinding.fromValue(MoeRouterParams, &params, 3)},
        );
    }

    pub fn encodeMoeDecodeOrSmallM(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        topk_idx: BufferSlice,
        topk_w: BufferSlice,
        sh_gate_scalar: BufferSlice,
        exp_gate_w: BufferSlice,
        exp_gate_s: BufferSlice,
        exp_gate_b: BufferSlice,
        exp_up_w: BufferSlice,
        exp_up_s: BufferSlice,
        exp_up_b: BufferSlice,
        exp_down_w: BufferSlice,
        exp_down_s: BufferSlice,
        exp_down_b: BufferSlice,
        sh_gate_w: BufferSlice,
        sh_gate_s: BufferSlice,
        sh_gate_b: BufferSlice,
        sh_up_w: BufferSlice,
        sh_up_s: BufferSlice,
        sh_up_b: BufferSlice,
        sh_down_w: BufferSlice,
        sh_down_s: BufferSlice,
        sh_down_b: BufferSlice,
        moe_act: BufferSlice,
        sh_act: BufferSlice,
        out: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        shared_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = @intCast(shared_ff),
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_groups = @intCast(d / config_mod.AFFINE_GROUP_SIZE),
            .ff_groups = @intCast(moe_ff / config_mod.AFFINE_GROUP_SIZE),
            .sh_ff_groups = @intCast(shared_ff / config_mod.AFFINE_GROUP_SIZE),
        };

        try enc.dispatchThreadgroups(
            &self.moe_gate_up_silu,
            .{ @intCast((moe_ff + 7) / 8), @intCast(top_k), @intCast(m) },
            .{ 128, 1, 1 },
            &.{
                x.binding(0),          topk_idx.binding(1),
                exp_gate_w.binding(2), exp_gate_s.binding(3),
                exp_gate_b.binding(4), exp_up_w.binding(5),
                exp_up_s.binding(6),   exp_up_b.binding(7),
                moe_act.binding(8),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 9)},
        );

        try enc.dispatchThreadgroups(
            &self.shared_gate_up_silu,
            .{ @intCast((shared_ff + 3) / 4), @intCast(m), 1 },
            .{ 128, 1, 1 },
            &.{
                x.binding(0),
                sh_gate_w.binding(1),
                sh_gate_s.binding(2),
                sh_gate_b.binding(3),
                sh_up_w.binding(4),
                sh_up_s.binding(5),
                sh_up_b.binding(6),
                sh_act.binding(7),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 8)},
        );

        enc.memoryBarrier();

        try enc.dispatchThreadgroups(
            &self.moe_down_reduce,
            .{ @intCast((d + 3) / 4), @intCast(m), 1 },
            .{ 128, 1, 1 },
            &.{
                moe_act.binding(0),    topk_idx.binding(1),       topk_w.binding(2),
                exp_down_w.binding(3), exp_down_s.binding(4),     exp_down_b.binding(5),
                sh_act.binding(6),     sh_gate_scalar.binding(7), sh_down_w.binding(8),
                sh_down_s.binding(9),  sh_down_b.binding(10),     out.binding(11),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 12)},
        );
    }

    pub fn encodeMoeGroupedPrefill(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        topk_idx: BufferSlice,
        topk_w: BufferSlice,
        sh_gate_scalar: BufferSlice,
        exp_gate_w: BufferSlice,
        exp_gate_s: BufferSlice,
        exp_gate_b: BufferSlice,
        exp_up_w: BufferSlice,
        exp_up_s: BufferSlice,
        exp_up_b: BufferSlice,
        exp_down_w: BufferSlice,
        exp_down_s: BufferSlice,
        exp_down_b: BufferSlice,
        sh_gate_w: BufferSlice,
        sh_gate_s: BufferSlice,
        sh_gate_b: BufferSlice,
        sh_up_w: BufferSlice,
        sh_up_s: BufferSlice,
        sh_up_b: BufferSlice,
        sh_down_w: BufferSlice,
        sh_down_s: BufferSlice,
        sh_down_b: BufferSlice,
        exp_offsets: BufferSlice,
        sorted_slots: BufferSlice,
        slot_to_sorted: BufferSlice,
        sorted_act: BufferSlice,
        sorted_down: BufferSlice,
        sh_act: BufferSlice,
        sh_down_out: BufferSlice,
        out: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        shared_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const rparams = MoeRouterParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .num_experts = @intCast(num_experts),
            .top_k = @intCast(top_k),
        };
        const eparams = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = @intCast(shared_ff),
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_groups = @intCast(d / config_mod.AFFINE_GROUP_SIZE),
            .ff_groups = @intCast(moe_ff / config_mod.AFFINE_GROUP_SIZE),
            .sh_ff_groups = @intCast(shared_ff / config_mod.AFFINE_GROUP_SIZE),
        };

        try enc.dispatchThreadgroups(
            &self.moe_bucket_sort,
            .{ 1, 1, 1 },
            .{ @intCast(@max(@as(usize, 256), num_experts)), 1, 1 },
            &.{ topk_idx.binding(0), exp_offsets.binding(1), sorted_slots.binding(2), slot_to_sorted.binding(3) },
            &.{BytesBinding.fromValue(MoeRouterParams, &rparams, 4)},
        );

        if (m >= 32 and self.shared_gate_up_silu_nax != null) {
            try enc.dispatchThreadgroups(
                &self.shared_gate_up_silu_nax.?,
                .{ @intCast((shared_ff + 63) / 64), @intCast((m + 63) / 64), 1 },
                .{ 256, 1, 1 },
                &.{
                    x.binding(0),
                    sh_gate_w.binding(1),
                    sh_gate_s.binding(2),
                    sh_gate_b.binding(3),
                    sh_up_w.binding(4),
                    sh_up_s.binding(5),
                    sh_up_b.binding(6),
                    sh_act.binding(7),
                },
                &.{BytesBinding.fromValue(MoeExpertParams, &eparams, 8)},
            );
        } else {
            try enc.dispatchThreadgroups(
                &self.shared_gate_up_silu,
                .{ @intCast((shared_ff + 3) / 4), @intCast(m), 1 },
                .{ 128, 1, 1 },
                &.{
                    x.binding(0),
                    sh_gate_w.binding(1),
                    sh_gate_s.binding(2),
                    sh_gate_b.binding(3),
                    sh_up_w.binding(4),
                    sh_up_s.binding(5),
                    sh_up_b.binding(6),
                    sh_act.binding(7),
                },
                &.{BytesBinding.fromValue(MoeExpertParams, &eparams, 8)},
            );
        }

        enc.memoryBarrier();

        if (m >= 512 and self.moe_grouped_gate_up_silu_nax64 != null) {
            try enc.dispatchThreadgroups(
                &self.moe_grouped_gate_up_silu_nax64.?,
                .{ @intCast((moe_ff + 63) / 64), @intCast(num_experts), 1 },
                .{ 256, 1, 1 },
                &.{
                    x.binding(0),          exp_offsets.binding(1), sorted_slots.binding(2),
                    exp_gate_w.binding(3), exp_gate_s.binding(4),  exp_gate_b.binding(5),
                    exp_up_w.binding(6),   exp_up_s.binding(7),    exp_up_b.binding(8),
                    sorted_act.binding(9),
                },
                &.{BytesBinding.fromValue(MoeExpertParams, &eparams, 10)},
            );
        } else if (m >= 128 and self.moe_grouped_gate_up_silu_nax != null) {
            try enc.dispatchThreadgroups(
                &self.moe_grouped_gate_up_silu_nax.?,
                .{ @intCast((moe_ff + 63) / 64), @intCast(num_experts), 1 },
                .{ 256, 1, 1 },
                &.{
                    x.binding(0),          exp_offsets.binding(1), sorted_slots.binding(2),
                    exp_gate_w.binding(3), exp_gate_s.binding(4),  exp_gate_b.binding(5),
                    exp_up_w.binding(6),   exp_up_s.binding(7),    exp_up_b.binding(8),
                    sorted_act.binding(9),
                },
                &.{BytesBinding.fromValue(MoeExpertParams, &eparams, 10)},
            );
        } else {
            try enc.dispatchThreadgroups(
                &self.moe_grouped_gate_up_silu,
                .{ @intCast((moe_ff + 3) / 4), @intCast(num_experts), 1 },
                .{ 128, 1, 1 },
                &.{
                    x.binding(0),          exp_offsets.binding(1), sorted_slots.binding(2),
                    exp_gate_w.binding(3), exp_gate_s.binding(4),  exp_gate_b.binding(5),
                    exp_up_w.binding(6),   exp_up_s.binding(7),    exp_up_b.binding(8),
                    sorted_act.binding(9),
                },
                &.{BytesBinding.fromValue(MoeExpertParams, &eparams, 10)},
            );
        }

        try self.encodeLinearA8G64(enc, sh_act, sh_down_w, sh_down_s, sh_down_b, sh_down_out, m, d, shared_ff);

        enc.memoryBarrier();

        if (m >= 512 and self.moe_grouped_down_nax64 != null) {
            try enc.dispatchThreadgroups(
                &self.moe_grouped_down_nax64.?,
                .{ @intCast((d + 63) / 64), @intCast(num_experts), 1 },
                .{ 256, 1, 1 },
                &.{
                    sorted_act.binding(0), exp_offsets.binding(1),
                    exp_down_w.binding(2), exp_down_s.binding(3),
                    exp_down_b.binding(4), sorted_down.binding(5),
                },
                &.{BytesBinding.fromValue(MoeExpertParams, &eparams, 6)},
            );
        } else if (m >= 128 and self.moe_grouped_down_nax != null) {
            try enc.dispatchThreadgroups(
                &self.moe_grouped_down_nax.?,
                .{ @intCast((d + 63) / 64), @intCast(num_experts), 1 },
                .{ 256, 1, 1 },
                &.{
                    sorted_act.binding(0), exp_offsets.binding(1),
                    exp_down_w.binding(2), exp_down_s.binding(3),
                    exp_down_b.binding(4), sorted_down.binding(5),
                },
                &.{BytesBinding.fromValue(MoeExpertParams, &eparams, 6)},
            );
        } else {
            try enc.dispatchThreadgroups(
                &self.moe_grouped_down,
                .{ @intCast((d + 3) / 4), @intCast(num_experts), 1 },
                .{ 128, 1, 1 },
                &.{
                    sorted_act.binding(0), exp_offsets.binding(1),
                    exp_down_w.binding(2), exp_down_s.binding(3),
                    exp_down_b.binding(4), sorted_down.binding(5),
                },
                &.{BytesBinding.fromValue(MoeExpertParams, &eparams, 6)},
            );
        }

        enc.memoryBarrier();

        try enc.dispatchThreads(
            &self.moe_gather_reduce,
            .{ @intCast(d), @intCast(m), 1 },
            .{ @intCast(@min(d, 256)), 1, 1 },
            &.{
                sorted_down.binding(0), slot_to_sorted.binding(1), topk_w.binding(2),
                sh_down_out.binding(3), sh_gate_scalar.binding(4), out.binding(5),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &eparams, 6)},
        );
    }

    pub fn encodeQsaPrepQkBf16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q_gate: BufferSlice,
        q_norm: BufferSlice,
        q_out: BufferSlice,
        gate_out: BufferSlice,
        k_inout: BufferSlice,
        k_norm: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
        eps: f32,
    ) MetalError!void {
        const params = QsaPrepParams{
            .seq_len = @intCast(seq_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .rotary_dim = @intCast(rotary_dim),
            .pos_offset = @intCast(pos_offset),
            .rope_theta = rope_theta,
            .eps = eps,
        };
        try enc.dispatchThreadgroups(
            &self.qsa_prep_q_bf16,
            .{ @intCast(n_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ q_gate.binding(0), q_norm.binding(1), q_out.binding(2), gate_out.binding(3) },
            &.{BytesBinding.fromValue(QsaPrepParams, &params, 4)},
        );
        try enc.dispatchThreadgroups(
            &self.qsa_prep_k_bf16,
            .{ @intCast(n_kv_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ k_inout.binding(0), k_norm.binding(1) },
            &.{BytesBinding.fromValue(QsaPrepParams, &params, 2)},
        );
    }

    pub fn encodeQsaIndexerUpdateAndSelect(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        idx_qk: BufferSlice,
        idx_q_norm: BufferSlice,
        idx_k_norm: BufferSlice,
        iq_scratch: BufferSlice,
        raw_k_cache: BufferSlice,
        block_k_cache: BufferSlice,
        scores_scratch: BufferSlice,
        sel_blocks: BufferSlice,
        num_selected: BufferSlice,
        seq_len: usize,
        pos_offset: usize,
        kv_len: usize,
        cfg: *const config_mod.Qwen4Config,
        run_selection: bool,
    ) MetalError!void {
        const r = cfg.indexer_compress_ratio;
        const first_blk = pos_offset / r;
        const end_blk = kv_len / r;
        const num_new_blks = if (end_blk > first_blk) (end_blk - first_blk) else 0;

        const params = QsaIndexerParams{
            .seq_len = @intCast(seq_len),
            .idx_n_heads = @intCast(cfg.indexer_n_heads),
            .idx_head_dim = @intCast(cfg.indexer_head_dim),
            .rotary_dim = @intCast(cfg.rotaryDim()),
            .compress_ratio = @intCast(r),
            .block_topk = @intCast(cfg.indexerBlockTopK()),
            .pos_offset = @intCast(pos_offset),
            .kv_len = @intCast(kv_len),
            .first_blk = @intCast(first_blk),
            .num_new_blks = @intCast(num_new_blks),
            .rope_theta = cfg.rope_theta,
            .eps = cfg.rms_norm_eps,
        };

        try enc.dispatchThreadgroups(
            &self.qsa_indexer_prep,
            .{ @intCast(cfg.indexer_n_heads + 1), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ idx_qk.binding(0), idx_q_norm.binding(1), iq_scratch.binding(2), raw_k_cache.binding(3) },
            &.{BytesBinding.fromValue(QsaIndexerParams, &params, 4)},
        );
        enc.memoryBarrier();

        if (num_new_blks > 0) {
            try enc.dispatchThreadgroups(
                &self.qsa_update_block_keys,
                .{ @intCast(num_new_blks), 1, 1 },
                .{ 32, 1, 1 },
                &.{ raw_k_cache.binding(0), idx_k_norm.binding(1), block_k_cache.binding(2) },
                &.{BytesBinding.fromValue(QsaIndexerParams, &params, 3)},
            );
            enc.memoryBarrier();
        }

        if (run_selection) {
            const max_complete = kv_len / r;
            if (max_complete > 0) {
                try enc.dispatchThreadgroups(
                    &self.qsa_score_blocks,
                    .{ @intCast((max_complete + 3) / 4), @intCast(seq_len), 1 },
                    .{ 128, 1, 1 },
                    &.{ iq_scratch.binding(0), block_k_cache.binding(1), scores_scratch.binding(2) },
                    &.{BytesBinding.fromValue(QsaIndexerParams, &params, 3)},
                );
                enc.memoryBarrier();
            }

            try enc.dispatchThreadgroups(
                &self.qsa_select_topk,
                .{ @intCast(seq_len), 1, 1 },
                .{ 256, 1, 1 },
                &.{ scores_scratch.binding(0), sel_blocks.binding(1), num_selected.binding(2) },
                &.{BytesBinding.fromValue(QsaIndexerParams, &params, 3)},
            );
            enc.memoryBarrier();
        }
    }

    pub fn encodeQsaSdpaSplitK(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        kv_precision: metal.KvPrecision,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: ?BufferSlice,
        v_scales: ?BufferSlice,
        sel_blocks: BufferSlice,
        num_sel: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        compress_ratio: usize,
        max_seq: usize,
        max_selected: usize,
        num_splits: usize,
    ) MetalError!void {
        const params = QsaSdpaParams{
            .q_len = @intCast(q_len),
            .kv_len = @intCast(kv_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .q_pos_offset = @intCast(q_pos_offset),
            .compress_ratio = @intCast(compress_ratio),
            .max_seq = @intCast(max_seq),
            .max_selected = @intCast(max_selected),
            .num_splits = @intCast(num_splits),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        if (kv_precision == .i8) {
            try enc.dispatchThreadgroups(
                &self.qsa_sdpa_splitk_i8,
                .{ @intCast(n_heads), @intCast(num_splits), @intCast(q_len) },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),          k_cache.binding(1),     v_cache.binding(2),
                    k_scales.?.binding(3), v_scales.?.binding(4),  sel_blocks.binding(5),
                    num_sel.binding(6),    partial_out.binding(7), partial_ml.binding(8),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 9)},
            );
        } else {
            try enc.dispatchThreadgroups(
                &self.qsa_sdpa_splitk_f32,
                .{ @intCast(n_heads), @intCast(num_splits), @intCast(q_len) },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),          k_cache.binding(1), v_cache.binding(2),
                    sel_blocks.binding(3), num_sel.binding(4), partial_out.binding(5),
                    partial_ml.binding(6),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 7)},
            );
        }
        enc.memoryBarrier();

        try enc.dispatchThreadgroups(
            &self.qsa_sdpa_splitk_merge,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 32, 1, 1 },
            &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(QsaSdpaParams, &params, 3)},
        );
    }

    pub fn encodeMtpCombine(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        fc_hid: BufferSlice,
        fc_emb: BufferSlice,
        hyper_out: BufferSlice,
        seq_len: usize,
        d: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = HcMixParams{
            .seq_len = @intCast(seq_len),
            .d = @intCast(d),
            .hc_count = @intCast(hc_count),
        };
        try enc.dispatchThreads(
            &self.mtp_combine,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ @intCast(@min(d, 256)), 1, 1 },
            &.{ fc_hid.binding(0), fc_emb.binding(1), hyper_out.binding(2) },
            &.{BytesBinding.fromValue(HcMixParams, &params, 3)},
        );
    }
};
