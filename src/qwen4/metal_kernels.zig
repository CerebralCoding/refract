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

pub const MropeSpec = struct {
    pos_thw: ?BufferSlice = null,
    interleaved: bool = true,
    section: [3]usize = .{ 11, 11, 10 },
};

const ConvertHint8Params = extern struct {
    num_experts: u32,
    rows_per_expert: u32,
    cols: u32,
    num_blocks: u32,
    groups: u32,
    seed: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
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
    seed: u32 = config_mod.HINT8_SEED,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

const HcDownMvParams = extern struct {
    down_rows: u32,
    hc_dim: u32,
    num_blocks: u32,
    lowrank: u32,
    hc_count: u32,
    use_combine: u32,
    m: u32 = 1,
    seed: u32 = config_mod.HINT8_SEED,
};

const HcUpMixMvParams = extern struct {
    d: u32,
    lowrank: u32,
    num_blocks: u32,
    hc_count: u32,
    m: u32 = 1,
    seed: u32 = config_mod.HINT8_SEED,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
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

const MvHcInjectParams = extern struct {
    n: u32,
    k: u32,
    num_blocks: u32,
    hc_count: u32,
    m: u32 = 1,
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
    d_blocks: u32,
    ff_blocks: u32,
    sh_ff_blocks: u32,
    hc_count: u32 = 0,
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
    use_mrope: u32 = 0,
    mrope_interleaved: u32 = 1,
    mrope_sec_t: u32 = 11,
    mrope_sec_h: u32 = 11,
    mrope_sec_w: u32 = 10,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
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
    rope_pos_offset: u32 = 0,
    use_mrope: u32 = 0,
    mrope_interleaved: u32 = 1,
    mrope_sec_t: u32 = 11,
    mrope_sec_h: u32 = 11,
    mrope_sec_w: u32 = 10,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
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
    a8g64_to_hint8_b256: Pipeline,
    bf16_to_hint8_b256: Pipeline,
    embed_tile_a8g64: Pipeline,
    embed_tile_multimodal_a8g64: Pipeline,
    group_rmsnorm_bf16: Pipeline,
    group_rmsnorm_rotate_h8_bf16: Pipeline,
    group_rmsnorm_fwht_i8_bf16: Pipeline,
    hc_down_act_h8_mv: Pipeline,
    hc_down_act_h8_smallm: Pipeline,
    hc_up_mix_h8_mv: Pipeline,
    hc_up_mix_h8_smallm: Pipeline,
    hc_down_act: Pipeline,
    hc_mix_reduce: Pipeline,
    hc_inject: Pipeline,
    h8_mv_hc_inject: Pipeline,
    h8_smallm_hc_inject: Pipeline,
    ple_gate: Pipeline,
    ple_dilated_conv1d_add: Pipeline,
    gdn_rms_norm_gated_bf16: Pipeline,
    attn_sigmoid_gate: Pipeline,
    moe_router_proj_bf16: Pipeline,
    moe_router_topk_select: Pipeline,
    moe_gate_up_silu_h8: Pipeline,
    moe_down_inject_h8: Pipeline,
    moe_smallm_dedup: Pipeline,
    moe_gate_up_silu_dedup_h8: Pipeline,
    moe_down_inject_dedup_h8: Pipeline,
    moe_bucket_sort: Pipeline,
    moe_gather_x_i8: Pipeline,
    moe_grouped_gate_up_silu_w8a8_nax: ?Pipeline,
    moe_grouped_down_w8a8_nax: ?Pipeline,
    moe_grouped_gate_up_silu_h8: Pipeline,
    moe_grouped_down_h8: Pipeline,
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
    has_nax: bool,

    pub fn init(device: *Device) MetalError!Qwen4KernelLib {
        var library = try Library.initFromData(device, QWEN4_MOE_METALLIB_BYTES);
        errdefer library.deinit();

        var a8g64_to_hint8 = try Pipeline.init(device, &library, "qwen4_a8g64_to_hint8_b256");
        errdefer a8g64_to_hint8.deinit();
        var bf16_to_hint8 = try Pipeline.init(device, &library, "qwen4_bf16_to_hint8_b256");
        errdefer bf16_to_hint8.deinit();
        var embed_tile = try Pipeline.init(device, &library, "qwen4_embed_tile_a8g64");
        errdefer embed_tile.deinit();
        var embed_tile_mm = try Pipeline.init(device, &library, "qwen4_embed_tile_multimodal_a8g64");
        errdefer embed_tile_mm.deinit();
        var group_rms = try Pipeline.init(device, &library, "qwen4_group_rmsnorm_bf16");
        errdefer group_rms.deinit();
        var group_rms_rot = try Pipeline.init(device, &library, "qwen4_group_rmsnorm_rotate_h8_bf16");
        errdefer group_rms_rot.deinit();
        var group_rms_i8 = try Pipeline.init(device, &library, "qwen4_group_rmsnorm_fwht_i8_bf16");
        errdefer group_rms_i8.deinit();
        var hc_down_mv = try Pipeline.init(device, &library, "qwen4_hc_down_act_h8_mv_f32");
        errdefer hc_down_mv.deinit();
        var hc_down_sm = try Pipeline.init(device, &library, "qwen4_hc_down_act_h8_smallm_f32");
        errdefer hc_down_sm.deinit();
        var hc_up_mv = try Pipeline.init(device, &library, "qwen4_hc_up_mix_h8_mv_f32");
        errdefer hc_up_mv.deinit();
        var hc_up_sm = try Pipeline.init(device, &library, "qwen4_hc_up_mix_h8_smallm_f32");
        errdefer hc_up_sm.deinit();
        var hc_down_act = try Pipeline.init(device, &library, "qwen4_hc_down_act");
        errdefer hc_down_act.deinit();
        var hc_mix = try Pipeline.init(device, &library, "qwen4_hc_mix_reduce");
        errdefer hc_mix.deinit();
        var hc_inj = try Pipeline.init(device, &library, "qwen4_hc_inject");
        errdefer hc_inj.deinit();
        var mv_inj = try Pipeline.init(device, &library, "qwen4_h8_mv_hc_inject_f32");
        errdefer mv_inj.deinit();
        var sm_inj = try Pipeline.init(device, &library, "qwen4_h8_smallm_hc_inject_f32");
        errdefer sm_inj.deinit();
        var ple_g = try Pipeline.init(device, &library, "qwen4_ple_gate");
        errdefer ple_g.deinit();
        var ple_c = try Pipeline.init(device, &library, "qwen4_ple_dilated_conv1d_add");
        errdefer ple_c.deinit();
        var gdn_norm = try Pipeline.init(device, &library, "qwen4_gdn_rms_norm_gated_bf16");
        errdefer gdn_norm.deinit();
        var attn_sg = try Pipeline.init(device, &library, "qwen4_attn_sigmoid_gate");
        errdefer attn_sg.deinit();
        var moe_rp = try Pipeline.init(device, &library, "qwen4_moe_router_proj_bf16");
        errdefer moe_rp.deinit();
        var moe_rt = try Pipeline.init(device, &library, "qwen4_moe_router_topk_select");
        errdefer moe_rt.deinit();
        var moe_gu = try Pipeline.init(device, &library, "qwen4_moe_gate_up_silu_h8");
        errdefer moe_gu.deinit();
        var moe_di = try Pipeline.init(device, &library, "qwen4_moe_down_inject_h8");
        errdefer moe_di.deinit();
        var moe_dedup = try Pipeline.init(device, &library, "qwen4_moe_smallm_dedup");
        errdefer moe_dedup.deinit();
        var moe_gu_dedup = try Pipeline.init(device, &library, "qwen4_moe_gate_up_silu_dedup_h8");
        errdefer moe_gu_dedup.deinit();
        var moe_di_dedup = try Pipeline.init(device, &library, "qwen4_moe_down_inject_dedup_h8");
        errdefer moe_di_dedup.deinit();
        var moe_bs = try Pipeline.init(device, &library, "qwen4_moe_bucket_sort");
        errdefer moe_bs.deinit();
        var moe_gx = try Pipeline.init(device, &library, "qwen4_moe_gather_x_i8");
        errdefer moe_gx.deinit();

        const supports_nax = device.info.supports_apple10 and device.info.supports_metal4;
        var moe_grp_gu_nax: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_moe_grouped_gate_up_silu_w8a8_nax") catch null
        else
            null;
        errdefer if (moe_grp_gu_nax) |*p| p.deinit();
        var moe_grp_dn_nax: ?Pipeline = if (supports_nax)
            Pipeline.init(device, &library, "qwen4_moe_grouped_down_w8a8_nax") catch null
        else
            null;
        errdefer if (moe_grp_dn_nax) |*p| p.deinit();

        var moe_grp_gu = try Pipeline.init(device, &library, "qwen4_moe_grouped_gate_up_silu_h8");
        errdefer moe_grp_gu.deinit();
        var moe_grp_dn = try Pipeline.init(device, &library, "qwen4_moe_grouped_down_h8");
        errdefer moe_grp_dn.deinit();
        var moe_gr = try Pipeline.init(device, &library, "qwen4_moe_gather_reduce");
        errdefer moe_gr.deinit();

        var qsa_pq = try Pipeline.init(device, &library, "qwen4_qsa_prep_q_bf16");
        errdefer qsa_pq.deinit();
        var qsa_pk = try Pipeline.init(device, &library, "qwen4_qsa_prep_k_bf16");
        errdefer qsa_pk.deinit();
        var qsa_ip = try Pipeline.init(device, &library, "qwen4_qsa_indexer_prep");
        errdefer qsa_ip.deinit();
        var qsa_ubk = try Pipeline.init(device, &library, "qwen4_qsa_update_block_keys");
        errdefer qsa_ubk.deinit();
        var qsa_sb = try Pipeline.init(device, &library, "qwen4_qsa_score_blocks");
        errdefer qsa_sb.deinit();
        var qsa_st = try Pipeline.init(device, &library, "qwen4_qsa_select_topk");
        errdefer qsa_st.deinit();
        var qsa_sf32 = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_f32");
        errdefer qsa_sf32.deinit();
        var qsa_si8 = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_i8");
        errdefer qsa_si8.deinit();
        var qsa_sm = try Pipeline.init(device, &library, "qwen4_qsa_sdpa_splitk_merge");
        errdefer qsa_sm.deinit();
        var mtp_c = try Pipeline.init(device, &library, "qwen4_mtp_combine");
        errdefer mtp_c.deinit();

        return .{
            .library = library,
            .a8g64_to_hint8_b256 = a8g64_to_hint8,
            .bf16_to_hint8_b256 = bf16_to_hint8,
            .embed_tile_a8g64 = embed_tile,
            .embed_tile_multimodal_a8g64 = embed_tile_mm,
            .group_rmsnorm_bf16 = group_rms,
            .group_rmsnorm_rotate_h8_bf16 = group_rms_rot,
            .group_rmsnorm_fwht_i8_bf16 = group_rms_i8,
            .hc_down_act_h8_mv = hc_down_mv,
            .hc_down_act_h8_smallm = hc_down_sm,
            .hc_up_mix_h8_mv = hc_up_mv,
            .hc_up_mix_h8_smallm = hc_up_sm,
            .hc_down_act = hc_down_act,
            .hc_mix_reduce = hc_mix,
            .hc_inject = hc_inj,
            .h8_mv_hc_inject = mv_inj,
            .h8_smallm_hc_inject = sm_inj,
            .ple_gate = ple_g,
            .ple_dilated_conv1d_add = ple_c,
            .gdn_rms_norm_gated_bf16 = gdn_norm,
            .attn_sigmoid_gate = attn_sg,
            .moe_router_proj_bf16 = moe_rp,
            .moe_router_topk_select = moe_rt,
            .moe_gate_up_silu_h8 = moe_gu,
            .moe_down_inject_h8 = moe_di,
            .moe_smallm_dedup = moe_dedup,
            .moe_gate_up_silu_dedup_h8 = moe_gu_dedup,
            .moe_down_inject_dedup_h8 = moe_di_dedup,
            .moe_bucket_sort = moe_bs,
            .moe_gather_x_i8 = moe_gx,
            .moe_grouped_gate_up_silu_w8a8_nax = moe_grp_gu_nax,
            .moe_grouped_down_w8a8_nax = moe_grp_dn_nax,
            .moe_grouped_gate_up_silu_h8 = moe_grp_gu,
            .moe_grouped_down_h8 = moe_grp_dn,
            .moe_gather_reduce = moe_gr,
            .qsa_prep_q_bf16 = qsa_pq,
            .qsa_prep_k_bf16 = qsa_pk,
            .qsa_indexer_prep = qsa_ip,
            .qsa_update_block_keys = qsa_ubk,
            .qsa_score_blocks = qsa_sb,
            .qsa_select_topk = qsa_st,
            .qsa_sdpa_splitk_f32 = qsa_sf32,
            .qsa_sdpa_splitk_i8 = qsa_si8,
            .qsa_sdpa_splitk_merge = qsa_sm,
            .mtp_combine = mtp_c,
            .has_nax = supports_nax and moe_grp_gu_nax != null and moe_grp_dn_nax != null,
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
        self.moe_grouped_down_h8.deinit();
        self.moe_grouped_gate_up_silu_h8.deinit();
        if (self.moe_grouped_down_w8a8_nax) |*p| p.deinit();
        if (self.moe_grouped_gate_up_silu_w8a8_nax) |*p| p.deinit();
        self.moe_gather_x_i8.deinit();
        self.moe_bucket_sort.deinit();
        self.moe_down_inject_dedup_h8.deinit();
        self.moe_gate_up_silu_dedup_h8.deinit();
        self.moe_smallm_dedup.deinit();
        self.moe_down_inject_h8.deinit();
        self.moe_gate_up_silu_h8.deinit();
        self.moe_router_topk_select.deinit();
        self.moe_router_proj_bf16.deinit();
        self.attn_sigmoid_gate.deinit();
        self.gdn_rms_norm_gated_bf16.deinit();
        self.ple_dilated_conv1d_add.deinit();
        self.ple_gate.deinit();
        self.h8_smallm_hc_inject.deinit();
        self.h8_mv_hc_inject.deinit();
        self.hc_inject.deinit();
        self.hc_mix_reduce.deinit();
        self.hc_down_act.deinit();
        self.hc_up_mix_h8_smallm.deinit();
        self.hc_up_mix_h8_mv.deinit();
        self.hc_down_act_h8_smallm.deinit();
        self.hc_down_act_h8_mv.deinit();
        self.group_rmsnorm_fwht_i8_bf16.deinit();
        self.group_rmsnorm_rotate_h8_bf16.deinit();
        self.group_rmsnorm_bf16.deinit();
        self.embed_tile_multimodal_a8g64.deinit();
        self.embed_tile_a8g64.deinit();
        self.bf16_to_hint8_b256.deinit();
        self.a8g64_to_hint8_b256.deinit();
        self.library.deinit();
    }

    pub fn encodeConvertA8G64ToHint8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        src_w: BufferSlice,
        src_s: BufferSlice,
        src_b: BufferSlice,
        dst_w: BufferSlice,
        dst_s: BufferSlice,
        num_experts: usize,
        rows_per_expert: usize,
        cols: usize,
    ) MetalError!void {
        const total_rows = num_experts * rows_per_expert;
        const num_blocks = cols / config_mod.HINT8_BLOCK_SIZE;
        const params = ConvertHint8Params{
            .num_experts = @intCast(num_experts),
            .rows_per_expert = @intCast(rows_per_expert),
            .cols = @intCast(cols),
            .num_blocks = @intCast(num_blocks),
            .groups = @intCast(cols / config_mod.AFFINE_GROUP_SIZE),
            .seed = config_mod.HINT8_SEED,
        };
        try enc.dispatchThreadgroups(
            &self.a8g64_to_hint8_b256,
            .{ @intCast(num_blocks), @intCast((total_rows + 3) / 4), 1 },
            .{ 128, 1, 1 },
            &.{ src_w.binding(0), src_s.binding(1), src_b.binding(2), dst_w.binding(3), dst_s.binding(4) },
            &.{BytesBinding.fromValue(ConvertHint8Params, &params, 5)},
        );
    }

    pub fn encodeConvertBf16ToHint8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        src_bf16: BufferSlice,
        dst_w: BufferSlice,
        dst_s: BufferSlice,
        num_experts: usize,
        rows_per_expert: usize,
        cols: usize,
    ) MetalError!void {
        const total_rows = num_experts * rows_per_expert;
        const num_blocks = cols / config_mod.HINT8_BLOCK_SIZE;
        const params = ConvertHint8Params{
            .num_experts = @intCast(num_experts),
            .rows_per_expert = @intCast(rows_per_expert),
            .cols = @intCast(cols),
            .num_blocks = @intCast(num_blocks),
            .groups = @intCast(cols / config_mod.AFFINE_GROUP_SIZE),
            .seed = config_mod.HINT8_SEED,
        };
        try enc.dispatchThreadgroups(
            &self.bf16_to_hint8_b256,
            .{ @intCast(num_blocks), @intCast((total_rows + 3) / 4), 1 },
            .{ 128, 1, 1 },
            &.{ src_bf16.binding(0), dst_w.binding(1), dst_s.binding(2) },
            &.{BytesBinding.fromValue(ConvertHint8Params, &params, 3)},
        );
    }

    pub fn encodeEmbedTile(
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
        const tg_x: u64 = @min(@as(u64, @intCast(d)), 256);
        try enc.dispatchThreads(
            &self.embed_tile_a8g64,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ tokens.binding(0), w.binding(1), scales.binding(2), biases.binding(3), out.binding(4) },
            &.{BytesBinding.fromValue(EmbedTileParams, &params, 5)},
        );
    }

    pub fn encodeEmbedTileMultimodal(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        tokens: BufferSlice,
        img_slots: BufferSlice,
        img_embeds: BufferSlice,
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
        const tg_x: u64 = @min(@as(u64, @intCast(d)), 256);
        try enc.dispatchThreads(
            &self.embed_tile_multimodal_a8g64,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{
                tokens.binding(0),
                img_slots.binding(1),
                img_embeds.binding(2),
                w.binding(3),
                scales.binding(4),
                biases.binding(5),
                out.binding(6),
            },
            &.{BytesBinding.fromValue(EmbedTileParams, &params, 7)},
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
        const tg_x: u64 = @min(@as(u64, 256), @max(@as(u64, 32), @as(u64, @intCast(group_size / 4))));
        try enc.dispatchThreadgroups(
            &self.group_rmsnorm_bf16,
            .{ @intCast(groups), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ x.binding(0), weight.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(GroupRmsNormParams, &params, 3)},
        );
    }

    pub fn encodeGroupRmsNormRotateH8Bf16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        weight: BufferSlice,
        out_normed: BufferSlice,
        out_rot: BufferSlice,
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
        const blocks = group_size / config_mod.HINT8_BLOCK_SIZE;
        const sgs: u64 = @min(@as(u64, 8), @max(@as(u64, 1), @as(u64, @intCast(blocks))));
        try enc.dispatchThreadgroups(
            &self.group_rmsnorm_rotate_h8_bf16,
            .{ @intCast(groups), @intCast(seq_len), 1 },
            .{ sgs * 32, 1, 1 },
            &.{ x.binding(0), weight.binding(1), out_normed.binding(2), out_rot.binding(3) },
            &.{BytesBinding.fromValue(GroupRmsNormParams, &params, 4)},
        );
    }

    pub fn encodeGroupRmsNormFwhtI8Bf16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        weight: BufferSlice,
        out_normed: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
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
        const blocks = group_size / config_mod.HINT8_BLOCK_SIZE;
        const sgs: u64 = @min(@as(u64, 8), @max(@as(u64, 1), @as(u64, @intCast(blocks))));
        try enc.dispatchThreadgroups(
            &self.group_rmsnorm_fwht_i8_bf16,
            .{ @intCast(groups), @intCast(seq_len), 1 },
            .{ sgs * 32, 1, 1 },
            &.{ x.binding(0), weight.binding(1), out_normed.binding(2), out_i8.binding(3), out_scales.binding(4) },
            &.{BytesBinding.fromValue(GroupRmsNormParams, &params, 5)},
        );
    }

    pub fn encodeHcDownActH8Mv(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        normed_rot: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        low_out: BufferSlice,
        inject_out: BufferSlice,
        down_rows: usize,
        hc_dim: usize,
        lowrank: usize,
        hc_count: usize,
        use_combine: bool,
    ) MetalError!void {
        const params = HcDownMvParams{
            .down_rows = @intCast(down_rows),
            .hc_dim = @intCast(hc_dim),
            .num_blocks = @intCast(hc_dim / config_mod.HINT8_BLOCK_SIZE),
            .lowrank = @intCast(lowrank),
            .hc_count = @intCast(hc_count),
            .use_combine = if (use_combine) 1 else 0,
            .m = 1,
        };
        try enc.dispatchThreadgroups(
            &self.hc_down_act_h8_mv,
            .{ @intCast((down_rows + 7) / 8), 1, 1 },
            .{ 128, 1, 1 },
            &.{ normed_rot.binding(0), w.binding(1), scales.binding(2), low_out.binding(3), inject_out.binding(4) },
            &.{BytesBinding.fromValue(HcDownMvParams, &params, 5)},
        );
    }

    pub fn encodeHcDownActH8SmallM(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        normed_rot: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        low_out: BufferSlice,
        inject_out: BufferSlice,
        m: usize,
        down_rows: usize,
        hc_dim: usize,
        lowrank: usize,
        hc_count: usize,
        use_combine: bool,
    ) MetalError!void {
        const params = HcDownMvParams{
            .down_rows = @intCast(down_rows),
            .hc_dim = @intCast(hc_dim),
            .num_blocks = @intCast(hc_dim / config_mod.HINT8_BLOCK_SIZE),
            .lowrank = @intCast(lowrank),
            .hc_count = @intCast(hc_count),
            .use_combine = if (use_combine) 1 else 0,
            .m = @intCast(m),
        };
        try enc.dispatchThreadgroups(
            &self.hc_down_act_h8_smallm,
            .{ @intCast((down_rows + 3) / 4), 1, 1 },
            .{ 128, 1, 1 },
            &.{ normed_rot.binding(0), w.binding(1), scales.binding(2), low_out.binding(3), inject_out.binding(4) },
            &.{BytesBinding.fromValue(HcDownMvParams, &params, 5)},
        );
    }

    pub fn encodeHcUpMixH8Mv(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        hc_low: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        normed: BufferSlice,
        mixed_out: BufferSlice,
        d: usize,
        lowrank: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = HcUpMixMvParams{
            .d = @intCast(d),
            .lowrank = @intCast(lowrank),
            .num_blocks = @intCast(lowrank / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
            .m = 1,
        };
        try enc.dispatchThreadgroups(
            &self.hc_up_mix_h8_mv,
            .{ @intCast((d + 3) / 4), 1, 1 },
            .{ 128, 1, 1 },
            &.{ hc_low.binding(0), w_up.binding(1), s_up.binding(2), normed.binding(3), mixed_out.binding(4) },
            &.{BytesBinding.fromValue(HcUpMixMvParams, &params, 5)},
        );
    }

    pub fn encodeHcUpMixH8SmallM(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        hc_low: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        normed: BufferSlice,
        mixed_out: BufferSlice,
        m: usize,
        d: usize,
        lowrank: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = HcUpMixMvParams{
            .d = @intCast(d),
            .lowrank = @intCast(lowrank),
            .num_blocks = @intCast(lowrank / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
            .m = @intCast(m),
        };
        try enc.dispatchThreadgroups(
            &self.hc_up_mix_h8_smallm,
            .{ @intCast((d + 3) / 4), 1, 1 },
            .{ 128, 1, 1 },
            &.{ hc_low.binding(0), w_up.binding(1), s_up.binding(2), normed.binding(3), mixed_out.binding(4) },
            &.{BytesBinding.fromValue(HcUpMixMvParams, &params, 5)},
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
        const down_dim = lowrank + (if (use_combine) hc_count else 0);
        const params = HcDownActParams{
            .seq_len = @intCast(seq_len),
            .lowrank = @intCast(lowrank),
            .hc_count = @intCast(hc_count),
            .use_combine = if (use_combine) 1 else 0,
        };
        const tg_x: u64 = @min(@as(u64, @intCast(down_dim)), 256);
        try enc.dispatchThreads(
            &self.hc_down_act,
            .{ @intCast(down_dim), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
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
        const tg_x: u64 = @min(@as(u64, @intCast(d)), 256);
        try enc.dispatchThreads(
            &self.hc_mix_reduce,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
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
        const tg_x: u64 = @min(@as(u64, @intCast(d)), 256);
        try enc.dispatchThreads(
            &self.hc_inject,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ hyper.binding(0), sub.binding(1), inject.binding(2) },
            &.{BytesBinding.fromValue(HcMixParams, &params, 3)},
        );
    }

    pub fn encodeH8MvHcInject(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        n: usize,
        k: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MvHcInjectParams{
            .n = @intCast(n),
            .k = @intCast(k),
            .num_blocks = @intCast(k / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
            .m = 1,
        };
        try enc.dispatchThreadgroups(
            &self.h8_mv_hc_inject,
            .{ @intCast((n + 7) / 8), 1, 1 },
            .{ 128, 1, 1 },
            &.{ x_rot.binding(0), w.binding(1), scales.binding(2), hc_inject.binding(3), hyper.binding(4) },
            &.{BytesBinding.fromValue(MvHcInjectParams, &params, 5)},
        );
    }

    pub fn encodeH8SmallMHcInject(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        w: BufferSlice,
        scales: BufferSlice,
        hc_inject: BufferSlice,
        hyper: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
        hc_count: usize,
    ) MetalError!void {
        const params = MvHcInjectParams{
            .n = @intCast(n),
            .k = @intCast(k),
            .num_blocks = @intCast(k / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
            .m = @intCast(m),
        };
        try enc.dispatchThreadgroups(
            &self.h8_smallm_hc_inject,
            .{ @intCast((n + 3) / 4), 1, 1 },
            .{ 128, 1, 1 },
            &.{ x_rot.binding(0), w.binding(1), scales.binding(2), hc_inject.binding(3), hyper.binding(4) },
            &.{BytesBinding.fromValue(MvHcInjectParams, &params, 5)},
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
        const tg_x: u64 = @min(@as(u64, 256), @max(@as(u64, 32), @as(u64, @intCast(d))));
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
        const tg_x: u64 = @min(@as(u64, @intCast(hc_dim)), 256);
        try enc.dispatchThreads(
            &self.ple_dilated_conv1d_add,
            .{ @intCast(hc_dim), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ hyper.binding(0), gated.binding(1), conv_in.binding(2), conv_w.binding(3), conv_state.binding(4) },
            &.{BytesBinding.fromValue(PleConvParams, &params, 5)},
        );
    }

    pub fn encodeGdnRmsNormGatedBf16(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        z: BufferSlice,
        weight: BufferSlice,
        seq_len: usize,
        n_v: usize,
        dv: usize,
        use_silu: bool,
        eps: f32,
    ) MetalError!void {
        const params = GdnGateNormParams{
            .seq_len = @intCast(seq_len),
            .n_v = @intCast(n_v),
            .dv = @intCast(dv),
            .use_silu = if (use_silu) 1 else 0,
            .eps = eps,
        };
        try enc.dispatchThreadgroups(
            &self.gdn_rms_norm_gated_bf16,
            .{ @intCast(n_v), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ x.binding(0), z.binding(1), weight.binding(2) },
            &.{BytesBinding.fromValue(GdnGateNormParams, &params, 3)},
        );
    }

    pub fn encodeAttnSigmoidGate(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        attn_out: BufferSlice,
        gate: BufferSlice,
        count: usize,
    ) MetalError!void {
        const count_u32: u32 = @intCast(count);
        const tg_x: u64 = @min(@as(u64, @intCast(count)), 256);
        try enc.dispatchThreads(
            &self.attn_sigmoid_gate,
            .{ @intCast(count), 1, 1 },
            .{ tg_x, 1, 1 },
            &.{ attn_out.binding(0), gate.binding(1) },
            &.{BytesBinding.fromValue(u32, &count_u32, 2)},
        );
    }

    pub fn encodeMoeRouter(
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
        try enc.dispatchThreadgroups(
            &self.moe_router_proj_bf16,
            .{ @intCast((num_experts + 1 + 3) / 4), @intCast(m), 1 },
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

    pub fn encodeMoeGateUpSiluH8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        topk_idx: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        act_out: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroups(
            &self.moe_gate_up_silu_h8,
            .{ @intCast((moe_ff + 7) / 8), @intCast(top_k), @intCast(m) },
            .{ 128, 1, 1 },
            &.{
                x_rot.binding(0),
                topk_idx.binding(1),
                gate_w.binding(2),
                gate_s.binding(3),
                up_w.binding(4),
                up_s.binding(5),
                act_out.binding(6),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 7)},
        );
    }

    pub fn encodeMoeDownInjectH8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        moe_act_rot: BufferSlice,
        topk_idx: BufferSlice,
        topk_w: BufferSlice,
        down_w: BufferSlice,
        down_s: BufferSlice,
        sh_act_rot: BufferSlice,
        sh_gate: BufferSlice,
        sh_down_w: BufferSlice,
        sh_down_s: BufferSlice,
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
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = @intCast(shared_ff / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
        };
        try enc.dispatchThreadgroups(
            &self.moe_down_inject_h8,
            .{ @intCast((d + 7) / 8), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                moe_act_rot.binding(0),
                topk_idx.binding(1),
                topk_w.binding(2),
                down_w.binding(3),
                down_s.binding(4),
                sh_act_rot.binding(5),
                sh_gate.binding(6),
                sh_down_w.binding(7),
                sh_down_s.binding(8),
                hc_inject.binding(9),
                hyper.binding(10),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 11)},
        );
    }

    pub fn encodeMoeSmallMDedup(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        topk_idx: BufferSlice,
        unique_meta: BufferSlice,
        unique_masks: BufferSlice,
        m: usize,
        num_experts: usize,
        top_k: usize,
    ) MetalError!void {
        const params = MoeRouterParams{
            .m = @intCast(m),
            .d = 0,
            .num_experts = @intCast(num_experts),
            .top_k = @intCast(top_k),
        };
        try enc.dispatchThreadgroups(
            &self.moe_smallm_dedup,
            .{ 1, 1, 1 },
            .{ 32, 1, 1 },
            &.{ topk_idx.binding(0), unique_meta.binding(1), unique_masks.binding(2) },
            &.{BytesBinding.fromValue(MoeRouterParams, &params, 3)},
        );
    }

    pub fn encodeMoeGateUpSiluDedupH8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        unique_meta: BufferSlice,
        unique_masks: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        act_out: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroups(
            &self.moe_gate_up_silu_dedup_h8,
            .{ @intCast((moe_ff + 7) / 8), @intCast(m * top_k), 1 },
            .{ 128, 1, 1 },
            &.{
                x_rot.binding(0),
                unique_meta.binding(1),
                unique_masks.binding(2),
                gate_w.binding(3),
                gate_s.binding(4),
                up_w.binding(5),
                up_s.binding(6),
                act_out.binding(7),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 8)},
        );
    }

    pub fn encodeMoeDownInjectDedupH8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        moe_act_rot: BufferSlice,
        unique_meta: BufferSlice,
        unique_masks: BufferSlice,
        topk_w: BufferSlice,
        down_w: BufferSlice,
        down_s: BufferSlice,
        sh_act_rot: BufferSlice,
        sh_gate: BufferSlice,
        sh_down_w: BufferSlice,
        sh_down_s: BufferSlice,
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
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = @intCast(shared_ff / config_mod.HINT8_BLOCK_SIZE),
            .hc_count = @intCast(hc_count),
        };
        try enc.dispatchThreadgroups(
            &self.moe_down_inject_dedup_h8,
            .{ @intCast((d + 7) / 8), 1, 1 },
            .{ 128, 1, 1 },
            &.{
                moe_act_rot.binding(0),
                unique_meta.binding(1),
                unique_masks.binding(2),
                topk_w.binding(3),
                down_w.binding(4),
                down_s.binding(5),
                sh_act_rot.binding(6),
                sh_gate.binding(7),
                sh_down_w.binding(8),
                sh_down_s.binding(9),
                hc_inject.binding(10),
                hyper.binding(11),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 12)},
        );
    }

    pub fn encodeMoeBucketSort(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        topk_idx: BufferSlice,
        exp_offsets: BufferSlice,
        sorted_slots: BufferSlice,
        slot_to_sorted: BufferSlice,
        m: usize,
        num_experts: usize,
        top_k: usize,
    ) MetalError!void {
        const params = MoeRouterParams{
            .m = @intCast(m),
            .d = 0,
            .num_experts = @intCast(num_experts),
            .top_k = @intCast(top_k),
        };
        try enc.dispatchThreadgroups(
            &self.moe_bucket_sort,
            .{ 1, 1, 1 },
            .{ 256, 1, 1 },
            &.{ topk_idx.binding(0), exp_offsets.binding(1), sorted_slots.binding(2), slot_to_sorted.binding(3) },
            &.{BytesBinding.fromValue(MoeRouterParams, &params, 4)},
        );
    }

    pub fn encodeMoeGatherXI8(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        sorted_slots: BufferSlice,
        sorted_x_i8: BufferSlice,
        sorted_x_scales: BufferSlice,
        m: usize,
        d: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = 0,
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = 0,
            .sh_ff_blocks = 0,
        };
        const d16 = d / 16;
        const tg_x: u64 = @min(@as(u64, @intCast(d16)), 128);
        try enc.dispatchThreads(
            &self.moe_gather_x_i8,
            .{ @intCast(d16), @intCast(m * top_k), 1 },
            .{ tg_x, 1, 1 },
            &.{
                x_i8.binding(0),
                x_scales.binding(1),
                sorted_slots.binding(2),
                sorted_x_i8.binding(3),
                sorted_x_scales.binding(4),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 5)},
        );
    }

    pub fn encodeMoeGroupedGateUpSiluW8A8Nax(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sorted_x_i8: BufferSlice,
        sorted_x_scales: BufferSlice,
        exp_offsets: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        sorted_act: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const pipe = &(self.moe_grouped_gate_up_silu_w8a8_nax orelse return error.Metal4Unavailable);
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((moe_ff + 127) / 128), @intCast(num_experts), 1 },
            .{ 128, 1, 1 },
            &.{
                sorted_x_i8.binding(0),
                sorted_x_scales.binding(1),
                exp_offsets.binding(2),
                gate_w.binding(3),
                gate_s.binding(4),
                up_w.binding(5),
                up_s.binding(6),
                sorted_act.binding(7),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 8)},
        );
    }

    pub fn encodeMoeGroupedDownW8A8Nax(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sorted_act_i8: BufferSlice,
        sorted_act_scales: BufferSlice,
        exp_offsets: BufferSlice,
        down_w: BufferSlice,
        down_s: BufferSlice,
        sorted_down: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const pipe = &(self.moe_grouped_down_w8a8_nax orelse return error.Metal4Unavailable);
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast((d + 127) / 128), @intCast(num_experts), 1 },
            .{ 128, 1, 1 },
            &.{
                sorted_act_i8.binding(0),
                sorted_act_scales.binding(1),
                exp_offsets.binding(2),
                down_w.binding(3),
                down_s.binding(4),
                sorted_down.binding(5),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 6)},
        );
    }

    pub fn encodeMoeGroupedGateUpSiluH8Fallback(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        x_rot: BufferSlice,
        exp_offsets: BufferSlice,
        sorted_slots: BufferSlice,
        gate_w: BufferSlice,
        gate_s: BufferSlice,
        up_w: BufferSlice,
        up_s: BufferSlice,
        sorted_act: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroups(
            &self.moe_grouped_gate_up_silu_h8,
            .{ @intCast((moe_ff + 3) / 4), @intCast(num_experts), 1 },
            .{ 128, 1, 1 },
            &.{
                x_rot.binding(0),
                exp_offsets.binding(1),
                sorted_slots.binding(2),
                gate_w.binding(3),
                gate_s.binding(4),
                up_w.binding(5),
                up_s.binding(6),
                sorted_act.binding(7),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 8)},
        );
    }

    pub fn encodeMoeGroupedDownH8Fallback(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sorted_act_rot: BufferSlice,
        exp_offsets: BufferSlice,
        down_w: BufferSlice,
        down_s: BufferSlice,
        sorted_down: BufferSlice,
        m: usize,
        d: usize,
        moe_ff: usize,
        top_k: usize,
        num_experts: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = @intCast(moe_ff),
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .d_blocks = @intCast(d / config_mod.HINT8_BLOCK_SIZE),
            .ff_blocks = @intCast(moe_ff / config_mod.HINT8_BLOCK_SIZE),
            .sh_ff_blocks = 0,
        };
        try enc.dispatchThreadgroups(
            &self.moe_grouped_down_h8,
            .{ @intCast((d + 3) / 4), @intCast(num_experts), 1 },
            .{ 128, 1, 1 },
            &.{
                sorted_act_rot.binding(0),
                exp_offsets.binding(1),
                down_w.binding(2),
                down_s.binding(3),
                sorted_down.binding(4),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 5)},
        );
    }

    pub fn encodeMoeGatherReduce(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        sorted_down: BufferSlice,
        slot_to_sorted: BufferSlice,
        topk_w: BufferSlice,
        sh_down_out: BufferSlice,
        sh_gate: BufferSlice,
        out: BufferSlice,
        m: usize,
        d: usize,
        top_k: usize,
    ) MetalError!void {
        const params = MoeExpertParams{
            .m = @intCast(m),
            .d = @intCast(d),
            .moe_ff = 0,
            .shared_ff = 0,
            .top_k = @intCast(top_k),
            .num_experts = 0,
            .d_blocks = 0,
            .ff_blocks = 0,
            .sh_ff_blocks = 0,
        };
        const tg_x: u64 = @min(@as(u64, @intCast(d)), 256);
        try enc.dispatchThreads(
            &self.moe_gather_reduce,
            .{ @intCast(d), @intCast(m), 1 },
            .{ tg_x, 1, 1 },
            &.{
                sorted_down.binding(0),
                slot_to_sorted.binding(1),
                topk_w.binding(2),
                sh_down_out.binding(3),
                sh_gate.binding(4),
                out.binding(5),
            },
            &.{BytesBinding.fromValue(MoeExpertParams, &params, 6)},
        );
    }

    pub fn encodeQsaPrepQ(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q_gate: BufferSlice,
        q_norm: BufferSlice,
        q_out: BufferSlice,
        gate_out: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
        eps: f32,
        mrope: MropeSpec,
    ) MetalError!void {
        const params = QsaPrepParams{
            .seq_len = @intCast(seq_len),
            .n_heads = @intCast(n_heads),
            .n_kv_heads = 0,
            .head_dim = @intCast(head_dim),
            .rotary_dim = @intCast(rotary_dim),
            .pos_offset = @intCast(pos_offset),
            .rope_theta = rope_theta,
            .eps = eps,
            .use_mrope = if (mrope.pos_thw != null) 1 else 0,
            .mrope_interleaved = if (mrope.interleaved) 1 else 0,
            .mrope_sec_t = @intCast(mrope.section[0]),
            .mrope_sec_h = @intCast(mrope.section[1]),
            .mrope_sec_w = @intCast(mrope.section[2]),
        };
        const pos_slice = mrope.pos_thw orelse q_out;
        try enc.dispatchThreadgroups(
            &self.qsa_prep_q_bf16,
            .{ @intCast(n_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ q_gate.binding(0), q_norm.binding(1), q_out.binding(2), gate_out.binding(3), pos_slice.binding(4) },
            &.{BytesBinding.fromValue(QsaPrepParams, &params, 5)},
        );
    }

    pub fn encodeQsaPrepK(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        k: BufferSlice,
        k_norm: BufferSlice,
        seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_theta: f32,
        eps: f32,
        mrope: MropeSpec,
    ) MetalError!void {
        const params = QsaPrepParams{
            .seq_len = @intCast(seq_len),
            .n_heads = 0,
            .n_kv_heads = @intCast(n_kv_heads),
            .head_dim = @intCast(head_dim),
            .rotary_dim = @intCast(rotary_dim),
            .pos_offset = @intCast(pos_offset),
            .rope_theta = rope_theta,
            .eps = eps,
            .use_mrope = if (mrope.pos_thw != null) 1 else 0,
            .mrope_interleaved = if (mrope.interleaved) 1 else 0,
            .mrope_sec_t = @intCast(mrope.section[0]),
            .mrope_sec_h = @intCast(mrope.section[1]),
            .mrope_sec_w = @intCast(mrope.section[2]),
        };
        const pos_slice = mrope.pos_thw orelse k;
        try enc.dispatchThreadgroups(
            &self.qsa_prep_k_bf16,
            .{ @intCast(n_kv_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ k.binding(0), k_norm.binding(1), pos_slice.binding(2) },
            &.{BytesBinding.fromValue(QsaPrepParams, &params, 3)},
        );
    }

    pub fn encodeQsaIndexerPrep(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        idx_qk: BufferSlice,
        q_norm: BufferSlice,
        iq_out: BufferSlice,
        raw_k_cache: BufferSlice,
        seq_len: usize,
        idx_n_heads: usize,
        idx_head_dim: usize,
        rotary_dim: usize,
        pos_offset: usize,
        rope_pos_offset: usize,
        rope_theta: f32,
        eps: f32,
        mrope: MropeSpec,
    ) MetalError!void {
        const params = QsaIndexerParams{
            .seq_len = @intCast(seq_len),
            .idx_n_heads = @intCast(idx_n_heads),
            .idx_head_dim = @intCast(idx_head_dim),
            .rotary_dim = @intCast(rotary_dim),
            .compress_ratio = 0,
            .block_topk = 0,
            .pos_offset = @intCast(pos_offset),
            .kv_len = 0,
            .first_blk = 0,
            .num_new_blks = 0,
            .rope_theta = rope_theta,
            .eps = eps,
            .rope_pos_offset = @intCast(rope_pos_offset),
            .use_mrope = if (mrope.pos_thw != null) 1 else 0,
            .mrope_interleaved = if (mrope.interleaved) 1 else 0,
            .mrope_sec_t = @intCast(mrope.section[0]),
            .mrope_sec_h = @intCast(mrope.section[1]),
            .mrope_sec_w = @intCast(mrope.section[2]),
        };
        const pos_slice = mrope.pos_thw orelse iq_out;
        try enc.dispatchThreadgroups(
            &self.qsa_indexer_prep,
            .{ @intCast(idx_n_heads + 1), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ idx_qk.binding(0), q_norm.binding(1), iq_out.binding(2), raw_k_cache.binding(3), pos_slice.binding(4) },
            &.{BytesBinding.fromValue(QsaIndexerParams, &params, 5)},
        );
    }

    pub fn encodeQsaUpdateBlockKeys(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        raw_k_cache: BufferSlice,
        k_norm: BufferSlice,
        block_k_cache: BufferSlice,
        idx_head_dim: usize,
        rotary_dim: usize,
        compress_ratio: usize,
        first_blk: usize,
        num_new_blks: usize,
        rope_theta: f32,
        eps: f32,
    ) MetalError!void {
        if (num_new_blks == 0) return;
        const params = QsaIndexerParams{
            .seq_len = 0,
            .idx_n_heads = 0,
            .idx_head_dim = @intCast(idx_head_dim),
            .rotary_dim = @intCast(rotary_dim),
            .compress_ratio = @intCast(compress_ratio),
            .block_topk = 0,
            .pos_offset = 0,
            .kv_len = 0,
            .first_blk = @intCast(first_blk),
            .num_new_blks = @intCast(num_new_blks),
            .rope_theta = rope_theta,
            .eps = eps,
        };
        try enc.dispatchThreadgroups(
            &self.qsa_update_block_keys,
            .{ @intCast(num_new_blks), 1, 1 },
            .{ 32, 1, 1 },
            &.{ raw_k_cache.binding(0), k_norm.binding(1), block_k_cache.binding(2) },
            &.{BytesBinding.fromValue(QsaIndexerParams, &params, 3)},
        );
    }

    pub fn encodeQsaScoreAndSelect(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        iq: BufferSlice,
        block_k_cache: BufferSlice,
        scores_buf: BufferSlice,
        sel_blocks: BufferSlice,
        num_selected: BufferSlice,
        seq_len: usize,
        idx_n_heads: usize,
        idx_head_dim: usize,
        compress_ratio: usize,
        block_topk: usize,
        pos_offset: usize,
        kv_len: usize,
    ) MetalError!void {
        const max_complete = kv_len / compress_ratio;
        const params = QsaIndexerParams{
            .seq_len = @intCast(seq_len),
            .idx_n_heads = @intCast(idx_n_heads),
            .idx_head_dim = @intCast(idx_head_dim),
            .rotary_dim = 0,
            .compress_ratio = @intCast(compress_ratio),
            .block_topk = @intCast(block_topk),
            .pos_offset = @intCast(pos_offset),
            .kv_len = @intCast(kv_len),
            .first_blk = 0,
            .num_new_blks = 0,
            .rope_theta = 0.0,
            .eps = 0.0,
        };
        if (max_complete > 0) {
            try enc.dispatchThreadgroups(
                &self.qsa_score_blocks,
                .{ @intCast((max_complete + 3) / 4), @intCast(seq_len), 1 },
                .{ 128, 1, 1 },
                &.{ iq.binding(0), block_k_cache.binding(1), scores_buf.binding(2) },
                &.{BytesBinding.fromValue(QsaIndexerParams, &params, 3)},
            );
            enc.memoryBarrier();
        }
        try enc.dispatchThreadgroups(
            &self.qsa_select_topk,
            .{ @intCast(seq_len), 1, 1 },
            .{ 256, 1, 1 },
            &.{ scores_buf.binding(0), sel_blocks.binding(1), num_selected.binding(2) },
            &.{BytesBinding.fromValue(QsaIndexerParams, &params, 3)},
        );
    }

    pub fn encodeQsaSdpaSplitK(
        self: *const Qwen4KernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: ?BufferSlice,
        v_scales: ?BufferSlice,
        sel_blocks: BufferSlice,
        num_selected: BufferSlice,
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
        if (k_scales != null and v_scales != null) {
            try enc.dispatchThreadgroups(
                &self.qsa_sdpa_splitk_i8,
                .{ @intCast(n_heads), @intCast(num_splits), @intCast(q_len) },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    k_scales.?.binding(3),
                    v_scales.?.binding(4),
                    sel_blocks.binding(5),
                    num_selected.binding(6),
                    partial_out.binding(7),
                    partial_ml.binding(8),
                },
                &.{BytesBinding.fromValue(QsaSdpaParams, &params, 9)},
            );
        } else {
            try enc.dispatchThreadgroups(
                &self.qsa_sdpa_splitk_f32,
                .{ @intCast(n_heads), @intCast(num_splits), @intCast(q_len) },
                .{ 128, 1, 1 },
                &.{
                    q.binding(0),
                    k_cache.binding(1),
                    v_cache.binding(2),
                    sel_blocks.binding(3),
                    num_selected.binding(4),
                    partial_out.binding(5),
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
        const tg_x: u64 = @min(@as(u64, @intCast(d)), 256);
        try enc.dispatchThreads(
            &self.mtp_combine,
            .{ @intCast(d), @intCast(seq_len), 1 },
            .{ tg_x, 1, 1 },
            &.{ fc_hid.binding(0), fc_emb.binding(1), hyper_out.binding(2) },
            &.{BytesBinding.fromValue(HcMixParams, &params, 3)},
        );
    }
};
