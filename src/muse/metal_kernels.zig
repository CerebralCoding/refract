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

pub const MUSE_GLIMMER_METALLIB_BYTES: []const u8 = @embedFile("muse_glimmer_metallib");

const MuseEmbedParams = extern struct {
    seq_len: u32,
    hidden_size: u32,
    groups: u32,
    eps: f32,
};

const MuseScatterParams = extern struct {
    num_slots: u32,
    hidden_size: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const MuseQkRopeKvParams = extern struct {
    seq_len: u32,
    start_pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_cap: u32,
    is_sliding: u32,
    kv_fmt: u32,
    rms_eps: f32,
    qk_scale: f32,
    rope_theta: f32,
    kv_cap_mask: u32 = 0,
};

const MuseSdpaParams = extern struct {
    seq_len: u32,
    start_pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_cap: u32,
    sliding_window: u32,
    kv_fmt: u32,
    num_splits: u32,
    inv_sqrt_hd: f32,
    kv_cap_mask: u32 = 0,
    _pad1: u32 = 0,
};

const MuseW8A8NarrowParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
    num_k128: u32,
    flags: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

const MuseW8A8NarrowStacked4Params = extern struct {
    m: u32,
    k: u32,
    num_k128: u32,
    num_slices: u32,
    slice_rows: [4]u32,
    scale_offsets: [4]u32,
    out_mode: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

const MuseSiluFwhtParams = extern struct {
    seq_len: u32,
    dim: u32,
    num_blocks: u32,
    seed: u32,
};

const MusePostNormParams = extern struct {
    seq_len: u32,
    hidden_size: u32,
    eps: f32,
    _pad0: u32 = 0,
};

const MuseReduceGateFwhtParams = extern struct {
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    num_splits: u32,
    q_dim: u32,
    num_blocks: u32,
    seed: u32,
    _pad0: u32 = 0,
};

const MuseFusedPostPreNormParams = extern struct {
    seq_len: u32,
    hidden_size: u32,
    num_blocks: u32,
    seed: u32,
    post_eps: f32,
    pre_eps: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const MuseArgmaxParams = extern struct {
    rows: u32,
    vocab_size: u32,
    num_splits: u32 = 1,
    _pad1: u32 = 0,
};

const MuseLogitPostParams = extern struct {
    count: u32,
    output_multiplier: f32,
    softcap: f32,
    _pad0: u32 = 0,
};

const MuseTapCopyParams = extern struct {
    seq_len: u32,
    hidden_size: u32,
    num_taps: u32,
    tap_idx: u32,
};

const MuseVisPatchParams = extern struct {
    num_patches: u32,
    patch_in: u32,
    dv: u32,
    gh: u32,
    gw: u32,
    pos_h: u32,
    pos_w: u32,
    use_ij: u32,
    ln_eps: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

const MuseVisLnParams = extern struct {
    rows: u32,
    dim: u32,
    eps: f32,
    _pad0: u32 = 0,
};

const MuseVisFusedLnFwhtParams = extern struct {
    rows: u32,
    dim: u32,
    num_blocks: u32,
    seed: u32,
    eps: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

const MuseVisRopeParams = extern struct {
    num_patches: u32,
    gw: u32,
    n_heads: u32,
    head_dim: u32,
    rope_theta: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

const MuseVisSdpaParams = extern struct {
    num_patches: u32,
    gh: u32,
    gw: u32,
    n_heads: u32,
    head_dim: u32,
    win_patches: u32,
    is_window: u32,
    inv_sqrt_hd: f32,
};

const MusePixelShuffleParams = extern struct {
    gh_m: u32,
    gw_m: u32,
    gw: u32,
    dv: u32,
    merge_size: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

const MuseConvertHint8Params = extern struct {
    rows: u32,
    cols: u32,
    num_blocks: u32,
    seed: u32,
};

pub const TOPK_SPLITV_MAX_K: usize = 64;
pub const TOPK_SPLITV_SPLITS: usize = 8;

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

const MuseApplyPenaltiesParams = extern struct {
    m: u32,
    vocab_size: u32,
    num_base: u32,
    num_draft: u32,
    rep_penalty: f32,
    pres_penalty: f32,
    freq_penalty: f32,
    _pad: u32 = 0,
};

const MuseTopKSplitVParams = extern struct {
    m: u32,
    vocab_size: u32,
    top_k: u32,
    num_splits: u32 = TOPK_SPLITV_SPLITS,
};

const MuseLmHeadArgmaxParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
    num_tiles_n: u32,
    flags: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

const MuseMlpGateUpSiluFwhtParams = extern struct {
    m: u32,
    ff: u32,
    k: u32,
    num_blocks: u32,
    scale_off_gate: u32,
    scale_off_up: u32,
    seed: u32,
    _pad0: u32 = 0,
};

const MuseTopKSplitVStatsParams = extern struct {
    m: u32,
    vocab_size: u32,
    top_k: u32,
    num_splits: u32 = TOPK_SPLITV_SPLITS,
    inv_temp: f32,
    output_mult: f32 = 0.0,
    softcap: f32 = 0.0,
    _pad0: u32 = 0,
};

fn checkedU32(val: usize) MetalError!u32 {
    return std.math.cast(u32, val) orelse error.InvalidThreadgroupSize;
}

fn divCeilU64(num: u64, den: u64) u64 {
    return (num + den - 1) / den;
}

fn pow2MaskU32(val: usize) u32 {
    if (val > 0 and (val & (val - 1)) == 0) {
        return std.math.cast(u32, val - 1) orelse 0;
    }
    return 0;
}

pub const MuseKernelLib = struct {
    library: Library,
    embed_a8g64_norm: Pipeline,
    scatter_vision_embeds: Pipeline,
    gather_rows_f32: Pipeline,
    qk_norm_rope_kv_write: Pipeline,
    qk_norm_rope_kv_write_q16: Pipeline,
    sdpa_splitk: Pipeline,
    sdpa_reduce: Pipeline,
    sdpa_nax_hd128_f32: ?Pipeline,
    sdpa_nax_hd128_i8: ?Pipeline,
    sdpa_nax_hd128_q4: ?Pipeline,
    sdpa_nax_hd128_prefill64_f32: ?Pipeline,
    sdpa_nax_hd128_prefill64_i8: ?Pipeline,
    sdpa_nax_hd128_prefill64_q4: ?Pipeline,
    sdpa_nax_hd128_prefill64x64_f32: ?Pipeline,
    sdpa_nax_hd128_prefill64x64_i8: ?Pipeline,
    sdpa_nax_hd128_prefill64x64_q4: ?Pipeline,
    sdpa_nax_hd128_splitk64x64_f32: ?Pipeline,
    sdpa_nax_hd128_splitk64x64_i8: ?Pipeline,
    sdpa_nax_hd128_splitk64x64_q4: ?Pipeline,
    sdpa_nax_hd128_splitk_f32: ?Pipeline,
    sdpa_nax_hd128_splitk_i8: ?Pipeline,
    sdpa_nax_hd128_splitk_q4: ?Pipeline,
    sdpa_nax_hd128_m1_splitk_f32: ?Pipeline,
    sdpa_nax_hd128_m1_splitk_i8: ?Pipeline,
    sdpa_nax_hd128_m1_splitk_q4: ?Pipeline,
    sdpa_nax_hd128_m1_splitk_4sg_f32: ?Pipeline,
    sdpa_nax_hd128_m1_splitk_4sg_i8: ?Pipeline,
    sdpa_nax_hd128_m1_splitk_4sg_q4: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_bk128_sg4: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_stacked4_bk128_sg4: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_16x32_bk64_sg8: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_32x32_bk64_sg8: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_64x32_bk128_sg8: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_stacked4_16x32_bk64_sg8: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_stacked4_32x32_bk64_sg8: ?Pipeline,
    matmul_i8_w8a8_nax_pc_narrow_stacked4_64x32_bk128_sg8: ?Pipeline,
    matmul_i8_w8a8_nax_pc_prefill_128x128_sg8: ?Pipeline,
    matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8: ?Pipeline,
    lm_head_argmax_splitk_16x32_sg8: ?Pipeline,
    lm_head_argmax_splitk_32x32_sg8: ?Pipeline,
    lm_head_argmax_splitk_64x32_sg8: ?Pipeline,
    mlp_gate_up_silu_fwht_rot_amax_64x256: ?Pipeline,
    quantize_f32_pc_from_block_amax: Pipeline,
    silu_mul_fwht_i8_pc: Pipeline,
    sdpa_reduce_gate_fwht_f32: Pipeline,
    sdpa_reduce_gate_fwht_i8_pc: Pipeline,
    post_norm_res_pre_norm_rot_f32: Pipeline,
    post_norm_res_pre_norm_i8_pc: Pipeline,
    argmax_rows_f32: Pipeline,
    argmax_rows_splitv_stage1_f32: Pipeline,
    argmax_rows_splitv_stage2_f32: Pipeline,
    argmax_reduce_partials_f32: Pipeline,
    post_norm_add_residual: Pipeline,
    logit_scale_softcap: Pipeline,
    copy_tap_hidden: Pipeline,
    vision_patch_pos_ln: Pipeline,
    vision_layernorm_f32: Pipeline,
    vision_ln_fwht_i8_pc: Pipeline,
    vision_add_ln_fwht_i8_pc: Pipeline,
    vision_gelu_fwht_i8_pc: Pipeline,
    vision_2d_rope_f32: Pipeline,
    vision_sdpa_f32: Pipeline,
    vision_sdpa_nax_hd96: ?Pipeline,
    vision_gelu_exact_f32: Pipeline,
    add_inplace_f32: Pipeline,
    vision_pixel_shuffle_f32: Pipeline,
    scaleless_rmsnorm_f32: Pipeline,
    convert_bf16_to_hint8_pc: Pipeline,
    apply_penalties_verify_f32: Pipeline,
    topk_splitv_stage1_f32: Pipeline,
    topk_splitv_stage2_f32: Pipeline,
    topk_splitv_stats_stage1_f32: Pipeline,
    topk_splitv_stats_stage2_f32: Pipeline,

    pub fn init(device: *Device) MetalError!MuseKernelLib {
        var lib = try device.loadLibraryFromData(MUSE_GLIMMER_METALLIB_BYTES);
        errdefer lib.deinit();

        var p_embed = try lib.createPipeline("muse_embed_a8g64_norm");
        errdefer p_embed.deinit();
        var p_scatter = try lib.createPipeline("muse_scatter_vision_embeds");
        errdefer p_scatter.deinit();
        var p_gather = try lib.createPipeline("muse_gather_rows_f32");
        errdefer p_gather.deinit();
        var p_qk = try lib.createPipeline("muse_qk_norm_rope_kv_write");
        errdefer p_qk.deinit();
        var p_qk16 = try lib.createPipeline("muse_qk_norm_rope_kv_write_q16");
        errdefer p_qk16.deinit();
        var p_splitk = try lib.createPipeline("muse_sdpa_splitk");
        errdefer p_splitk.deinit();
        var p_reduce = try lib.createPipeline("muse_sdpa_reduce");
        errdefer p_reduce.deinit();

        const supports_nax = device.info.supports_apple10 and device.info.supports_metal4;
        var p_nax_f32: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_f32") catch null else null;
        errdefer if (p_nax_f32) |*p| p.deinit();
        var p_nax_i8: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_i8") catch null else null;
        errdefer if (p_nax_i8) |*p| p.deinit();
        var p_nax_q4: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_q4") catch null else null;
        errdefer if (p_nax_q4) |*p| p.deinit();
        var p_nax_p64_f32: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_prefill64_f32") catch null else null;
        errdefer if (p_nax_p64_f32) |*p| p.deinit();
        var p_nax_p64_i8: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_prefill64_i8") catch null else null;
        errdefer if (p_nax_p64_i8) |*p| p.deinit();
        var p_nax_p64_q4: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_prefill64_q4") catch null else null;
        errdefer if (p_nax_p64_q4) |*p| p.deinit();
        var p_nax_p64x64_f32: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_prefill64x64_f32") catch null else null;
        errdefer if (p_nax_p64x64_f32) |*p| p.deinit();
        var p_nax_p64x64_i8: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_prefill64x64_i8") catch null else null;
        errdefer if (p_nax_p64x64_i8) |*p| p.deinit();
        var p_nax_p64x64_q4: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_prefill64x64_q4") catch null else null;
        errdefer if (p_nax_p64x64_q4) |*p| p.deinit();
        var p_nax_sk64x64_f32: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_splitk64x64_f32") catch null else null;
        errdefer if (p_nax_sk64x64_f32) |*p| p.deinit();
        var p_nax_sk64x64_i8: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_splitk64x64_i8") catch null else null;
        errdefer if (p_nax_sk64x64_i8) |*p| p.deinit();
        var p_nax_sk64x64_q4: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_splitk64x64_q4") catch null else null;
        errdefer if (p_nax_sk64x64_q4) |*p| p.deinit();
        var p_nax_sk_f32: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_splitk_f32") catch null else null;
        errdefer if (p_nax_sk_f32) |*p| p.deinit();
        var p_nax_sk_i8: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_splitk_i8") catch null else null;
        errdefer if (p_nax_sk_i8) |*p| p.deinit();
        var p_nax_sk_q4: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_splitk_q4") catch null else null;
        errdefer if (p_nax_sk_q4) |*p| p.deinit();
        var p_nax_m1_f32: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_m1_splitk_f32") catch null else null;
        errdefer if (p_nax_m1_f32) |*p| p.deinit();
        var p_nax_m1_i8: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_m1_splitk_i8") catch null else null;
        errdefer if (p_nax_m1_i8) |*p| p.deinit();
        var p_nax_m1_q4: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_m1_splitk_q4") catch null else null;
        errdefer if (p_nax_m1_q4) |*p| p.deinit();
        var p_nax_m1_4sg_f32: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_m1_splitk_4sg_f32") catch null else null;
        errdefer if (p_nax_m1_4sg_f32) |*p| p.deinit();
        var p_nax_m1_4sg_i8: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_m1_splitk_4sg_i8") catch null else null;
        errdefer if (p_nax_m1_4sg_i8) |*p| p.deinit();
        var p_nax_m1_4sg_q4: ?Pipeline = if (supports_nax) lib.createPipeline("muse_sdpa_nax_hd128_m1_splitk_4sg_q4") catch null else null;
        errdefer if (p_nax_m1_4sg_q4) |*p| p.deinit();
        var p_w8a8_bk128: ?Pipeline = if (supports_nax) lib.createPipeline("muse_matmul_i8_w8a8_nax_pc_narrow_bk128_sg4_f32") catch null else null;
        errdefer if (p_w8a8_bk128) |*p| p.deinit();
        var p_w8a8_s4_bk128: ?Pipeline = if (supports_nax) lib.createPipeline("muse_matmul_i8_w8a8_nax_pc_narrow_stacked4_bk128_sg4_f32") catch null else null;
        errdefer if (p_w8a8_s4_bk128) |*p| p.deinit();
        var p_w8a8_16_bk64: ?Pipeline = if (supports_nax) lib.createPipeline("muse_matmul_i8_w8a8_nax_pc_narrow_16x32_bk64_sg8_f32") catch null else null;
        errdefer if (p_w8a8_16_bk64) |*p| p.deinit();
        var p_w8a8_32_bk64: ?Pipeline = if (supports_nax) lib.createPipeline("muse_matmul_i8_w8a8_nax_pc_narrow_32x32_bk64_sg8_f32") catch null else null;
        errdefer if (p_w8a8_32_bk64) |*p| p.deinit();
        var p_w8a8_64_bk128: ?Pipeline = if (supports_nax) lib.createPipeline("muse_matmul_i8_w8a8_nax_pc_narrow_64x32_bk128_sg8_f32") catch null else null;
        errdefer if (p_w8a8_64_bk128) |*p| p.deinit();
        var p_w8a8_s4_16_bk64: ?Pipeline = if (supports_nax) lib.createPipeline("muse_matmul_i8_w8a8_nax_pc_narrow_stacked4_16x32_bk64_sg8_f32") catch null else null;
        errdefer if (p_w8a8_s4_16_bk64) |*p| p.deinit();
        var p_w8a8_s4_32_bk64: ?Pipeline = if (supports_nax) lib.createPipeline("muse_matmul_i8_w8a8_nax_pc_narrow_stacked4_32x32_bk64_sg8_f32") catch null else null;
        errdefer if (p_w8a8_s4_32_bk64) |*p| p.deinit();
        var p_w8a8_s4_64_bk128: ?Pipeline = if (supports_nax) lib.createPipeline("muse_matmul_i8_w8a8_nax_pc_narrow_stacked4_64x32_bk128_sg8_f32") catch null else null;
        errdefer if (p_w8a8_s4_64_bk128) |*p| p.deinit();
        var p_w8a8_pre128: ?Pipeline = if (supports_nax) lib.createPipeline("muse_matmul_i8_w8a8_nax_pc_prefill_128x128_sg8_f32") catch null else null;
        errdefer if (p_w8a8_pre128) |*p| p.deinit();
        var p_w8a8_s4_pre128: ?Pipeline = if (supports_nax) lib.createPipeline("muse_matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8_f32") catch null else null;
        errdefer if (p_w8a8_s4_pre128) |*p| p.deinit();
        var p_lm_argmax_sk: ?Pipeline = if (supports_nax) lib.createPipeline("muse_lm_head_argmax_splitk_16x32_sg8_f32") catch null else null;
        errdefer if (p_lm_argmax_sk) |*p| p.deinit();
        var p_lm_argmax_sk32: ?Pipeline = if (supports_nax) lib.createPipeline("muse_lm_head_argmax_splitk_32x32_sg8_f32") catch null else null;
        errdefer if (p_lm_argmax_sk32) |*p| p.deinit();
        var p_lm_argmax_sk64: ?Pipeline = if (supports_nax) lib.createPipeline("muse_lm_head_argmax_splitk_64x32_sg8_f32") catch null else null;
        errdefer if (p_lm_argmax_sk64) |*p| p.deinit();
        var p_mlp_gu_silu: ?Pipeline = if (supports_nax) lib.createPipeline("muse_mlp_gate_up_silu_fwht_rot_amax_64x256_f32") catch null else null;
        errdefer if (p_mlp_gu_silu) |*p| p.deinit();
        var p_quant_ba = try lib.createPipeline("muse_quantize_f32_pc_from_block_amax");
        errdefer p_quant_ba.deinit();

        var p_silu_fwht = try lib.createPipeline("muse_silu_mul_fwht_i8_pc");
        errdefer p_silu_fwht.deinit();
        var p_rgf_f32 = try lib.createPipeline("muse_sdpa_reduce_gate_fwht_f32");
        errdefer p_rgf_f32.deinit();
        var p_rgf_i8 = try lib.createPipeline("muse_sdpa_reduce_gate_fwht_i8_pc");
        errdefer p_rgf_i8.deinit();
        var p_ppn_f32 = try lib.createPipeline("muse_post_norm_res_pre_norm_rot_f32");
        errdefer p_ppn_f32.deinit();
        var p_ppn_i8 = try lib.createPipeline("muse_post_norm_res_pre_norm_i8_pc");
        errdefer p_ppn_i8.deinit();
        var p_argmax = try lib.createPipeline("muse_argmax_rows_f32");
        errdefer p_argmax.deinit();
        var p_argmax_s1 = try lib.createPipeline("muse_argmax_rows_splitv_stage1_f32");
        errdefer p_argmax_s1.deinit();
        var p_argmax_s2 = try lib.createPipeline("muse_argmax_rows_splitv_stage2_f32");
        errdefer p_argmax_s2.deinit();
        var p_argmax_rp = try lib.createPipeline("muse_argmax_reduce_partials_f32");
        errdefer p_argmax_rp.deinit();

        var p_post = try lib.createPipeline("muse_post_norm_add_residual");
        errdefer p_post.deinit();
        var p_logit = try lib.createPipeline("muse_logit_scale_softcap");
        errdefer p_logit.deinit();
        var p_tap = try lib.createPipeline("muse_copy_tap_hidden");
        errdefer p_tap.deinit();
        var p_vpatch = try lib.createPipeline("muse_vision_patch_pos_ln");
        errdefer p_vpatch.deinit();
        var p_vln = try lib.createPipeline("muse_vision_layernorm_f32");
        errdefer p_vln.deinit();
        var p_vln_fwht = try lib.createPipeline("muse_vision_ln_fwht_i8_pc");
        errdefer p_vln_fwht.deinit();
        var p_vadd_ln_fwht = try lib.createPipeline("muse_vision_add_ln_fwht_i8_pc");
        errdefer p_vadd_ln_fwht.deinit();
        var p_vgelu_fwht = try lib.createPipeline("muse_vision_gelu_fwht_i8_pc");
        errdefer p_vgelu_fwht.deinit();
        var p_vrope = try lib.createPipeline("muse_vision_2d_rope_f32");
        errdefer p_vrope.deinit();
        var p_vsdpa = try lib.createPipeline("muse_vision_sdpa_f32");
        errdefer p_vsdpa.deinit();
        var p_vsdpa_nax: ?Pipeline = if (supports_nax) lib.createPipeline("muse_vision_sdpa_nax_hd96") catch null else null;
        errdefer if (p_vsdpa_nax) |*p| p.deinit();
        var p_vgelu = try lib.createPipeline("muse_vision_gelu_exact_f32");
        errdefer p_vgelu.deinit();
        var p_add = try lib.createPipeline("muse_add_inplace_f32");
        errdefer p_add.deinit();
        var p_vshuf = try lib.createPipeline("muse_vision_pixel_shuffle_f32");
        errdefer p_vshuf.deinit();
        var p_srms = try lib.createPipeline("muse_scaleless_rmsnorm_f32");
        errdefer p_srms.deinit();
        var p_conv = try lib.createPipeline("muse_convert_bf16_to_hint8_pc");
        errdefer p_conv.deinit();
        var p_pen = try lib.createPipeline("muse_apply_penalties_verify_f32");
        errdefer p_pen.deinit();
        var p_tk1 = try lib.createPipeline("muse_topk_splitv_stage1_f32");
        errdefer p_tk1.deinit();
        var p_tk2 = try lib.createPipeline("muse_topk_splitv_stage2_f32");
        errdefer p_tk2.deinit();
        var p_tks1 = try lib.createPipeline("muse_topk_splitv_stats_stage1_f32");
        errdefer p_tks1.deinit();
        const p_tks2 = try lib.createPipeline("muse_topk_splitv_stats_stage2_f32");

        return .{
            .library = lib,
            .embed_a8g64_norm = p_embed,
            .scatter_vision_embeds = p_scatter,
            .gather_rows_f32 = p_gather,
            .qk_norm_rope_kv_write = p_qk,
            .qk_norm_rope_kv_write_q16 = p_qk16,
            .sdpa_splitk = p_splitk,
            .sdpa_reduce = p_reduce,
            .sdpa_nax_hd128_f32 = p_nax_f32,
            .sdpa_nax_hd128_i8 = p_nax_i8,
            .sdpa_nax_hd128_q4 = p_nax_q4,
            .sdpa_nax_hd128_prefill64_f32 = p_nax_p64_f32,
            .sdpa_nax_hd128_prefill64_i8 = p_nax_p64_i8,
            .sdpa_nax_hd128_prefill64_q4 = p_nax_p64_q4,
            .sdpa_nax_hd128_prefill64x64_f32 = p_nax_p64x64_f32,
            .sdpa_nax_hd128_prefill64x64_i8 = p_nax_p64x64_i8,
            .sdpa_nax_hd128_prefill64x64_q4 = p_nax_p64x64_q4,
            .sdpa_nax_hd128_splitk64x64_f32 = p_nax_sk64x64_f32,
            .sdpa_nax_hd128_splitk64x64_i8 = p_nax_sk64x64_i8,
            .sdpa_nax_hd128_splitk64x64_q4 = p_nax_sk64x64_q4,
            .sdpa_nax_hd128_splitk_f32 = p_nax_sk_f32,
            .sdpa_nax_hd128_splitk_i8 = p_nax_sk_i8,
            .sdpa_nax_hd128_splitk_q4 = p_nax_sk_q4,
            .sdpa_nax_hd128_m1_splitk_f32 = p_nax_m1_f32,
            .sdpa_nax_hd128_m1_splitk_i8 = p_nax_m1_i8,
            .sdpa_nax_hd128_m1_splitk_q4 = p_nax_m1_q4,
            .sdpa_nax_hd128_m1_splitk_4sg_f32 = p_nax_m1_4sg_f32,
            .sdpa_nax_hd128_m1_splitk_4sg_i8 = p_nax_m1_4sg_i8,
            .sdpa_nax_hd128_m1_splitk_4sg_q4 = p_nax_m1_4sg_q4,
            .matmul_i8_w8a8_nax_pc_narrow_bk128_sg4 = p_w8a8_bk128,
            .matmul_i8_w8a8_nax_pc_narrow_stacked4_bk128_sg4 = p_w8a8_s4_bk128,
            .matmul_i8_w8a8_nax_pc_narrow_16x32_bk64_sg8 = p_w8a8_16_bk64,
            .matmul_i8_w8a8_nax_pc_narrow_32x32_bk64_sg8 = p_w8a8_32_bk64,
            .matmul_i8_w8a8_nax_pc_narrow_64x32_bk128_sg8 = p_w8a8_64_bk128,
            .matmul_i8_w8a8_nax_pc_narrow_stacked4_16x32_bk64_sg8 = p_w8a8_s4_16_bk64,
            .matmul_i8_w8a8_nax_pc_narrow_stacked4_32x32_bk64_sg8 = p_w8a8_s4_32_bk64,
            .matmul_i8_w8a8_nax_pc_narrow_stacked4_64x32_bk128_sg8 = p_w8a8_s4_64_bk128,
            .matmul_i8_w8a8_nax_pc_prefill_128x128_sg8 = p_w8a8_pre128,
            .matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8 = p_w8a8_s4_pre128,
            .lm_head_argmax_splitk_16x32_sg8 = p_lm_argmax_sk,
            .lm_head_argmax_splitk_32x32_sg8 = p_lm_argmax_sk32,
            .lm_head_argmax_splitk_64x32_sg8 = p_lm_argmax_sk64,
            .mlp_gate_up_silu_fwht_rot_amax_64x256 = p_mlp_gu_silu,
            .quantize_f32_pc_from_block_amax = p_quant_ba,
            .silu_mul_fwht_i8_pc = p_silu_fwht,
            .sdpa_reduce_gate_fwht_f32 = p_rgf_f32,
            .sdpa_reduce_gate_fwht_i8_pc = p_rgf_i8,
            .post_norm_res_pre_norm_rot_f32 = p_ppn_f32,
            .post_norm_res_pre_norm_i8_pc = p_ppn_i8,
            .argmax_rows_f32 = p_argmax,
            .argmax_rows_splitv_stage1_f32 = p_argmax_s1,
            .argmax_rows_splitv_stage2_f32 = p_argmax_s2,
            .argmax_reduce_partials_f32 = p_argmax_rp,
            .post_norm_add_residual = p_post,
            .logit_scale_softcap = p_logit,
            .copy_tap_hidden = p_tap,
            .vision_patch_pos_ln = p_vpatch,
            .vision_layernorm_f32 = p_vln,
            .vision_ln_fwht_i8_pc = p_vln_fwht,
            .vision_add_ln_fwht_i8_pc = p_vadd_ln_fwht,
            .vision_gelu_fwht_i8_pc = p_vgelu_fwht,
            .vision_2d_rope_f32 = p_vrope,
            .vision_sdpa_f32 = p_vsdpa,
            .vision_sdpa_nax_hd96 = p_vsdpa_nax,
            .vision_gelu_exact_f32 = p_vgelu,
            .add_inplace_f32 = p_add,
            .vision_pixel_shuffle_f32 = p_vshuf,
            .scaleless_rmsnorm_f32 = p_srms,
            .convert_bf16_to_hint8_pc = p_conv,
            .apply_penalties_verify_f32 = p_pen,
            .topk_splitv_stage1_f32 = p_tk1,
            .topk_splitv_stage2_f32 = p_tk2,
            .topk_splitv_stats_stage1_f32 = p_tks1,
            .topk_splitv_stats_stage2_f32 = p_tks2,
        };
    }

    pub fn deinit(self: *MuseKernelLib) void {
        self.topk_splitv_stats_stage2_f32.deinit();
        self.topk_splitv_stats_stage1_f32.deinit();
        self.topk_splitv_stage2_f32.deinit();
        self.topk_splitv_stage1_f32.deinit();
        self.apply_penalties_verify_f32.deinit();
        self.convert_bf16_to_hint8_pc.deinit();
        self.scaleless_rmsnorm_f32.deinit();
        self.vision_pixel_shuffle_f32.deinit();
        self.add_inplace_f32.deinit();
        self.vision_gelu_exact_f32.deinit();
        if (self.vision_sdpa_nax_hd96) |*p| p.deinit();
        self.vision_sdpa_f32.deinit();
        self.vision_2d_rope_f32.deinit();
        self.vision_gelu_fwht_i8_pc.deinit();
        self.vision_add_ln_fwht_i8_pc.deinit();
        self.vision_ln_fwht_i8_pc.deinit();
        self.vision_layernorm_f32.deinit();
        self.vision_patch_pos_ln.deinit();
        self.copy_tap_hidden.deinit();
        self.logit_scale_softcap.deinit();
        self.post_norm_add_residual.deinit();
        self.argmax_reduce_partials_f32.deinit();
        self.argmax_rows_splitv_stage2_f32.deinit();
        self.argmax_rows_splitv_stage1_f32.deinit();
        self.argmax_rows_f32.deinit();
        self.post_norm_res_pre_norm_i8_pc.deinit();
        self.post_norm_res_pre_norm_rot_f32.deinit();
        self.sdpa_reduce_gate_fwht_i8_pc.deinit();
        self.sdpa_reduce_gate_fwht_f32.deinit();
        self.silu_mul_fwht_i8_pc.deinit();
        self.quantize_f32_pc_from_block_amax.deinit();
        if (self.mlp_gate_up_silu_fwht_rot_amax_64x256) |*p| p.deinit();
        if (self.lm_head_argmax_splitk_64x32_sg8) |*p| p.deinit();
        if (self.lm_head_argmax_splitk_32x32_sg8) |*p| p.deinit();
        if (self.lm_head_argmax_splitk_16x32_sg8) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_prefill_128x128_sg8) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_stacked4_64x32_bk128_sg8) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_stacked4_32x32_bk64_sg8) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_stacked4_16x32_bk64_sg8) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_64x32_bk128_sg8) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_32x32_bk64_sg8) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_16x32_bk64_sg8) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_stacked4_bk128_sg4) |*p| p.deinit();
        if (self.matmul_i8_w8a8_nax_pc_narrow_bk128_sg4) |*p| p.deinit();
        if (self.sdpa_nax_hd128_m1_splitk_4sg_q4) |*p| p.deinit();
        if (self.sdpa_nax_hd128_m1_splitk_4sg_i8) |*p| p.deinit();
        if (self.sdpa_nax_hd128_m1_splitk_4sg_f32) |*p| p.deinit();
        if (self.sdpa_nax_hd128_m1_splitk_q4) |*p| p.deinit();
        if (self.sdpa_nax_hd128_m1_splitk_i8) |*p| p.deinit();
        if (self.sdpa_nax_hd128_m1_splitk_f32) |*p| p.deinit();
        if (self.sdpa_nax_hd128_splitk_q4) |*p| p.deinit();
        if (self.sdpa_nax_hd128_splitk_i8) |*p| p.deinit();
        if (self.sdpa_nax_hd128_splitk_f32) |*p| p.deinit();
        if (self.sdpa_nax_hd128_splitk64x64_q4) |*p| p.deinit();
        if (self.sdpa_nax_hd128_splitk64x64_i8) |*p| p.deinit();
        if (self.sdpa_nax_hd128_splitk64x64_f32) |*p| p.deinit();
        if (self.sdpa_nax_hd128_prefill64x64_q4) |*p| p.deinit();
        if (self.sdpa_nax_hd128_prefill64x64_i8) |*p| p.deinit();
        if (self.sdpa_nax_hd128_prefill64x64_f32) |*p| p.deinit();
        if (self.sdpa_nax_hd128_prefill64_q4) |*p| p.deinit();
        if (self.sdpa_nax_hd128_prefill64_i8) |*p| p.deinit();
        if (self.sdpa_nax_hd128_prefill64_f32) |*p| p.deinit();
        if (self.sdpa_nax_hd128_q4) |*p| p.deinit();
        if (self.sdpa_nax_hd128_i8) |*p| p.deinit();
        if (self.sdpa_nax_hd128_f32) |*p| p.deinit();
        self.sdpa_reduce.deinit();
        self.sdpa_splitk.deinit();
        self.qk_norm_rope_kv_write_q16.deinit();
        self.qk_norm_rope_kv_write.deinit();
        self.gather_rows_f32.deinit();
        self.scatter_vision_embeds.deinit();
        self.embed_a8g64_norm.deinit();
        self.library.deinit();
    }

    pub fn encodeEmbedA8G64Norm(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        token_ids: BufferSlice,
        w_u8: BufferSlice,
        scales_bf16: BufferSlice,
        biases_bf16: BufferSlice,
        out_h: BufferSlice,
        seq_len: usize,
        hidden_size: usize,
        eps: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = MuseEmbedParams{
            .seq_len = try checkedU32(seq_len),
            .hidden_size = try checkedU32(hidden_size),
            .groups = try checkedU32(hidden_size / config_mod.AFFINE_GROUP_SIZE),
            .eps = eps,
        };
        const tg: u64 = @min(@as(u64, 256), self.embed_a8g64_norm.max_total_threads_per_threadgroup);
        try enc.dispatchThreadgroups(
            &self.embed_a8g64_norm,
            .{ @intCast(seq_len), 1, 1 },
            .{ tg, 1, 1 },
            &.{ token_ids.binding(0), w_u8.binding(1), scales_bf16.binding(2), biases_bf16.binding(3), out_h.binding(4) },
            &.{BytesBinding.fromValue(MuseEmbedParams, &params, 5)},
        );
    }

    pub fn encodeScatterVisionEmbeds(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        slot_indices: BufferSlice,
        img_embeds: BufferSlice,
        hidden: BufferSlice,
        num_slots: usize,
        hidden_size: usize,
    ) MetalError!void {
        if (num_slots == 0) return;
        const params = MuseScatterParams{
            .num_slots = try checkedU32(num_slots),
            .hidden_size = try checkedU32(hidden_size),
        };
        try enc.dispatchThreadgroups(
            &self.scatter_vision_embeds,
            .{ divCeilU64(@intCast(hidden_size), 256), @intCast(num_slots), 1 },
            .{ 256, 1, 1 },
            &.{ slot_indices.binding(0), img_embeds.binding(1), hidden.binding(2) },
            &.{BytesBinding.fromValue(MuseScatterParams, &params, 3)},
        );
    }

    pub fn encodeGatherRowsF32(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        src_h: BufferSlice,
        row_indices: BufferSlice,
        dst_h: BufferSlice,
        num_rows: usize,
        hidden_size: usize,
    ) MetalError!void {
        if (num_rows == 0) return;
        const params = MuseScatterParams{
            .num_slots = try checkedU32(num_rows),
            .hidden_size = try checkedU32(hidden_size),
        };
        const work_x: u64 = if ((hidden_size & 3) == 0) @intCast(hidden_size >> 2) else @intCast(hidden_size);
        try enc.dispatchThreadgroups(
            &self.gather_rows_f32,
            .{ divCeilU64(work_x, 256), @intCast(num_rows), 1 },
            .{ 256, 1, 1 },
            &.{ src_h.binding(0), row_indices.binding(1), dst_h.binding(2) },
            &.{BytesBinding.fromValue(MuseScatterParams, &params, 3)},
        );
    }

    pub fn encodeQkNormRopeKvWrite(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        q_buf: BufferSlice,
        k_buf: BufferSlice,
        v_buf: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        rope_inv_freq: BufferSlice,
        seq_len: usize,
        start_pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        kv_cap: usize,
        is_sliding: bool,
        kv_fmt: config_mod.MuseKvPrecision,
        rms_eps: f32,
        qk_scale: f32,
        rope_theta: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = MuseQkRopeKvParams{
            .seq_len = try checkedU32(seq_len),
            .start_pos = try checkedU32(start_pos),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .kv_cap = try checkedU32(kv_cap),
            .is_sliding = if (is_sliding) 1 else 0,
            .kv_fmt = @intFromEnum(kv_fmt),
            .rms_eps = rms_eps,
            .qk_scale = qk_scale,
            .rope_theta = rope_theta,
            .kv_cap_mask = if (is_sliding) pow2MaskU32(kv_cap) else 0,
        };
        try enc.dispatchThreadgroups(
            &self.qk_norm_rope_kv_write,
            .{ @intCast(n_heads + n_kv_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{
                q_buf.binding(0),
                k_buf.binding(1),
                v_buf.binding(2),
                k_cache.binding(3),
                v_cache.binding(4),
                k_scales.binding(5),
                v_scales.binding(6),
                rope_inv_freq.binding(7),
            },
            &.{BytesBinding.fromValue(MuseQkRopeKvParams, &params, 8)},
        );
    }

    pub fn encodeQkNormRopeKvWriteQ16(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        q_buf: BufferSlice,
        k_buf: BufferSlice,
        v_buf: BufferSlice,
        q_half_gqa: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        rope_inv_freq: BufferSlice,
        seq_len: usize,
        start_pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        kv_cap: usize,
        is_sliding: bool,
        kv_fmt: config_mod.MuseKvPrecision,
        rms_eps: f32,
        qk_scale: f32,
        rope_theta: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = MuseQkRopeKvParams{
            .seq_len = try checkedU32(seq_len),
            .start_pos = try checkedU32(start_pos),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = 128,
            .kv_cap = try checkedU32(kv_cap),
            .is_sliding = if (is_sliding) 1 else 0,
            .kv_fmt = @intFromEnum(kv_fmt),
            .rms_eps = rms_eps,
            .qk_scale = qk_scale,
            .rope_theta = rope_theta,
            .kv_cap_mask = if (is_sliding) pow2MaskU32(kv_cap) else 0,
        };
        try enc.dispatchThreadgroups(
            &self.qk_norm_rope_kv_write_q16,
            .{ @intCast(n_heads + n_kv_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{
                q_buf.binding(0),
                k_buf.binding(1),
                v_buf.binding(2),
                q_half_gqa.binding(3),
                k_cache.binding(4),
                v_cache.binding(5),
                k_scales.binding(6),
                v_scales.binding(7),
                rope_inv_freq.binding(8),
            },
            &.{BytesBinding.fromValue(MuseQkRopeKvParams, &params, 9)},
        );
    }

    pub fn encodeSdpa(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        q_buf: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        partial_out: BufferSlice,
        partial_m: BufferSlice,
        partial_l: BufferSlice,
        attn_out: BufferSlice,
        seq_len: usize,
        start_pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        kv_cap: usize,
        sliding_window: usize,
        kv_fmt: config_mod.MuseKvPrecision,
        num_splits: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = MuseSdpaParams{
            .seq_len = try checkedU32(seq_len),
            .start_pos = try checkedU32(start_pos),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .kv_cap = try checkedU32(kv_cap),
            .sliding_window = try checkedU32(sliding_window),
            .kv_fmt = @intFromEnum(kv_fmt),
            .num_splits = try checkedU32(num_splits),
            .inv_sqrt_hd = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .kv_cap_mask = if (sliding_window > 0) pow2MaskU32(kv_cap) else 0,
        };
        try enc.dispatchThreadgroups(
            &self.sdpa_splitk,
            .{ @intCast(n_heads), @intCast(num_splits), @intCast(seq_len) },
            .{ 32, 1, 1 },
            &.{
                q_buf.binding(0),
                k_cache.binding(1),
                v_cache.binding(2),
                k_scales.binding(3),
                v_scales.binding(4),
                partial_out.binding(5),
                partial_m.binding(6),
                partial_l.binding(7),
            },
            &.{BytesBinding.fromValue(MuseSdpaParams, &params, 8)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.sdpa_reduce,
            .{ @intCast(n_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ partial_out.binding(0), partial_m.binding(1), partial_l.binding(2), attn_out.binding(3) },
            &.{BytesBinding.fromValue(MuseSdpaParams, &params, 4)},
        );
    }

    pub fn hasSdpaNaxHd128(self: *const MuseKernelLib) bool {
        return self.sdpa_nax_hd128_f32 != null and
            self.sdpa_nax_hd128_i8 != null and
            self.sdpa_nax_hd128_q4 != null and
            self.sdpa_nax_hd128_splitk_f32 != null and
            self.sdpa_nax_hd128_splitk_i8 != null and
            self.sdpa_nax_hd128_splitk_q4 != null;
    }

    pub fn hasSdpaNaxHd128Prefill64(self: *const MuseKernelLib) bool {
        return self.sdpa_nax_hd128_prefill64_f32 != null and
            self.sdpa_nax_hd128_prefill64_i8 != null and
            self.sdpa_nax_hd128_prefill64_q4 != null;
    }

    pub fn hasSdpaNaxHd128Prefill64x64(self: *const MuseKernelLib) bool {
        return self.sdpa_nax_hd128_prefill64x64_f32 != null and
            self.sdpa_nax_hd128_prefill64x64_i8 != null and
            self.sdpa_nax_hd128_prefill64x64_q4 != null;
    }

    pub fn hasSdpaNaxHd128SplitK64x64(self: *const MuseKernelLib) bool {
        return self.sdpa_nax_hd128_splitk64x64_f32 != null and
            self.sdpa_nax_hd128_splitk64x64_i8 != null and
            self.sdpa_nax_hd128_splitk64x64_q4 != null;
    }

    pub fn hasW8A8Prefill128x128Sg8(self: *const MuseKernelLib) bool {
        return self.matmul_i8_w8a8_nax_pc_prefill_128x128_sg8 != null and
            self.matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8 != null;
    }

    pub fn hasLmHeadArgmaxSplitK(self: *const MuseKernelLib) bool {
        return self.lm_head_argmax_splitk_16x32_sg8 != null;
    }

    pub fn hasLmHeadArgmaxSplitKM64(self: *const MuseKernelLib) bool {
        return self.lm_head_argmax_splitk_16x32_sg8 != null and
            self.lm_head_argmax_splitk_32x32_sg8 != null and
            self.lm_head_argmax_splitk_64x32_sg8 != null;
    }

    pub fn hasW8A8NarrowM64(self: *const MuseKernelLib) bool {
        return self.matmul_i8_w8a8_nax_pc_narrow_64x32_bk128_sg8 != null and
            self.matmul_i8_w8a8_nax_pc_narrow_stacked4_64x32_bk128_sg8 != null;
    }

    pub fn hasFusedMlpGateUpSiluFwht64x256(self: *const MuseKernelLib) bool {
        return self.mlp_gate_up_silu_fwht_rot_amax_64x256 != null;
    }

    pub fn hasSdpaNaxHd128M1SplitK(self: *const MuseKernelLib) bool {
        return self.sdpa_nax_hd128_m1_splitk_f32 != null and
            self.sdpa_nax_hd128_m1_splitk_i8 != null and
            self.sdpa_nax_hd128_m1_splitk_q4 != null;
    }

    pub fn hasSdpaNaxHd128M1SplitK4Sg(self: *const MuseKernelLib) bool {
        return self.sdpa_nax_hd128_m1_splitk_4sg_f32 != null and
            self.sdpa_nax_hd128_m1_splitk_4sg_i8 != null and
            self.sdpa_nax_hd128_m1_splitk_4sg_q4 != null;
    }

    pub fn hasW8A8NarrowBk64Sg8(self: *const MuseKernelLib) bool {
        return self.matmul_i8_w8a8_nax_pc_narrow_16x32_bk64_sg8 != null and
            self.matmul_i8_w8a8_nax_pc_narrow_32x32_bk64_sg8 != null and
            self.matmul_i8_w8a8_nax_pc_narrow_stacked4_16x32_bk64_sg8 != null and
            self.matmul_i8_w8a8_nax_pc_narrow_stacked4_32x32_bk64_sg8 != null;
    }

    pub fn hasW8A8NarrowBk128Sg4(self: *const MuseKernelLib) bool {
        return self.matmul_i8_w8a8_nax_pc_narrow_bk128_sg4 != null and
            self.matmul_i8_w8a8_nax_pc_narrow_stacked4_bk128_sg4 != null;
    }

    fn naxSdpaGridShape(seq_len: usize, n_heads: usize, n_kv_heads: usize) struct { n_h_groups: usize, num_q_tiles: usize } {
        const gqa = n_heads / n_kv_heads;
        const heads_per_tg: usize = if (gqa <= 32 and (32 % gqa) == 0)
            gqa
        else if (gqa % 16 == 0)
            16
        else if (gqa % 8 == 0)
            8
        else
            1;
        const toks_per_tg: usize = 32 / heads_per_tg;
        return .{
            .n_h_groups = n_heads / heads_per_tg,
            .num_q_tiles = (seq_len + toks_per_tg - 1) / toks_per_tg,
        };
    }

    fn naxSdpaPrefill64GridShape(seq_len: usize, n_heads: usize, n_kv_heads: usize) struct { n_h_groups: usize, num_q_tiles: usize } {
        const gqa = n_heads / n_kv_heads;
        const heads_per_tg: usize = if (gqa <= 64 and (64 % gqa) == 0)
            gqa
        else if (gqa % 32 == 0)
            32
        else if (gqa % 16 == 0)
            16
        else if (gqa % 8 == 0)
            8
        else
            1;
        const toks_per_tg: usize = 64 / heads_per_tg;
        return .{
            .n_h_groups = n_heads / heads_per_tg,
            .num_q_tiles = (seq_len + toks_per_tg - 1) / toks_per_tg,
        };
    }

    /// Direct Metal 4 NAX GQA-grouped FlashAttention SDPA (`head_dim == 128`, 32 Q-rows x 32 KV-tokens).
    pub fn encodeSdpaNaxHd128(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        q_buf: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        attn_out: BufferSlice,
        seq_len: usize,
        start_pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        kv_cap: usize,
        sliding_window: usize,
        kv_fmt: config_mod.MuseKvPrecision,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = MuseSdpaParams{
            .seq_len = try checkedU32(seq_len),
            .start_pos = try checkedU32(start_pos),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = 128,
            .kv_cap = try checkedU32(kv_cap),
            .sliding_window = try checkedU32(sliding_window),
            .kv_fmt = @intFromEnum(kv_fmt),
            .num_splits = 1,
            .inv_sqrt_hd = 1.0 / @sqrt(@as(f32, 128.0)),
            .kv_cap_mask = if (sliding_window > 0) pow2MaskU32(kv_cap) else 0,
        };
        const g = naxSdpaGridShape(seq_len, n_heads, n_kv_heads);
        switch (kv_fmt) {
            .f32 => {
                const pipe = &(self.sdpa_nax_hd128_f32 orelse return error.Metal4Unavailable);
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ @intCast(g.n_h_groups), @intCast(g.num_q_tiles), 1 },
                    .{ 128, 1, 1 },
                    &.{ q_buf.binding(0), k_cache.binding(1), v_cache.binding(2), attn_out.binding(3) },
                    &.{BytesBinding.fromValue(MuseSdpaParams, &params, 4)},
                );
            },
            .i8 => {
                const pipe = &(self.sdpa_nax_hd128_i8 orelse return error.Metal4Unavailable);
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ @intCast(g.n_h_groups), @intCast(g.num_q_tiles), 1 },
                    .{ 128, 1, 1 },
                    &.{ q_buf.binding(0), k_cache.binding(1), v_cache.binding(2), k_scales.binding(3), v_scales.binding(4), attn_out.binding(5) },
                    &.{BytesBinding.fromValue(MuseSdpaParams, &params, 6)},
                );
            },
            .q4 => {
                const pipe = &(self.sdpa_nax_hd128_q4 orelse return error.Metal4Unavailable);
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ @intCast(g.n_h_groups), @intCast(g.num_q_tiles), 1 },
                    .{ 128, 1, 1 },
                    &.{ q_buf.binding(0), k_cache.binding(1), v_cache.binding(2), k_scales.binding(3), v_scales.binding(4), attn_out.binding(5) },
                    &.{BytesBinding.fromValue(MuseSdpaParams, &params, 6)},
                );
            },
        }
    }

    /// Prefill-specialized Metal 4 NAX GQA-grouped FlashAttention SDPA (`head_dim == 128`, 64 Q-rows x 32 KV-tokens, 8 SGs).
    /// Halves K & V cache DRAM reads per query token during prefill!
    pub fn encodeSdpaNaxHd128Prefill64(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        q_buf: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        attn_out: BufferSlice,
        seq_len: usize,
        start_pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        kv_cap: usize,
        sliding_window: usize,
        kv_fmt: config_mod.MuseKvPrecision,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = MuseSdpaParams{
            .seq_len = try checkedU32(seq_len),
            .start_pos = try checkedU32(start_pos),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = 128,
            .kv_cap = try checkedU32(kv_cap),
            .sliding_window = try checkedU32(sliding_window),
            .kv_fmt = @intFromEnum(kv_fmt),
            .num_splits = 1,
            .inv_sqrt_hd = 1.0 / @sqrt(@as(f32, 128.0)),
            .kv_cap_mask = if (sliding_window > 0) pow2MaskU32(kv_cap) else 0,
        };
        const g = naxSdpaPrefill64GridShape(seq_len, n_heads, n_kv_heads);
        switch (kv_fmt) {
            .f32 => {
                const pipe = &(self.sdpa_nax_hd128_prefill64_f32 orelse return error.Metal4Unavailable);
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ @intCast(g.n_h_groups), @intCast(g.num_q_tiles), 1 },
                    .{ 256, 1, 1 },
                    &.{ q_buf.binding(0), k_cache.binding(1), v_cache.binding(2), attn_out.binding(3) },
                    &.{BytesBinding.fromValue(MuseSdpaParams, &params, 4)},
                );
            },
            .i8 => {
                const pipe = &(self.sdpa_nax_hd128_prefill64_i8 orelse return error.Metal4Unavailable);
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ @intCast(g.n_h_groups), @intCast(g.num_q_tiles), 1 },
                    .{ 256, 1, 1 },
                    &.{ q_buf.binding(0), k_cache.binding(1), v_cache.binding(2), k_scales.binding(3), v_scales.binding(4), attn_out.binding(5) },
                    &.{BytesBinding.fromValue(MuseSdpaParams, &params, 6)},
                );
            },
            .q4 => {
                const pipe = &(self.sdpa_nax_hd128_prefill64_q4 orelse return error.Metal4Unavailable);
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ @intCast(g.n_h_groups), @intCast(g.num_q_tiles), 1 },
                    .{ 256, 1, 1 },
                    &.{ q_buf.binding(0), k_cache.binding(1), v_cache.binding(2), k_scales.binding(3), v_scales.binding(4), attn_out.binding(5) },
                    &.{BytesBinding.fromValue(MuseSdpaParams, &params, 6)},
                );
            },
        }
    }

    /// Prefill-64x64 Metal 4 NAX GQA-16 FlashAttention SDPA (`BM=64, BN=64`, 8 SGs, exact 32 KiB SRAM, 4x-wider coalesced KV loads).
    /// Halves KV tile count, halving barriers, softmax reductions, and register rescalings vs `prefill64`!
    pub fn encodeSdpaNaxHd128Prefill64x64(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        q_half_gqa: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        attn_out: BufferSlice,
        seq_len: usize,
        start_pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        kv_cap: usize,
        sliding_window: usize,
        kv_fmt: config_mod.MuseKvPrecision,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = MuseSdpaParams{
            .seq_len = try checkedU32(seq_len),
            .start_pos = try checkedU32(start_pos),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = 128,
            .kv_cap = try checkedU32(kv_cap),
            .sliding_window = try checkedU32(sliding_window),
            .kv_fmt = @intFromEnum(kv_fmt),
            .num_splits = 1,
            .inv_sqrt_hd = 1.0 / @sqrt(@as(f32, 128.0)),
            .kv_cap_mask = if (sliding_window > 0) pow2MaskU32(kv_cap) else 0,
        };
        const grid_x: u64 = @intCast(n_kv_heads);
        const grid_y: u64 = divCeilU64(@intCast(seq_len), 4);
        switch (kv_fmt) {
            .f32 => {
                const pipe = &(self.sdpa_nax_hd128_prefill64x64_f32 orelse return error.Metal4Unavailable);
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ grid_x, grid_y, 1 },
                    .{ 256, 1, 1 },
                    &.{ q_half_gqa.binding(0), k_cache.binding(1), v_cache.binding(2), attn_out.binding(3) },
                    &.{BytesBinding.fromValue(MuseSdpaParams, &params, 4)},
                );
            },
            .i8 => {
                const pipe = &(self.sdpa_nax_hd128_prefill64x64_i8 orelse return error.Metal4Unavailable);
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ grid_x, grid_y, 1 },
                    .{ 256, 1, 1 },
                    &.{ q_half_gqa.binding(0), k_cache.binding(1), v_cache.binding(2), k_scales.binding(3), v_scales.binding(4), attn_out.binding(5) },
                    &.{BytesBinding.fromValue(MuseSdpaParams, &params, 6)},
                );
            },
            .q4 => {
                const pipe = &(self.sdpa_nax_hd128_prefill64x64_q4 orelse return error.Metal4Unavailable);
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ grid_x, grid_y, 1 },
                    .{ 256, 1, 1 },
                    &.{ q_half_gqa.binding(0), k_cache.binding(1), v_cache.binding(2), k_scales.binding(3), v_scales.binding(4), attn_out.binding(5) },
                    &.{BytesBinding.fromValue(MuseSdpaParams, &params, 6)},
                );
            },
        }
    }

    /// Split-K 64x64 Metal 4 NAX GQA-16 FlashAttention SDPA (`BM=64 = 4 tok x 16 heads`, `BN=64`, 8 SGs, `uint4`/`ushort4` loads).
    pub fn encodeSdpaNaxHd128SplitK64x64(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        q_half_gqa: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        partial_out: BufferSlice,
        partial_m: BufferSlice,
        partial_l: BufferSlice,
        seq_len: usize,
        start_pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        kv_cap: usize,
        sliding_window: usize,
        kv_fmt: config_mod.MuseKvPrecision,
        num_splits: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = MuseSdpaParams{
            .seq_len = try checkedU32(seq_len),
            .start_pos = try checkedU32(start_pos),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = 128,
            .kv_cap = try checkedU32(kv_cap),
            .sliding_window = try checkedU32(sliding_window),
            .kv_fmt = @intFromEnum(kv_fmt),
            .num_splits = try checkedU32(num_splits),
            .inv_sqrt_hd = 1.0 / @sqrt(@as(f32, 128.0)),
            .kv_cap_mask = if (sliding_window > 0) pow2MaskU32(kv_cap) else 0,
        };
        const grid_x: u64 = @intCast(n_kv_heads);
        const grid_y: u64 = @intCast(num_splits);
        const grid_z: u64 = divCeilU64(@intCast(seq_len), 4);
        switch (kv_fmt) {
            .f32 => {
                const pipe = &(self.sdpa_nax_hd128_splitk64x64_f32 orelse return error.Metal4Unavailable);
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ grid_x, grid_y, grid_z },
                    .{ 256, 1, 1 },
                    &.{ q_half_gqa.binding(0), k_cache.binding(1), v_cache.binding(2), partial_out.binding(3), partial_m.binding(4), partial_l.binding(5) },
                    &.{BytesBinding.fromValue(MuseSdpaParams, &params, 6)},
                );
            },
            .i8 => {
                const pipe = &(self.sdpa_nax_hd128_splitk64x64_i8 orelse return error.Metal4Unavailable);
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ grid_x, grid_y, grid_z },
                    .{ 256, 1, 1 },
                    &.{ q_half_gqa.binding(0), k_cache.binding(1), v_cache.binding(2), k_scales.binding(3), v_scales.binding(4), partial_out.binding(5), partial_m.binding(6), partial_l.binding(7) },
                    &.{BytesBinding.fromValue(MuseSdpaParams, &params, 8)},
                );
            },
            .q4 => {
                const pipe = &(self.sdpa_nax_hd128_splitk64x64_q4 orelse return error.Metal4Unavailable);
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ grid_x, grid_y, grid_z },
                    .{ 256, 1, 1 },
                    &.{ q_half_gqa.binding(0), k_cache.binding(1), v_cache.binding(2), k_scales.binding(3), v_scales.binding(4), partial_out.binding(5), partial_m.binding(6), partial_l.binding(7) },
                    &.{BytesBinding.fromValue(MuseSdpaParams, &params, 8)},
                );
            },
        }
    }

    /// Split-K Metal 4 NAX GQA-grouped FlashAttention SDPA (`head_dim == 128`).
    /// Auto-routes `seq_len == 1` (with `n_heads % 16 == 0` and `gqa % 16 == 0`) to the zero-TG-barrier 1-SG/TG 14.4 KiB NAX kernel!
    pub fn encodeSdpaNaxHd128SplitK(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        q_buf: BufferSlice,
        k_cache: BufferSlice,
        v_cache: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        partial_out: BufferSlice,
        partial_m: BufferSlice,
        partial_l: BufferSlice,
        seq_len: usize,
        start_pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        kv_cap: usize,
        sliding_window: usize,
        kv_fmt: config_mod.MuseKvPrecision,
        num_splits: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = MuseSdpaParams{
            .seq_len = try checkedU32(seq_len),
            .start_pos = try checkedU32(start_pos),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = 128,
            .kv_cap = try checkedU32(kv_cap),
            .sliding_window = try checkedU32(sliding_window),
            .kv_fmt = @intFromEnum(kv_fmt),
            .num_splits = try checkedU32(num_splits),
            .inv_sqrt_hd = 1.0 / @sqrt(@as(f32, 128.0)),
            .kv_cap_mask = if (sliding_window > 0) pow2MaskU32(kv_cap) else 0,
        };
        const gqa = n_heads / n_kv_heads;
        if (seq_len == 1 and (n_heads % 16) == 0 and (gqa % 16) == 0 and self.hasSdpaNaxHd128M1SplitK4Sg()) {
            const n_h_groups = n_heads / 16;
            switch (kv_fmt) {
                .f32 => {
                    const pipe = &(self.sdpa_nax_hd128_m1_splitk_4sg_f32 orelse return error.Metal4Unavailable);
                    try enc.dispatchThreadgroups(
                        pipe,
                        .{ @intCast(n_h_groups), @intCast(num_splits), 1 },
                        .{ 128, 1, 1 },
                        &.{ q_buf.binding(0), k_cache.binding(1), v_cache.binding(2), partial_out.binding(3), partial_m.binding(4), partial_l.binding(5) },
                        &.{BytesBinding.fromValue(MuseSdpaParams, &params, 6)},
                    );
                    return;
                },
                .i8 => {
                    const pipe = &(self.sdpa_nax_hd128_m1_splitk_4sg_i8 orelse return error.Metal4Unavailable);
                    try enc.dispatchThreadgroups(
                        pipe,
                        .{ @intCast(n_h_groups), @intCast(num_splits), 1 },
                        .{ 128, 1, 1 },
                        &.{ q_buf.binding(0), k_cache.binding(1), v_cache.binding(2), k_scales.binding(3), v_scales.binding(4), partial_out.binding(5), partial_m.binding(6), partial_l.binding(7) },
                        &.{BytesBinding.fromValue(MuseSdpaParams, &params, 8)},
                    );
                    return;
                },
                .q4 => {
                    const pipe = &(self.sdpa_nax_hd128_m1_splitk_4sg_q4 orelse return error.Metal4Unavailable);
                    try enc.dispatchThreadgroups(
                        pipe,
                        .{ @intCast(n_h_groups), @intCast(num_splits), 1 },
                        .{ 128, 1, 1 },
                        &.{ q_buf.binding(0), k_cache.binding(1), v_cache.binding(2), k_scales.binding(3), v_scales.binding(4), partial_out.binding(5), partial_m.binding(6), partial_l.binding(7) },
                        &.{BytesBinding.fromValue(MuseSdpaParams, &params, 8)},
                    );
                    return;
                },
            }
        }
        const g = naxSdpaGridShape(seq_len, n_heads, n_kv_heads);
        switch (kv_fmt) {
            .f32 => {
                const pipe = &(self.sdpa_nax_hd128_splitk_f32 orelse return error.Metal4Unavailable);
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ @intCast(g.n_h_groups), @intCast(num_splits), @intCast(g.num_q_tiles) },
                    .{ 128, 1, 1 },
                    &.{ q_buf.binding(0), k_cache.binding(1), v_cache.binding(2), partial_out.binding(3), partial_m.binding(4), partial_l.binding(5) },
                    &.{BytesBinding.fromValue(MuseSdpaParams, &params, 6)},
                );
            },
            .i8 => {
                const pipe = &(self.sdpa_nax_hd128_splitk_i8 orelse return error.Metal4Unavailable);
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ @intCast(g.n_h_groups), @intCast(num_splits), @intCast(g.num_q_tiles) },
                    .{ 128, 1, 1 },
                    &.{ q_buf.binding(0), k_cache.binding(1), v_cache.binding(2), k_scales.binding(3), v_scales.binding(4), partial_out.binding(5), partial_m.binding(6), partial_l.binding(7) },
                    &.{BytesBinding.fromValue(MuseSdpaParams, &params, 8)},
                );
            },
            .q4 => {
                const pipe = &(self.sdpa_nax_hd128_splitk_q4 orelse return error.Metal4Unavailable);
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ @intCast(g.n_h_groups), @intCast(num_splits), @intCast(g.num_q_tiles) },
                    .{ 128, 1, 1 },
                    &.{ q_buf.binding(0), k_cache.binding(1), v_cache.binding(2), k_scales.binding(3), v_scales.binding(4), partial_out.binding(5), partial_m.binding(6), partial_l.binding(7) },
                    &.{BytesBinding.fromValue(MuseSdpaParams, &params, 8)},
                );
            },
        }
    }

    /// Balanced BLOCK_K=128, NUM_SGS=4 (8 KiB SRAM) Narrow W8A8 NAX GEMM for `M < 48` & `K % 512 == 0`.
    pub fn encodeMatmulI8W8A8PcNarrowBk128Sg4(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % 128) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.matmul_i8_w8a8_nax_pc_narrow_bk128_sg4 orelse return error.Metal4Unavailable);
        const padded_m = std.mem.alignForward(usize, m, 16);
        const x_avail = if (x_i8.buffer.logical_bytes > x_i8.offset) x_i8.buffer.logical_bytes - x_i8.offset else 0;
        const x_padded_flag: u32 = if (padded_m > m and x_avail >= padded_m * k) 2 else 0;
        const params = MuseW8A8NarrowParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_k128 = try checkedU32(k / 128),
            .flags = (if (bias != null) @as(u32, 1) else 0) | x_padded_flag,
        };
        const bias_slice = bias orelse out_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ divCeilU64(@intCast(n), 32), divCeilU64(@intCast(m), 16), 1 },
            .{ 128, 1, 1 },
            &.{ x_i8.binding(0), x_scales.binding(1), w_i8.binding(2), w_scales.binding(3), bias_slice.binding(4), out_f32.binding(5) },
            &.{BytesBinding.fromValue(MuseW8A8NarrowParams, &params, 6)},
        );
    }

    /// Balanced BLOCK_K=128, NUM_SGS=4 (8 KiB SRAM) Stacked-4 Narrow W8A8 NAX GEMM for `M < 48` & `K % 512 == 0`.
    pub fn encodeMatmulI8W8A8PcNarrowStacked4Bk128Sg4(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_stacked: BufferSlice,
        s_stacked: BufferSlice,
        out0: BufferSlice,
        out1: ?BufferSlice,
        out2: ?BufferSlice,
        out3: ?BufferSlice,
        m: usize,
        k: usize,
        num_slices: usize,
        slice_rows: [4]usize,
        scale_elem_offsets: [4]usize,
        contiguous_out: bool,
    ) MetalError!void {
        if (m == 0 or num_slices == 0 or num_slices > 4) return;
        if (k == 0 or (k % 128) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.matmul_i8_w8a8_nax_pc_narrow_stacked4_bk128_sg4 orelse return error.Metal4Unavailable);
        var total_n: usize = 0;
        var sr_u32: [4]u32 = .{ 0, 0, 0, 0 };
        var so_u32: [4]u32 = .{ 0, 0, 0, 0 };
        for (0..num_slices) |i| {
            total_n += slice_rows[i];
            sr_u32[i] = try checkedU32(slice_rows[i]);
            so_u32[i] = try checkedU32(scale_elem_offsets[i]);
        }
        if (total_n == 0) return;
        const padded_m = std.mem.alignForward(usize, m, 16);
        const x_avail = if (x_i8.buffer.logical_bytes > x_i8.offset) x_i8.buffer.logical_bytes - x_i8.offset else 0;
        const x_padded_flag: u32 = if (padded_m > m and x_avail >= padded_m * k) 2 else 0;
        const params = MuseW8A8NarrowStacked4Params{
            .m = try checkedU32(m),
            .k = try checkedU32(k),
            .num_k128 = try checkedU32(k / 128),
            .num_slices = try checkedU32(num_slices),
            .slice_rows = sr_u32,
            .scale_offsets = so_u32,
            .out_mode = (if (contiguous_out) @as(u32, 1) else 0) | x_padded_flag,
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ divCeilU64(@intCast(total_n), 32), divCeilU64(@intCast(m), 16), 1 },
            .{ 128, 1, 1 },
            &.{
                x_i8.binding(0),
                x_scales.binding(1),
                w_stacked.binding(2),
                s_stacked.binding(3),
                out0.binding(4),
                (out1 orelse out0).binding(5),
                (out2 orelse out0).binding(6),
                (out3 orelse out0).binding(7),
            },
            &.{BytesBinding.fromValue(MuseW8A8NarrowStacked4Params, &params, 8)},
        );
    }

    /// Zero-barrier, 0-SRAM Layout-S Narrow W8A8 NAX GEMM (`16x128`, `16x256`, `32x128`, `32x256`)
    /// OR single-call contiguous `K/4` Split-K (`16x32_contig_sg4`) when `N` is small (`N < 16384`) at `M <= 16`.
    pub fn encodeMatmulI8W8A8PcNarrowFast(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % 128) != 0) return error.InvalidThreadgroupSize;
        const bias_slice = bias orelse out_f32;
        const x_avail = if (x_i8.buffer.logical_bytes > x_i8.offset) x_i8.buffer.logical_bytes - x_i8.offset else 0;

        // Static-slice BLOCK_K=64 Split-K (0% imbalance on Muse K=4096/6656/19968, 16 KiB SRAM -> 2 TGs/core!)
        if (m <= 16) {
            if ((k % 512) == 0 and self.matmul_i8_w8a8_nax_pc_narrow_16x32_bk64_sg8 != null) {
                const padded_m = std.mem.alignForward(usize, m, 16);
                const x_padded_flag: u32 = if (padded_m > m and x_avail >= padded_m * k) 2 else 0;
                const params = MuseW8A8NarrowParams{
                    .m = try checkedU32(m),
                    .n = try checkedU32(n),
                    .k = try checkedU32(k),
                    .num_k128 = try checkedU32(k / 128),
                    .flags = (if (bias != null) @as(u32, 1) else 0) | x_padded_flag,
                };
                try enc.dispatchThreadgroups(
                    &self.matmul_i8_w8a8_nax_pc_narrow_16x32_bk64_sg8.?,
                    .{ divCeilU64(@intCast(n), 32), divCeilU64(@intCast(m), 16), 1 },
                    .{ 256, 1, 1 },
                    &.{ x_i8.binding(0), x_scales.binding(1), w_i8.binding(2), w_scales.binding(3), bias_slice.binding(4), out_f32.binding(5) },
                    &.{BytesBinding.fromValue(MuseW8A8NarrowParams, &params, 6)},
                );
                return;
            }
        } else if (m <= 32) {
            if ((k % 512) == 0 and self.matmul_i8_w8a8_nax_pc_narrow_32x32_bk64_sg8 != null) {
                const padded_m = std.mem.alignForward(usize, m, 32);
                const x_padded_flag: u32 = if (padded_m > m and x_avail >= padded_m * k) 2 else 0;
                const params = MuseW8A8NarrowParams{
                    .m = try checkedU32(m),
                    .n = try checkedU32(n),
                    .k = try checkedU32(k),
                    .num_k128 = try checkedU32(k / 128),
                    .flags = (if (bias != null) @as(u32, 1) else 0) | x_padded_flag,
                };
                try enc.dispatchThreadgroups(
                    &self.matmul_i8_w8a8_nax_pc_narrow_32x32_bk64_sg8.?,
                    .{ divCeilU64(@intCast(n), 32), divCeilU64(@intCast(m), 32), 1 },
                    .{ 256, 1, 1 },
                    &.{ x_i8.binding(0), x_scales.binding(1), w_i8.binding(2), w_scales.binding(3), bias_slice.binding(4), out_f32.binding(5) },
                    &.{BytesBinding.fromValue(MuseW8A8NarrowParams, &params, 6)},
                );
                return;
            }
        } else {
            if ((k % 512) == 0 and self.matmul_i8_w8a8_nax_pc_narrow_64x32_bk128_sg8 != null) {
                const padded_m = std.mem.alignForward(usize, m, 64);
                const x_padded_flag: u32 = if (padded_m > m and x_avail >= padded_m * k) 2 else 0;
                const params = MuseW8A8NarrowParams{
                    .m = try checkedU32(m),
                    .n = try checkedU32(n),
                    .k = try checkedU32(k),
                    .num_k128 = try checkedU32(k / 128),
                    .flags = (if (bias != null) @as(u32, 1) else 0) | x_padded_flag,
                };
                try enc.dispatchThreadgroups(
                    &self.matmul_i8_w8a8_nax_pc_narrow_64x32_bk128_sg8.?,
                    .{ divCeilU64(@intCast(n), 32), divCeilU64(@intCast(m), 64), 1 },
                    .{ 256, 1, 1 },
                    &.{ x_i8.binding(0), x_scales.binding(1), w_i8.binding(2), w_scales.binding(3), bias_slice.binding(4), out_f32.binding(5) },
                    &.{BytesBinding.fromValue(MuseW8A8NarrowParams, &params, 6)},
                );
                return;
            }
        }
        return self.encodeMatmulI8W8A8PcNarrowBk128Sg4(enc, x_i8, x_scales, w_i8, w_scales, bias, out_f32, m, n, k);
    }

    pub fn encodeMatmulI8W8A8PcNarrowStacked4Fast(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_stacked: BufferSlice,
        s_stacked: BufferSlice,
        out0: BufferSlice,
        out1: ?BufferSlice,
        out2: ?BufferSlice,
        out3: ?BufferSlice,
        m: usize,
        k: usize,
        num_slices: usize,
        slice_rows: [4]usize,
        scale_elem_offsets: [4]usize,
        contiguous_out: bool,
    ) MetalError!void {
        if (m == 0 or num_slices == 0 or num_slices > 4) return;
        if (k == 0 or (k % 128) != 0) return error.InvalidThreadgroupSize;
        var total_n: usize = 0;
        var sr_u32: [4]u32 = .{ 0, 0, 0, 0 };
        var so_u32: [4]u32 = .{ 0, 0, 0, 0 };
        for (0..num_slices) |i| {
            total_n += slice_rows[i];
            sr_u32[i] = try checkedU32(slice_rows[i]);
            so_u32[i] = try checkedU32(scale_elem_offsets[i]);
        }
        if (total_n == 0) return;
        const x_avail = if (x_i8.buffer.logical_bytes > x_i8.offset) x_i8.buffer.logical_bytes - x_i8.offset else 0;

        if (m <= 16) {
            if ((k % 512) == 0 and self.matmul_i8_w8a8_nax_pc_narrow_stacked4_16x32_bk64_sg8 != null) {
                const padded_m = std.mem.alignForward(usize, m, 16);
                const x_padded_flag: u32 = if (padded_m > m and x_avail >= padded_m * k) 2 else 0;
                const params = MuseW8A8NarrowStacked4Params{
                    .m = try checkedU32(m),
                    .k = try checkedU32(k),
                    .num_k128 = try checkedU32(k / 128),
                    .num_slices = try checkedU32(num_slices),
                    .slice_rows = sr_u32,
                    .scale_offsets = so_u32,
                    .out_mode = (if (contiguous_out) @as(u32, 1) else 0) | x_padded_flag,
                };
                try enc.dispatchThreadgroups(
                    &self.matmul_i8_w8a8_nax_pc_narrow_stacked4_16x32_bk64_sg8.?,
                    .{ divCeilU64(@intCast(total_n), 32), divCeilU64(@intCast(m), 16), 1 },
                    .{ 256, 1, 1 },
                    &.{ x_i8.binding(0), x_scales.binding(1), w_stacked.binding(2), s_stacked.binding(3), out0.binding(4), (out1 orelse out0).binding(5), (out2 orelse out0).binding(6), (out3 orelse out0).binding(7) },
                    &.{BytesBinding.fromValue(MuseW8A8NarrowStacked4Params, &params, 8)},
                );
                return;
            }
        } else if (m <= 32) {
            if ((k % 512) == 0 and self.matmul_i8_w8a8_nax_pc_narrow_stacked4_32x32_bk64_sg8 != null) {
                const padded_m = std.mem.alignForward(usize, m, 32);
                const x_padded_flag: u32 = if (padded_m > m and x_avail >= padded_m * k) 2 else 0;
                const params = MuseW8A8NarrowStacked4Params{
                    .m = try checkedU32(m),
                    .k = try checkedU32(k),
                    .num_k128 = try checkedU32(k / 128),
                    .num_slices = try checkedU32(num_slices),
                    .slice_rows = sr_u32,
                    .scale_offsets = so_u32,
                    .out_mode = (if (contiguous_out) @as(u32, 1) else 0) | x_padded_flag,
                };
                try enc.dispatchThreadgroups(
                    &self.matmul_i8_w8a8_nax_pc_narrow_stacked4_32x32_bk64_sg8.?,
                    .{ divCeilU64(@intCast(total_n), 32), divCeilU64(@intCast(m), 32), 1 },
                    .{ 256, 1, 1 },
                    &.{ x_i8.binding(0), x_scales.binding(1), w_stacked.binding(2), s_stacked.binding(3), out0.binding(4), (out1 orelse out0).binding(5), (out2 orelse out0).binding(6), (out3 orelse out0).binding(7) },
                    &.{BytesBinding.fromValue(MuseW8A8NarrowStacked4Params, &params, 8)},
                );
                return;
            }
        } else {
            if ((k % 512) == 0 and self.matmul_i8_w8a8_nax_pc_narrow_stacked4_64x32_bk128_sg8 != null) {
                const padded_m = std.mem.alignForward(usize, m, 64);
                const x_padded_flag: u32 = if (padded_m > m and x_avail >= padded_m * k) 2 else 0;
                const params = MuseW8A8NarrowStacked4Params{
                    .m = try checkedU32(m),
                    .k = try checkedU32(k),
                    .num_k128 = try checkedU32(k / 128),
                    .num_slices = try checkedU32(num_slices),
                    .slice_rows = sr_u32,
                    .scale_offsets = so_u32,
                    .out_mode = (if (contiguous_out) @as(u32, 1) else 0) | x_padded_flag,
                };
                try enc.dispatchThreadgroups(
                    &self.matmul_i8_w8a8_nax_pc_narrow_stacked4_64x32_bk128_sg8.?,
                    .{ divCeilU64(@intCast(total_n), 32), divCeilU64(@intCast(m), 64), 1 },
                    .{ 256, 1, 1 },
                    &.{ x_i8.binding(0), x_scales.binding(1), w_stacked.binding(2), s_stacked.binding(3), out0.binding(4), (out1 orelse out0).binding(5), (out2 orelse out0).binding(6), (out3 orelse out0).binding(7) },
                    &.{BytesBinding.fromValue(MuseW8A8NarrowStacked4Params, &params, 8)},
                );
                return;
            }
        }
        return self.encodeMatmulI8W8A8PcNarrowStacked4Bk128Sg4(
            enc,
            x_i8,
            x_scales,
            w_stacked,
            s_stacked,
            out0,
            out1,
            out2,
            out3,
            m,
            k,
            num_slices,
            slice_rows,
            scale_elem_offsets,
            contiguous_out,
        );
    }

    pub fn encodeMatmulI8W8A8PcPrefill128x128Sg8(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        bias: ?BufferSlice,
        out_f32: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        const pipe = &(self.matmul_i8_w8a8_nax_pc_prefill_128x128_sg8 orelse return error.Metal4Unavailable);
        const params = MuseW8A8NarrowParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_k128 = try checkedU32(k / 128),
            .flags = if (bias != null) 1 else 0,
        };
        const bias_slice = bias orelse out_f32;
        try enc.dispatchThreadgroups(
            pipe,
            .{ divCeilU64(@intCast(n), 128), divCeilU64(@intCast(m), 128), 1 },
            .{ 256, 1, 1 },
            &.{ x_i8.binding(0), x_scales.binding(1), w_i8.binding(2), w_scales.binding(3), bias_slice.binding(4), out_f32.binding(5) },
            &.{BytesBinding.fromValue(MuseW8A8NarrowParams, &params, 6)},
        );
    }

    pub fn encodeMatmulI8W8A8PcPrefillStacked4128x128Sg8(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_stacked: BufferSlice,
        s_stacked: BufferSlice,
        out0: BufferSlice,
        out1: ?BufferSlice,
        out2: ?BufferSlice,
        out3: ?BufferSlice,
        m: usize,
        k: usize,
        num_slices: usize,
        slice_rows: [4]usize,
        scale_elem_offsets: [4]usize,
        contiguous_out: bool,
    ) MetalError!void {
        if (m == 0 or num_slices == 0 or num_slices > 4) return;
        const pipe = &(self.matmul_i8_w8a8_nax_pc_prefill_stacked4_128x128_sg8 orelse return error.Metal4Unavailable);
        var total_n: usize = 0;
        var sr_u32: [4]u32 = .{ 0, 0, 0, 0 };
        var so_u32: [4]u32 = .{ 0, 0, 0, 0 };
        for (0..num_slices) |i| {
            total_n += slice_rows[i];
            sr_u32[i] = try checkedU32(slice_rows[i]);
            so_u32[i] = try checkedU32(scale_elem_offsets[i]);
        }
        if (total_n == 0) return;
        const params = MuseW8A8NarrowStacked4Params{
            .m = try checkedU32(m),
            .k = try checkedU32(k),
            .num_k128 = try checkedU32(k / 128),
            .num_slices = try checkedU32(num_slices),
            .slice_rows = sr_u32,
            .scale_offsets = so_u32,
            .out_mode = if (contiguous_out) 1 else 0,
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ divCeilU64(@intCast(total_n), 128), divCeilU64(@intCast(m), 128), 1 },
            .{ 256, 1, 1 },
            &.{
                x_i8.binding(0),
                x_scales.binding(1),
                w_stacked.binding(2),
                s_stacked.binding(3),
                out0.binding(4),
                (out1 orelse out0).binding(5),
                (out2 orelse out0).binding(6),
                (out3 orelse out0).binding(7),
            },
            &.{BytesBinding.fromValue(MuseW8A8NarrowStacked4Params, &params, 8)},
        );
    }

    /// Fused zero-DRAM-logits Split-K LM head + GPU argmax (`M = 1..64`, single weight read for `M <= 64`!).
    pub fn encodeLmHeadArgmaxSplitK(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        part_v: BufferSlice,
        part_i: BufferSlice,
        out_tokens: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        if (k == 0 or (k % 64) != 0) return error.InvalidThreadgroupSize;
        const num_tiles_n = (n + 31) / 32;
        const x_avail = if (x_i8.buffer.logical_bytes > x_i8.offset) x_i8.buffer.logical_bytes - x_i8.offset else 0;

        const use_m64 = (m > 32 and (k % 512) == 0 and self.lm_head_argmax_splitk_64x32_sg8 != null);
        const use_m32 = (!use_m64 and m > 16 and self.lm_head_argmax_splitk_32x32_sg8 != null);
        const tile_m: usize = if (use_m64) 64 else if (use_m32) 32 else 16;
        const pipe = if (use_m64)
            &self.lm_head_argmax_splitk_64x32_sg8.?
        else if (use_m32)
            &self.lm_head_argmax_splitk_32x32_sg8.?
        else
            &(self.lm_head_argmax_splitk_16x32_sg8 orelse return error.Metal4Unavailable);

        const padded_m = std.mem.alignForward(usize, m, tile_m);
        const x_padded_flag: u32 = if (padded_m > m and x_avail >= padded_m * k) 2 else 0;
        const params = MuseLmHeadArgmaxParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_tiles_n = try checkedU32(num_tiles_n),
            .flags = x_padded_flag,
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_tiles_n), divCeilU64(@intCast(m), @intCast(tile_m)), 1 },
            .{ 256, 1, 1 },
            &.{ x_i8.binding(0), x_scales.binding(1), w_i8.binding(2), w_scales.binding(3), part_v.binding(4), part_i.binding(5) },
            &.{BytesBinding.fromValue(MuseLmHeadArgmaxParams, &params, 6)},
        );
        enc.memoryBarrier();
        const rparams = MuseArgmaxParams{
            .rows = try checkedU32(m),
            .vocab_size = try checkedU32(n),
            .num_splits = try checkedU32(num_tiles_n),
        };
        try enc.dispatchThreadgroups(
            &self.argmax_reduce_partials_f32,
            .{ @intCast(m), 1, 1 },
            .{ 256, 1, 1 },
            &.{ part_v.binding(0), part_i.binding(1), out_tokens.binding(2) },
            &.{BytesBinding.fromValue(MuseArgmaxParams, &rparams, 3)},
        );
    }

    /// Fused Prefill MLP Gate+Up + SiLU + FWHT-256 + Per-Row I8-PC Quantize (`M >= 64`, `FF % 256 == 0`).
    /// Eliminates `mlp_gate_buf` + `mlp_up_buf` DRAM writes & reads (34.03 GB/chunk on Muse 30B!).
    pub fn encodeFusedMlpGateUpSiluFwhtI8Pc(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_stacked: BufferSlice,
        s_stacked: BufferSlice,
        x_rot: BufferSlice,
        part_amax: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        m: usize,
        ff: usize,
        k: usize,
        scale_off_gate: usize,
        scale_off_up: usize,
        seed: u32,
    ) MetalError!void {
        if (m == 0 or ff == 0) return;
        if ((ff % config_mod.HINT8_BLOCK_SIZE) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.mlp_gate_up_silu_fwht_rot_amax_64x256 orelse return error.Metal4Unavailable);
        const num_blocks = ff / config_mod.HINT8_BLOCK_SIZE;
        const params = MuseMlpGateUpSiluFwhtParams{
            .m = try checkedU32(m),
            .ff = try checkedU32(ff),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .scale_off_gate = try checkedU32(scale_off_gate),
            .scale_off_up = try checkedU32(scale_off_up),
            .seed = seed,
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_blocks), divCeilU64(@intCast(m), 64), 1 },
            .{ 512, 1, 1 },
            &.{ x_i8.binding(0), x_scales.binding(1), w_stacked.binding(2), s_stacked.binding(3), x_rot.binding(4), part_amax.binding(5) },
            &.{BytesBinding.fromValue(MuseMlpGateUpSiluFwhtParams, &params, 6)},
        );
        enc.memoryBarrier();
        const qparams = MuseSiluFwhtParams{
            .seq_len = try checkedU32(m),
            .dim = try checkedU32(ff),
            .num_blocks = try checkedU32(num_blocks),
            .seed = seed,
        };
        try enc.dispatchThreadgroups(
            &self.quantize_f32_pc_from_block_amax,
            .{ divCeilU64(@intCast(num_blocks), 4), @intCast(m), 1 },
            .{ 128, 1, 1 },
            &.{ x_rot.binding(0), part_amax.binding(1), out_i8.binding(2), out_scales.binding(3) },
            &.{BytesBinding.fromValue(MuseSiluFwhtParams, &qparams, 4)},
        );
    }

    pub fn canSinglePassSiluFwhtI8Pc(self: *const MuseKernelLib, dim: usize) bool {
        if (dim == 0 or (dim % config_mod.HINT8_BLOCK_SIZE) != 0) return false;
        const num_blocks = dim / config_mod.HINT8_BLOCK_SIZE;
        if (num_blocks == 0 or num_blocks > 96) return false;
        const num_sgs = (num_blocks + 2) / 3;
        return @as(u64, @intCast(num_sgs * 32)) <= self.silu_mul_fwht_i8_pc.max_total_threads_per_threadgroup;
    }

    pub fn encodeSiluMulFwhtI8Pc(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        gate_buf: BufferSlice,
        up_buf: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        seq_len: usize,
        dim: usize,
        seed: u32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const num_blocks = dim / config_mod.HINT8_BLOCK_SIZE;
        const num_sgs = (num_blocks + 2) / 3;
        const params = MuseSiluFwhtParams{
            .seq_len = try checkedU32(seq_len),
            .dim = try checkedU32(dim),
            .num_blocks = try checkedU32(num_blocks),
            .seed = seed,
        };
        try enc.dispatchThreadgroups(
            &self.silu_mul_fwht_i8_pc,
            .{ @intCast(seq_len), 1, 1 },
            .{ @intCast(num_sgs * 32), 1, 1 },
            &.{ gate_buf.binding(0), up_buf.binding(1), out_i8.binding(2), out_scales.binding(3) },
            &.{BytesBinding.fromValue(MuseSiluFwhtParams, &params, 4)},
        );
    }

    pub fn encodeSdpaReduce(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        partial_out: BufferSlice,
        partial_m: BufferSlice,
        partial_l: BufferSlice,
        attn_out: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        num_splits: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = MuseSdpaParams{
            .seq_len = try checkedU32(seq_len),
            .start_pos = 0,
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = 1,
            .head_dim = try checkedU32(head_dim),
            .kv_cap = 1,
            .sliding_window = 0,
            .kv_fmt = 0,
            .num_splits = try checkedU32(num_splits),
            .inv_sqrt_hd = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            .kv_cap_mask = 0,
        };
        try enc.dispatchThreadgroups(
            &self.sdpa_reduce,
            .{ @intCast(n_heads), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ partial_out.binding(0), partial_m.binding(1), partial_l.binding(2), attn_out.binding(3) },
            &.{BytesBinding.fromValue(MuseSdpaParams, &params, 4)},
        );
    }

    pub fn canFuseReduceGateFwht(self: *const MuseKernelLib, n_heads: usize, head_dim: usize, use_i8: bool) bool {
        const q_dim = n_heads * head_dim;
        if (q_dim == 0 or (q_dim % config_mod.HINT8_BLOCK_SIZE) != 0 or (head_dim % 8) != 0) return false;
        const num_blocks = q_dim / config_mod.HINT8_BLOCK_SIZE;
        if (num_blocks == 0) return false;
        if (!use_i8) return true;
        if (num_blocks > 32) return false;
        return @as(u64, @intCast(num_blocks * 32)) <= self.sdpa_reduce_gate_fwht_i8_pc.max_total_threads_per_threadgroup;
    }

    pub fn encodeSdpaReduceGateFwhtF32(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        partial_out: BufferSlice,
        partial_m: BufferSlice,
        partial_l: BufferSlice,
        gate_buf: BufferSlice,
        out_rot: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        num_splits: usize,
        seed: u32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const q_dim = n_heads * head_dim;
        const num_blocks = q_dim / config_mod.HINT8_BLOCK_SIZE;
        const params = MuseReduceGateFwhtParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .num_splits = try checkedU32(num_splits),
            .q_dim = try checkedU32(q_dim),
            .num_blocks = try checkedU32(num_blocks),
            .seed = seed,
        };
        try enc.dispatchThreadgroups(
            &self.sdpa_reduce_gate_fwht_f32,
            .{ @intCast(num_blocks), @intCast(seq_len), 1 },
            .{ 32, 1, 1 },
            &.{ partial_out.binding(0), partial_m.binding(1), partial_l.binding(2), gate_buf.binding(3), out_rot.binding(4) },
            &.{BytesBinding.fromValue(MuseReduceGateFwhtParams, &params, 5)},
        );
    }

    pub fn encodeSdpaReduceGateFwhtI8Pc(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        partial_out: BufferSlice,
        partial_m: BufferSlice,
        partial_l: BufferSlice,
        gate_buf: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        num_splits: usize,
        seed: u32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const q_dim = n_heads * head_dim;
        const num_blocks = q_dim / config_mod.HINT8_BLOCK_SIZE;
        const params = MuseReduceGateFwhtParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .num_splits = try checkedU32(num_splits),
            .q_dim = try checkedU32(q_dim),
            .num_blocks = try checkedU32(num_blocks),
            .seed = seed,
        };
        try enc.dispatchThreadgroups(
            &self.sdpa_reduce_gate_fwht_i8_pc,
            .{ @intCast(seq_len), 1, 1 },
            .{ @intCast(num_blocks * 32), 1, 1 },
            &.{
                partial_out.binding(0),
                partial_m.binding(1),
                partial_l.binding(2),
                gate_buf.binding(3),
                out_i8.binding(4),
                out_scales.binding(5),
            },
            &.{BytesBinding.fromValue(MuseReduceGateFwhtParams, &params, 6)},
        );
    }

    pub fn canFusePostPreNorm(self: *const MuseKernelLib, hidden_size: usize, use_i8: bool) bool {
        if (hidden_size == 0 or (hidden_size % config_mod.HINT8_BLOCK_SIZE) != 0) return false;
        const num_blocks = hidden_size / config_mod.HINT8_BLOCK_SIZE;
        if (num_blocks == 0 or num_blocks > 64) return false;
        const num_sgs = (num_blocks + 1) / 2;
        const max_tg = if (use_i8)
            self.post_norm_res_pre_norm_i8_pc.max_total_threads_per_threadgroup
        else
            self.post_norm_res_pre_norm_rot_f32.max_total_threads_per_threadgroup;
        return @as(u64, @intCast(num_sgs * 32)) <= max_tg;
    }

    pub fn encodePostNormResPreNormRotF32(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        residual: BufferSlice,
        branch: BufferSlice,
        post_norm_w: BufferSlice,
        pre_norm_w: BufferSlice,
        out_rot: BufferSlice,
        seq_len: usize,
        hidden_size: usize,
        post_eps: f32,
        pre_eps: f32,
        seed: u32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const num_blocks = hidden_size / config_mod.HINT8_BLOCK_SIZE;
        const num_sgs = (num_blocks + 1) / 2;
        const params = MuseFusedPostPreNormParams{
            .seq_len = try checkedU32(seq_len),
            .hidden_size = try checkedU32(hidden_size),
            .num_blocks = try checkedU32(num_blocks),
            .seed = seed,
            .post_eps = post_eps,
            .pre_eps = pre_eps,
        };
        try enc.dispatchThreadgroups(
            &self.post_norm_res_pre_norm_rot_f32,
            .{ @intCast(seq_len), 1, 1 },
            .{ @intCast(num_sgs * 32), 1, 1 },
            &.{ residual.binding(0), branch.binding(1), post_norm_w.binding(2), pre_norm_w.binding(3), out_rot.binding(4) },
            &.{BytesBinding.fromValue(MuseFusedPostPreNormParams, &params, 5)},
        );
    }

    pub fn encodePostNormResPreNormI8Pc(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        residual: BufferSlice,
        branch: BufferSlice,
        post_norm_w: BufferSlice,
        pre_norm_w: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        seq_len: usize,
        hidden_size: usize,
        post_eps: f32,
        pre_eps: f32,
        seed: u32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const num_blocks = hidden_size / config_mod.HINT8_BLOCK_SIZE;
        const num_sgs = (num_blocks + 1) / 2;
        const params = MuseFusedPostPreNormParams{
            .seq_len = try checkedU32(seq_len),
            .hidden_size = try checkedU32(hidden_size),
            .num_blocks = try checkedU32(num_blocks),
            .seed = seed,
            .post_eps = post_eps,
            .pre_eps = pre_eps,
        };
        try enc.dispatchThreadgroups(
            &self.post_norm_res_pre_norm_i8_pc,
            .{ @intCast(seq_len), 1, 1 },
            .{ @intCast(num_sgs * 32), 1, 1 },
            &.{
                residual.binding(0),
                branch.binding(1),
                post_norm_w.binding(2),
                pre_norm_w.binding(3),
                out_i8.binding(4),
                out_scales.binding(5),
            },
            &.{BytesBinding.fromValue(MuseFusedPostPreNormParams, &params, 6)},
        );
    }

    pub fn encodeArgmaxRowsF32(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        out_tokens: BufferSlice,
        rows: usize,
        vocab_size: usize,
    ) MetalError!void {
        if (rows == 0 or vocab_size == 0) return;
        const params = MuseArgmaxParams{
            .rows = try checkedU32(rows),
            .vocab_size = try checkedU32(vocab_size),
            .num_splits = 1,
        };
        const tg: u64 = @min(@as(u64, 1024), self.argmax_rows_f32.max_total_threads_per_threadgroup);
        try enc.dispatchThreadgroups(
            &self.argmax_rows_f32,
            .{ @intCast(rows), 1, 1 },
            .{ tg, 1, 1 },
            &.{ logits.binding(0), out_tokens.binding(1) },
            &.{BytesBinding.fromValue(MuseArgmaxParams, &params, 2)},
        );
    }

    pub fn encodeArgmaxRowsSplitVF32(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        partial_v: BufferSlice,
        partial_i: BufferSlice,
        out_tokens: BufferSlice,
        rows: usize,
        vocab_size: usize,
        num_splits: usize,
    ) MetalError!void {
        if (rows == 0 or vocab_size == 0) return;
        if (vocab_size < 16384 or num_splits <= 1 or num_splits > 32) {
            return self.encodeArgmaxRowsF32(enc, logits, out_tokens, rows, vocab_size);
        }
        const params = MuseArgmaxParams{
            .rows = try checkedU32(rows),
            .vocab_size = try checkedU32(vocab_size),
            .num_splits = try checkedU32(num_splits),
        };
        try enc.dispatchThreadgroups(
            &self.argmax_rows_splitv_stage1_f32,
            .{ @intCast(num_splits), @intCast(rows), 1 },
            .{ 256, 1, 1 },
            &.{ logits.binding(0), partial_v.binding(1), partial_i.binding(2) },
            &.{BytesBinding.fromValue(MuseArgmaxParams, &params, 3)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.argmax_rows_splitv_stage2_f32,
            .{ @intCast(rows), 1, 1 },
            .{ 32, 1, 1 },
            &.{ partial_v.binding(0), partial_i.binding(1), out_tokens.binding(2) },
            &.{BytesBinding.fromValue(MuseArgmaxParams, &params, 3)},
        );
    }

    pub fn encodePostNormAddResidual(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        residual: BufferSlice,
        branch: BufferSlice,
        norm_w: BufferSlice,
        seq_len: usize,
        hidden_size: usize,
        eps: f32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = MusePostNormParams{
            .seq_len = try checkedU32(seq_len),
            .hidden_size = try checkedU32(hidden_size),
            .eps = eps,
        };
        const tg: u64 = @min(@as(u64, 256), self.post_norm_add_residual.max_total_threads_per_threadgroup);
        try enc.dispatchThreadgroups(
            &self.post_norm_add_residual,
            .{ @intCast(seq_len), 1, 1 },
            .{ tg, 1, 1 },
            &.{ residual.binding(0), branch.binding(1), norm_w.binding(2) },
            &.{BytesBinding.fromValue(MusePostNormParams, &params, 3)},
        );
    }

    pub fn encodeLogitScaleSoftcap(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        logits: BufferSlice,
        count: usize,
        output_multiplier: f32,
        softcap: f32,
    ) MetalError!void {
        if (count == 0) return;
        const params = MuseLogitPostParams{
            .count = try checkedU32(count),
            .output_multiplier = output_multiplier,
            .softcap = softcap,
        };
        try enc.dispatchThreadgroups(
            &self.logit_scale_softcap,
            .{ divCeilU64(@intCast(count), 1024), 1, 1 },
            .{ 256, 1, 1 },
            &.{logits.binding(0)},
            &.{BytesBinding.fromValue(MuseLogitPostParams, &params, 1)},
        );
    }

    pub fn encodeCopyTapHidden(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        src_h: BufferSlice,
        dst_taps: BufferSlice,
        seq_len: usize,
        hidden_size: usize,
        num_taps: usize,
        tap_idx: usize,
    ) MetalError!void {
        if (seq_len == 0) return;
        const params = MuseTapCopyParams{
            .seq_len = try checkedU32(seq_len),
            .hidden_size = try checkedU32(hidden_size),
            .num_taps = try checkedU32(num_taps),
            .tap_idx = try checkedU32(tap_idx),
        };
        try enc.dispatchThreadgroups(
            &self.copy_tap_hidden,
            .{ divCeilU64(@intCast(hidden_size), 256), @intCast(seq_len), 1 },
            .{ 256, 1, 1 },
            &.{ src_h.binding(0), dst_taps.binding(1) },
            &.{BytesBinding.fromValue(MuseTapCopyParams, &params, 2)},
        );
    }

    pub fn encodeVisionPatchPosLn(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        patches: BufferSlice,
        patch_w: BufferSlice,
        pos_table: BufferSlice,
        ln_w: BufferSlice,
        ln_b: BufferSlice,
        out_h: BufferSlice,
        num_patches: usize,
        patch_in: usize,
        dv: usize,
        gh: usize,
        gw: usize,
        pos_h: usize,
        pos_w: usize,
        use_ij: bool,
        ln_eps: f32,
    ) MetalError!void {
        if (num_patches == 0) return;
        const params = MuseVisPatchParams{
            .num_patches = try checkedU32(num_patches),
            .patch_in = try checkedU32(patch_in),
            .dv = try checkedU32(dv),
            .gh = try checkedU32(gh),
            .gw = try checkedU32(gw),
            .pos_h = try checkedU32(pos_h),
            .pos_w = try checkedU32(pos_w),
            .use_ij = if (use_ij) 1 else 0,
            .ln_eps = ln_eps,
        };
        const tg: u64 = @min(@as(u64, 256), self.vision_patch_pos_ln.max_total_threads_per_threadgroup);
        try enc.dispatchThreadgroups(
            &self.vision_patch_pos_ln,
            .{ @intCast(num_patches), 1, 1 },
            .{ tg, 1, 1 },
            &.{ patches.binding(0), patch_w.binding(1), pos_table.binding(2), ln_w.binding(3), ln_b.binding(4), out_h.binding(5) },
            &.{BytesBinding.fromValue(MuseVisPatchParams, &params, 6)},
        );
    }

    pub fn encodeVisionLayerNorm(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: BufferSlice,
        b: BufferSlice,
        y: BufferSlice,
        rows: usize,
        dim: usize,
        eps: f32,
    ) MetalError!void {
        if (rows == 0) return;
        const params = MuseVisLnParams{
            .rows = try checkedU32(rows),
            .dim = try checkedU32(dim),
            .eps = eps,
        };
        const tg: u64 = @min(@as(u64, 256), self.vision_layernorm_f32.max_total_threads_per_threadgroup);
        try enc.dispatchThreadgroups(
            &self.vision_layernorm_f32,
            .{ @intCast(rows), 1, 1 },
            .{ tg, 1, 1 },
            &.{ x.binding(0), w.binding(1), b.binding(2), y.binding(3) },
            &.{BytesBinding.fromValue(MuseVisLnParams, &params, 4)},
        );
    }

    pub fn encodeVision2dRope(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        q_buf: BufferSlice,
        k_buf: BufferSlice,
        num_patches: usize,
        gw: usize,
        n_heads: usize,
        head_dim: usize,
        rope_theta: f32,
    ) MetalError!void {
        if (num_patches == 0) return;
        const params = MuseVisRopeParams{
            .num_patches = try checkedU32(num_patches),
            .gw = try checkedU32(gw),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rope_theta = rope_theta,
        };
        try enc.dispatchThreadgroups(
            &self.vision_2d_rope_f32,
            .{ @intCast(n_heads), @intCast(num_patches), 1 },
            .{ 32, 1, 1 },
            &.{ q_buf.binding(0), k_buf.binding(1) },
            &.{BytesBinding.fromValue(MuseVisRopeParams, &params, 2)},
        );
    }

    pub fn hasVisionSdpaNaxHd96(self: *const MuseKernelLib) bool {
        return self.vision_sdpa_nax_hd96 != null;
    }

    pub fn encodeVisionSdpaScalar(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        q_buf: BufferSlice,
        k_buf: BufferSlice,
        v_buf: BufferSlice,
        out_buf: BufferSlice,
        num_patches: usize,
        gh: usize,
        gw: usize,
        n_heads: usize,
        head_dim: usize,
        win_patches: usize,
        is_window: bool,
    ) MetalError!void {
        if (num_patches == 0) return;
        const params = MuseVisSdpaParams{
            .num_patches = try checkedU32(num_patches),
            .gh = try checkedU32(gh),
            .gw = try checkedU32(gw),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .win_patches = try checkedU32(win_patches),
            .is_window = if (is_window) 1 else 0,
            .inv_sqrt_hd = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        try enc.dispatchThreadgroups(
            &self.vision_sdpa_f32,
            .{ @intCast(n_heads), @intCast(num_patches), 1 },
            .{ 32, 1, 1 },
            &.{ q_buf.binding(0), k_buf.binding(1), v_buf.binding(2), out_buf.binding(3) },
            &.{BytesBinding.fromValue(MuseVisSdpaParams, &params, 4)},
        );
    }

    pub fn encodeVisionSdpa(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        q_buf: BufferSlice,
        k_buf: BufferSlice,
        v_buf: BufferSlice,
        out_buf: BufferSlice,
        num_patches: usize,
        gh: usize,
        gw: usize,
        n_heads: usize,
        head_dim: usize,
        win_patches: usize,
        is_window: bool,
    ) MetalError!void {
        if (num_patches == 0) return;
        if (head_dim == 96) {
            if (self.vision_sdpa_nax_hd96) |*pipe| {
                const params = MuseVisSdpaParams{
                    .num_patches = try checkedU32(num_patches),
                    .gh = try checkedU32(gh),
                    .gw = try checkedU32(gw),
                    .n_heads = try checkedU32(n_heads),
                    .head_dim = 96,
                    .win_patches = try checkedU32(win_patches),
                    .is_window = if (is_window) 1 else 0,
                    .inv_sqrt_hd = 1.0 / @sqrt(@as(f32, 96.0)),
                };
                const num_win_r: usize = if (is_window) (gh + win_patches - 1) / win_patches else 1;
                const num_win_c: usize = if (is_window) (gw + win_patches - 1) / win_patches else 1;
                const max_win_n: usize = if (is_window) @min(win_patches, gh) * @min(win_patches, gw) else num_patches;
                try enc.dispatchThreadgroups(
                    pipe,
                    .{ @intCast(n_heads), divCeilU64(@intCast(max_win_n), 64), @intCast(num_win_r * num_win_c) },
                    .{ 128, 1, 1 },
                    &.{ q_buf.binding(0), k_buf.binding(1), v_buf.binding(2), out_buf.binding(3) },
                    &.{BytesBinding.fromValue(MuseVisSdpaParams, &params, 4)},
                );
                return;
            }
        }
        return self.encodeVisionSdpaScalar(enc, q_buf, k_buf, v_buf, out_buf, num_patches, gh, gw, n_heads, head_dim, win_patches, is_window);
    }

    pub fn canFuseVisionLnFwht(self: *const MuseKernelLib, dim: usize) bool {
        if (dim == 0 or (dim % config_mod.HINT8_BLOCK_SIZE) != 0) return false;
        const num_blocks = dim / config_mod.HINT8_BLOCK_SIZE;
        if (num_blocks == 0 or num_blocks > 32) return false;
        return @as(u64, @intCast(num_blocks * 32)) <= self.vision_ln_fwht_i8_pc.max_total_threads_per_threadgroup and
            @as(u64, @intCast(num_blocks * 32)) <= self.vision_add_ln_fwht_i8_pc.max_total_threads_per_threadgroup;
    }

    pub fn encodeVisionLnFwhtI8Pc(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        w: BufferSlice,
        b: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        rows: usize,
        dim: usize,
        eps: f32,
        seed: u32,
    ) MetalError!void {
        if (rows == 0) return;
        const num_blocks = dim / config_mod.HINT8_BLOCK_SIZE;
        const params = MuseVisFusedLnFwhtParams{
            .rows = try checkedU32(rows),
            .dim = try checkedU32(dim),
            .num_blocks = try checkedU32(num_blocks),
            .seed = seed,
            .eps = eps,
        };
        try enc.dispatchThreadgroups(
            &self.vision_ln_fwht_i8_pc,
            .{ @intCast(rows), 1, 1 },
            .{ @intCast(num_blocks * 32), 1, 1 },
            &.{ x.binding(0), w.binding(1), b.binding(2), out_i8.binding(3), out_scales.binding(4) },
            &.{BytesBinding.fromValue(MuseVisFusedLnFwhtParams, &params, 5)},
        );
    }

    pub fn encodeVisionAddLnFwhtI8Pc(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        h: BufferSlice,
        proj: BufferSlice,
        w: BufferSlice,
        b: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        rows: usize,
        dim: usize,
        eps: f32,
        seed: u32,
    ) MetalError!void {
        if (rows == 0) return;
        const num_blocks = dim / config_mod.HINT8_BLOCK_SIZE;
        const params = MuseVisFusedLnFwhtParams{
            .rows = try checkedU32(rows),
            .dim = try checkedU32(dim),
            .num_blocks = try checkedU32(num_blocks),
            .seed = seed,
            .eps = eps,
        };
        try enc.dispatchThreadgroups(
            &self.vision_add_ln_fwht_i8_pc,
            .{ @intCast(rows), 1, 1 },
            .{ @intCast(num_blocks * 32), 1, 1 },
            &.{ h.binding(0), proj.binding(1), w.binding(2), b.binding(3), out_i8.binding(4), out_scales.binding(5) },
            &.{BytesBinding.fromValue(MuseVisFusedLnFwhtParams, &params, 6)},
        );
    }

    pub fn canFuseVisionGeluFwht(self: *const MuseKernelLib, dim: usize) bool {
        if (dim == 0 or (dim % config_mod.HINT8_BLOCK_SIZE) != 0) return false;
        const num_blocks = dim / config_mod.HINT8_BLOCK_SIZE;
        if (num_blocks == 0 or num_blocks > 96) return false;
        const num_sgs = (num_blocks + 2) / 3;
        return @as(u64, @intCast(num_sgs * 32)) <= self.vision_gelu_fwht_i8_pc.max_total_threads_per_threadgroup;
    }

    pub fn encodeVisionGeluFwhtI8Pc(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        in_buf: BufferSlice,
        out_i8: BufferSlice,
        out_scales: BufferSlice,
        rows: usize,
        dim: usize,
        seed: u32,
    ) MetalError!void {
        if (rows == 0) return;
        const num_blocks = dim / config_mod.HINT8_BLOCK_SIZE;
        const num_sgs = (num_blocks + 2) / 3;
        const params = MuseSiluFwhtParams{
            .seq_len = try checkedU32(rows),
            .dim = try checkedU32(dim),
            .num_blocks = try checkedU32(num_blocks),
            .seed = seed,
        };
        try enc.dispatchThreadgroups(
            &self.vision_gelu_fwht_i8_pc,
            .{ @intCast(rows), 1, 1 },
            .{ @intCast(num_sgs * 32), 1, 1 },
            &.{ in_buf.binding(0), out_i8.binding(1), out_scales.binding(2) },
            &.{BytesBinding.fromValue(MuseSiluFwhtParams, &params, 3)},
        );
    }

    pub fn encodeVisionGeluExact(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const n = try checkedU32(count);
        try enc.dispatchThreadgroups(
            &self.vision_gelu_exact_f32,
            .{ divCeilU64(@intCast(count), 1024), 1, 1 },
            .{ 256, 1, 1 },
            &.{x.binding(0)},
            &.{BytesBinding.fromValue(u32, &n, 1)},
        );
    }

    pub fn encodeAddInplace(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        dst: BufferSlice,
        src: BufferSlice,
        count: usize,
    ) MetalError!void {
        if (count == 0) return;
        const n = try checkedU32(count);
        try enc.dispatchThreadgroups(
            &self.add_inplace_f32,
            .{ divCeilU64(@intCast(count), 1024), 1, 1 },
            .{ 256, 1, 1 },
            &.{ dst.binding(0), src.binding(1) },
            &.{BytesBinding.fromValue(u32, &n, 2)},
        );
    }

    pub fn encodeVisionPixelShuffle(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        src: BufferSlice,
        dst: BufferSlice,
        gh_m: usize,
        gw_m: usize,
        gw: usize,
        dv: usize,
        merge_size: usize,
    ) MetalError!void {
        const out_dim = merge_size * merge_size * dv;
        const num_tok = gh_m * gw_m;
        if (num_tok == 0 or out_dim == 0) return;
        const params = MusePixelShuffleParams{
            .gh_m = try checkedU32(gh_m),
            .gw_m = try checkedU32(gw_m),
            .gw = try checkedU32(gw),
            .dv = try checkedU32(dv),
            .merge_size = try checkedU32(merge_size),
        };
        try enc.dispatchThreadgroups(
            &self.vision_pixel_shuffle_f32,
            .{ divCeilU64(@intCast(out_dim), 256), @intCast(num_tok), 1 },
            .{ 256, 1, 1 },
            &.{ src.binding(0), dst.binding(1) },
            &.{BytesBinding.fromValue(MusePixelShuffleParams, &params, 2)},
        );
    }

    pub fn encodeScalelessRmsNorm(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        x: BufferSlice,
        rows: usize,
        dim: usize,
        eps: f32,
    ) MetalError!void {
        if (rows == 0) return;
        const params = MusePostNormParams{
            .seq_len = try checkedU32(rows),
            .hidden_size = try checkedU32(dim),
            .eps = eps,
        };
        const tg: u64 = @min(@as(u64, 256), self.scaleless_rmsnorm_f32.max_total_threads_per_threadgroup);
        try enc.dispatchThreadgroups(
            &self.scaleless_rmsnorm_f32,
            .{ @intCast(rows), 1, 1 },
            .{ tg, 1, 1 },
            &.{x.binding(0)},
            &.{BytesBinding.fromValue(MusePostNormParams, &params, 1)},
        );
    }

    pub fn encodeConvertBf16ToHint8Pc(
        self: *const MuseKernelLib,
        enc: *ComputeEncoder,
        src_bf16: BufferSlice,
        dst_i8: BufferSlice,
        dst_scales: BufferSlice,
        rows: usize,
        cols: usize,
        seed: u32,
    ) MetalError!void {
        if (rows == 0) return;
        const params = MuseConvertHint8Params{
            .rows = try checkedU32(rows),
            .cols = try checkedU32(cols),
            .num_blocks = try checkedU32(cols / config_mod.HINT8_BLOCK_SIZE),
            .seed = seed,
        };
        try enc.dispatchThreadgroups(
            &self.convert_bf16_to_hint8_pc,
            .{ @intCast(rows), 1, 1 },
            .{ 32, 1, 1 },
            &.{ src_bf16.binding(0), dst_i8.binding(1), dst_scales.binding(2) },
            &.{BytesBinding.fromValue(MuseConvertHint8Params, &params, 3)},
        );
    }

    pub fn encodeApplyPenaltiesVerifyF32(
        self: *const MuseKernelLib,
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
        if (work == 0) return;
        const params = MuseApplyPenaltiesParams{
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
            &.{BytesBinding.fromValue(MuseApplyPenaltiesParams, &params, 3)},
        );
    }

    pub fn encodeTopkSplitVF32(
        self: *const MuseKernelLib,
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
        const params = MuseTopKSplitVParams{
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
            &.{BytesBinding.fromValue(MuseTopKSplitVParams, &params, 4)},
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
            &.{BytesBinding.fromValue(MuseTopKSplitVParams, &params, 6)},
        );
    }

    pub fn encodeTopkSplitVStatsF32(
        self: *const MuseKernelLib,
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
        return self.encodeTopkSplitVStatsF32WithPost(
            enc,
            logits,
            part_ids,
            part_vals,
            part_flags,
            part_max,
            part_sum_exp,
            out_ids,
            out_vals,
            out_flags,
            out_sum_exp,
            m,
            vocab_size,
            top_k,
            inv_temp,
            0.0,
            0.0,
        );
    }

    pub fn encodeTopkSplitVStatsF32WithPost(
        self: *const MuseKernelLib,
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
        output_mult: f32,
        softcap: f32,
    ) MetalError!void {
        if (m == 0 or top_k == 0 or top_k > TOPK_SPLITV_MAX_K) return error.InvalidThreadgroupSize;
        const params = MuseTopKSplitVStatsParams{
            .m = try checkedU32(m),
            .vocab_size = try checkedU32(vocab_size),
            .top_k = try checkedU32(top_k),
            .num_splits = @intCast(TOPK_SPLITV_SPLITS),
            .inv_temp = inv_temp,
            .output_mult = output_mult,
            .softcap = softcap,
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
            &.{BytesBinding.fromValue(MuseTopKSplitVStatsParams, &params, 6)},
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
            &.{BytesBinding.fromValue(MuseTopKSplitVStatsParams, &params, 9)},
        );
    }
};
