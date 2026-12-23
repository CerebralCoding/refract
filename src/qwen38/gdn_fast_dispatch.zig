const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const gdn_metal = @import("gdn_metal.zig");

const MetalError = core.MetalError;
const Device = metal.Device;
const Buffer = metal.Buffer;
const Library = metal.Library;
const Pipeline = metal.Pipeline;
const ComputeEncoder = metal.ComputeEncoder;
const BytesBinding = metal.BytesBinding;
const BufferSlice = metal.BufferSlice;

const GdnStepParams = gdn_metal.GdnStepParams;
const BlockSparseSelectParams = gdn_metal.BlockSparseSelectParams;
const BlockSparseSdpaParams = gdn_metal.BlockSparseSdpaParams;

pub const GdnWy64ParParams = extern struct {
    seq_len: u32,
    num_k_heads: u32,
    num_v_heads: u32,
    tok_offset: u32,
    num_chunks: u32,
    gate_mode: u32 = 0,
    dv_splits: u32 = 4,
    _pad0: u32 = 0,
    eps: f32,
    norm_eps: f32,
    q_scale: f32,
    _pad1: f32 = 0.0,
};

pub const GDN_WY64_PAR_MAX_V_SLOTS: usize = 768; // 16 chunks * 48 heads (1024 tok/window for Qwen3.8-27B; Qwen4 32-head still uses 512 slots)
pub const GDN_WY64_PAR_MAX_K_SLOTS: usize = 256; // 16 chunks * 16 k-heads
const GDN_WY64_TILE_BYTES: usize = 64 * 128 * @sizeOf(f16);
const GDN_WY64_META_BYTES: usize = 1024;
pub const GDN_WY64_OFF_U: u64 = 0;
pub const GDN_WY64_OFF_NEGW: u64 = GDN_WY64_OFF_U + GDN_WY64_PAR_MAX_V_SLOTS * GDN_WY64_TILE_BYTES;
pub const GDN_WY64_OFF_OINTER: u64 = GDN_WY64_OFF_NEGW + GDN_WY64_PAR_MAX_V_SLOTS * GDN_WY64_TILE_BYTES;
pub const GDN_WY64_OFF_KNORM: u64 = GDN_WY64_OFF_OINTER + GDN_WY64_PAR_MAX_V_SLOTS * GDN_WY64_TILE_BYTES;
pub const GDN_WY64_OFF_QNORM: u64 = GDN_WY64_OFF_KNORM + GDN_WY64_PAR_MAX_K_SLOTS * GDN_WY64_TILE_BYTES;
pub const GDN_WY64_OFF_META: u64 = GDN_WY64_OFF_QNORM + GDN_WY64_PAR_MAX_K_SLOTS * GDN_WY64_TILE_BYTES;
const GDN_WY64_SCRATCH_BYTES: usize = @intCast(GDN_WY64_OFF_META + GDN_WY64_PAR_MAX_V_SLOTS * GDN_WY64_META_BYTES);

pub const SPLIT_KV_DECODE_SPLITS: usize = 4;
pub const SPLIT_KV_PREFILL_SPLITS: usize = 8;
pub const SPLIT_KV_MIN_SELECTED_BLOCKS: usize = 16;

pub const W8A8SwiGluParams = extern struct {
    m: u32,
    n: u32,
    k: u32,
    num_blocks: u32,
    flags: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const LmHeadArgmaxParams = extern struct {
    m: u32,
    vocab_size: u32,
    k: u32,
    num_blocks: u32,
    cols_per_block: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const LM_HEAD_ARGMAX_MAX_BLOCKS: usize = 512;

fn checkedU32(val: usize) MetalError!u32 {
    return std.math.cast(u32, val) orelse error.InvalidThreadgroupSize;
}

/// Self-contained Metal 4 compute pipeline library for Track K2 fast kernels:
/// - GDN WY-64 prefill (`d_k == 128`, `d_v == 128`, `seq_len >= 64`)
/// - 3-pass 11+11+10-bit order-preserving IEEE-754 Radix Top-K
/// - Half-tile `B=32` `simdgroup_half8x8` Block-Sparse SDPA prefill (`f32`/`i8`/`q4`)
/// - Split-KV (`S=4`) Block-Sparse SDPA decode (`f32`/`i8`/`q4`) + online-softmax merge
pub const Qwen38FastKernelLib = struct {
    library: Library,
    has_nax: bool,
    gdn_prefill_wy64_hd128_f32: Pipeline,
    gdn_prefill_wy64_hd128_f16out: Pipeline,
    gdn_wy64_par_stage1_nax: ?Pipeline,
    gdn_wy64_par_stage2_dv32_nax: ?Pipeline,
    gdn_wy64_par_stage2_dv64_nax: ?Pipeline,
    gdn_wy64_par_stage3_nax_f32: ?Pipeline,
    gdn_wy64_par_stage3_nax_f16out: ?Pipeline,
    gdn_wy64_scratch: ?Buffer,
    block_sparse_score_decode: Pipeline,
    block_sparse_score_prefill: Pipeline,
    block_sparse_radix_topk: Pipeline,
    block_sparse_sdpa_prefill_fast_f32: Pipeline,
    block_sparse_sdpa_prefill_fast_i8: Pipeline,
    block_sparse_sdpa_prefill_fast_q4: Pipeline,
    block_sparse_sdpa_prefill_fast_splitk_i8: Pipeline,
    block_sparse_sdpa_prefill_fast_splitk_q4: Pipeline,
    block_sparse_sdpa_decode_splitk_f32: Pipeline,
    block_sparse_sdpa_decode_splitk_i8: Pipeline,
    block_sparse_sdpa_decode_splitk_q4: Pipeline,
    dense_sdpa_prefill_fast_f32: Pipeline,
    dense_sdpa_prefill_fast_i8: Pipeline,
    dense_sdpa_prefill_gqa_nax_f32: ?Pipeline,
    dense_sdpa_prefill_gqa_nax_i8: ?Pipeline,
    dense_sdpa_prefill_gqa32_nax_f32: ?Pipeline,
    dense_sdpa_prefill_gqa32_nax_i8: ?Pipeline,
    dense_sdpa_verify_gqa32_splitk_nax_f32: ?Pipeline,
    dense_sdpa_verify_gqa32_splitk_nax_i8: ?Pipeline,
    dense_sdpa_prefill_gqa64_nax_f32: ?Pipeline,
    dense_sdpa_prefill_gqa64_nax_i8: ?Pipeline,
    dense_sdpa_verify_gqa64_splitk_nax_f32: ?Pipeline,
    dense_sdpa_verify_gqa64_splitk_nax_i8: ?Pipeline,
    matmul_i8_w8a8_pc_swiglu_layouts_f32: ?Pipeline,
    matmul_i8_w8a8_pc_swiglu_narrow_sg4_f32: ?Pipeline,
    lm_head_argmax_nax_f16_stage1: ?Pipeline,
    lm_head_argmax_smallm_f32_stage1: Pipeline,
    lm_head_argmax_stage2: Pipeline,
    dense_sdpa_prefill_fast_q4: Pipeline,
    dense_sdpa_prefill_fast_splitk_f32: Pipeline,
    dense_sdpa_prefill_fast_splitk_i8: Pipeline,
    dense_sdpa_prefill_fast_splitk_q4: Pipeline,
    dense_sdpa_decode_splitk_f32: Pipeline,
    dense_sdpa_decode_splitk_i8: Pipeline,
    dense_sdpa_decode_gqa6_splitk_i8: Pipeline,
    dense_sdpa_decode_splitk_q4: Pipeline,
    block_sparse_splitk_merge: Pipeline,

    pub fn init(device: *Device) MetalError!Qwen38FastKernelLib {
        return initFromData(device, gdn_metal.qwen38_gdn_metallib_bytes);
    }

    pub fn initFromData(device: *Device, metallib_bytes: []const u8) MetalError!Qwen38FastKernelLib {
        var lib: Qwen38FastKernelLib = undefined;
        lib.library = try device.loadLibraryFromData(metallib_bytes);
        errdefer lib.library.deinit();

        const hw_nax = device.info.supports_apple10 and device.info.supports_metal4;
        const jobs = [_]Pipeline.ParallelJob{
            .{ .fn_name = "qwen38_gdn_prefill_wy64_hd128_f32", .dst_req = &lib.gdn_prefill_wy64_hd128_f32 },
            .{ .fn_name = "qwen38_gdn_prefill_wy64_hd128_f16out", .dst_req = &lib.gdn_prefill_wy64_hd128_f16out },
            .{ .fn_name = "qwen38_block_sparse_score_decode", .dst_req = &lib.block_sparse_score_decode },
            .{ .fn_name = "qwen38_block_sparse_score_prefill", .dst_req = &lib.block_sparse_score_prefill },
            .{ .fn_name = "qwen38_block_sparse_radix_topk", .dst_req = &lib.block_sparse_radix_topk },
            .{ .fn_name = "qwen38_block_sparse_sdpa_prefill_fast_f32", .dst_req = &lib.block_sparse_sdpa_prefill_fast_f32 },
            .{ .fn_name = "qwen38_block_sparse_sdpa_prefill_fast_i8", .dst_req = &lib.block_sparse_sdpa_prefill_fast_i8 },
            .{ .fn_name = "qwen38_block_sparse_sdpa_prefill_fast_q4", .dst_req = &lib.block_sparse_sdpa_prefill_fast_q4 },
            .{ .fn_name = "qwen38_block_sparse_sdpa_prefill_fast_splitk_i8", .dst_req = &lib.block_sparse_sdpa_prefill_fast_splitk_i8 },
            .{ .fn_name = "qwen38_block_sparse_sdpa_prefill_fast_splitk_q4", .dst_req = &lib.block_sparse_sdpa_prefill_fast_splitk_q4 },
            .{ .fn_name = "qwen38_block_sparse_sdpa_decode_splitk_f32", .dst_req = &lib.block_sparse_sdpa_decode_splitk_f32 },
            .{ .fn_name = "qwen38_block_sparse_sdpa_decode_splitk_i8", .dst_req = &lib.block_sparse_sdpa_decode_splitk_i8 },
            .{ .fn_name = "qwen38_block_sparse_sdpa_decode_splitk_q4", .dst_req = &lib.block_sparse_sdpa_decode_splitk_q4 },
            .{ .fn_name = "qwen38_dense_sdpa_prefill_fast_f32", .dst_req = &lib.dense_sdpa_prefill_fast_f32 },
            .{ .fn_name = "qwen38_dense_sdpa_prefill_fast_i8", .dst_req = &lib.dense_sdpa_prefill_fast_i8 },
            .{ .fn_name = "qwen38_dense_sdpa_prefill_fast_q4", .dst_req = &lib.dense_sdpa_prefill_fast_q4 },
            .{ .fn_name = "qwen38_dense_sdpa_prefill_fast_splitk_f32", .dst_req = &lib.dense_sdpa_prefill_fast_splitk_f32 },
            .{ .fn_name = "qwen38_dense_sdpa_prefill_fast_splitk_i8", .dst_req = &lib.dense_sdpa_prefill_fast_splitk_i8 },
            .{ .fn_name = "qwen38_dense_sdpa_prefill_fast_splitk_q4", .dst_req = &lib.dense_sdpa_prefill_fast_splitk_q4 },
            .{ .fn_name = "qwen38_dense_sdpa_decode_splitk_f32", .dst_req = &lib.dense_sdpa_decode_splitk_f32 },
            .{ .fn_name = "qwen38_dense_sdpa_decode_splitk_i8", .dst_req = &lib.dense_sdpa_decode_splitk_i8 },
            .{ .fn_name = "qwen38_dense_sdpa_decode_gqa6_splitk_i8", .dst_req = &lib.dense_sdpa_decode_gqa6_splitk_i8 },
            .{ .fn_name = "qwen38_dense_sdpa_decode_splitk_q4", .dst_req = &lib.dense_sdpa_decode_splitk_q4 },
            .{ .fn_name = "qwen38_block_sparse_splitk_merge", .dst_req = &lib.block_sparse_splitk_merge },
            .{ .fn_name = "qwen38_gdn_wy64_par_stage1_nax", .dst_opt = &lib.gdn_wy64_par_stage1_nax, .enabled = hw_nax },
            .{ .fn_name = "qwen38_gdn_wy64_par_stage2_dv32_nax", .dst_opt = &lib.gdn_wy64_par_stage2_dv32_nax, .enabled = hw_nax },
            .{ .fn_name = "qwen38_gdn_wy64_par_stage2_dv64_nax", .dst_opt = &lib.gdn_wy64_par_stage2_dv64_nax, .enabled = hw_nax },
            .{ .fn_name = "qwen38_gdn_wy64_par_stage3_nax_f32", .dst_opt = &lib.gdn_wy64_par_stage3_nax_f32, .enabled = hw_nax },
            .{ .fn_name = "qwen38_gdn_wy64_par_stage3_nax_f16out", .dst_opt = &lib.gdn_wy64_par_stage3_nax_f16out, .enabled = hw_nax },
            .{ .fn_name = "qwen38_dense_sdpa_prefill_gqa_nax_f32", .dst_opt = &lib.dense_sdpa_prefill_gqa_nax_f32, .enabled = hw_nax },
            .{ .fn_name = "qwen38_dense_sdpa_prefill_gqa_nax_i8", .dst_opt = &lib.dense_sdpa_prefill_gqa_nax_i8, .enabled = hw_nax },
            .{ .fn_name = "qwen38_dense_sdpa_prefill_gqa32_nax_f32", .dst_opt = &lib.dense_sdpa_prefill_gqa32_nax_f32, .enabled = hw_nax },
            .{ .fn_name = "qwen38_dense_sdpa_prefill_gqa32_nax_i8", .dst_opt = &lib.dense_sdpa_prefill_gqa32_nax_i8, .enabled = hw_nax },
            .{ .fn_name = "qwen38_dense_sdpa_verify_gqa32_splitk_nax_f32", .dst_opt = &lib.dense_sdpa_verify_gqa32_splitk_nax_f32, .enabled = hw_nax },
            .{ .fn_name = "qwen38_dense_sdpa_verify_gqa32_splitk_nax_i8", .dst_opt = &lib.dense_sdpa_verify_gqa32_splitk_nax_i8, .enabled = hw_nax },
            .{ .fn_name = "qwen38_dense_sdpa_prefill_gqa64_nax_f32", .dst_opt = &lib.dense_sdpa_prefill_gqa64_nax_f32, .enabled = hw_nax },
            .{ .fn_name = "qwen38_dense_sdpa_prefill_gqa64_nax_i8", .dst_opt = &lib.dense_sdpa_prefill_gqa64_nax_i8, .enabled = hw_nax },
            .{ .fn_name = "qwen38_dense_sdpa_verify_gqa64_splitk_nax_f32", .dst_opt = &lib.dense_sdpa_verify_gqa64_splitk_nax_f32, .enabled = hw_nax },
            .{ .fn_name = "qwen38_dense_sdpa_verify_gqa64_splitk_nax_i8", .dst_opt = &lib.dense_sdpa_verify_gqa64_splitk_nax_i8, .enabled = hw_nax },
            .{ .fn_name = "qwen38_matmul_i8_w8a8_pc_swiglu_layouts_f32", .dst_opt = &lib.matmul_i8_w8a8_pc_swiglu_layouts_f32, .enabled = hw_nax },
            .{ .fn_name = "qwen38_matmul_i8_w8a8_pc_swiglu_narrow_sg4_f32", .dst_opt = &lib.matmul_i8_w8a8_pc_swiglu_narrow_sg4_f32, .enabled = hw_nax },
            .{ .fn_name = "qwen38_lm_head_argmax_nax_f16_stage1", .dst_opt = &lib.lm_head_argmax_nax_f16_stage1, .enabled = hw_nax },
            .{ .fn_name = "qwen38_lm_head_argmax_smallm_f32_stage1", .dst_req = &lib.lm_head_argmax_smallm_f32_stage1 },
            .{ .fn_name = "qwen38_lm_head_argmax_stage2", .dst_req = &lib.lm_head_argmax_stage2 },
        };
        try Pipeline.initManyParallel(device, &lib.library, &jobs);

        const has_par_nax = hw_nax and
            lib.gdn_wy64_par_stage1_nax != null and
            lib.gdn_wy64_par_stage2_dv32_nax != null and
            lib.gdn_wy64_par_stage2_dv64_nax != null and
            lib.gdn_wy64_par_stage3_nax_f32 != null and
            lib.gdn_wy64_par_stage3_nax_f16out != null;

        lib.has_nax = has_par_nax;
        lib.gdn_wy64_scratch = if (has_par_nax) device.allocPrivate(GDN_WY64_SCRATCH_BYTES) catch |err| {
            lib.gdn_wy64_scratch = null;
            lib.deinit();
            return err;
        } else null;

        return lib;
    }

    pub fn deinit(self: *Qwen38FastKernelLib) void {
        self.lm_head_argmax_stage2.deinit();
        self.lm_head_argmax_smallm_f32_stage1.deinit();
        if (self.lm_head_argmax_nax_f16_stage1) |*p| p.deinit();
        if (self.matmul_i8_w8a8_pc_swiglu_narrow_sg4_f32) |*p| p.deinit();
        if (self.matmul_i8_w8a8_pc_swiglu_layouts_f32) |*p| p.deinit();
        if (self.dense_sdpa_verify_gqa64_splitk_nax_i8) |*p| p.deinit();
        if (self.dense_sdpa_verify_gqa64_splitk_nax_f32) |*p| p.deinit();
        if (self.dense_sdpa_prefill_gqa64_nax_i8) |*p| p.deinit();
        if (self.dense_sdpa_prefill_gqa64_nax_f32) |*p| p.deinit();
        if (self.dense_sdpa_verify_gqa32_splitk_nax_i8) |*p| p.deinit();
        if (self.dense_sdpa_verify_gqa32_splitk_nax_f32) |*p| p.deinit();
        if (self.dense_sdpa_prefill_gqa32_nax_i8) |*p| p.deinit();
        if (self.dense_sdpa_prefill_gqa32_nax_f32) |*p| p.deinit();
        if (self.dense_sdpa_prefill_gqa_nax_i8) |*p| p.deinit();
        if (self.dense_sdpa_prefill_gqa_nax_f32) |*p| p.deinit();
        if (self.gdn_wy64_scratch) |*b| b.deinit();
        if (self.gdn_wy64_par_stage3_nax_f16out) |*p| p.deinit();
        if (self.gdn_wy64_par_stage3_nax_f32) |*p| p.deinit();
        if (self.gdn_wy64_par_stage2_dv64_nax) |*p| p.deinit();
        if (self.gdn_wy64_par_stage2_dv32_nax) |*p| p.deinit();
        if (self.gdn_wy64_par_stage1_nax) |*p| p.deinit();
        self.block_sparse_splitk_merge.deinit();
        self.dense_sdpa_decode_splitk_q4.deinit();
        self.dense_sdpa_decode_gqa6_splitk_i8.deinit();
        self.dense_sdpa_decode_splitk_i8.deinit();
        self.dense_sdpa_decode_splitk_f32.deinit();
        self.dense_sdpa_prefill_fast_splitk_q4.deinit();
        self.dense_sdpa_prefill_fast_splitk_i8.deinit();
        self.dense_sdpa_prefill_fast_splitk_f32.deinit();
        self.dense_sdpa_prefill_fast_q4.deinit();
        self.dense_sdpa_prefill_fast_i8.deinit();
        self.dense_sdpa_prefill_fast_f32.deinit();
        self.block_sparse_sdpa_decode_splitk_q4.deinit();
        self.block_sparse_sdpa_decode_splitk_i8.deinit();
        self.block_sparse_sdpa_decode_splitk_f32.deinit();
        self.block_sparse_sdpa_prefill_fast_splitk_q4.deinit();
        self.block_sparse_sdpa_prefill_fast_splitk_i8.deinit();
        self.block_sparse_sdpa_prefill_fast_q4.deinit();
        self.block_sparse_sdpa_prefill_fast_i8.deinit();
        self.block_sparse_sdpa_prefill_fast_f32.deinit();
        self.block_sparse_radix_topk.deinit();
        self.block_sparse_score_prefill.deinit();
        self.block_sparse_score_decode.deinit();
        self.gdn_prefill_wy64_hd128_f16out.deinit();
        self.gdn_prefill_wy64_hd128_f32.deinit();
        self.library.deinit();
    }

    pub fn encodeGdnPrefillWy64Hd128F32(
        self: *const Qwen38FastKernelLib,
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
        norm_eps: f32,
    ) MetalError!void {
        return self.encodeGdnPrefillWy64Hd128F32WithGate(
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
            norm_eps,
            0,
        );
    }

    pub fn encodeGdnPrefillWy64SingleTgHd128F32WithGate(
        self: *const Qwen38FastKernelLib,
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
        norm_eps: f32,
        gate_mode: u32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const q_scale: f32 = 1.0 / @sqrt(@as(f32, 128.0));
        const params = GdnStepParams{
            .seq_len = try checkedU32(seq_len),
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .key_head_dim = 128,
            .val_head_dim = 128,
            .eps = 1e-6,
            .norm_eps = norm_eps,
            .q_scale = q_scale,
            .gate_mode = gate_mode,
        };
        try enc.dispatchThreadgroups(
            &self.gdn_prefill_wy64_hd128_f32,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ 256, 1, 1 },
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

    pub fn encodeGdnPrefillWy64ParallelHd128(
        self: *const Qwen38FastKernelLib,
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
        norm_eps: f32,
        gate_mode: u32,
        f16_out: bool,
        dv_splits: u32,
    ) MetalError!void {
        if (seq_len == 0) return;
        const scratch = &(self.gdn_wy64_scratch orelse return error.PipelineCreationFailed);
        const s1_pipe = &(self.gdn_wy64_par_stage1_nax orelse return error.PipelineCreationFailed);
        const use_dv64 = (dv_splits == 2);
        const s2_pipe = &(if (use_dv64)
            (self.gdn_wy64_par_stage2_dv64_nax orelse return error.PipelineCreationFailed)
        else
            (self.gdn_wy64_par_stage2_dv32_nax orelse return error.PipelineCreationFailed));
        const s3_pipe = &(if (f16_out) (self.gdn_wy64_par_stage3_nax_f16out orelse return error.PipelineCreationFailed) else (self.gdn_wy64_par_stage3_nax_f32 orelse return error.PipelineCreationFailed));

        const max_chunks_v = GDN_WY64_PAR_MAX_V_SLOTS / num_v_heads;
        const max_chunks_k = GDN_WY64_PAR_MAX_K_SLOTS / num_k_heads;
        const win_chunks_cap = @min(max_chunks_v, max_chunks_k);
        if (win_chunks_cap == 0) return error.InvalidThreadgroupSize;

        const u_slice = BufferSlice.at(scratch, GDN_WY64_OFF_U);
        const negw_slice = BufferSlice.at(scratch, GDN_WY64_OFF_NEGW);
        const ointer_slice = BufferSlice.at(scratch, GDN_WY64_OFF_OINTER);
        const knorm_slice = BufferSlice.at(scratch, GDN_WY64_OFF_KNORM);
        const qnorm_slice = BufferSlice.at(scratch, GDN_WY64_OFF_QNORM);
        const meta_slice = BufferSlice.at(scratch, GDN_WY64_OFF_META);

        const q_scale: f32 = 1.0 / @sqrt(@as(f32, 128.0));
        const total_chunks: usize = (seq_len + 63) / 64;
        const eff_splits: u32 = if (use_dv64) 2 else 4;
        const s2_threads: u64 = if (use_dv64) 256 else 128;

        var chunk_off: usize = 0;
        while (chunk_off < total_chunks) {
            if (chunk_off > 0) enc.memoryBarrier();
            const win_chunks = @min(win_chunks_cap, total_chunks - chunk_off);
            const params = GdnWy64ParParams{
                .seq_len = try checkedU32(seq_len),
                .num_k_heads = try checkedU32(num_k_heads),
                .num_v_heads = try checkedU32(num_v_heads),
                .tok_offset = try checkedU32(chunk_off * 64),
                .num_chunks = try checkedU32(win_chunks),
                .gate_mode = gate_mode,
                .dv_splits = eff_splits,
                .eps = 1e-6,
                .norm_eps = norm_eps,
                .q_scale = q_scale,
            };

            // Stage 1: Parallel Intra-Chunk WY-64 (Grid = (win_chunks, num_v_heads, 1))
            try enc.dispatchThreadgroups(
                s1_pipe,
                .{ @intCast(win_chunks), @intCast(num_v_heads), 1 },
                .{ 256, 1, 1 },
                &.{
                    qkv_conv.binding(0),
                    a_in.binding(1),
                    b_in.binding(2),
                    a_log.binding(3),
                    dt_bias.binding(4),
                    u_slice.binding(5),
                    negw_slice.binding(6),
                    knorm_slice.binding(7),
                    qnorm_slice.binding(8),
                    meta_slice.binding(9),
                },
                &.{BytesBinding.fromValue(GdnWy64ParParams, &params, 10)},
            );
            enc.memoryBarrier();

            // Stage 2: Resident-State Inter-Chunk Recurrence (Grid = (num_v_heads, eff_splits, 1))
            try enc.dispatchThreadgroups(
                s2_pipe,
                .{ @intCast(num_v_heads), @intCast(eff_splits), 1 },
                .{ s2_threads, 1, 1 },
                &.{
                    state.binding(0),
                    u_slice.binding(1),
                    negw_slice.binding(2),
                    ointer_slice.binding(3),
                    knorm_slice.binding(4),
                    qnorm_slice.binding(5),
                    meta_slice.binding(6),
                },
                &.{BytesBinding.fromValue(GdnWy64ParParams, &params, 7)},
            );
            enc.memoryBarrier();

            // Stage 3: Parallel Output NAX GEMM + Fused Gated RMSNorm (Grid = (win_chunks, num_v_heads, 1))
            try enc.dispatchThreadgroups(
                s3_pipe,
                .{ @intCast(win_chunks), @intCast(num_v_heads), 1 },
                .{ 256, 1, 1 },
                &.{
                    qnorm_slice.binding(0),
                    knorm_slice.binding(1),
                    u_slice.binding(2),
                    ointer_slice.binding(3),
                    meta_slice.binding(4),
                    z_in.binding(5),
                    norm_w.binding(6),
                    out.binding(7),
                },
                &.{BytesBinding.fromValue(GdnWy64ParParams, &params, 8)},
            );

            chunk_off += win_chunks;
        }
    }

    pub fn encodeGdnPrefillWy64Hd128F32WithGate(
        self: *const Qwen38FastKernelLib,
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
        norm_eps: f32,
        gate_mode: u32,
    ) MetalError!void {
        if (seq_len == 0) return;
        if (self.has_nax and seq_len > 64 and num_k_heads > 0 and num_v_heads > 0 and
            num_v_heads <= GDN_WY64_PAR_MAX_V_SLOTS and num_k_heads <= GDN_WY64_PAR_MAX_K_SLOTS)
        {
            return self.encodeGdnPrefillWy64ParallelHd128(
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
                norm_eps,
                gate_mode,
                false,
                4,
            );
        }
        return self.encodeGdnPrefillWy64SingleTgHd128F32WithGate(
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
            norm_eps,
            gate_mode,
        );
    }

    pub fn encodeGdnPrefillWy64Hd128F16Out(
        self: *const Qwen38FastKernelLib,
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
        norm_eps: f32,
    ) MetalError!void {
        return self.encodeGdnPrefillWy64Hd128F16OutWithGate(
            enc,
            qkv_conv,
            z_in,
            a_in,
            b_in,
            a_log,
            dt_bias,
            norm_w,
            state,
            out_f16,
            seq_len,
            num_k_heads,
            num_v_heads,
            norm_eps,
            0,
        );
    }

    pub fn encodeGdnPrefillWy64Hd128F16OutWithGate(
        self: *const Qwen38FastKernelLib,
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
        norm_eps: f32,
        gate_mode: u32,
    ) MetalError!void {
        if (seq_len == 0) return;
        if (self.has_nax and seq_len > 64 and num_k_heads > 0 and num_v_heads > 0 and
            num_v_heads <= GDN_WY64_PAR_MAX_V_SLOTS and num_k_heads <= GDN_WY64_PAR_MAX_K_SLOTS)
        {
            return self.encodeGdnPrefillWy64ParallelHd128(
                enc,
                qkv_conv,
                z_in,
                a_in,
                b_in,
                a_log,
                dt_bias,
                norm_w,
                state,
                out_f16,
                seq_len,
                num_k_heads,
                num_v_heads,
                norm_eps,
                gate_mode,
                true,
                4,
            );
        }
        const q_scale: f32 = 1.0 / @sqrt(@as(f32, 128.0));
        const params = GdnStepParams{
            .seq_len = try checkedU32(seq_len),
            .num_k_heads = try checkedU32(num_k_heads),
            .num_v_heads = try checkedU32(num_v_heads),
            .key_head_dim = 128,
            .val_head_dim = 128,
            .eps = 1e-6,
            .norm_eps = norm_eps,
            .q_scale = q_scale,
            .gate_mode = gate_mode,
        };
        try enc.dispatchThreadgroups(
            &self.gdn_prefill_wy64_hd128_f16out,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ 256, 1, 1 },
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

    pub fn encodeBlockSparseRadixTopK(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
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
        tile_size: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const eff_tile = @max(@as(usize, 1), tile_size);
        const slots_y: u64 = @intCast((q_len + eff_tile - 1) / eff_tile);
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
            .tile_size = try checkedU32(eff_tile),
        };
        try enc.dispatchThreadgroups(
            &self.block_sparse_radix_topk,
            .{ @intCast(n_heads), slots_y, 1 },
            .{ 256, 1, 1 },
            &.{ block_scores.binding(0), selected_blocks.binding(1), num_selected.binding(2) },
            &.{BytesBinding.fromValue(BlockSparseSelectParams, &params, 3)},
        );
    }

    pub fn encodeBlockSparseSelectDecodeRadix(
        self: *const Qwen38FastKernelLib,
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

    pub fn encodeBlockSparseSelectPrefillRadix(
        self: *const Qwen38FastKernelLib,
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

    pub fn encodeBlockSparseSdpaPrefillFastF32(
        self: *const Qwen38FastKernelLib,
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
            &self.block_sparse_sdpa_prefill_fast_f32,
            .{ @intCast(n_heads), q_tiles, 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), selected_blocks.binding(3), num_selected.binding(4), out.binding(5) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 6)},
        );
    }

    pub fn encodeBlockSparseSdpaPrefillFastI8(
        self: *const Qwen38FastKernelLib,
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
            &self.block_sparse_sdpa_prefill_fast_i8,
            .{ @intCast(n_heads), q_tiles, 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), k_scales.binding(3), v_scales.binding(4), selected_blocks.binding(5), num_selected.binding(6), out.binding(7) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 8)},
        );
    }

    pub fn encodeBlockSparseSdpaPrefillFastQ4(
        self: *const Qwen38FastKernelLib,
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
            &self.block_sparse_sdpa_prefill_fast_q4,
            .{ @intCast(n_heads), q_tiles, 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), selected_blocks.binding(3), num_selected.binding(4), out.binding(5) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 6)},
        );
    }

    pub fn encodeBlockSparseSdpaPrefillFastSplitKI8(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        selected_blocks: BufferSlice,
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
        block_size: usize,
        max_seq: usize,
        max_selected: usize,
        num_splits: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const splits = @max(@as(usize, 1), num_splits);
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
            ._pad0 = try checkedU32(splits),
        };
        const q_tiles: u64 = (@as(u64, @intCast(q_len)) + 15) / 16;
        try enc.dispatchThreadgroups(
            &self.block_sparse_sdpa_prefill_fast_splitk_i8,
            .{ @intCast(n_heads), @intCast(splits), q_tiles },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_fine.binding(1),
                v_fine.binding(2),
                k_scales.binding(3),
                v_scales.binding(4),
                selected_blocks.binding(5),
                num_selected.binding(6),
                partial_out.binding(7),
                partial_ml.binding(8),
            },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 9)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.block_sparse_splitk_merge,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 256, 1, 1 },
            &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 3)},
        );
    }

    pub fn encodeBlockSparseSdpaPrefillFastSplitKQ4(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        selected_blocks: BufferSlice,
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
        block_size: usize,
        max_seq: usize,
        max_selected: usize,
        num_splits: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const splits = @max(@as(usize, 1), num_splits);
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
            ._pad0 = try checkedU32(splits),
        };
        const q_tiles: u64 = (@as(u64, @intCast(q_len)) + 15) / 16;
        try enc.dispatchThreadgroups(
            &self.block_sparse_sdpa_prefill_fast_splitk_q4,
            .{ @intCast(n_heads), @intCast(splits), q_tiles },
            .{ 128, 1, 1 },
            &.{
                q.binding(0),
                k_fine.binding(1),
                v_fine.binding(2),
                selected_blocks.binding(3),
                num_selected.binding(4),
                partial_out.binding(5),
                partial_ml.binding(6),
            },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 7)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.block_sparse_splitk_merge,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 256, 1, 1 },
            &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 3)},
        );
    }

    pub fn encodeBlockSparseSdpaDecodeSplitKF32(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        selected_blocks: BufferSlice,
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
        block_size: usize,
        max_seq: usize,
        max_selected: usize,
        num_splits: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const splits = @max(@as(usize, 1), num_splits);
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
            ._pad0 = try checkedU32(splits),
        };
        try enc.dispatchThreadgroups(
            &self.block_sparse_sdpa_decode_splitk_f32,
            .{ @intCast(n_heads), @intCast(splits), @intCast(q_len) },
            .{ 256, 1, 1 },
            &.{
                q.binding(0),
                k_fine.binding(1),
                v_fine.binding(2),
                selected_blocks.binding(3),
                num_selected.binding(4),
                partial_out.binding(5),
                partial_ml.binding(6),
            },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 7)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.block_sparse_splitk_merge,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 256, 1, 1 },
            &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 3)},
        );
    }

    pub fn encodeBlockSparseSdpaDecodeSplitKI8(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        selected_blocks: BufferSlice,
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
        block_size: usize,
        max_seq: usize,
        max_selected: usize,
        num_splits: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const splits = @max(@as(usize, 1), num_splits);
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
            ._pad0 = try checkedU32(splits),
        };
        try enc.dispatchThreadgroups(
            &self.block_sparse_sdpa_decode_splitk_i8,
            .{ @intCast(n_heads), @intCast(splits), @intCast(q_len) },
            .{ 256, 1, 1 },
            &.{
                q.binding(0),
                k_fine.binding(1),
                v_fine.binding(2),
                k_scales.binding(3),
                v_scales.binding(4),
                selected_blocks.binding(5),
                num_selected.binding(6),
                partial_out.binding(7),
                partial_ml.binding(8),
            },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 9)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.block_sparse_splitk_merge,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 256, 1, 1 },
            &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 3)},
        );
    }

    pub fn encodeBlockSparseSdpaDecodeSplitKQ4(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        selected_blocks: BufferSlice,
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
        block_size: usize,
        max_seq: usize,
        max_selected: usize,
        num_splits: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const splits = @max(@as(usize, 1), num_splits);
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
            ._pad0 = try checkedU32(splits),
        };
        try enc.dispatchThreadgroups(
            &self.block_sparse_sdpa_decode_splitk_q4,
            .{ @intCast(n_heads), @intCast(splits), @intCast(q_len) },
            .{ 256, 1, 1 },
            &.{
                q.binding(0),
                k_fine.binding(1),
                v_fine.binding(2),
                selected_blocks.binding(3),
                num_selected.binding(4),
                partial_out.binding(5),
                partial_ml.binding(6),
            },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 7)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.block_sparse_splitk_merge,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 256, 1, 1 },
            &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 3)},
        );
    }

    pub fn encodeDenseSdpaPrefillFastF32(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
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
            .max_selected = 0,
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        if (self.dense_sdpa_prefill_gqa32_nax_f32) |*gqa32_pipe| {
            if (head_dim == 256 and n_kv_heads > 0 and n_heads >= n_kv_heads and (n_heads % n_kv_heads) == 0 and q_len >= 32) {
                const gqa = n_heads / n_kv_heads;
                const heads_per_tg: usize = if (gqa == 8 or gqa == 4 or gqa == 2) gqa else if ((gqa % 2) == 0) 2 else 1;
                const toks_per_tg: usize = 32 / heads_per_tg;
                const h_groups: u64 = @intCast(n_heads / heads_per_tg);
                const q_tiles: u64 = @intCast((q_len + toks_per_tg - 1) / toks_per_tg);
                return enc.dispatchThreadgroups(
                    gqa32_pipe,
                    .{ h_groups, q_tiles, 1 },
                    .{ 256, 1, 1 },
                    &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), out.binding(3) },
                    &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 4)},
                );
            }
        }
        if (self.dense_sdpa_prefill_gqa_nax_f32) |*gqa_pipe| {
            if (head_dim == 256 and n_kv_heads > 0 and n_heads >= n_kv_heads and (n_heads % n_kv_heads) == 0 and q_len >= 16) {
                const gqa = n_heads / n_kv_heads;
                const heads_per_tg: usize = if (gqa == 8 or gqa == 4 or gqa == 2) gqa else if ((gqa % 2) == 0) 2 else 1;
                const toks_per_tg: usize = 16 / heads_per_tg;
                const h_groups: u64 = @intCast(n_heads / heads_per_tg);
                const q_tiles: u64 = @intCast((q_len + toks_per_tg - 1) / toks_per_tg);
                return enc.dispatchThreadgroups(
                    gqa_pipe,
                    .{ h_groups, q_tiles, 1 },
                    .{ 128, 1, 1 },
                    &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), out.binding(3) },
                    &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 4)},
                );
            }
        }
        const q_tiles: u64 = (@as(u64, @intCast(q_len)) + 15) / 16;
        try enc.dispatchThreadgroups(
            &self.dense_sdpa_prefill_fast_f32,
            .{ @intCast(n_heads), q_tiles, 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 4)},
        );
    }

    pub fn encodeDenseSdpaPrefillFastI8(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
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
            .max_selected = 0,
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        if (self.dense_sdpa_prefill_gqa32_nax_i8) |*gqa32_pipe| {
            if (head_dim == 256 and n_kv_heads > 0 and n_heads >= n_kv_heads and (n_heads % n_kv_heads) == 0 and q_len >= 32) {
                const gqa = n_heads / n_kv_heads;
                const heads_per_tg: usize = if (gqa == 8 or gqa == 4 or gqa == 2) gqa else if ((gqa % 2) == 0) 2 else 1;
                const toks_per_tg: usize = 32 / heads_per_tg;
                const h_groups: u64 = @intCast(n_heads / heads_per_tg);
                const q_tiles: u64 = @intCast((q_len + toks_per_tg - 1) / toks_per_tg);
                return enc.dispatchThreadgroups(
                    gqa32_pipe,
                    .{ h_groups, q_tiles, 1 },
                    .{ 256, 1, 1 },
                    &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), k_scales.binding(3), v_scales.binding(4), out.binding(5) },
                    &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 6)},
                );
            }
        }
        if (self.dense_sdpa_prefill_gqa_nax_i8) |*gqa_pipe| {
            if (head_dim == 256 and n_kv_heads > 0 and n_heads >= n_kv_heads and (n_heads % n_kv_heads) == 0 and q_len >= 16) {
                const gqa = n_heads / n_kv_heads;
                const heads_per_tg: usize = if (gqa == 8 or gqa == 4 or gqa == 2) gqa else if ((gqa % 2) == 0) 2 else 1;
                const toks_per_tg: usize = 16 / heads_per_tg;
                const h_groups: u64 = @intCast(n_heads / heads_per_tg);
                const q_tiles: u64 = @intCast((q_len + toks_per_tg - 1) / toks_per_tg);
                return enc.dispatchThreadgroups(
                    gqa_pipe,
                    .{ h_groups, q_tiles, 1 },
                    .{ 128, 1, 1 },
                    &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), k_scales.binding(3), v_scales.binding(4), out.binding(5) },
                    &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 6)},
                );
            }
        }
        const q_tiles: u64 = (@as(u64, @intCast(q_len)) + 15) / 16;
        try enc.dispatchThreadgroups(
            &self.dense_sdpa_prefill_fast_i8,
            .{ @intCast(n_heads), q_tiles, 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), k_scales.binding(3), v_scales.binding(4), out.binding(5) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 6)},
        );
    }

    pub fn encodeDenseSdpaPrefillFastQ4(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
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
            .max_selected = 0,
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        const q_tiles: u64 = (@as(u64, @intCast(q_len)) + 15) / 16;
        try enc.dispatchThreadgroups(
            &self.dense_sdpa_prefill_fast_q4,
            .{ @intCast(n_heads), q_tiles, 1 },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), out.binding(3) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 4)},
        );
    }

    pub fn encodeDenseSdpaPrefillFastSplitKF32(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
        num_splits: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const splits = @max(@as(usize, 1), num_splits);
        const params = BlockSparseSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .block_size = try checkedU32(block_size),
            .max_seq = try checkedU32(max_seq),
            .max_selected = 0,
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            ._pad0 = try checkedU32(splits),
        };
        const q_tiles: u64 = (@as(u64, @intCast(q_len)) + 15) / 16;
        if (self.dense_sdpa_verify_gqa32_splitk_nax_f32) |*gqa32_pipe| {
            if (head_dim == 256 and n_kv_heads > 0 and n_heads >= n_kv_heads and (n_heads % n_kv_heads) == 0 and ((n_heads / n_kv_heads) % 2) == 0) {
                const gqa = n_heads / n_kv_heads;
                const heads_per_tg: usize = if (gqa == 6 and q_len <= 15) 6 else if ((gqa == 8 or gqa == 4) and q_len <= 8) gqa else 2;
                const toks_per_tg: usize = 32 / heads_per_tg;
                const h_groups: u64 = @intCast(n_heads / heads_per_tg);
                const gqa_q_tiles: u64 = @intCast((q_len + toks_per_tg - 1) / toks_per_tg);
                try enc.dispatchThreadgroups(
                    gqa32_pipe,
                    .{ h_groups, @intCast(splits), gqa_q_tiles },
                    .{ 256, 1, 1 },
                    &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), partial_out.binding(3), partial_ml.binding(4) },
                    &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 5)},
                );
                enc.memoryBarrier();
                return enc.dispatchThreadgroups(
                    &self.block_sparse_splitk_merge,
                    .{ @intCast(n_heads), @intCast(q_len), 1 },
                    .{ 256, 1, 1 },
                    &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
                    &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 3)},
                );
            }
        }
        try enc.dispatchThreadgroups(
            &self.dense_sdpa_prefill_fast_splitk_f32,
            .{ @intCast(n_heads), @intCast(splits), q_tiles },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), partial_out.binding(3), partial_ml.binding(4) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 5)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.block_sparse_splitk_merge,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 256, 1, 1 },
            &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 3)},
        );
    }

    pub fn encodeDenseSdpaPrefillFastSplitKI8(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
        num_splits: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const splits = @max(@as(usize, 1), num_splits);
        const params = BlockSparseSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .block_size = try checkedU32(block_size),
            .max_seq = try checkedU32(max_seq),
            .max_selected = 0,
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            ._pad0 = try checkedU32(splits),
        };
        const q_tiles: u64 = (@as(u64, @intCast(q_len)) + 15) / 16;
        if (self.dense_sdpa_verify_gqa32_splitk_nax_i8) |*gqa32_pipe| {
            if (head_dim == 256 and n_kv_heads > 0 and n_heads >= n_kv_heads and (n_heads % n_kv_heads) == 0 and ((n_heads / n_kv_heads) % 2) == 0) {
                const gqa = n_heads / n_kv_heads;
                const heads_per_tg: usize = if (gqa == 6 and q_len <= 15) 6 else if ((gqa == 8 or gqa == 4) and q_len <= 8) gqa else 2;
                const toks_per_tg: usize = 32 / heads_per_tg;
                const h_groups: u64 = @intCast(n_heads / heads_per_tg);
                const gqa_q_tiles: u64 = @intCast((q_len + toks_per_tg - 1) / toks_per_tg);
                try enc.dispatchThreadgroups(
                    gqa32_pipe,
                    .{ h_groups, @intCast(splits), gqa_q_tiles },
                    .{ 256, 1, 1 },
                    &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), k_scales.binding(3), v_scales.binding(4), partial_out.binding(5), partial_ml.binding(6) },
                    &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 7)},
                );
                enc.memoryBarrier();
                return enc.dispatchThreadgroups(
                    &self.block_sparse_splitk_merge,
                    .{ @intCast(n_heads), @intCast(q_len), 1 },
                    .{ 256, 1, 1 },
                    &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
                    &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 3)},
                );
            }
        }
        try enc.dispatchThreadgroups(
            &self.dense_sdpa_prefill_fast_splitk_i8,
            .{ @intCast(n_heads), @intCast(splits), q_tiles },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), k_scales.binding(3), v_scales.binding(4), partial_out.binding(5), partial_ml.binding(6) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 7)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.block_sparse_splitk_merge,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 256, 1, 1 },
            &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 3)},
        );
    }

    pub fn encodeDenseSdpaPrefillFastSplitKQ4(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
        num_splits: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const splits = @max(@as(usize, 1), num_splits);
        const params = BlockSparseSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .block_size = try checkedU32(block_size),
            .max_seq = try checkedU32(max_seq),
            .max_selected = 0,
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            ._pad0 = try checkedU32(splits),
        };
        const q_tiles: u64 = (@as(u64, @intCast(q_len)) + 15) / 16;
        try enc.dispatchThreadgroups(
            &self.dense_sdpa_prefill_fast_splitk_q4,
            .{ @intCast(n_heads), @intCast(splits), q_tiles },
            .{ 128, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), partial_out.binding(3), partial_ml.binding(4) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 5)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.block_sparse_splitk_merge,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 256, 1, 1 },
            &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 3)},
        );
    }

    pub fn encodeDenseSdpaDecodeSplitKF32(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
        num_splits: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const splits = @max(@as(usize, 1), num_splits);
        const params = BlockSparseSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .block_size = try checkedU32(block_size),
            .max_seq = try checkedU32(max_seq),
            .max_selected = 0,
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            ._pad0 = try checkedU32(splits),
        };
        try enc.dispatchThreadgroups(
            &self.dense_sdpa_decode_splitk_f32,
            .{ @intCast(n_heads), @intCast(splits), @intCast(q_len) },
            .{ 256, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), partial_out.binding(3), partial_ml.binding(4) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 5)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.block_sparse_splitk_merge,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 256, 1, 1 },
            &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 3)},
        );
    }

    pub fn encodeDenseSdpaDecodeSplitKI8(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
        num_splits: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const splits = @max(@as(usize, 1), num_splits);
        const params = BlockSparseSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .block_size = try checkedU32(block_size),
            .max_seq = try checkedU32(max_seq),
            .max_selected = 0,
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            ._pad0 = try checkedU32(splits),
        };
        if (head_dim == 256 and n_kv_heads > 0 and n_heads >= n_kv_heads and (n_heads % n_kv_heads) == 0 and (n_heads / n_kv_heads) <= 8) {
            const dst_buf = if (splits == 1) out else partial_out;
            try enc.dispatchThreadgroups(
                &self.dense_sdpa_decode_gqa6_splitk_i8,
                .{ @intCast(n_kv_heads), @intCast(splits), @intCast(q_len) },
                .{ 256, 1, 1 },
                &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), k_scales.binding(3), v_scales.binding(4), dst_buf.binding(5), partial_ml.binding(6) },
                &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 7)},
            );
            if (splits == 1) return;
            enc.memoryBarrier();
            return enc.dispatchThreadgroups(
                &self.block_sparse_splitk_merge,
                .{ @intCast(n_heads), @intCast(q_len), 1 },
                .{ 256, 1, 1 },
                &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
                &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 3)},
            );
        }
        try enc.dispatchThreadgroups(
            &self.dense_sdpa_decode_splitk_i8,
            .{ @intCast(n_heads), @intCast(splits), @intCast(q_len) },
            .{ 256, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), k_scales.binding(3), v_scales.binding(4), partial_out.binding(5), partial_ml.binding(6) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 7)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.block_sparse_splitk_merge,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 256, 1, 1 },
            &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 3)},
        );
    }

    pub fn encodeDenseSdpaDecodeSplitKQ4(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
        num_splits: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const splits = @max(@as(usize, 1), num_splits);
        const params = BlockSparseSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .block_size = try checkedU32(block_size),
            .max_seq = try checkedU32(max_seq),
            .max_selected = 0,
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            ._pad0 = try checkedU32(splits),
        };
        try enc.dispatchThreadgroups(
            &self.dense_sdpa_decode_splitk_q4,
            .{ @intCast(n_heads), @intCast(splits), @intCast(q_len) },
            .{ 256, 1, 1 },
            &.{ q.binding(0), k_fine.binding(1), v_fine.binding(2), partial_out.binding(3), partial_ml.binding(4) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 5)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.block_sparse_splitk_merge,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 256, 1, 1 },
            &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 3)},
        );
    }

    pub fn hasDenseSdpaGqa64NaxI8(self: *const Qwen38FastKernelLib) bool {
        return self.dense_sdpa_prefill_gqa64_nax_i8 != null and self.dense_sdpa_verify_gqa64_splitk_nax_i8 != null;
    }

    pub fn hasW8A8PcSwiGluNax(self: *const Qwen38FastKernelLib) bool {
        return self.matmul_i8_w8a8_pc_swiglu_layouts_f32 != null and self.matmul_i8_w8a8_pc_swiglu_narrow_sg4_f32 != null;
    }

    pub fn hasLmHeadArgmaxNaxF16(self: *const Qwen38FastKernelLib) bool {
        return self.lm_head_argmax_nax_f16_stage1 != null;
    }

    pub fn encodeDenseSdpaPrefillGqa64NaxI8(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q_f16: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const pipe = &(self.dense_sdpa_prefill_gqa64_nax_i8 orelse return error.PipelineCreationFailed);
        const gqa = n_heads / n_kv_heads;
        const q_tiles: u64 = @intCast((q_len * gqa + 63) / 64);
        const params = BlockSparseSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .block_size = try checkedU32(block_size),
            .max_seq = try checkedU32(max_seq),
            .max_selected = 0,
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(n_kv_heads), q_tiles, 1 },
            .{ 256, 1, 1 },
            &.{ q_f16.binding(0), k_fine.binding(1), v_fine.binding(2), k_scales.binding(3), v_scales.binding(4), out.binding(5) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 6)},
        );
    }

    pub fn encodeDenseSdpaVerifyGqa64SplitKNaxI8Stage1(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q_f16: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
        num_splits: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const pipe = &(self.dense_sdpa_verify_gqa64_splitk_nax_i8 orelse return error.PipelineCreationFailed);
        const splits = @max(@as(usize, 1), num_splits);
        const gqa = n_heads / n_kv_heads;
        const q_tiles: u64 = @intCast((q_len * gqa + 63) / 64);
        const params = BlockSparseSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = try checkedU32(kv_len),
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = try checkedU32(n_kv_heads),
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = try checkedU32(q_pos_offset),
            .block_size = try checkedU32(block_size),
            .max_seq = try checkedU32(max_seq),
            .max_selected = 0,
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            ._pad0 = try checkedU32(splits),
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(n_kv_heads), @intCast(splits), q_tiles },
            .{ 256, 1, 1 },
            &.{ q_f16.binding(0), k_fine.binding(1), v_fine.binding(2), k_scales.binding(3), v_scales.binding(4), partial_out.binding(5), partial_ml.binding(6) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 7)},
        );
    }

    pub fn encodeSplitKMerge(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        n_heads: usize,
        head_dim: usize,
        num_splits: usize,
    ) MetalError!void {
        if (q_len == 0) return;
        const splits = @max(@as(usize, 1), num_splits);
        const params = BlockSparseSdpaParams{
            .q_len = try checkedU32(q_len),
            .kv_len = 0,
            .n_heads = try checkedU32(n_heads),
            .n_kv_heads = 1,
            .head_dim = try checkedU32(head_dim),
            .q_pos_offset = 0,
            .block_size = 32,
            .max_seq = 0,
            .max_selected = 0,
            .num_groups = try checkedU32((head_dim + 31) / 32),
            .scale = 1.0,
            ._pad0 = try checkedU32(splits),
        };
        try enc.dispatchThreadgroups(
            &self.block_sparse_splitk_merge,
            .{ @intCast(n_heads), @intCast(q_len), 1 },
            .{ 256, 1, 1 },
            &.{ partial_out.binding(0), partial_ml.binding(1), out.binding(2) },
            &.{BytesBinding.fromValue(BlockSparseSdpaParams, &params, 3)},
        );
    }

    pub fn encodeDenseSdpaVerifyGqa64SplitKNaxI8(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        q_f16: BufferSlice,
        k_fine: BufferSlice,
        v_fine: BufferSlice,
        k_scales: BufferSlice,
        v_scales: BufferSlice,
        partial_out: BufferSlice,
        partial_ml: BufferSlice,
        out: BufferSlice,
        q_len: usize,
        kv_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_pos_offset: usize,
        block_size: usize,
        max_seq: usize,
        num_splits: usize,
    ) MetalError!void {
        try self.encodeDenseSdpaVerifyGqa64SplitKNaxI8Stage1(
            enc,
            q_f16,
            k_fine,
            v_fine,
            k_scales,
            v_scales,
            partial_out,
            partial_ml,
            q_len,
            kv_len,
            n_heads,
            n_kv_heads,
            head_dim,
            q_pos_offset,
            block_size,
            max_seq,
            num_splits,
        );
        enc.memoryBarrier();
        try self.encodeSplitKMerge(enc, partial_out, partial_ml, out, q_len, n_heads, head_dim, num_splits);
    }

    pub fn encodeMatmulI8W8A8PcSwiGlu(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        x_i8: BufferSlice,
        x_scales: BufferSlice,
        w_gate: BufferSlice,
        s_gate: BufferSlice,
        w_up: BufferSlice,
        s_up: BufferSlice,
        out: BufferSlice,
        m: usize,
        n: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or n == 0) return;
        const b = metal.int8_kernels.w8a8_hadamard_block_size;
        if (k == 0 or (k % b) != 0) return error.InvalidThreadgroupSize;
        const num_blocks = k / b;
        if (m < 48) {
            const pipe = &(self.matmul_i8_w8a8_pc_swiglu_narrow_sg4_f32 orelse return error.PipelineCreationFailed);
            const padded_m = std.mem.alignForward(usize, m, 16);
            const x_avail = if (x_i8.buffer.logical_bytes > x_i8.offset) x_i8.buffer.logical_bytes - x_i8.offset else 0;
            const flags: u32 = if (padded_m > m and x_avail >= padded_m * k) 2 else 0;
            const params = W8A8SwiGluParams{
                .m = try checkedU32(m),
                .n = try checkedU32(n),
                .k = try checkedU32(k),
                .num_blocks = try checkedU32(num_blocks),
                .flags = flags,
            };
            try enc.dispatchThreadgroups(
                pipe,
                .{ (@as(u64, @intCast(n)) + 31) / 32, (@as(u64, @intCast(m)) + 15) / 16, 1 },
                .{ 128, 1, 1 },
                &.{ x_i8.binding(0), x_scales.binding(1), w_gate.binding(2), s_gate.binding(3), w_up.binding(4), s_up.binding(5), out.binding(6) },
                &.{BytesBinding.fromValue(W8A8SwiGluParams, &params, 7)},
            );
            return;
        }
        const pipe = &(self.matmul_i8_w8a8_pc_swiglu_layouts_f32 orelse return error.PipelineCreationFailed);
        const params = W8A8SwiGluParams{
            .m = try checkedU32(m),
            .n = try checkedU32(n),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ (@as(u64, @intCast(n)) + 63) / 64, (@as(u64, @intCast(m)) + 63) / 64, 1 },
            .{ 128, 1, 1 },
            &.{ x_i8.binding(0), x_scales.binding(1), w_gate.binding(2), s_gate.binding(3), w_up.binding(4), s_up.binding(5), out.binding(6) },
            &.{BytesBinding.fromValue(W8A8SwiGluParams, &params, 7)},
        );
    }

    pub fn encodeLmHeadArgmaxNaxF16(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        x_f16: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        part_vals: BufferSlice,
        part_idxs: BufferSlice,
        out_tok: BufferSlice,
        m: usize,
        vocab_size: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or vocab_size == 0 or k < 64 or (k % 64) != 0) return error.InvalidThreadgroupSize;
        const pipe = &(self.lm_head_argmax_nax_f16_stage1 orelse return error.PipelineCreationFailed);
        const raw_cols = (vocab_size + LM_HEAD_ARGMAX_MAX_BLOCKS - 1) / LM_HEAD_ARGMAX_MAX_BLOCKS;
        const cols_per_block = @max(@as(usize, 512), std.mem.alignForward(usize, raw_cols, 32));
        const num_blocks = (vocab_size + cols_per_block - 1) / cols_per_block;
        const params = LmHeadArgmaxParams{
            .m = try checkedU32(m),
            .vocab_size = try checkedU32(vocab_size),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .cols_per_block = try checkedU32(cols_per_block),
        };
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_blocks), (@as(u64, @intCast(m)) + 15) / 16, 1 },
            .{ 256, 1, 1 },
            &.{ x_f16.binding(0), w_i8.binding(1), w_scales.binding(2), part_vals.binding(3), part_idxs.binding(4) },
            &.{BytesBinding.fromValue(LmHeadArgmaxParams, &params, 5)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.lm_head_argmax_stage2,
            .{ @intCast(m), 1, 1 },
            .{ 256, 1, 1 },
            &.{ part_vals.binding(0), part_idxs.binding(1), out_tok.binding(2) },
            &.{BytesBinding.fromValue(LmHeadArgmaxParams, &params, 3)},
        );
    }

    pub fn encodeLmHeadArgmaxSmallMF32(
        self: *const Qwen38FastKernelLib,
        enc: *ComputeEncoder,
        x_f32: BufferSlice,
        w_i8: BufferSlice,
        w_scales: BufferSlice,
        part_vals: BufferSlice,
        part_idxs: BufferSlice,
        out_tok: BufferSlice,
        m: usize,
        vocab_size: usize,
        k: usize,
    ) MetalError!void {
        if (m == 0 or m > 4 or vocab_size == 0 or (k % 16) != 0) return error.InvalidThreadgroupSize;
        const target_blocks: usize = @min(LM_HEAD_ARGMAX_MAX_BLOCKS, @max(@as(usize, 1), (vocab_size + 255) / 256));
        const cols_per_block = (vocab_size + target_blocks - 1) / target_blocks;
        const num_blocks = (vocab_size + cols_per_block - 1) / cols_per_block;
        const params = LmHeadArgmaxParams{
            .m = try checkedU32(m),
            .vocab_size = try checkedU32(vocab_size),
            .k = try checkedU32(k),
            .num_blocks = try checkedU32(num_blocks),
            .cols_per_block = try checkedU32(cols_per_block),
        };
        try enc.dispatchThreadgroups(
            &self.lm_head_argmax_smallm_f32_stage1,
            .{ @intCast(num_blocks), 1, 1 },
            .{ 128, 1, 1 },
            &.{ x_f32.binding(0), w_i8.binding(1), w_scales.binding(2), part_vals.binding(3), part_idxs.binding(4) },
            &.{BytesBinding.fromValue(LmHeadArgmaxParams, &params, 5)},
        );
        enc.memoryBarrier();
        try enc.dispatchThreadgroups(
            &self.lm_head_argmax_stage2,
            .{ @intCast(m), 1, 1 },
            .{ 256, 1, 1 },
            &.{ part_vals.binding(0), part_idxs.binding(1), out_tok.binding(2) },
            &.{BytesBinding.fromValue(LmHeadArgmaxParams, &params, 3)},
        );
    }
};
