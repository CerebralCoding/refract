const std = @import("std");
const core = @import("../core/mod.zig");
const metal = @import("../metal/mod.zig");
const config_mod = @import("config.zig");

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
const KvPrecision = metal.KvPrecision;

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

pub const GdnStepParams = extern struct {
    seq_len: u32,
    num_k_heads: u32,
    num_v_heads: u32,
    key_head_dim: u32,
    val_head_dim: u32,
    eps: f32,
    norm_eps: f32,
    q_scale: f32,
};

pub const PartialRopeParams = extern struct {
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_offset: u32,
    rope_theta: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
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

comptime {
    std.debug.assert(@sizeOf(GdnConvParams) == 16);
    std.debug.assert(@sizeOf(GdnStepParams) == 32);
    std.debug.assert(@sizeOf(PartialRopeParams) == 32);
    std.debug.assert(@sizeOf(PartialRopeChunkedPrefixParams) == 32);
    std.debug.assert(@sizeOf(SplitQGateParams) == 16);
    std.debug.assert(@sizeOf(GateElemParams) == 8);
}

fn checkedU32(val: usize) MetalError!u32 {
    return std.math.cast(u32, val) orelse error.InvalidThreadgroupSize;
}

/// Cached Metal 4 compute pipelines for Qwen3.8 / Qwen3.5 Gated DeltaNet & full attention ops.
pub const Qwen38KernelLib = struct {
    library: Library,
    gdn_conv1d_silu_f32: Pipeline,
    gdn_step_f32: Pipeline,
    gdn_prefill_f32: Pipeline,
    gdn_prefill_wy_f32: Pipeline,
    rope_partial_f32: Pipeline,
    rope_partial_chunked_prefix_f32: Pipeline,
    split_q_gate_f32: Pipeline,
    apply_sigmoid_gate_f32: Pipeline,

    pub fn init(device: *Device) MetalError!Qwen38KernelLib {
        return initFromData(device, qwen38_gdn_metallib_bytes);
    }

    pub fn initFromData(device: *Device, metallib_bytes: []const u8) MetalError!Qwen38KernelLib {
        var library = try device.loadLibraryFromData(metallib_bytes);
        errdefer library.deinit();

        var gdn_conv1d_silu_f32 = try library.createPipeline("qwen38_gdn_conv1d_silu_f32");
        errdefer gdn_conv1d_silu_f32.deinit();

        var gdn_step_f32 = try library.createPipeline("qwen38_gdn_step_f32");
        errdefer gdn_step_f32.deinit();

        var gdn_prefill_f32 = try library.createPipeline("qwen38_gdn_prefill_f32");
        errdefer gdn_prefill_f32.deinit();

        var gdn_prefill_wy_f32 = try library.createPipeline("qwen38_gdn_prefill_wy_f32");
        errdefer gdn_prefill_wy_f32.deinit();

        var rope_partial_f32 = try library.createPipeline("qwen38_rope_partial_f32");
        errdefer rope_partial_f32.deinit();

        var rope_partial_chunked_prefix_f32 = try library.createPipeline("qwen38_rope_partial_chunked_prefix_f32");
        errdefer rope_partial_chunked_prefix_f32.deinit();

        var split_q_gate_f32 = try library.createPipeline("qwen38_split_q_gate_f32");
        errdefer split_q_gate_f32.deinit();

        var apply_sigmoid_gate_f32 = try library.createPipeline("qwen38_apply_sigmoid_gate_f32");
        errdefer apply_sigmoid_gate_f32.deinit();

        return .{
            .library = library,
            .gdn_conv1d_silu_f32 = gdn_conv1d_silu_f32,
            .gdn_step_f32 = gdn_step_f32,
            .gdn_prefill_f32 = gdn_prefill_f32,
            .gdn_prefill_wy_f32 = gdn_prefill_wy_f32,
            .rope_partial_f32 = rope_partial_f32,
            .rope_partial_chunked_prefix_f32 = rope_partial_chunked_prefix_f32,
            .split_q_gate_f32 = split_q_gate_f32,
            .apply_sigmoid_gate_f32 = apply_sigmoid_gate_f32,
        };
    }

    pub fn deinit(self: *Qwen38KernelLib) void {
        self.apply_sigmoid_gate_f32.deinit();
        self.split_q_gate_f32.deinit();
        self.rope_partial_chunked_prefix_f32.deinit();
        self.rope_partial_f32.deinit();
        self.gdn_prefill_wy_f32.deinit();
        self.gdn_prefill_f32.deinit();
        self.gdn_step_f32.deinit();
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
        };
        const pipe: *const Pipeline = if (seq_len == 1)
            &self.gdn_step_f32
        else if (use_wy_prefill and key_head_dim <= 128 and val_head_dim <= 128)
            &self.gdn_prefill_wy_f32
        else
            &self.gdn_prefill_f32;

        const tg_x: u64 = 128;
        try enc.dispatchThreadgroups(
            pipe,
            .{ @intCast(num_v_heads), 1, 1 },
            .{ tg_x, 1, 1 },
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
        if (seq_len == 0 or rotary_dim == 0) return;
        const params = PartialRopeParams{
            .seq_len = try checkedU32(seq_len),
            .n_heads = try checkedU32(n_heads),
            .head_dim = try checkedU32(head_dim),
            .rotary_dim = try checkedU32(rotary_dim),
            .pos_offset = try checkedU32(pos_offset),
            .rope_theta = rope_theta,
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

    pub fn deinit(self: *MetalLinearWeight) void {
        switch (self.*) {
            .f32 => |*b| b.deinit(),
            .i8 => |*q| q.deinit(),
        }
    }

    pub fn byteLen(self: *const MetalLinearWeight) usize {
        return switch (self.*) {
            .f32 => |*b| @intCast(b.logical_bytes),
            .i8 => |*q| @intCast(q.weights.logical_bytes + q.scales.logical_bytes),
        };
    }
};

pub fn uploadF32Buffer(device: *Device, data: []const f32, mode: StorageMode) (MetalError || CoreError)!Buffer {
    const bytes = data.len * @sizeOf(f32);
    if (mode == .shared) {
        var buf = try device.allocShared(bytes);
        errdefer buf.deinit();
        try buf.writeSlice(f32, data);
        return buf;
    }
    var stage = try device.allocShared(bytes);
    defer stage.deinit();
    try stage.writeSlice(f32, data);

    var priv = try device.allocPrivate(bytes);
    errdefer priv.deinit();
    var cmd = try device.beginCommandBuffer();
    defer cmd.deinit();
    try cmd.encodeBlitCopy(&stage, 0, &priv, 0, @intCast(bytes));
    _ = try cmd.commitAndWait(null, "qwen38_upload_f32");
    return priv;
}

pub fn encodeLinearDispatch(
    photon_kernels: *const PhotonKernelLib,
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
            if (m >= 16 and ik.hasNaxF16()) {
                if (x_f16) |xf16| {
                    try ik.encodeMatmulNaxPerRowF16(enc, xf16, qw.weightsSlice(), qw.scalesSlice(), null, out, m, n, k);
                    return;
                }
            }
            try ik.encodeLinearPerRow(enc, x, qw.weightsSlice(), qw.scalesSlice(), null, out, m, n, k);
        },
    }
}

pub fn encodeLinearAddResidualDispatch(
    photon_kernels: *const PhotonKernelLib,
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
    if (m == 1 and w.* == .i8) {
        const ik = int8_kernels orelse return error.Metal4Unavailable;
        const qw = &w.i8;
        try ik.encodeMatvecPerRowAddResidual(enc, x, qw.weightsSlice(), qw.scalesSlice(), null, residual, out, 1, n, k);
        return;
    }
    try encodeLinearDispatch(photon_kernels, int8_kernels, enc, x, x_f16, w, tmp_sub_out, m, n, k);
    enc.memoryBarrier();
    try photon_kernels.encodeResidualAdd(enc, residual, tmp_sub_out, out, m * n);
}

pub fn encodeSwiGluMlp(
    photon_kernels: *const PhotonKernelLib,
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
    if (m == 1 and w_gate.* == .i8 and w_up.* == .i8) {
        const ik = int8_kernels orelse return error.Metal4Unavailable;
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
        enc.memoryBarrier();
        try encodeLinearAddResidualDispatch(photon_kernels, int8_kernels, enc, ffn_gate, null, w_down, residual, sub_out, out, 1, d, ff);
        return;
    }

    try encodeLinearDispatch(photon_kernels, int8_kernels, enc, normed, normed_f16, w_gate, ffn_gate, m, ff, d);
    try encodeLinearDispatch(photon_kernels, int8_kernels, enc, normed, normed_f16, w_up, ffn_up, m, ff, d);
    enc.memoryBarrier();

    if (m >= 16 and w_down.* == .i8 and int8_kernels != null and int8_kernels.?.hasNaxF16() and ffn_f16 != null) {
        try photon_kernels.encodeSiluMulToF16(enc, ffn_gate, ffn_up, ffn_f16.?, m * ff);
        enc.memoryBarrier();
        try encodeLinearAddResidualDispatch(photon_kernels, int8_kernels, enc, ffn_gate, ffn_f16, w_down, residual, sub_out, out, m, d, ff);
    } else {
        try photon_kernels.encodeSiluMul(enc, ffn_gate, ffn_up, ffn_gate, m * ff);
        enc.memoryBarrier();
        try encodeLinearAddResidualDispatch(photon_kernels, int8_kernels, enc, ffn_gate, null, w_down, residual, sub_out, out, m, d, ff);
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

pub const Qwen38MetalWeights = struct {
    allocator: std.mem.Allocator,
    config: Qwen38Config,
    precision: WeightPrecision,
    embed_tokens: Buffer, // [vocab_size, D] FP32
    final_norm: Buffer, // [D] FP32 (folded 1+w)
    lm_head: ?MetalLinearWeight, // null only when tied AND precision == .f32
    layers: []MetalLayerWeights,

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
        return total;
    }
};

// ============================================================================
// Vanilla Qwen3.5 / Qwen3.8 Metal Session (O(1) GDN + Full Growing KV Cache)
// ============================================================================

pub const MetalGdnLayerState = struct {
    conv_state: Buffer, // [conv_dim, conv_k] FP32
    ssm_state: Buffer, // [H_v, d_k, d_v] FP32

    pub fn init(device: *Device, cfg: *const Qwen38Config) MetalError!MetalGdnLayerState {
        const conv_bytes = cfg.convDim() * cfg.linear_conv_kernel_dim * @sizeOf(f32);
        const ssm_bytes = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * @sizeOf(f32);
        var conv_state = try device.allocShared(conv_bytes);
        errdefer conv_state.deinit();
        @memset(try conv_state.asBytesMut(), 0);

        var ssm_state = try device.allocShared(ssm_bytes);
        errdefer ssm_state.deinit();
        @memset(try ssm_state.asBytesMut(), 0);

        return .{ .conv_state = conv_state, .ssm_state = ssm_state };
    }

    pub fn deinit(self: *MetalGdnLayerState) void {
        self.ssm_state.deinit();
        self.conv_state.deinit();
    }

    pub fn reset(self: *MetalGdnLayerState) void {
        @memset(self.conv_state.asBytesMut() catch unreachable, 0);
        @memset(self.ssm_state.asBytesMut() catch unreachable, 0);
    }

    pub fn byteLen(self: *const MetalGdnLayerState) usize {
        return @intCast(self.conv_state.logical_bytes + self.ssm_state.logical_bytes);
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

pub const SessionOptions = struct {
    max_seq: usize = 2048,
    max_prefill_chunk: usize = 256,
    kv_precision: KvPrecision = .f32,
    use_wy_prefill: bool = false,
};

pub const SessionMemoryReport = struct {
    gdn_state_bytes: usize,
    full_kv_bytes: usize,
    scratch_bytes: usize,
    total_session_bytes: usize,
};

pub const Qwen38MetalSession = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    photon_kernels: *const PhotonKernelLib,
    qwen38_kernels: *const Qwen38KernelLib,
    int8_kernels: ?*const Int8KernelLib,
    weights: *const Qwen38MetalWeights,
    options: SessionOptions,
    pos: usize = 0,

    layer_states: []MetalLayerState,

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

        const layer_states = try allocator.alloc(MetalLayerState, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (layer_states[0..built]) |*s| s.deinit();
            allocator.free(layer_states);
        }
        for (0..cfg.num_hidden_layers) |li| {
            layer_states[li] = switch (cfg.layer_types[li]) {
                .linear_attention => .{ .linear_attention = try MetalGdnLayerState.init(device, cfg) },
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
        var normed_f16 = try device.allocPrivate(max_chunk * d * @sizeOf(u16));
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
        var ffn_f16 = try device.allocPrivate(max_chunk * ff * @sizeOf(u16));
        errdefer ffn_f16.deinit();
        var logits_buf = try device.allocShared(cfg.vocab_size * @sizeOf(f32));
        errdefer logits_buf.deinit();
        var argmax_vals = try device.allocPrivate(metal.photon_kernels.ARGMAX_MAX_BLOCKS * @sizeOf(f32));
        errdefer argmax_vals.deinit();
        var argmax_idxs = try device.allocPrivate(metal.photon_kernels.ARGMAX_MAX_BLOCKS * @sizeOf(u32));
        errdefer argmax_idxs.deinit();
        var argmax_out = try device.allocShared(@sizeOf(u32));
        errdefer argmax_out.deinit();

        const max_splits = metal.SPLITK_MAX_SPLITS;
        var splitk_max = try device.allocPrivate(cfg.num_attention_heads * max_splits * @sizeOf(f32));
        errdefer splitk_max.deinit();
        var splitk_sum = try device.allocPrivate(cfg.num_attention_heads * max_splits * @sizeOf(f32));
        errdefer splitk_sum.deinit();
        const splitk_out = try device.allocPrivate(cfg.num_attention_heads * max_splits * cfg.head_dim * @sizeOf(f32));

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
        };
    }

    pub fn deinit(self: *Qwen38MetalSession) void {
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
    }

    pub fn reset(self: *Qwen38MetalSession) void {
        self.pos = 0;
        for (self.layer_states) |*s| {
            switch (s.*) {
                .linear_attention => |*g| g.reset(),
                .full_attention => {},
            }
        }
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
        const cfg = &self.weights.config;
        const seq_len = tokens.len;
        for (tokens) |t| {
            if (t >= cfg.vocab_size) return error.InvalidTokenId;
        }
        @memcpy((try self.tok_buf.asSliceMut(u32))[0..seq_len], tokens);

        const d = cfg.hidden_size;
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
        const use_nax_f16 = (seq_len >= 16 and self.weights.precision == .i8 and self.int8_kernels != null and self.int8_kernels.?.hasNaxF16());

        var cmd = try self.device.beginCommandBuffer();
        defer cmd.deinit();
        var enc = try cmd.beginComputeEncoder();
        errdefer enc.end();

        // 1. Embedding lookup into hidden_a
        try self.photon_kernels.encodeEmbedLookup(
            &enc,
            BufferSlice.whole(&self.tok_buf),
            BufferSlice.whole(&self.weights.embed_tokens),
            BufferSlice.whole(&self.hidden_a),
            seq_len,
            cfg.vocab_size,
            d,
        );
        enc.memoryBarrier();

        const cur_in = BufferSlice.whole(&self.hidden_a);
        const cur_out = BufferSlice.whole(&self.hidden_b);

        for (0..cfg.num_hidden_layers) |li| {
            switch (self.weights.layers[li]) {
                .linear_attention => |*w| {
                    const st = &self.layer_states[li].linear_attention;
                    // Input RMSNorm
                    if (use_nax_f16) {
                        try self.photon_kernels.encodeRmsNormToF16(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed_f16), seq_len, d, cfg.rms_norm_eps);
                    } else {
                        try self.photon_kernels.encodeRmsNorm(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                    }
                    enc.memoryBarrier();

                    const nf16: ?BufferSlice = if (use_nax_f16) BufferSlice.whole(&self.normed_f16) else null;
                    try encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.in_proj_qkv, BufferSlice.whole(&self.qkv_buf), seq_len, conv_dim, d);
                    try encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.in_proj_z, BufferSlice.whole(&self.z_buf), seq_len, val_dim, d);
                    try encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.in_proj_a, BufferSlice.whole(&self.a_buf), seq_len, hv, d);
                    try encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.in_proj_b, BufferSlice.whole(&self.b_buf), seq_len, hv, d);
                    enc.memoryBarrier();

                    // Causal depthwise Conv1d + SiLU
                    try self.qwen38_kernels.encodeGdnConv1dSilu(
                        &enc,
                        BufferSlice.whole(&self.qkv_buf),
                        BufferSlice.whole(&w.conv1d),
                        BufferSlice.whole(&st.conv_state),
                        BufferSlice.whole(&self.qkv_conv_buf),
                        seq_len,
                        conv_dim,
                        ck,
                    );
                    enc.memoryBarrier();

                    // Gated DeltaNet recurrent/WY step + fused Gated RMSNorm
                    try self.qwen38_kernels.encodeGdnStepOrPrefill(
                        &enc,
                        BufferSlice.whole(&self.qkv_conv_buf),
                        BufferSlice.whole(&self.z_buf),
                        BufferSlice.whole(&self.a_buf),
                        BufferSlice.whole(&self.b_buf),
                        BufferSlice.whole(&w.a_log),
                        BufferSlice.whole(&w.dt_bias),
                        BufferSlice.whole(&w.norm_weight),
                        BufferSlice.whole(&st.ssm_state),
                        BufferSlice.whole(&self.gdn_out),
                        seq_len,
                        hk,
                        hv,
                        d_k,
                        d_v,
                        cfg.rms_norm_eps,
                        self.options.use_wy_prefill,
                    );
                    enc.memoryBarrier();

                    // Output projection + residual into cur_out
                    var gdn_f16: ?BufferSlice = null;
                    if (use_nax_f16) {
                        try self.int8_kernels.?.encodeCastF32ToF16(&enc, BufferSlice.whole(&self.gdn_out), BufferSlice.whole(&self.gdn_out_f16), seq_len * val_dim);
                        enc.memoryBarrier();
                        gdn_f16 = BufferSlice.whole(&self.gdn_out_f16);
                    }
                    try encodeLinearAddResidualDispatch(
                        self.photon_kernels,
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

                    // Post-attention RMSNorm + SwiGLU MLP + residual into cur_in (ping-pong)
                    if (use_nax_f16) {
                        try self.photon_kernels.encodeRmsNormToF16(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), BufferSlice.whole(&self.normed_f16), seq_len, d, cfg.rms_norm_eps);
                    } else {
                        try self.photon_kernels.encodeRmsNorm(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                    }
                    enc.memoryBarrier();

                    try encodeSwiGluMlp(
                        self.photon_kernels,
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
                },
                .full_attention => |*w| {
                    const st = &self.layer_states[li].full_attention;
                    if (use_nax_f16) {
                        try self.photon_kernels.encodeRmsNormToF16(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed_f16), seq_len, d, cfg.rms_norm_eps);
                    } else {
                        try self.photon_kernels.encodeRmsNorm(&enc, cur_in, BufferSlice.whole(&w.input_layernorm), BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                    }
                    enc.memoryBarrier();

                    const nf16: ?BufferSlice = if (use_nax_f16) BufferSlice.whole(&self.normed_f16) else null;
                    if (cfg.attn_output_gate) {
                        try encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.q_proj, BufferSlice.whole(&self.q_gate_buf), seq_len, q_proj_out, d);
                    } else {
                        try encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.q_proj, BufferSlice.whole(&self.q_buf), seq_len, q_dim, d);
                    }
                    try encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.k_proj, BufferSlice.whole(&self.k_buf), seq_len, kv_dim, d);
                    try encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), nf16, &w.v_proj, BufferSlice.whole(&self.v_buf), seq_len, kv_dim, d);
                    enc.memoryBarrier();

                    if (cfg.attn_output_gate) {
                        try self.qwen38_kernels.encodeSplitQGate(&enc, BufferSlice.whole(&self.q_gate_buf), BufferSlice.whole(&self.q_buf), BufferSlice.whole(&self.gate_buf), seq_len, n_heads, hd);
                        enc.memoryBarrier();
                    }

                    // Per-head QK-RMSNorm (folded 1+w)
                    try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.q_buf), BufferSlice.whole(&w.q_norm), BufferSlice.whole(&self.q_buf), seq_len * n_heads, hd, cfg.rms_norm_eps);
                    try self.photon_kernels.encodeRmsNorm(&enc, BufferSlice.whole(&self.k_buf), BufferSlice.whole(&w.k_norm), BufferSlice.whole(&self.k_buf), seq_len * n_kv, hd, cfg.rms_norm_eps);
                    enc.memoryBarrier();

                    // Partial RoPE on [0..rotary_dim)
                    try self.qwen38_kernels.encodePartialRopeInPlace(&enc, BufferSlice.whole(&self.q_buf), seq_len, n_heads, hd, rdim, self.pos, cfg.rope_theta);
                    try self.qwen38_kernels.encodePartialRopeInPlace(&enc, BufferSlice.whole(&self.k_buf), seq_len, n_kv, hd, rdim, self.pos, cfg.rope_theta);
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

                    // Attention output sigmoid gate epilogue: attn_out *= sigmoid(gate)
                    if (cfg.attn_output_gate) {
                        try self.qwen38_kernels.encodeApplySigmoidGate(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.gate_buf), seq_len * q_dim);
                        enc.memoryBarrier();
                    }

                    // Output projection + residual into cur_out
                    var attn_f16: ?BufferSlice = null;
                    if (use_nax_f16) {
                        try self.int8_kernels.?.encodeCastF32ToF16(&enc, BufferSlice.whole(&self.attn_out), BufferSlice.whole(&self.attn_out_f16), seq_len * q_dim);
                        enc.memoryBarrier();
                        attn_f16 = BufferSlice.whole(&self.attn_out_f16);
                    }
                    try encodeLinearAddResidualDispatch(
                        self.photon_kernels,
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

                    // Post-attention RMSNorm + SwiGLU MLP + residual into cur_in
                    if (use_nax_f16) {
                        try self.photon_kernels.encodeRmsNormToF16(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), BufferSlice.whole(&self.normed_f16), seq_len, d, cfg.rms_norm_eps);
                    } else {
                        try self.photon_kernels.encodeRmsNorm(&enc, cur_out, BufferSlice.whole(&w.post_attention_layernorm), BufferSlice.whole(&self.normed), seq_len, d, cfg.rms_norm_eps);
                    }
                    enc.memoryBarrier();

                    try encodeSwiGluMlp(
                        self.photon_kernels,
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
                },
            }
        }

        if (compute_logits) {
            const last_row_off: u64 = @intCast((seq_len - 1) * d * @sizeOf(f32));
            const last_hidden = BufferSlice.at(&self.hidden_a, last_row_off);
            try self.photon_kernels.encodeRmsNorm(&enc, last_hidden, BufferSlice.whole(&self.weights.final_norm), BufferSlice.whole(&self.normed), 1, d, cfg.rms_norm_eps);
            enc.memoryBarrier();

            if (self.weights.lm_head) |*h| {
                try encodeLinearDispatch(self.photon_kernels, self.int8_kernels, &enc, BufferSlice.whole(&self.normed), null, h, BufferSlice.whole(&self.logits_buf), 1, cfg.vocab_size, d);
            } else {
                try self.photon_kernels.encodeLinear(&enc, BufferSlice.whole(&self.normed), BufferSlice.whole(&self.weights.embed_tokens), null, BufferSlice.whole(&self.logits_buf), 1, cfg.vocab_size, d);
            }

            if (run_argmax) {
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

        enc.end();
        _ = try cmd.commitAndWait(null, "qwen38_forward");
        self.pos += seq_len;
    }
};
